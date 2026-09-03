"""Helpers for worktree-backed coding competitions."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
import shutil
import subprocess
import tempfile


# Verification runs the project's own test command, and running it rewrites
# lockfiles and build output. Those are not the worker's contribution, but they
# land in its diff all the same -- so the first task to integrate brings a
# lockfile, the second collides on it, and a complete task is discarded over a
# file nobody wrote. `scoring.py` already excludes these from a judged diff for
# the same reason; an integrated diff needs it more, because there the noise
# does not merely mislead, it destroys work.
GENERATED_EXCLUDES = (
    ":(exclude)package-lock.json",
    ":(exclude)npm-shrinkwrap.json",
    ":(exclude)yarn.lock",
    ":(exclude)pnpm-lock.yaml",
    ":(exclude)bun.lockb",
    ":(exclude)Cargo.lock",
    ":(exclude)poetry.lock",
    ":(exclude)Pipfile.lock",
    ":(exclude)composer.lock",
    ":(exclude)Gemfile.lock",
    ":(exclude)go.sum",
    ":(exclude)*.lock",
    # Both forms per directory: `**/dist/**` does not match a top-level `dist/`,
    # which is exactly where a single-package project puts its build output.
    *(
        spec
        for name in ("node_modules", "dist", "build", ".next", "target")
        for spec in (f":(exclude){name}/**", f":(exclude)**/{name}/**")
    ),
)


def unborn_head_reason(cwd: str | None = None) -> str | None:
    """Why worktree-based workflows cannot run here, or None when they can.

    Solve/pipeline/fanout branch worktrees from HEAD and diff against it, so a
    directory with no repository -- or a freshly `git init`ed one with no
    commits (an unborn HEAD) -- fails deep inside git with a cryptic fatal,
    after the planning turn has already been paid for. Callers check this up
    front so the failure is instant and tells the user the actual fix.
    """
    where = cwd or os.getcwd()
    try:
        probe = subprocess.run(
            ["git", "rev-parse", "--verify", "-q", "HEAD"],
            cwd=where, capture_output=True, timeout=30,
        )
        if probe.returncode == 0:
            return None
        inside = subprocess.run(
            ["git", "rev-parse", "--is-inside-work-tree"],
            cwd=where, capture_output=True, timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return "git is unavailable -- verified workflows need a git repository"
    if inside.returncode != 0 or inside.stdout.strip() != b"true":
        return (
            "this directory is not a git repository -- verified workflows "
            "branch from and roll back to commits; run `git init` and make "
            "an initial commit first"
        )
    return (
        "this repository has no commits yet -- verified workflows diff "
        "against HEAD; make an initial commit first (even "
        "`git commit --allow-empty -m start` unblocks it)"
    )


class WorktreeSetupError(RuntimeError):
    """A worktree could not be prepared, said as a sentence a user can act on."""


# What git's own text means, and what to do about it. Each entry is a marker
# git writes and the next step it implies; the list is deliberately short --
# every entry is a failure seen in a real run, and a guess dressed up as advice
# costs more than the silence it replaces.
_GIT_ADVICE = (
    ("already exists", "clear that path, or run `git worktree prune`, and try again"),
    ("already checked out", "run `git worktree prune` and try again"),
    ("missing but already registered", "run `git worktree prune` and try again"),
    (
        "No space left on device",
        "free space in the worktree cache, or point CASCADE_WORKTREE_ROOT at a "
        "disk with room, and try again",
    ),
    (
        "Permission denied",
        "check write permission on the worktree cache, or point "
        "CASCADE_WORKTREE_ROOT somewhere writable, and try again",
    ),
    (
        "index.lock",
        "another git process is using this repository -- let it finish (or "
        "remove the stale lock it left) and try again",
    ),
)


def _worktree_failure(event: str, exc: BaseException) -> str:
    """Say what happened, what it cost, and what to do -- git's text last.

    A raw `fatal: ...` is an error message where help belongs (Norman, The
    Design of Everyday Things, pp. 39-40): it names the mechanism and leaves
    the consequence and the next step to be guessed. The consequence is always
    the same and always worth stating, because it is the thing the user is
    actually afraid of: the run did not start, and their own tree is untouched.
    Advice is only ever offered for a failure we recognise.
    """
    detail = " ".join(str(exc).split()) or "git command failed"
    consequence = "the run did not start and nothing in your working tree changed"
    for marker, advice in _GIT_ADVICE:
        if marker in detail:
            return f"{event} -- {consequence}; {advice}. git said: {detail}"
    return f"{event} -- {consequence}. git said: {detail}"


@dataclass(frozen=True)
class PreparedWorktree:
    """A per-provider git worktree prepared from the current repo state."""

    provider: str
    path: str


@dataclass(frozen=True)
class WorktreeSnapshot:
    """Captured git state from an isolated worktree after execution.

    ``baseline_ref`` is what the diffs were taken against. It matters to the
    user-facing apply hint: verification commits guardrail baselines inside
    the worktree, so a plain ``git diff`` (implicit HEAD) there shows only the
    final step's leftovers, not the run's whole contribution.
    """

    status: str = ""
    changed_files: tuple[str, ...] = ()
    diff_stat: str = ""
    diff_excerpt: str = ""
    baseline_ref: str = "HEAD"


@dataclass
class WorktreeManager:
    """Create detached git worktrees that mirror the current working tree."""

    cwd: str | None = None
    diff_excerpt_chars: int = 6000
    repo_root: str = field(init=False)
    temp_root: str = field(init=False)
    _source_patch: str = field(init=False, repr=False)
    _untracked_files: tuple[str, ...] = field(init=False, repr=False)
    _baseline_refs: dict[str, str] = field(init=False, default_factory=dict, repr=False)
    _prepared: dict[str, PreparedWorktree] = field(init=False, default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        base_cwd = Path(self.cwd or os.getcwd()).resolve()
        # Asked before `rev-parse`, not after it: outside a repository git's own
        # answer is a bare fatal, while this one says why a worktree workflow
        # needs a repo and what to run. It is raised rather than wrapped because
        # nothing here failed -- the precondition was never met.
        reason = unborn_head_reason(str(base_cwd))
        if reason:
            raise RuntimeError(reason)
        # Everything else is setup that can fail on the machine rather than in
        # the request -- an unwritable cache, a full disk, a locked index. Those
        # are exactly the failures `_GIT_ADVICE` has advice for, and they all
        # happen here rather than in prepare(), so the wrapper belongs here too.
        try:
            self.repo_root = self._git(
                ["rev-parse", "--show-toplevel"],
                cwd=str(base_cwd),
            ).strip()
            cache_root = self._cache_root()
            cache_root.mkdir(parents=True, exist_ok=True)
            self.temp_root = tempfile.mkdtemp(
                prefix="cascade-compete-", dir=str(cache_root)
            )
            self._source_patch = self._git(
                ["diff", "--binary", "HEAD"], cwd=self.repo_root
            )
            self._untracked_files = self._list_untracked_files()
        except Exception as exc:
            raise WorktreeSetupError(
                _worktree_failure("could not prepare the isolated worktree", exc)
            ) from exc

    def prepare(self, provider: str) -> PreparedWorktree:
        """Create a detached worktree for *provider* and sync dirty repo state into it."""
        if provider in self._prepared:
            return self._prepared[provider]

        worktree_path = Path(self.temp_root, provider)
        try:
            self._git(
                ["worktree", "add", "--detach", str(worktree_path), "HEAD"],
                cwd=self.repo_root,
            )
        except Exception as exc:
            raise WorktreeSetupError(
                _worktree_failure("could not create the isolated worktree", exc)
            ) from exc
        try:
            self._apply_source_state(worktree_path)
            self._baseline_refs[str(worktree_path)] = self._capture_baseline(worktree_path)
        except Exception as exc:
            self.remove_path(str(worktree_path))
            raise WorktreeSetupError(
                _worktree_failure(
                    "made the isolated worktree but could not set it up", exc
                )
            ) from exc

        prepared = PreparedWorktree(provider=provider, path=str(worktree_path))
        self._prepared[provider] = prepared
        return prepared

    def baseline_ref(self, worktree_path: str) -> str:
        """The ref *worktree_path*'s diffs are taken against, or "" if unknown.

        Callers that show the user a review command need this: the run commits
        its own guardrail baselines inside the worktree, so a diff against
        HEAD there is not the run's contribution.
        """
        return self._baseline_refs.get(worktree_path, "")

    def rebaseline(self, worktree_path: str) -> None:
        """Treat the worktree's current contents as its new starting point.

        A cascade run seeds each wave's worktrees with the work the previous
        waves produced, so that a task which depends on another can actually see
        it. Without moving the baseline afterwards, the seeded changes would
        show up in this task's own diff and be applied to the integration a
        second time. Re-baselining says: everything up to here is context, and
        only what happens next is this task's contribution.
        """
        self._baseline_refs[worktree_path] = self._capture_baseline(Path(worktree_path))

    def capture_snapshot(self, worktree_path: str) -> WorktreeSnapshot:
        """Collect git status and a clipped diff from the worktree."""
        baseline_ref = self._baseline_refs.get(worktree_path, "HEAD")
        self._discard_untracked_generated_artifacts(worktree_path, baseline_ref)
        self._git(["add", "-N", "."], cwd=worktree_path, check=False)
        status = self._git(["status", "--short"], cwd=worktree_path, check=False)
        diff_stat = self._git(["diff", "--stat", baseline_ref], cwd=worktree_path, check=False)
        diff_text = self._git(["diff", "--binary", baseline_ref], cwd=worktree_path, check=False)
        # Generated bytecode/cache that is TRACKED in the baseline survives the
        # untracked-artifact sweep above (it is not untracked), so a regenerated
        # __pycache__/*.pyc lands here as a "change". It is never the worker's
        # contribution -- filter it out with the same predicate the sweep uses.
        changed_files = tuple(
            path
            for path in self._parse_changed_files(status)
            if not self._is_generated_artifact(path)
        )
        return WorktreeSnapshot(
            status=status.strip(),
            changed_files=changed_files,
            diff_stat=diff_stat.strip(),
            diff_excerpt=self._clip_text(diff_text.strip()),
            baseline_ref=baseline_ref,
        )

    def diff_patch(self, worktree_path: str, only: "tuple[str, ...]" = ()) -> str:
        """Full (unclipped) binary diff of a worktree vs its baseline.

        Unlike ``capture_snapshot``'s clipped excerpt, this is a re-appliable patch
        -- the fan-out integrator collects one per subtask worktree and replays the
        passing ones onto a fresh integration worktree.
        """
        baseline_ref = self._baseline_refs.get(worktree_path, "HEAD")
        self._discard_untracked_generated_artifacts(worktree_path, baseline_ref)
        self._git(["add", "-N", "."], cwd=worktree_path, check=False)
        args = ["diff", "--binary", baseline_ref, "--", *(_as_pathspecs(only) or ["."])]
        args += GENERATED_EXCLUDES
        return self._git(args, cwd=worktree_path, check=False)

    def apply_patch(self, worktree_path: str, patch: str) -> bool:
        """Apply *patch* into a worktree. Returns True on success, False on conflict.

        Tries a plain apply first (clean, no side effects on conflict), then falls
        back to a 3-way merge -- which lands non-overlapping edits to an already-
        touched file (e.g. two subtasks each appending a different export to the
        same __init__.py, which a plain apply rejects because the context shifted).
        On a genuine overlapping conflict the touched files are restored to their
        pre-apply state so no conflict markers leak into the integration, and the
        subtask is reported as a conflict rather than aborting the whole fan-out.
        """
        if not patch.strip():
            return False

        # Plain apply first -- clean and atomic; on any conflict it changes nothing.
        # Stage the result so the index tracks accumulated merges: git apply --3way
        # refuses ("does not match index") if the working tree has drifted from the
        # index, which happens after a prior working-tree-only apply.
        try:
            self._git(
                ["apply", "--whitespace=nowarn", "-"],
                cwd=worktree_path,
                input_text=patch,
            )
            self._git(["add", "-A"], cwd=worktree_path, check=False)
            return True
        except Exception:
            pass

        # 3-way merge -- lands non-overlapping edits to an already-touched file
        # (two subtasks each appending a different export to the same __init__.py).
        # Snapshot the touched files so a genuine overlapping conflict rolls back
        # cleanly instead of leaving markers in the integration.
        root = Path(worktree_path)
        affected = self._patched_paths(patch)
        saved = {rel: self._read_if_exists(root / rel) for rel in affected}
        try:
            self._git(
                ["apply", "--3way", "--whitespace=nowarn", "-"],
                cwd=worktree_path,
                input_text=patch,
            )
            if not self._has_conflict_markers(root, affected):
                self._git(["add", "-A"], cwd=worktree_path, check=False)
                return True
        except Exception:
            pass

        # Overlapping conflict (or hard failure): undo just the files this patch
        # touched and resync the index, leaving prior merges intact.
        for rel, content in saved.items():
            target = root / rel
            if content is None:
                target.unlink(missing_ok=True)
            else:
                target.write_bytes(content)
        self._git(["add", "-A"], cwd=worktree_path, check=False)
        return False

    @staticmethod
    def apply_to_tree(root: str, patch: str) -> "tuple[bool, str]":
        """Apply *patch* onto the repo containing *root* (for /apply).

        The solve patch paths are repo-root-relative, so the apply MUST run
        from the repo top-level -- run from a subdirectory, git apply
        silently SKIPS paths outside it and still returns success, which
        would discard the verified changes. We resolve the top-level, apply
        there, and treat any 'Skipped' hunk as a failure so a partial/no-op
        apply is never reported as success. Plain ``git apply`` is atomic:
        on conflict the tree is left untouched. Returns ``(applied, msg)``.
        """
        if not patch.strip():
            return False, "nothing to apply"
        try:
            top = WorktreeManager._git(
                ["rev-parse", "--show-toplevel"], cwd=root,
            ).strip()
        except Exception:
            return False, "not inside a git repository"
        if not top:
            return False, "could not resolve the repository root"
        try:
            out = WorktreeManager._git(
                ["apply", "--whitespace=nowarn", "-"],
                cwd=top,
                input_text=patch,
            )
        except Exception as exc:
            return False, (
                f"could not apply cleanly ({exc}); the working tree may have "
                "changed since the solve. Review it manually."
            )
        if "Skipped" in out:
            # git apply skipped a path (rc 0) -- a partial/no-op apply. Report
            # failure so the caller does not discard the patch as 'applied'.
            return False, "some changes could not be applied; review manually"
        return True, "applied"

    @staticmethod
    def _patched_paths(patch: str) -> tuple[str, ...]:
        """Repo-relative paths a unified diff writes to.

        Not merely its ``+++ b/`` targets: a deletion writes ``+++ /dev/null``
        and a ``--binary`` blob writes no ``+++`` line at all, so reading only
        that one header makes the two changes a user can least afford to
        misread -- a removed file, a rewritten binary -- look like no change.
        The section header is the fallback because git always emits it.
        """
        sections = _diff_sections(patch)
        if sections:
            paths = [path for path in map(_section_path, sections) if path]
        else:
            # No `diff --git` anywhere: a hand-rolled unified diff, which we
            # cannot section, so read its targets the one way that is safe.
            paths = [
                line[len("+++ b/"):].strip()
                for line in patch.splitlines()
                if line.startswith("+++ b/")
            ]
        return tuple(dict.fromkeys(paths))

    @staticmethod
    def _read_if_exists(path: Path) -> "bytes | None":
        """Contents, or None only when the file is genuinely absent.

        Bytes rather than text, and the missing case distinguished from the
        unreadable one. Reading as text conflated "no such file" with "not
        UTF-8", so rolling back a conflicting patch deleted every tracked
        binary it touched -- a PNG removed from the integration tree the user
        was about to land -- and rewrote CRLF files to LF on the way past.
        """
        try:
            return path.read_bytes()
        except FileNotFoundError:
            return None
        except OSError:
            return b""

    @staticmethod
    def _has_conflict_markers(root: Path, paths: tuple[str, ...]) -> bool:
        for rel in paths:
            content = WorktreeManager._read_if_exists(root / rel)
            if content and b"<<<<<<<" in content:
                return True
        return False

    def cleanup(self, keep_provider: str = "", keep_paths: "tuple[str, ...]" = ()) -> None:
        """Remove temporary worktrees, keeping the winner's and any named paths.

        ``keep_paths`` exists for failures. A task's worktree is the only record
        of why it failed -- what the worker actually wrote, how far it got, what
        the test run said -- and deleting it leaves the user with a one-line
        reason and nothing to check it against.
        """
        kept = {path for path in keep_paths if path}
        for provider, prepared in list(self._prepared.items()):
            if keep_provider and provider == keep_provider:
                continue
            if prepared.path in kept:
                continue
            self.remove_path(prepared.path)
            self._prepared.pop(provider, None)

        if not keep_provider and not kept:
            shutil.rmtree(self.temp_root, ignore_errors=True)

    def remove_path(self, path: str) -> None:
        """Force-remove a managed worktree path."""
        self._git(["worktree", "remove", "--force", path], cwd=self.repo_root, check=False)
        shutil.rmtree(path, ignore_errors=True)
        self._baseline_refs.pop(path, None)

    def _apply_source_state(self, worktree_path: Path) -> None:
        if self._source_patch.strip():
            self._git(
                ["apply", "--whitespace=nowarn", "-"],
                cwd=str(worktree_path),
                input_text=self._source_patch,
            )

        repo_root = Path(self.repo_root)
        for rel_path in self._untracked_files:
            source = repo_root / rel_path
            target = worktree_path / rel_path
            if not source.exists():
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)

    def _list_untracked_files(self) -> tuple[str, ...]:
        raw = self._git(
            ["ls-files", "--others", "--exclude-standard", "-z"],
            cwd=self.repo_root,
            check=False,
        )
        if not raw:
            return ()
        return tuple(entry for entry in raw.split("\0") if entry)

    @staticmethod
    def _parse_changed_files(status_text: str) -> list[str]:
        files: list[str] = []
        for line in status_text.splitlines():
            line = line.rstrip()
            if len(line) < 4:
                continue
            path = line[3:]
            if " -> " in path:
                path = path.split(" -> ", 1)[1]
            if path:
                files.append(path)
        return files

    @staticmethod
    def _is_generated_artifact(path: str) -> bool:
        """Whether an untracked path is execution debris, never a deliverable."""
        parsed = Path(path)
        cache_dirs = {
            "__pycache__",
            ".pytest_cache",
            ".mypy_cache",
            ".ruff_cache",
            ".tox",
            ".nox",
        }
        return (
            any(part in cache_dirs for part in parsed.parts)
            or parsed.suffix in {".pyc", ".pyo"}
            or parsed.name in {".coverage", ".DS_Store"}
        )

    def _discard_untracked_generated_artifacts(
        self,
        worktree_path: str,
        baseline_ref: str,
    ) -> None:
        """Remove generated files absent from baseline, including intent-to-add."""
        baseline_raw = self._git(
            ["ls-tree", "-r", "--name-only", "-z", baseline_ref],
            cwd=worktree_path,
            check=False,
        )
        baseline_files = {entry for entry in baseline_raw.split("\0") if entry}
        status = self._git(
            ["status", "--short", "--untracked-files=all"],
            cwd=worktree_path,
            check=False,
        )
        root = Path(worktree_path)
        parents: set[Path] = set()
        for relative in self._parse_changed_files(status):
            if relative in baseline_files or not self._is_generated_artifact(relative):
                continue
            target = root / relative
            try:
                if target.is_dir() and not target.is_symlink():
                    shutil.rmtree(target)
                else:
                    target.unlink(missing_ok=True)
                parents.update(parent for parent in target.parents if parent != root)
            except OSError:
                continue
            # An earlier `git add -N` may have made this path intent-to-add.
            # Reset just that non-baseline path so it cannot survive in the diff.
            self._git(
                ["reset", "-q", baseline_ref, "--", relative],
                cwd=worktree_path,
                check=False,
            )
        for parent in sorted(parents, key=lambda path: len(path.parts), reverse=True):
            try:
                parent.rmdir()
            except OSError:
                pass

    def _clip_text(self, text: str) -> str:
        if len(text) <= self.diff_excerpt_chars:
            return text
        head = self.diff_excerpt_chars // 2
        tail = self.diff_excerpt_chars - head - len("\n...\n")
        return f"{text[:head].rstrip()}\n...\n{text[-tail:].lstrip()}"

    @staticmethod
    def _cache_root() -> Path:
        override = os.environ.get("CASCADE_WORKTREE_ROOT", "").strip()
        if override:
            return Path(override).expanduser()
        xdg_cache_home = os.environ.get("XDG_CACHE_HOME", "").strip()
        if xdg_cache_home:
            return Path(xdg_cache_home).expanduser() / "cascade" / "worktrees"
        return Path.home() / ".cache" / "cascade" / "worktrees"

    def _capture_baseline(self, worktree_path: Path) -> str:
        """Commit mirrored source-tree dirt into the isolated worktree baseline."""
        path_str = str(worktree_path)
        self._git(["add", "-A"], cwd=path_str, check=False)
        status = self._git(["status", "--short"], cwd=path_str, check=False).strip()
        if not status:
            return self._git(["rev-parse", "HEAD"], cwd=path_str).strip()

        self._git(
            [
                "-c", "user.name=Cascade",
                "-c", "user.email=cascade@local",
                "commit",
                "--no-gpg-sign",
                "-m", "cascade compete baseline",
            ],
            cwd=path_str,
        )
        return self._git(["rev-parse", "HEAD"], cwd=path_str).strip()

    @staticmethod
    def _git(
        args: list[str],
        cwd: str,
        check: bool = True,
        input_text: str | None = None,
    ) -> str:
        # Bytes, not text=True. Python's text mode decodes with universal
        # newlines, which rewrites every CRLF in git's output to LF -- and a
        # patch whose context lines have been silently de-CRLF'd no longer
        # matches the CRLF file it came from, so `git apply` rejects it. One
        # CRLF file anywhere in the repo was enough to fail every worktree the
        # run tried to prepare, before any model was called.
        result = subprocess.run(
            ["git", *args],
            cwd=cwd,
            input=None if input_text is None else input_text.encode("utf-8"),
            capture_output=True,
        )
        if check and result.returncode != 0:
            detail = (
                _decode(result.stderr).strip()
                or _decode(result.stdout).strip()
                or "git command failed"
            )
            raise RuntimeError(detail)
        output = _decode(result.stdout)
        if result.stderr and not output:
            output = _decode(result.stderr)
        return output


def _diff_sections(patch: str) -> list[list[str]]:
    """Split a git diff into one line list per file, or [] if it is not one.

    ``diff --git`` starts every section git writes, and every patch Cascade
    handles comes from git. Sectioning on anything weaker (a bare ``---``)
    would mistake a removed line of a diff-of-a-diff for a new file, so a
    patch with no such header is reported as unsectionable and read the old
    ``+++ b/`` way by the caller.
    """
    sections: list[list[str]] = []
    for line in patch.splitlines():
        if line.startswith("diff --git "):
            sections.append([])
        if sections:
            sections[-1].append(line)
    return sections


def _section_path(lines: list[str]) -> str:
    """The repo-relative path one diff section writes to, or "".

    Three shapes, in the order that keeps the most specific answer: an edit or
    an addition names its target in ``+++ b/``; a deletion sends that target to
    ``/dev/null`` and names the file only in ``--- a/``; a binary blob or a
    pure rename has neither pair and leaves only the ``diff --git`` header.
    """
    for line in lines:
        if line.startswith("+++ b/"):
            return line[len("+++ b/"):].strip()
    for line in lines:
        if line.startswith("--- a/"):
            return line[len("--- a/"):].strip()
    head = lines[0] if lines else ""
    if head.startswith("diff --git ") and " b/" in head:
        # `a/<path> b/<path>`: the b-side is last, so split from the right to
        # survive a path that itself contains " b/".
        return head.rsplit(" b/", 1)[-1].strip()
    return ""


def _as_pathspecs(owns: "tuple[str, ...]") -> list[str]:
    """Turn declared ownership into git pathspecs.

    A plan writes ownership the way a person would -- ``core/**``,
    ``docs/har-notes/**`` -- so the trailing wildcards become the directory
    itself, and anything still containing a wildcard is handed to git as an
    explicit glob rather than a literal path.
    """
    specs: list[str] = []
    for raw in owns:
        cleaned = (raw or "").strip().rstrip("/")
        while cleaned.endswith("/**") or cleaned.endswith("/*"):
            cleaned = cleaned.rsplit("/", 1)[0]
        if not cleaned:
            continue
        specs.append(f":(glob){cleaned}" if "*" in cleaned else cleaned)
    return list(dict.fromkeys(specs))


def _decode(raw: bytes) -> str:
    """Decode git output verbatim -- no newline translation, never raising."""
    return raw.decode("utf-8", errors="replace")
