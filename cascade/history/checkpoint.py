"""Per-turn workspace snapshots, and a way back to one.

Cascade persists what a turn *said* and *ran*, but nothing recorded what the
working tree looked like before it started. A long turn that goes wrong is
therefore unrecoverable except by hand -- the single largest structural hole
the ten-CLI audit found, and one aider, cline and Claude Code each solved
independently.

The shape is cline's -- a commit object pinned under a private ref namespace,
so it survives gc while staying invisible to ``git stash list`` and ``git
branch`` -- but not its mechanism. cline uses ``git stash create``, which
misses untracked files; ``git stash create -u`` is not the fix, because git
accepts that flag and silently ignores it. Staging into a throwaway
``GIT_INDEX_FILE`` and writing a tree from that captures tracked and untracked
alike while touching neither the user's index nor their worktree, which matters
most for exactly the files a turn created and that have no other copy.

Restore is deliberately NOT a rewind. ``reset --hard`` plus ``clean -fd`` is how
you turn a recovery tool into a second disaster, so restore only ever writes the
snapshot's version of files back over the current ones. Anything created since
is reported, never deleted -- the user can remove those themselves, having been
told exactly what they are.
"""

import os
import subprocess
import tempfile
from dataclasses import dataclass
from typing import Optional

# Cascade's own namespace. Nothing outside it is ever restorable, so a stray
# sha typed by hand cannot be applied to the worktree.
REF_PREFIX = "refs/cascade/checkpoints"

# Git shells out; a hung invocation must not hang the turn. cline has no
# timeout here at all.
_TIMEOUT = 15


def _git(args: list[str], cwd: str, index: str = "") -> tuple[int, str]:
    """Run git. ``index`` points GIT_INDEX_FILE at a scratch index.

    Staging into a scratch index is what lets a snapshot include untracked
    files without ever touching the user's real index or worktree.
    """
    env = None
    if index:
        env = {**os.environ, "GIT_INDEX_FILE": index}
    try:
        proc = subprocess.run(
            ["git", *args], cwd=cwd, capture_output=True, text=True,
            timeout=_TIMEOUT, env=env,
        )
    except (OSError, subprocess.SubprocessError):
        return 1, ""
    return proc.returncode, (proc.stdout or "").strip()


def _write_blob(cwd: str, sha: str, path: str) -> bool:
    """Write one file's snapshot content back, without touching the index.

    ``git checkout <sha> -- <path>`` is the obvious call and has a side effect
    worth avoiding: it STAGES what it restores, so a rewind silently rewrites
    the user's index and an untracked file comes back staged. Reading the blob
    and writing the bytes leaves the index exactly as it was.
    """
    try:
        proc = subprocess.run(
            ["git", "cat-file", "blob", f"{sha}:{path}"],
            cwd=cwd, capture_output=True, timeout=_TIMEOUT,
        )
        if proc.returncode != 0:
            return False
        target = os.path.join(cwd, path)
        os.makedirs(os.path.dirname(target) or cwd, exist_ok=True)
        with open(target, "wb") as handle:
            handle.write(proc.stdout)
    except (OSError, subprocess.SubprocessError):
        return False
    return True


def is_repo(cwd: str) -> bool:
    code, out = _git(["rev-parse", "--is-inside-work-tree"], cwd)
    return code == 0 and out == "true"


def _snapshot_commit(cwd: str) -> str:
    """Commit the current worktree, including untracked files, out of band.

    ``git stash create -u`` looks like the obvious tool and is a trap: the
    flag is accepted and silently ignored, so untracked files are absent from
    the object. Staging into a scratch GIT_INDEX_FILE and writing a tree from
    it captures everything, and because the index is a throwaway path neither
    the user's index nor their worktree is touched.
    """
    with tempfile.TemporaryDirectory() as scratch:
        index = os.path.join(scratch, "index")
        code, _ = _git(["read-tree", "HEAD"], cwd, index)
        if code != 0:
            # An empty repo has no HEAD; an empty index is still a valid base.
            _git(["read-tree", "--empty"], cwd, index)
        code, _ = _git(["add", "-A", "."], cwd, index)
        if code != 0:
            return ""
        code, tree = _git(["write-tree"], cwd, index)
        if code != 0 or not tree:
            return ""
    args = ["commit-tree", tree, "-m", "cascade checkpoint"]
    code, head = _git(["rev-parse", "HEAD"], cwd)
    if code == 0 and head:
        args += ["-p", head]
    # A fixed identity: these commits are never pushed and must not inherit or
    # require the user's git identity, which may not be configured at all.
    code, sha = _git(
        ["-c", "user.name=cascade", "-c", "user.email=cascade@localhost", *args],
        cwd,
    )
    return sha if code == 0 else ""


@dataclass(frozen=True)
class Checkpoint:
    session_id: str
    turn: int
    sha: str
    ref: str


def capture(cwd: str, session_id: str, turn: int) -> Optional[Checkpoint]:
    """Snapshot the worktree before a turn. Returns None when there is nothing.

    Captures tracked AND untracked files, which is the case that matters most:
    a file the turn itself created is exactly the one with no other copy.
    """
    if not is_repo(cwd):
        return None
    sha = _snapshot_commit(cwd)
    if not sha:
        return None
    ref = f"{REF_PREFIX}/{session_id}/{turn}"
    code, _ = _git(["update-ref", ref, sha], cwd)
    if code != 0:
        return None
    return Checkpoint(session_id=session_id, turn=turn, sha=sha, ref=ref)


def list_checkpoints(cwd: str, session_id: str = "") -> list[Checkpoint]:
    """Every checkpoint Cascade holds, newest turn first."""
    if not is_repo(cwd):
        return []
    prefix = f"{REF_PREFIX}/{session_id}" if session_id else REF_PREFIX
    code, out = _git(
        ["for-each-ref", "--format=%(refname) %(objectname)", prefix], cwd,
    )
    if code != 0 or not out:
        return []
    found = []
    for line in out.splitlines():
        ref, _, sha = line.partition(" ")
        parts = ref.rsplit("/", 2)
        if len(parts) != 3 or not parts[2].isdigit():
            continue
        found.append(
            Checkpoint(session_id=parts[1], turn=int(parts[2]), sha=sha, ref=ref)
        )
    return sorted(found, key=lambda c: c.turn, reverse=True)


def _diff_names(cwd: str, old: str, new: str, filters: str = "") -> list[str]:
    args = ["diff", "--name-only"]
    if filters:
        args.append(f"--diff-filter={filters}")
    code, out = _git([*args, old, new], cwd)
    if code != 0:
        return []
    return [line for line in out.splitlines() if line]


def snapshot(cwd: str) -> str:
    """A commit of the worktree as it is now, untracked files included.

    Unreferenced and never checked out: a way to ask later which files changed
    in between, without touching the user's index, worktree or refs. "" when
    *cwd* is not a git repository.
    """
    return _snapshot_commit(cwd) if is_repo(cwd) else ""


def changed_between(cwd: str, old: str, new: str) -> list[str]:
    """Files that differ between two snapshots; [] when either is missing."""
    return _diff_names(cwd, old, new) if old and new else []


def changed_since(cwd: str, checkpoint: Checkpoint) -> list[str]:
    """Files that differ between the snapshot and the tree right now.

    Diffs the snapshot against a fresh snapshot of the current state rather
    than against the worktree: ``git diff <sha>`` cannot see untracked files,
    so a file the turn created would be invisible to a plain worktree diff --
    which is precisely the file most worth knowing about.
    """
    current = _snapshot_commit(cwd)
    if not current:
        return []
    return _diff_names(cwd, checkpoint.sha, current)


def created_since(cwd: str, checkpoint: Checkpoint) -> list[str]:
    """Files present now that the snapshot does not contain.

    Restore reports these rather than deleting them: an unwanted new file is a
    nuisance, a deleted one the user meant to keep is a catastrophe.
    """
    current = _snapshot_commit(cwd)
    if not current:
        return []
    return _diff_names(cwd, checkpoint.sha, current, filters="A")


def restore(cwd: str, checkpoint: Checkpoint) -> tuple[list[str], list[str]]:
    """Write the snapshot's version of every changed file back.

    Returns ``(restored, created_since)``. Never resets, never cleans: files
    the turn created are listed for the caller to deal with, not removed.
    """
    if not is_repo(cwd):
        return [], []
    code, _ = _git(["cat-file", "-e", f"{checkpoint.sha}^{{commit}}"], cwd)
    if code != 0:
        return [], []
    created = set(created_since(cwd, checkpoint))
    restored = []
    for path in changed_since(cwd, checkpoint):
        if path in created:
            continue  # not in the snapshot; nothing to write back
        if _write_blob(cwd, checkpoint.sha, path):
            restored.append(path)
    return restored, sorted(created)


def prune(cwd: str, session_id: str, keep: int = 100) -> int:
    """Drop the oldest checkpoints for a session. Returns how many went.

    Every pinned object is kept alive against gc, so an unbounded history is a
    slow repo leak -- cline's does not prune at all.
    """
    existing = list_checkpoints(cwd, session_id)
    doomed = existing[keep:]
    for checkpoint in doomed:
        _git(["update-ref", "-d", checkpoint.ref], cwd)
    return len(doomed)
