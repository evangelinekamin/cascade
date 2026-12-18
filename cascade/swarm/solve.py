"""run_solve: the runnable verified worker.

Wires the three real callables -- worktree isolation, the worktree-scoped agent,
and a cwd-aware test runner -- into a VerifiedWorker and runs a single task to a
verified diff. Non-destructive: all work happens in an isolated git worktree, so
the caller's working tree is never touched.
"""

from __future__ import annotations

import os
import re
import subprocess
from dataclasses import dataclass, replace
from fnmatch import fnmatch
from pathlib import Path
from typing import Callable, Optional

from .goal_benchmark import GoalBenchmark, project_config_paths
from ._measured_optimization import MeasuredOptimization, EvaluationFailed, SearchStopped
from ..context.pricing import ESTIMATED, REPORTED, UNKNOWN, priced_cost
from ..models import is_subscription_lane
from ..prompts.contract import IN_WORKTREE, worker_contract
from ..providers.errors import is_fatal_provider_error, is_terminal_provider_error
from ..providers.usage import Usage
from ..runtime import portable_python_command, python_invocation_hint
from .lifecycle import (
    CancellationToken,
    RunCancelled,
    RunContext,
    TaskStatus,
    run_cancellable_shell,
)
from .outcome import RunOutcome
from .verify_loop import VerifiedWorker, VerifyAttempt, WorkerResult
from .workspace import run_agent_in_worktree
from .worktree import WorktreeManager

ProgressCallback = Optional[Callable[[str, str], None]]
# (input_tokens, output_tokens[, cache_read, cache_write]) -- the cache split is
# passed positionally where the receiver accepts it.
TokensCallback = Optional[Callable[..., None]]
# The second argument is the cost's provenance (see cascade.context.pricing).
# It is optional on the receiving end: existing callbacks that take only the
# figure keep working, and gain provenance by adding a defaulted parameter.
CostCallback = Optional[Callable[..., None]]
# (turns) -- how many round trips one agent call took, when the provider
# tracked it. Never called with a count it does not actually know.
TurnsCallback = Optional[Callable[[int], None]]

DEFAULT_TEST_CMD = "python -m pytest -x -q"

# The shared helper contract (cascade.prompts.contract), placed in a worktree:
# how to work from a brief, when to stop, and the report its final message is.
# That report reaches the orchestrator through the task's run-log event.
_WORKER_SYSTEM = worker_contract(IN_WORKTREE)


# --- Per-model behavioral guidance for the verified-build worker ------------------
#
# Cheap "bulk" models each have their own empirically-observed failure modes. Rather
# than bloat the shared worker prompt with caveats only one model needs, a model's
# guidance is appended only on the iterations that model actually runs. Each registry
# entry pairs a lowercase substring matched against the running model id with steering
# that counters that model's dogfooded failures; ``worker_guidance_for`` concatenates
# every matching entry, so a model id can accumulate steering from more than one.

_DEEPSEEK_GUIDANCE = """\
Guidance tuned to this model's known failure modes:
- Prefer a targeted, surgical edit over rewriting a whole file with `write_file`
  unless a full rewrite is truly needed -- whole-file rewrites drop code and waste
  tokens (use whichever surgical edit tool your tool list offers).
- Do NOT modify shared helper functions or modules unless the task explicitly requires
  it -- incidental edits to shared code cause collateral test failures elsewhere.
- When writing ngspice/SPICE decks for analog circuits, model an active regulator as a
  behavioral CURRENT source (a transconductance, e.g. "Bout 0 vout I=..."), never a
  self-referential voltage source, or the DC operating point will not converge.
- Act using the tools; do not merely narrate what you would do.\
"""

# Substring -> guidance. Order is the concatenation order for a multi-match model id.
_WORKER_GUIDANCE: tuple[tuple[str, str], ...] = (("deepseek", _DEEPSEEK_GUIDANCE),)

# A backtick-quoted snake_case token in guidance names a tool (e.g. `replace_in_file`).
_GUIDANCE_TOOL_RE = re.compile(r"`([a-z]+(?:_[a-z]+)+)`")


def _filter_guidance_to_tools(guidance: str, available: "set[str]") -> str:
    """Drop guidance lines that steer toward a tool absent from *available*.

    The solve worker's WorkspaceTools has ``replace_in_file``; the chat tool loop
    does not. Injecting "prefer `replace_in_file`" where it does not exist would
    send the model chasing an unknown tool, so any line naming a tool the current
    tool-set lacks is removed. Lines that name no tool are always kept.
    """
    kept = []
    for line in guidance.splitlines():
        named = _GUIDANCE_TOOL_RE.findall(line)
        if any(tool not in available for tool in named):
            continue
        kept.append(line)
    return "\n".join(kept).strip()


def worker_guidance_for(model: str, available_tools: "Optional[set[str]]" = None) -> str:
    """Return per-model steering for the worker prompt, or "" if none applies.

    Each registry entry pairs a case-insensitive substring of the running model id
    with guidance countering that model's empirically-known failure modes. The
    guidance of every matching entry is concatenated in registry order (blank-line
    separated), so a model id can accumulate steering from more than one entry.

    When ``available_tools`` is given (the tool-set the model will actually see),
    guidance lines that reference a tool not in it are dropped -- so solve-worker
    advice about ``replace_in_file`` never reaches the chat loop, which lacks it.
    """
    model_id = (model or "").lower()
    matches = [text for needle, text in _WORKER_GUIDANCE if needle in model_id]
    guidance = "\n\n".join(matches)
    if available_tools is not None and guidance:
        guidance = _filter_guidance_to_tools(guidance, set(available_tools))
    return guidance


def worker_system_for(model: str) -> str:
    """Assemble the solve worker's system prompt for *model*.

    Layered onto the base worker contract: the environment note (use
    ``python3`` when this box lacks ``python`` -- so the worker does not waste an
    iteration on ``python: not found``) and any per-model steering that matches.
    Each layer is appended only when non-empty, so with neither the result is
    exactly ``_WORKER_SYSTEM``.
    """
    system = _WORKER_SYSTEM
    hint = python_invocation_hint()
    if hint:
        system = f"{system}\n{hint}"
    guidance = worker_guidance_for(model)
    if guidance:
        system = f"{system}\n{guidance}"
    return system


@dataclass(frozen=True)
class SolveResult:
    """Outcome of a verified solve run."""

    task: str
    provider: str
    passed: bool
    iterations: int
    attempts: tuple[VerifyAttempt, ...]
    worktree_path: str
    outcome: RunOutcome = RunOutcome.FAILED
    diff_stat: str = ""
    diff_excerpt: str = ""
    changed_files: tuple[str, ...] = ()
    models_used: tuple[str, ...] = ()
    providers_used: tuple[str, ...] = ()
    input_tokens: int = 0
    output_tokens: int = 0
    cost: float = 0.0
    # Per-provider breakdown so an escalation's tokens/cost are attributed to
    # the model that actually incurred them, not lumped under the base provider.
    # (provider, input_tokens, output_tokens) and (provider, cost).
    tokens_by_provider: tuple[tuple[str, int, int], ...] = ()
    cost_by_provider: tuple[tuple[str, float], ...] = ()
    guardrail_fired: bool = False
    verification_kind: str = ""
    # Full re-appliable binary patch (worktree vs its baseline). Unlike the
    # clipped diff_excerpt, this is what /apply lands on the real tree.
    patch: str = ""
    # The ref the diffs are against; the apply hint names it because guardrail
    # baseline commits make a bare `git diff` in the worktree incomplete.
    apply_ref: str = ""
    error: str = ""
    test_command: str = ""
    measurements: tuple[str, ...] = ()


def _verify_test_from(data: dict) -> Optional[str]:
    """Pull ``workflows.verify.test`` or a terser ``verify.test`` from a doc."""
    if not isinstance(data, dict):
        return None
    workflows = data.get("workflows", {})
    nested = workflows.get("verify", {}) if isinstance(workflows, dict) else {}
    for section in (nested, data.get("verify", {})):
        if isinstance(section, dict):
            test = section.get("test")
            if isinstance(test, str) and test.strip():
                return test.strip()
    return None


def _project_verify_test(start: Optional[str] = None) -> Optional[str]:
    """Read the verify/test command from a project-local config, if any.

    Checks both a top-level ``.cascade.yml`` and the ``.cascade/agents.yaml``
    that ``/init`` writes -- previously only the former was consulted, so an
    ``/init``-scaffolded verify command was silently ignored.
    """
    import yaml

    for path in project_config_paths(start):
        try:
            data = yaml.safe_load(path.read_text()) or {}
        except Exception:
            continue
        test = _verify_test_from(data)
        if test:
            return test
    return None


# Ecosystem -> default verify command, chosen from the project's manifests so a
# Node repo never inherits a python runner (and vice-versa). A greenfield TS
# project with no test script still gets a meaningful gate: does it typecheck?
def _detect_test_command(root: Path) -> Optional[str]:
    """Best-effort verify command for the project's ecosystem, or None."""
    pkg = root / "package.json"
    if pkg.is_file():
        try:
            import json

            scripts = json.loads(pkg.read_text()).get("scripts", {})
        except Exception:
            scripts = {}
        if isinstance(scripts, dict) and str(scripts.get("test", "")).strip():
            return "npm test"
        if (root / "tsconfig.json").is_file():
            return "npx tsc --noEmit"
        return "npm test"
    if (root / "Cargo.toml").is_file():
        return "cargo test"
    if (root / "go.mod").is_file():
        return "go test ./..."
    if any((root / f).is_file() for f in ("pyproject.toml", "setup.py", "setup.cfg")):
        return "python -m pytest -x -q"
    return None


def _command_ecosystem(cmd: str) -> str:
    c = (cmd or "").lower()
    if any(k in c for k in ("pytest", "python", "uv ", "tox", "nox", "unittest")):
        return "python"
    if any(k in c for k in ("npm", "pnpm", "yarn", "vitest", "jest", "tsc", "bun", "node")):
        return "node"
    if "cargo" in c:
        return "rust"
    if "go test" in c:
        return "go"
    return ""


def _test_command(app, root: Optional[Path] = None) -> str:
    """Resolve the verify/test command.

    Precedence: an explicit project-local config (``.cascade.yml`` or
    ``.cascade/agents.yaml``) always wins. Otherwise the project's detected
    ecosystem decides -- and a globally-configured command is honored only when
    it matches that ecosystem (so a custom ``uv run pytest`` survives on a
    python repo, but a python default never runs on a Node repo). The built-in
    default is the last resort.
    """
    project = _project_verify_test(str(root) if root else None)
    if project:
        return portable_python_command(project)

    try:
        configured = (
            app.config.data.get("workflows", {}).get("verify", {}).get("test") or ""
        ).strip()
    except Exception:
        configured = ""

    detected = _detect_test_command(root or Path(os.getcwd()))
    if configured:
        # Override a global command ONLY on a proven cross-ecosystem mismatch
        # (e.g. python default vs a Node repo). A custom/unrecognized command
        # -- make test, ./run.sh, a stub -- is respected, since an unknown
        # ecosystem is not proof it's wrong for this project.
        eco_c = _command_ecosystem(configured)
        eco_d = _command_ecosystem(detected) if detected else ""
        if detected and eco_c and eco_d and eco_c != eco_d:
            return portable_python_command(detected)
        return portable_python_command(configured)
    return portable_python_command(detected or DEFAULT_TEST_CMD)


# --- Anti-proxy verification classifier -----------------------------------------
#
# A cheap model can turn the verify gate green without doing real work -- by
# pointing it at a grep, a ``test -f``, or a bare ``true``. classify_verification
# labels what the resolved verify command actually exercises so a passing run can
# be annotated when its "check" proves little. It only informs a warning; it never
# changes the pass/fail decision. Patterns use word boundaries so short tokens
# (``rg``, ``ls``, ``cat``) do not match inside unrelated words (``large``,
# ``tools``, ``concatenate``). ``bare test`` is deliberately absent from the test
# tier: ``go test``/``cargo test`` are runners, but ``test -f`` is a file check.
_TEST_RUNNER_RE = re.compile(
    r"\bpytest\b|\bunittest\b|\bjest\b|\bvitest\b|\bgo\s+test\b|\bcargo\s+test\b"
)
_SYNTACTIC_RE = re.compile(r"\bruff\b|\bflake8\b|\bmypy\b|\btsc\b|\bpy_compile\b|\beslint\b")
_PROXY_RE = re.compile(r"\bgrep\b|\brg\b|\bls\b|\bcat\b|\btest\s+-f\b|\[\s*-f\b")
_SENTINEL_RE = re.compile(r"\btouch\b|\btrue\b|(?:^|\s):(?:\s|$)")


def classify_verification(test_cmd: str) -> str:
    """Classify what the resolved verify command actually exercises.

    Returns one of:

      * ``"test"``      -- a real test runner (pytest, unittest, jest, vitest,
                           ``go test``, ``cargo test``): exercises behavior.
      * ``"syntactic"`` -- compile/lint only (ruff, flake8, mypy, tsc,
                           ``py_compile``, eslint): proves it parses, not that it
                           works.
      * ``"proxy"``     -- existence/grep checks (grep, rg, ls, cat, ``test -f``,
                           ``[ -f``): proves the check ran, nothing more.
      * ``"sentinel"``  -- a no-op that always passes (touch, true, ``:``).
      * ``"unknown"``   -- none of the above.

    A real test runner anywhere in the command wins, so ``ruff && pytest`` is
    ``"test"``. Otherwise the strongest signal present is reported.
    """
    haystack = (test_cmd or "").lower()
    if _TEST_RUNNER_RE.search(haystack):
        return "test"
    if _SYNTACTIC_RE.search(haystack):
        return "syntactic"
    if _PROXY_RE.search(haystack):
        return "proxy"
    if _SENTINEL_RE.search(haystack):
        return "sentinel"
    return "unknown"


def _annotate_verification(
    error: str,
    passed: bool,
    kind: str,
    *,
    allow_weak: bool = False,
) -> "tuple[bool, str]":
    """Reject a green proxy/sentinel gate unless explicitly permitted.

    A passing run whose verify command was only a proxy (grep/existence) or a
    sentinel (a no-op that always succeeds) may be green without exercising real
    behavior. Verified orchestration fails closed here; callers with an intentionally
    weak project gate can explicitly opt in.
    """
    if not (passed and kind in ("proxy", "sentinel")):
        return passed, error
    if allow_weak:
        note = f"warning: the passing check ({kind}) may not exercise real behavior"
        return passed, f"{error}\n{note}" if error else note
    note = (
        f"verification rejected: the configured {kind} check does not prove "
        "behavior; configure a real test command or explicitly allow a weak gate"
    )
    return False, f"{error}\n{note}" if error else note


def _worktree_change_summary(path: str, cap: int = 1500) -> str:
    """Return a capped ``git diff --stat`` of the worker's changes so far, or ''.

    Diffs against the worktree's baseline commit (its HEAD, into which the
    manager folded any pre-existing dirt) and marks new files intent-to-add so
    freshly created files also appear. Best-effort: any git error yields ''. Fed
    into retry prompts so a re-running agent builds on prior work, not cold.
    """
    def _git(args: list[str]) -> subprocess.CompletedProcess:
        return subprocess.run(
            ["git", *args], cwd=path, capture_output=True, text=True, timeout=30
        )

    try:
        _git(["add", "-N", "."])
        result = _git(["diff", "--stat", "HEAD"])
    except Exception:
        return ""
    if result.returncode != 0:
        return ""
    out = (result.stdout or "").strip()
    if len(out) > cap:
        out = out[-cap:]
    return out


def _run_tests_in(
    cmd: str,
    cwd: str,
    timeout: int,
    cancel_token: Optional[CancellationToken] = None,
) -> "tuple[str, int]":
    """Run *cmd* inside *cwd*; return (combined output, returncode)."""
    from .verification import check_candidate

    def run():
        output, returncode, timed_out = run_cancellable_shell(cmd, cwd, timeout, cancel_token)
        if timed_out:
            return f"[tests timed out after {timeout}s]", -1
        return output.strip(), returncode

    return check_candidate(cwd, run)


# Signatures that mean the verify command never actually ran -- an environment
# problem (missing interpreter, missing pytest, nothing collected) that a coding
# agent cannot fix by editing code. Distinct from "tests ran and reported failures".
_INFRA_FAILURE_SIGNATURES = (
    "command not found",
    "no module named pytest",
    "no module named 'pytest'",
    "no tests ran",
    "no tests were collected",
    "is not recognized as an internal or external command",
)


def _is_infra_failure(output: str, returncode: int) -> bool:
    """True when the verify command failed to RUN, not merely failed its tests."""
    if returncode == 0:
        return False
    if returncode in (126, 127):  # shell: not executable / command not found
        return True
    if returncode == 5:  # pytest exit code for "no tests collected"
        return True
    low = output.lower()
    # Missing application imports can be the bug being repaired. Only identify
    # missing test/build tooling here, rather than every MODULE_NOT_FOUND error.
    missing_node_runner = re.search(
        r"cannot find (?:module|package) ['\"](?:vitest|jest|mocha|"
        r"@playwright/test|playwright|typescript|ts-node|tsx)(?:/[^'\"]*)?['\"]",
        low,
    )
    missing_node_binary = re.search(
        r"cannot find module ['\"][^'\"]*/node_modules/"
        r"(?:vitest|jest|mocha|@playwright/test|playwright|typescript|ts-node|tsx)/",
        low,
    )
    return bool(missing_node_runner or missing_node_binary) or any(
        signature in low for signature in _INFRA_FAILURE_SIGNATURES
    )


# The subset of infra signatures that mean "the runner started and collected
# nothing" rather than "the runner could not start". On the PREFLIGHT gate this
# is the expected state of a greenfield/create task -- the worker is supposed to
# write the tests -- so it is NOT an abort. Post-work it stays a real fail: the
# verified loop scores exit != 0 as unpassed, which is the hollow-green guard.
_NO_TESTS_COLLECTED_SIGNATURES = (
    "no tests ran",
    "no tests were collected",
)


def _is_no_tests_collected(output: str, returncode: int) -> bool:
    """True when the verify command RAN but found no tests to check yet."""
    if returncode == 5:  # pytest's dedicated "no tests collected" exit code
        return True
    low = output.lower()
    return any(signature in low for signature in _NO_TESTS_COLLECTED_SIGNATURES)


def _preflight_gate(
    test_cmd: str,
    cwd: str,
    timeout: int,
    cancel_token: Optional[CancellationToken] = None,
) -> Optional[str]:
    """Confirm the verify command can execute before spending agent iterations.

    Returns a human-readable error when the command does not run at all (an
    environment/config problem the agent cannot fix); returns None when the gate
    is healthy -- whether or not its tests currently pass.

    A gate that RAN but collected no tests (pytest exit 5) is healthy here: a
    greenfield/create task starts with no tests, and the worker is supposed to
    write them. That is distinct from an environment failure and, post-work,
    from a hollow-green suite -- both of which are handled elsewhere.
    """
    if cancel_token is None:
        output, returncode = _run_tests_in(test_cmd, cwd, timeout)
    else:
        output, returncode = _run_tests_in(test_cmd, cwd, timeout, cancel_token)
    if _is_infra_failure(output, returncode) and not _is_no_tests_collected(
        output, returncode
    ):
        stripped = output.strip()
        detail = stripped.splitlines()[-1] if stripped else f"exit code {returncode}"
        return f"verify command did not run ({test_cmd!r}): {detail}"
    return None


# The verified loop OWNS the scaffolded tests -- they are the contract the worker
# is graded against -- so it protects them here rather than in the generic
# WorkspaceTools layer, which cannot know which tests are the contract.
_TEST_DIR_SEGMENTS = frozenset({"tests", "test"})


def _is_test_file(rel_path: Path) -> bool:
    """True when *rel_path* (relative to the worktree) is a gating test file.

    A file counts as a test if its basename matches ``test_*.py``, ``*_test.py``,
    or ``conftest.py``, or if any parent directory segment is ``tests`` or ``test``.
    """
    name = rel_path.name
    if fnmatch(name, "test_*.py") or fnmatch(name, "*_test.py") or name == "conftest.py":
        return True
    return any(segment in _TEST_DIR_SEGMENTS for segment in rel_path.parent.parts)


def _snapshot_test_files(worktree_path: str) -> dict[str, str]:
    """Capture path -> content for every test file currently in the worktree.

    Taken before the worker runs; restored before each verification so worker
    edits to the gating tests never count. Binary or unreadable files are skipped
    (only text that can be faithfully restored is recorded).
    """
    root = Path(worktree_path)
    snapshot: dict[str, str] = {}
    for path in sorted(root.rglob("*")):
        if not path.is_file() or not _is_test_file(path.relative_to(root)):
            continue
        try:
            snapshot[str(path)] = path.read_text()
        except (OSError, UnicodeDecodeError):
            continue
    return snapshot


def _restore_files(mapping: dict[str, str]) -> None:
    """Restore each recorded path to its snapshotted content, overwriting edits.

    Only paths present in *mapping* (all of which existed at snapshot time) are
    touched; worker-created new files and the worker's implementation are left
    untouched.
    """
    for path, content in mapping.items():
        try:
            target = Path(path)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content)
        except OSError as exc:
            raise RuntimeError(f"Could not restore verification file {path}") from exc


# --- Fix 3: blast-radius guardrail (drop a careless model's needless edits) -------
#
# A cheap worker often builds the target feature correctly but, in passing,
# needlessly rewrites or deletes pre-existing shared code it only had to call --
# collateral damage that reddens unrelated tests even though the target itself is
# done. When the worker leaves the suite red, the guardrail diffs its work against
# a pre-worker baseline, reverts only the *non-additive* hunks (removals/rewrites
# of existing code) while keeping every addition, and re-verifies once. It keeps
# the minimized tree only if that turns the suite green, so it can never make
# things worse.

_GUARDRAIL_BASELINE_MSG = "cascade-guardrail-baseline"
_HUNK_HEADER_RE = re.compile(r"^@@ -\d+(?:,(\d+))? \+\d+(?:,(\d+))? @@")


@dataclass(frozen=True)
class _DiffHunk:
    """One ``@@ ... @@`` hunk of a unified diff, split from its file header."""

    header: str
    body: tuple[str, ...]

    @property
    def is_additive(self) -> bool:
        """True when the hunk only adds lines (touches no pre-existing line).

        A single removal line (``-`` prefix) makes a hunk non-additive -- the
        signature of a rewrite or deletion of code that already existed. The
        file-header ``---``/``+++`` lines never reach a hunk body, so they are
        never mistaken for removals.
        """
        return not any(line.startswith("-") for line in self.body)


@dataclass(frozen=True)
class _FileDiff:
    """A single file's unified diff: its header lines plus its classified hunks."""

    header: tuple[str, ...]
    post_path: Optional[str]
    hunks: tuple[_DiffHunk, ...]


def _post_image_path(header: tuple[str, ...]) -> Optional[str]:
    """Return the worktree-relative path from a file diff's ``+++ b/<path>`` line.

    Returns None when the post-image is ``/dev/null`` (the worker deleted the
    file) -- a case the guardrail leaves alone, having no current file to revert
    into safely.
    """
    for line in header:
        if line.startswith("+++ "):
            target = line[4:].strip()
            if target == "/dev/null":
                return None
            return target[2:] if target.startswith("b/") else target
    return None


def _read_hunk_body(
    lines: list[str], start: int, match: Optional["re.Match[str]"]
) -> "tuple[tuple[str, ...], int]":
    """Read one hunk's body from *lines* at *start*; return (body, next index).

    When the ``@@`` header parsed, the body is read by its declared old/new line
    counts, so content lines that themselves look like ``@@`` or ``diff --git`` do
    not corrupt the split. When it did not parse, the body is scanned to the next
    marker as a best-effort fallback.
    """
    body: list[str] = []
    i, n = start, len(lines)
    if match is None:
        while i < n and not lines[i].startswith("@@") and not lines[i].startswith("diff --git"):
            body.append(lines[i])
            i += 1
        return tuple(body), i

    old_count = int(match.group(1)) if match.group(1) else 1
    new_count = int(match.group(2)) if match.group(2) else 1
    old_seen = new_seen = 0
    while i < n and (old_seen < old_count or new_seen < new_count):
        line = lines[i]
        if line.startswith("+"):
            new_seen += 1
        elif line.startswith("-"):
            old_seen += 1
        elif not line.startswith("\\"):  # "\ No newline at end of file" counts for neither side
            old_seen += 1
            new_seen += 1
        body.append(line)
        i += 1
    return tuple(body), i


def _parse_file_diffs(diff_text: str) -> tuple[_FileDiff, ...]:
    """Split unified ``git diff`` output into per-file diffs with classified hunks."""
    files: list[_FileDiff] = []
    lines = diff_text.splitlines()
    i, n = 0, len(lines)
    while i < n:
        if not lines[i].startswith("diff --git"):
            i += 1
            continue
        header = [lines[i]]
        i += 1
        while i < n and not lines[i].startswith("@@") and not lines[i].startswith("diff --git"):
            header.append(lines[i])
            i += 1
        hunks: list[_DiffHunk] = []
        while i < n and lines[i].startswith("@@"):
            hunk_header = lines[i]
            body, i = _read_hunk_body(lines, i + 1, _HUNK_HEADER_RE.match(hunk_header))
            hunks.append(_DiffHunk(header=hunk_header, body=body))
        files.append(
            _FileDiff(
                header=tuple(header),
                post_path=_post_image_path(tuple(header)),
                hunks=tuple(hunks),
            )
        )
    return tuple(files)


def _nonadditive_patch(file_diffs: tuple[_FileDiff, ...]) -> "tuple[str, tuple[str, ...]]":
    """Build a patch of only the non-additive hunks, plus the paths they touch.

    For each modified file with at least one non-additive hunk, emit its header
    followed by just those hunks. Reverse-applying the result drops the worker's
    removals/rewrites of pre-existing code while leaving its additions (and any
    purely-additive files) in place. Returns ``("", ())`` when the whole diff is
    additive. Whole-file deletions are skipped -- there is no current file to
    restore into, so the guardrail leaves them for the loop to handle.
    """
    blocks: list[str] = []
    affected: list[str] = []
    for file_diff in file_diffs:
        if file_diff.post_path is None:
            continue
        non_additive = [hunk for hunk in file_diff.hunks if not hunk.is_additive]
        if not non_additive:
            continue
        section = list(file_diff.header)
        for hunk in non_additive:
            section.append(hunk.header)
            section.extend(hunk.body)
        blocks.append("\n".join(section))
        affected.append(file_diff.post_path)
    if not blocks:
        return "", ()
    return "\n".join(blocks) + "\n", tuple(affected)


def _git_in(
    worktree: str,
    args: list[str],
    input_text: Optional[str] = None,
    timeout: int = 30,
) -> subprocess.CompletedProcess:
    """Run ``git`` inside *worktree*, capturing output; callers inspect returncode."""
    return subprocess.run(
        ["git", *args],
        cwd=worktree,
        input=input_text,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def _establish_guardrail_baseline(worktree: str) -> Optional[str]:
    """Commit the worktree's pre-worker state and return that commit ref, or None.

    Called after the preflight gate and before the worker's first edit, so the
    ref is a stable "before the worker touched anything" point to diff against.
    Any uncommitted state is folded into the baseline commit; an already-clean
    tree simply reuses HEAD. Any git failure yields None, which disables the
    guardrail without ever crashing the loop.
    """
    try:
        _git_in(worktree, ["add", "-A"])
        staged = _git_in(worktree, ["diff", "--cached", "--name-only"])
        if staged.returncode != 0:
            return None
        if staged.stdout.strip():
            committed = _git_in(
                worktree,
                [
                    "-c", "user.name=Cascade",
                    "-c", "user.email=cascade@local",
                    "commit", "--no-gpg-sign", "-q", "-m", _GUARDRAIL_BASELINE_MSG,
                ],
            )
            if committed.returncode != 0:
                return None
        head = _git_in(worktree, ["rev-parse", "HEAD"])
        if head.returncode != 0:
            return None
        return head.stdout.strip() or None
    except Exception:
        return None


def _minimize_blast_radius(
    worktree: str,
    baseline_ref: str,
    test_cmd: str,
    timeout: int,
    cancel_token: Optional[CancellationToken] = None,
) -> bool:
    """Revert the worker's needless edits to shared code if that greens the suite.

    Diffs the worktree against *baseline_ref* (its pre-worker state) and -- only
    when some hunks are non-additive -- reverse-applies just those hunks, keeping
    every addition, then re-runs *test_cmd* once:

      * green -> the modifications were needless; the minimized tree is kept and
        True is returned (the guardrail fired).
      * red   -> the modifications were load-bearing; the worker's full changes
        are restored verbatim and False is returned.

    A pure-additive diff, an unreadable target, or any git failure short-circuits
    to False with the worker's changes left exactly as they were. The guardrail
    only ever keeps a revert that turns the suite green, so it can never make the
    suite worse.
    """
    try:
        diff = _git_in(worktree, ["diff", baseline_ref])
    except Exception:
        return False
    if diff.returncode != 0:
        return False

    patch, affected = _nonadditive_patch(_parse_file_diffs(diff.stdout))
    if not patch:
        return False  # nothing non-additive: a pure-additive build cannot regress this way

    # Snapshot the worker's current content of the files the revert will touch, so
    # a revert that fails to green can be undone without depending on git.
    saved: dict[str, str] = {}
    for rel_path in affected:
        target = str(Path(worktree) / rel_path)
        try:
            saved[target] = Path(target).read_text()
        except (OSError, UnicodeDecodeError):
            return False  # cannot guarantee restoration -> do not risk a revert

    try:
        reverted = _git_in(
            worktree, ["apply", "--reverse", "--whitespace=nowarn", "-"], input_text=patch
        )
    except Exception:
        return False
    if reverted.returncode != 0:
        return False  # git apply is atomic -- the worker's changes are untouched

    if cancel_token is None:
        _output, returncode = _run_tests_in(test_cmd, worktree, timeout)
    else:
        _output, returncode = _run_tests_in(
            test_cmd, worktree, timeout, cancel_token,
        )
    if returncode == 0:
        return True  # the needless modifications are gone and the suite is green
    _restore_files(saved)  # the revert did not help -> restore the worker verbatim
    return False


class _TransportAborted(RuntimeError):
    """Raised inside the verify loop when a task's transport keeps failing.

    Carries the last provider error so the abandoned task can still say what
    killed it. Private to this module: it never escapes ``run_verified_task``,
    which converts it into a failed WorkerResult like any other dead end.
    """

    def __init__(self, detail: str, failures: int) -> None:
        super().__init__(detail)
        self.detail = detail
        self.failures = failures


class _FatalProviderError(RuntimeError):
    """Raised when an iteration dies of something no retry could survive.

    Session limits, dead keys, empty balances, unknown models and over-long
    prompts fail identically every time, so the verify loop must not spend its
    retry and escalation budget on them. Carries the rendered reason so the
    abandoned task can say, in the provider's own words, what stopped it.
    """

    def __init__(self, detail: str) -> None:
        super().__init__(detail)
        self.detail = detail


def _snapshot_worktree(path: str) -> Optional[str]:
    """Capture *path*'s whole diff against HEAD to identify this attempt's edits.

    New files are marked intent-to-add first, so a file the worker is about to
    create is part of the snapshot rather than invisible to it. An empty string
    is a legitimate snapshot (a clean tree); ``None`` means git could not answer,
    which leaves the changed-file diagnostic unavailable.
    """
    try:
        if _git_in(path, ["add", "-N", "."]).returncode != 0:
            return None
        diff = _git_in(path, ["diff", "--binary", "HEAD"])
    except Exception:
        return None
    return diff.stdout if diff.returncode == 0 else None


def _iteration_edits(before: Optional[str], after: Optional[str]) -> "tuple[str, ...]":
    """Paths whose diff-against-HEAD changed between the two snapshots.

    Scoped to what THIS iteration wrote: a file already edited by an earlier,
    kept iteration only counts if this one changed it further.
    """
    if before is None or after is None:
        return ()

    def _by_path(patch: str) -> dict[str, tuple[str, ...]]:
        return {
            fd.post_path: tuple(h.body for h in fd.hunks)
            for fd in _parse_file_diffs(patch)
            if fd.post_path
        }

    old = _by_path(before)
    new = _by_path(after)
    return tuple(sorted(
        path for path in set(old) | set(new) if old.get(path) != new.get(path)
    ))


def _fatal_failure_text(
    exc: BaseException,
    model: str,
    label: str,
    edits: "tuple[str, ...]" = (),
) -> str:
    """Render a fatal provider error as the task's reason for stopping.

    Read by a human staring at a failed row, not by the next iteration -- there
    is no next iteration. So it names the lane and model that raised it and then
    quotes the provider verbatim, because the upstream sentence ("You've hit your
    session limit - resets 12:50am") is the whole answer and any paraphrase of it
    is worse.
    """
    lane = f"{label} ({model})" if label else model
    text = f"{lane} raised {type(exc).__name__}: {exc}"
    text = (
        f"{text.rstrip('.')}. This cannot succeed on retry, so the task was "
        "abandoned without another attempt."
    )
    if not edits:
        return f"{text} No edits were made."
    listed = ", ".join(edits)
    return (
        f"{text} It died mid-edit and left these files partially changed: {listed}."
    )


def _transport_failure_text(
    exc: BaseException,
    model: str,
    edits: "tuple[str, ...]" = (),
) -> str:
    """Render a provider exception as feedback the next iteration can read.

    The worker gets up to ``max_rounds`` tool-calling rounds, so a stream that
    dies late has already written files. Saying "no edits were made" in that case
    contradicts the changed-files note the verify loop prepends from the live
    worktree, and hands the next iteration a prompt that argues with itself. So
    the text reports what actually happened to the half-finished work.
    """
    reached = (
        f"The previous attempt was interrupted: {model} raised "
        f"{type(exc).__name__}: {exc}."
    )
    if not edits:
        return f"{reached} No edits were made."
    listed = ", ".join(edits)
    return (
        f"{reached} It died mid-edit and left these files partially changed: "
        f"{listed}. Review them and either finish or revert them."
    )


def run_verified_task(
    provider,
    worktree_path: str,
    task: str,
    test_cmd: str,
    *,
    bulk_model: str,
    frontier_model: str,
    max_iterations: int = 3,
    max_rounds: int = 15,
    escalate: bool = True,
    escalate_after: int = 1,
    escalation_provider=None,
    escalation_model: Optional[str] = None,
    provider_label: str = "",
    escalation_label: str = "",
    timeout: int = 300,
    on_progress: ProgressCallback = None,
    on_tokens: TokensCallback = None,
    on_cost: CostCallback = None,
    on_turns: TurnsCallback = None,
    on_tool_event=None,
    cancel_token: Optional[CancellationToken] = None,
    context: str = "",
    max_transport_failures: int = 2,
    worker_session=None,
    measured: Optional[MeasuredOptimization] = None,
) -> "tuple[WorkerResult, list[str], list[str]]":
    """Run the escalating verified loop for one task against an existing worktree.

    Bulk-first tiering: the first ``escalate_after`` iteration(s) use
    ``bulk_model`` on ``provider``; continued test failure escalates. When an
    ``escalation_provider`` is supplied the escalation hands the whole iteration
    to that *second provider* (running ``escalation_model``, or its own configured
    model when that is None) -- the cross-provider handoff. Without one, escalation
    stays on ``provider`` and merely lifts the model to ``frontier_model`` (the
    original within-provider behavior). ``provider_label``/``escalation_label``
    name each provider for the returned handoff record.

    A provider or transport error during an iteration is treated as a failed
    iteration rather than a dead task: the loop retries and escalates exactly as
    it does for a red suite, because most such errors are transient and the
    escalation lane is usually a different endpoint. ``max_transport_failures``
    consecutive ones on the same task abandon it, so a dead key cannot spend the
    whole retry budget proving it is dead. A worker gets many tool-calling rounds
    per iteration, so a late failure has already written files: those partial
    edits are retained for inspection and recovery. Gating tests are restored,
    and the next attempt must pass verification before integration.

    Returns (WorkerResult, models used per iteration, providers used per iteration).
    """
    models_used: list[str] = []
    providers_used: list[str] = []
    tokens_by_provider: dict[str, list[int]] = {}
    cost_by_provider: dict[str, float] = {}
    state = {"iteration": 0}
    from ..providers.base import BaseProvider
    from .worker_session import WorkerSession

    session = worker_session or WorkerSession()
    if worker_session is not None:
        session.validate(worktree_path, task, test_cmd, max_iterations, max_rounds)
        state["iteration"] = session.attempts_used
        _restore_files(session.metadata["test_snapshot"])
    # Feedback from a transport failure, handed to run_tests so the iteration is
    # scored red without running a suite against an unedited worktree.
    transport = {"error": "", "consecutive": 0}

    def _agent_for(iteration: int) -> "tuple[object, str, str]":
        """Resolve the (provider, model, provider label) that runs *iteration*."""
        if escalate and iteration > escalate_after:
            if escalation_provider is not None:
                model = escalation_model or escalation_provider.config.model
                return escalation_provider, model, (escalation_label or provider_label)
            return provider, frontier_model, provider_label
        return provider, bulk_model, provider_label

    def run_agent(prompt: str, path: str) -> str:
        if cancel_token is not None:
            cancel_token.checkpoint()
        state["iteration"] += 1
        agent, model, label = _agent_for(state["iteration"])
        models_used.append(model)
        providers_used.append(label)
        if on_progress:
            on_progress("editing", model)
        original_model = agent.config.model
        agent.config.model = model
        worker_system = worker_system_for(model)
        try:
            agent_kwargs = {
                "system": worker_system,
                "max_rounds": max_rounds,
                "on_tool_event": on_tool_event,
            }
            if issubclass(type(agent), BaseProvider):
                agent_kwargs["session"] = session
            if cancel_token is not None:
                agent_kwargs["cancel_token"] = cancel_token
            # Taken before the call so a transport death can be scoped to what
            # THIS iteration wrote, so recovery receives accurate change evidence.
            before = _snapshot_worktree(path)
            try:
                response = run_agent_in_worktree(agent, prompt, path, **agent_kwargs)
            except (RunCancelled, KeyboardInterrupt):
                raise
            except Exception as exc:  # provider/transport error -> failed iteration
                edits = _iteration_edits(before, _snapshot_worktree(path))
                # Completed edits are recovery evidence, even if a later HTTP
                # request failed. Keep them; gating tests are restored below and
                # no candidate can integrate without subsequent verification.
                _restore_files(test_snapshot)
                if is_fatal_provider_error(exc):
                    # Retire the failing account, not an independently configured
                    # healthy fallback. Never retry a fatal error on this lane.
                    # A terminal error (an exhausted absolute turn ceiling) is
                    # excluded from the fallback as well: replaying the turn on
                    # a different provider would replay the same overrun.
                    if (escalate and escalation_provider is not None
                            and agent is not escalation_provider
                            and not is_terminal_provider_error(exc)
                            and state["iteration"] < max_iterations):
                        transport["error"] = (
                            f"{label} ({model}) is unavailable: {exc}. "
                            "Continuing on the configured escalation provider."
                        )
                        state["iteration"] = max(state["iteration"], escalate_after)
                        if on_progress:
                            on_progress("provider-unavailable", transport["error"])
                        return ""
                    # No retry and no escalation: every further attempt would
                    # buy the same sentence back at full price.
                    raise _FatalProviderError(
                        _fatal_failure_text(exc, model, label, edits)
                    ) from exc
                detail = _transport_failure_text(exc, model, edits)
                transport["consecutive"] += 1
                transport["error"] = detail
                if on_progress:
                    on_progress("provider-error", detail)
                if transport["consecutive"] >= max_transport_failures:
                    raise _TransportAborted(detail, transport["consecutive"]) from exc
                return detail
            transport["consecutive"] = 0
            return response
        finally:
            usage = getattr(agent, "last_usage", None)
            if isinstance(usage, Usage):
                bucket = tokens_by_provider.setdefault(label, [0, 0])
                bucket[0] += usage.prompt_total
                bucket[1] += usage.output
                if on_tokens is not None:
                    on_tokens(
                        usage.prompt_total, usage.output,
                        usage.cache_read, usage.cache_write,
                    )
            # Round trips for THIS call. Read here, beside the usage, because
            # it is the only point that sees every iteration -- last_rounds is
            # overwritten by the next one. None means the provider does not
            # track it, and an untracked turn is credited as nothing.
            rounds = getattr(agent, "last_rounds", None)
            if on_turns is not None and isinstance(rounds, int) and rounds > 0:
                on_turns(rounds)
            cost = getattr(agent, "last_cost", None)
            source = REPORTED
            if not isinstance(cost, (int, float)):
                # Only OpenRouter reports a real per-request cost. For every
                # other provider, price the tokens from the rate table -- keyed
                # on the model that actually produced them (this iteration's
                # model, not the run's), so a Claude/Gemini escalation is billed
                # as itself instead of silently contributing $0 to the run. A
                # real reported cost always wins; this is only the fallback.
                # A flat-rate CLI lane has no per-token bill at all, so the
                # table would invent dollars nobody was sent. Only the live
                # agent knows how its lane authenticates.
                cost, source = (
                    priced_cost(
                        label, model, usage,
                        subscription=is_subscription_lane(agent),
                    )
                    if isinstance(usage, Usage) else (None, UNKNOWN)
                )
            if cost:
                cost_by_provider[label] = cost_by_provider.get(label, 0.0) + float(cost)
                if on_cost is not None:
                    on_cost(float(cost), source)
            agent.config.model = original_model

    def run_tests(path: str) -> "tuple[str, int]":
        # Restore the scaffolded gating tests (snapshotted below, once the
        # preflight gate passes) at EVERY iteration boundary, so any worker edits
        # to them are reverted and cannot weaken the spec that grades the worker.
        # Above the transport short-circuit on purpose: a worker that weakened a
        # gating test and then lost its stream must not leave that weakening
        # behind, and the restore is cheap and idempotent.
        _restore_files(test_snapshot)
        # An iteration whose transport died was already scored: its edits (if
        # any) remain unfinished. The next attempt must inspect them before
        # verification can certify the candidate.
        if transport["error"]:
            failure = transport["error"]
            transport["error"] = ""
            return failure, 1
        if on_progress:
            on_progress("verifying", f"running: {test_cmd}")
        if cancel_token is None:
            return _run_tests_in(test_cmd, path, timeout)
        return _run_tests_in(test_cmd, path, timeout, cancel_token)

    def on_attempt(attempt: VerifyAttempt) -> None:
        if on_progress:
            outcome = "passed" if attempt.passed else "failed"
            on_progress("verified", f"iteration {attempt.iteration}: tests {outcome}")

    if measured is not None:
        # Score exactly the patch we could land, in a fresh checkout each time.
        # The measured loop keeps its own durable winning patch; the ordinary
        # worker checkpoint has no benchmark contract and cannot resume it.
        test_snapshot = {}
        def edit(prompt, path):
            transport["error"] = ""
            try:
                reply = run_agent(prompt, path)
            except (_TransportAborted, _FatalProviderError) as exc:
                raise SearchStopped(str(exc)) from exc
            if transport["error"]:
                raise EvaluationFailed(transport["error"])
            return reply

        def check(checkout):
            return _run_tests_in(test_cmd, checkout, timeout, cancel_token)

        result = measured.run(
            task, context, max_iterations, edit, check,
            protected=measured.protected_paths(_is_test_file), on_progress=on_progress,
        )
        breakdown = tuple((label, *counts) for label, counts in tokens_by_provider.items())
        return result, models_used, providers_used, breakdown, tuple(cost_by_provider.items())

    gate_error = _preflight_gate(
        test_cmd, worktree_path, timeout, cancel_token,
    )
    if gate_error is not None:
        if on_progress:
            on_progress("aborted", gate_error)
        aborted = WorkerResult(
            task=task,
            passed=False,
            iterations=0,
            attempts=(),
            worktree_path=worktree_path,
            error=gate_error,
        )
        return aborted, [], [], (), ()

    # Snapshot the scaffolded tests now -- after the gate proves them healthy and
    # before the worker touches anything -- so run_tests can restore them each
    # cycle, making the contract immutable to the worker.
    test_snapshot = (session.metadata["test_snapshot"] if worker_session is not None
                     else _snapshot_test_files(worktree_path))

    # Baseline the worktree at the same instant -- before the worker's first edit
    # -- so the blast-radius guardrail can diff the worker's work against a true
    # "before" state should the suite end red.
    guardrail_baseline = (session.metadata["guardrail_baseline"] if worker_session is not None
                          else _establish_guardrail_baseline(worktree_path))
    if worker_session is None and issubclass(type(provider), BaseProvider):
        session = WorkerSession.create({
            "workspace": str(Path(worktree_path).resolve()), "head": WorkerSession.head(worktree_path),
            "task": task, "test_cmd": test_cmd, "test_snapshot": test_snapshot,
            "guardrail_baseline": guardrail_baseline, "max_iterations": max_iterations,
            "max_rounds": max_rounds, "timeout": timeout, "context": context,
        })
    if session.path is not None and on_progress:
        on_progress("checkpoint", str(session.path))

    worker = VerifiedWorker(
        run_agent,
        run_tests,
        lambda: worktree_path,
        max_iterations=max_iterations - session.attempts_used,
        describe_changes=_worktree_change_summary,
        context=context,
    )
    seen: list[VerifyAttempt] = []

    def record(attempt: VerifyAttempt) -> None:
        seen.append(attempt)
        on_attempt(attempt)

    try:
        result = worker.run(task, on_attempt=record)
    except (RunCancelled, KeyboardInterrupt):
        session.release()
        raise
    except _FatalProviderError as fatal:
        # The lane said something a retry cannot change. Report it verbatim.
        if on_progress:
            on_progress("aborted", fatal.detail)
        failed = WorkerResult(
            task=task,
            passed=False,
            iterations=state["iteration"],
            attempts=tuple(seen),
            worktree_path=worktree_path,
            error=fatal.detail,
        )
        tokens_breakdown = tuple(
            (prov, ins, outs) for prov, (ins, outs) in tokens_by_provider.items()
        )
        session.finish(False)
        return (
            failed, models_used, providers_used,
            tokens_breakdown, tuple(cost_by_provider.items()),
        )
    except _TransportAborted as aborted:
        # The lane, not the task, is broken. Report what was seen so far with the
        # provider's own words, rather than a bare "tests failed".
        error = (
            f"abandoned after {aborted.failures} consecutive provider failures. "
            f"{aborted.detail}"
        )
        if on_progress:
            on_progress("aborted", error)
        failed = WorkerResult(
            task=task,
            passed=False,
            iterations=state["iteration"],
            attempts=tuple(seen),
            worktree_path=worktree_path,
            error=error,
        )
        tokens_breakdown = tuple(
            (prov, ins, outs) for prov, (ins, outs) in tokens_by_provider.items()
        )
        session.finish(False)
        return (
            failed, models_used, providers_used,
            tokens_breakdown, tuple(cost_by_provider.items()),
        )
    except Exception:
        session.release()
        raise

    try:
        # Blast-radius guardrail: when the worker leaves the suite red, try dropping
        # just its needless (non-additive) edits to shared code and re-verifying once.
        if not result.passed and guardrail_baseline is not None:
            _restore_files(test_snapshot)  # re-verify against the true contract
            if _minimize_blast_radius(
                worktree_path,
                guardrail_baseline,
                test_cmd,
                timeout,
                cancel_token,
            ):
                if on_progress:
                    on_progress("guardrail", "reverted needless edits to shared code; suite green")
                result = replace(result, passed=True, guardrail_fired=True)

        tokens_breakdown = tuple(
            (prov, ins, outs) for prov, (ins, outs) in tokens_by_provider.items()
        )
        cost_breakdown = tuple(cost_by_provider.items())
        session.finish(result.passed)
        return result, models_used, providers_used, tokens_breakdown, cost_breakdown
    finally:
        session.release()


def _resolve_escalation(
    app,
    escalate_to,
    current: "Optional[tuple[str, str]]" = None,
) -> "tuple[Optional[object], str, Optional[str]]":
    """Resolve *escalate_to* into (provider instance, provider name, model).

    *escalate_to* is either a provider name (``"glm"``) or a
    ``(provider_name, model)`` pair. The instance is looked up in
    ``app.providers``; when no explicit model is given, the provider's frontier
    model is read from ``app.config``. Returns ``(None, "", None)`` when
    *escalate_to* is falsy or names a provider that is not available -- in which
    case escalation stays within the primary provider (within-provider frontier
    lift), a graceful degradation rather than an abort.

    *current* is the ``(provider, model)`` lane that just ran. Escalating into it
    would re-run the exact model that already failed, so that resolves to no
    escalation too -- the caller reports the stall honestly instead.
    """
    if not escalate_to:
        return None, "", None
    if isinstance(escalate_to, (tuple, list)):
        name = escalate_to[0]
        model = escalate_to[1] if len(escalate_to) > 1 else None
    else:
        name, model = escalate_to, None
    provider = app.providers.get(name)
    if provider is None:
        return None, "", None
    if not model:
        model = app.config.get_model_for(name, fast=False)
    if current is not None and (name, model) == tuple(current):
        return None, "", None
    return provider, name, model


def run_solve(
    app,
    task: str,
    provider_name: Optional[str] = None,
    *,
    max_iterations: int = 3,
    benchmark: Optional[GoalBenchmark] = None,
    max_rounds: int = 15,
    escalate: bool = True,
    escalate_after: int = 1,
    escalate_to: "Optional[str | tuple[str, str]]" = None,
    timeout: int = 300,
    bulk_model_override: Optional[str] = None,
    provider_preferences_override: Optional[dict] = None,
    allow_noop: bool = False,
    allow_weak_verification: bool = False,
    on_progress: ProgressCallback = None,
    on_tokens: TokensCallback = None,
    on_tool_event=None,
    cancel_token: Optional[CancellationToken] = None,
    run_context: Optional[RunContext] = None,
    context: str = "",
    max_transport_failures: int = 2,
) -> SolveResult:
    """Run *task* to a verified diff in an isolated worktree.

    The provider edits files in a fresh git worktree; the configured test command
    runs inside that worktree each iteration, and failures are fed back until the
    tests pass or ``max_iterations`` is reached. The worktree is left in place so
    its diff can be inspected; the caller's working tree is untouched.

    When ``escalate`` is set, the first ``escalate_after`` iteration(s) run on the
    provider's fast (bulk) model and later iterations escalate -- bulk-first,
    stronger-on-failure, all in one worktree. By default escalation lifts the
    model within the same provider (fast -> frontier); pass ``escalate_to`` (a
    provider name like ``"glm"`` or a ``(provider_name, model)`` pair) to instead
    hand stalled iterations to a stronger *provider* entirely. The returned
    ``SolveResult`` records ``providers_used`` alongside ``models_used`` so the
    handoff is visible. ``bulk_model_override`` and
    ``provider_preferences_override`` let the automatic router start a tiny
    verified task on its selected fast lane without mutating global config.

    ``context`` is an optional bounded digest of the prior conversation (see
    :func:`cascade.conversation.build_lane_context`) prepended to the worker
    prompt so a referential task -- "fix the errors codex found" -- can resolve
    its referent; the worktree itself still carries no chat history.
    """
    provider_name = provider_name or app.config.get_default_provider()
    token = cancel_token or (run_context.token if run_context is not None else None)
    if token is not None:
        token.checkpoint()
    if run_context is not None:
        run_context.start(workflow="goal" if run_context.workflow == "goal" else "solve",
                          provider=provider_name)
        run_context.declare_task("solve", task)
    provider = app.providers.get(provider_name)
    if provider is None:
        if run_context is not None:
            run_context.task_status(
                "solve",
                task,
                TaskStatus.BLOCKED,
                error=f"Provider '{provider_name}' not available",
            )
        return SolveResult(
            task=task,
            provider=provider_name,
            passed=False,
            iterations=0,
            attempts=(),
            worktree_path="",
            outcome=RunOutcome.BLOCKED,
            error=f"Provider '{provider_name}' not available",
        )
    if provider_preferences_override is not None:
        try:
            _original = provider
            provider = type(provider)(
                replace(
                    provider.config,
                    provider_preferences=dict(provider_preferences_override),
                )
            )
            # The re-instantiated provider must keep the wired gates.
            provider.hook_runner = getattr(_original, "hook_runner", None)
            provider.permission_engine = getattr(_original, "permission_engine", None)
        except Exception as exc:
            if run_context is not None:
                run_context.task_status(
                    "solve", task, TaskStatus.BLOCKED, error=str(exc),
                )
            return SolveResult(
                task=task,
                provider=provider_name,
                passed=False,
                iterations=0,
                attempts=(),
                worktree_path="",
                outcome=RunOutcome.BLOCKED,
                error=f"Could not isolate provider routing preferences: {exc}",
            )

    measurements = []
    test_cmd = _test_command(app)
    verification_kind = classify_verification(test_cmd)
    frontier_model = app.config.get_model_for(provider_name, fast=False)
    bulk_model = (
        bulk_model_override
        or (app.config.get_bulk_model(provider_name) if escalate else frontier_model)
    )
    escalation_provider, escalation_name, escalation_model = _resolve_escalation(
        # The workers already run this lane, so escalating into it would re-run
        # the model that just stalled and charge for the same answer twice.
        app, escalate_to, current=(provider_name, bulk_model),
    )
    # Built here rather than left to raise: a setup failure means the run never
    # started, and an exception escaping the lane reaches the screen as a raw
    # `Error: <repr>`. The manager's own message already names the consequence
    # and the next step, so it is carried through as the blocked reason.
    try:
        manager = WorktreeManager()
    except Exception as exc:
        if run_context is not None:
            run_context.task_status("solve", task, TaskStatus.BLOCKED, error=str(exc))
        return SolveResult(
            task=task,
            provider=provider_name,
            passed=False,
            iterations=0,
            attempts=(),
            worktree_path="",
            outcome=RunOutcome.BLOCKED,
            verification_kind=verification_kind,
            test_command=test_cmd,
            measurements=tuple(measurements),
            error=str(exc),
        )
    token_totals = [0, 0]
    cost_total = [0.0]
    path = ""
    models_used: list[str] = []
    providers_used: list[str] = []

    def _accumulate_tokens(
        in_tokens: int, out_tokens: int, cache_read: int = 0, cache_write: int = 0,
    ) -> None:
        token_totals[0] += in_tokens
        token_totals[1] += out_tokens
        if run_context is not None:
            run_context.add_tokens(in_tokens, out_tokens, cache_read, cache_write)
        if on_tokens is not None:
            # The caller's callback is the public two-int contract; the cache
            # split goes only to the ledger, which has a column for it.
            on_tokens(in_tokens, out_tokens)

    def _accumulate_turns(turns: int) -> None:
        if run_context is not None:
            run_context.add_turns(turns)

    def _accumulate_cost(cost: float, source: str = ESTIMATED) -> None:
        cost_total[0] += cost
        if run_context is not None:
            run_context.add_cost(cost, source)

    try:
        if token is not None:
            token.checkpoint()
        path = manager.prepare(provider_name).path
        if run_context is not None:
            run_context.set_worktree(path)
            run_context.task_status(
                "solve", task, TaskStatus.RUNNING, worktree_path=path,
            )
        if on_progress:
            on_progress("workspace", path)
        measured = None
        if benchmark is not None:
            if verification_kind in ("proxy", "sentinel", "syntactic"):
                raise ValueError(f"Measured goals require a correctness test; configured check is {verification_kind}")
            measured = MeasuredOptimization(path, benchmark, timeout, token, measurements)
        result, models_used, providers_used, tokens_by_provider, cost_by_provider = run_verified_task(
            provider,
            path,
            task,
            test_cmd,
            bulk_model=bulk_model,
            frontier_model=frontier_model,
            max_iterations=max_iterations,
            max_transport_failures=max_transport_failures,
            measured=measured,
            max_rounds=max_rounds,
            escalate=escalate,
            escalate_after=escalate_after,
            escalation_provider=escalation_provider,
            escalation_model=escalation_model,
            provider_label=provider_name,
            escalation_label=escalation_name,
            timeout=timeout,
            on_progress=on_progress,
            on_tokens=_accumulate_tokens,
            on_cost=_accumulate_cost,
            on_turns=_accumulate_turns,
            on_tool_event=on_tool_event,
            cancel_token=token,
            context=context,
        )
        if token is not None:
            token.checkpoint()
        snapshot = manager.capture_snapshot(path)
        # Full patch for /apply -- captured only when there is something to
        # apply, so a failed/noop solve carries no patch.
        full_patch = ""
        if measured is not None:
            # Return the exact bytes evaluated; a fresh Git diff can be encoded
            # differently or include generated files outside the winning patch.
            full_patch = measured.best_patch.decode("utf-8")
        elif snapshot.changed_files:
            try:
                full_patch = manager.diff_patch(path)
            except Exception:
                full_patch = ""
        passed = result.passed
        error = result.error
        if passed and not snapshot.changed_files and not allow_noop:
            passed = False
            no_change = (
                f"The checks already pass ({test_cmd}) and no code changes were made "
                "-- the fix may already be in place, or the problem isn't caught by "
                "that verify command (e.g. a type/lint error the test suite misses). "
                "If you had a specific change in mind, say exactly what to change."
            )
            error = f"{error}\n{no_change}" if error else no_change
        passed, error = _annotate_verification(
            error,
            passed,
            verification_kind,
            allow_weak=allow_weak_verification,
        )
        if run_context is not None:
            run_context.task_status(
                "solve",
                task,
                TaskStatus.SUCCEEDED if passed else TaskStatus.FAILED,
                model=models_used[-1] if models_used else "",
                worktree_path=path,
                error=error,
                metadata={"iterations": result.iterations},
            )
        return SolveResult(
            task=task,
            provider=provider_name,
            passed=passed,
            iterations=result.iterations,
            attempts=result.attempts,
            worktree_path=path,
            outcome=RunOutcome.SUCCEEDED if passed else RunOutcome.FAILED,
            diff_stat=snapshot.diff_stat,
            diff_excerpt=snapshot.diff_excerpt,
            changed_files=snapshot.changed_files,
            apply_ref=getattr(snapshot, "baseline_ref", ""),
            models_used=tuple(models_used),
            providers_used=tuple(providers_used),
            input_tokens=token_totals[0],
            output_tokens=token_totals[1],
            cost=cost_total[0],
            tokens_by_provider=tokens_by_provider,
            cost_by_provider=cost_by_provider,
            guardrail_fired=result.guardrail_fired,
            verification_kind=verification_kind,
            test_command=test_cmd,
            measurements=tuple(measurements),
            patch=full_patch,
            error=error,
        )
    except RunCancelled as exc:
        snapshot = None
        if path:
            try:
                snapshot = manager.capture_snapshot(path)
            except Exception:
                pass
        if run_context is not None:
            run_context.task_status(
                "solve",
                task,
                TaskStatus.CANCELLED,
                model=models_used[-1] if models_used else "",
                worktree_path=path,
                error=str(exc),
            )
        return SolveResult(
            task=task,
            provider=provider_name,
            passed=False,
            iterations=0,
            attempts=(),
            worktree_path=path,
            outcome=RunOutcome.CANCELLED,
            diff_stat=snapshot.diff_stat if snapshot else "",
            diff_excerpt=snapshot.diff_excerpt if snapshot else "",
            changed_files=snapshot.changed_files if snapshot else (),
            models_used=tuple(models_used),
            providers_used=tuple(providers_used),
            input_tokens=token_totals[0],
            output_tokens=token_totals[1],
            cost=cost_total[0],
            verification_kind=verification_kind,
            test_command=test_cmd,
            measurements=tuple(measurements),
            error=str(exc),
        )
    except Exception as exc:
        if run_context is not None:
            run_context.task_status(
                "solve", task, TaskStatus.FAILED,
                worktree_path=path, error=str(exc),
            )
        return SolveResult(
            task=task,
            provider=provider_name,
            passed=False,
            iterations=0,
            attempts=(),
            worktree_path=path,
            outcome=RunOutcome.FAILED,
            input_tokens=token_totals[0],
            output_tokens=token_totals[1],
            cost=cost_total[0],
            verification_kind=verification_kind,
            test_command=test_cmd,
            measurements=tuple(measurements),
            error=str(exc),
        )
