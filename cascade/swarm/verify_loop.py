"""VerifiedWorker: a test-gated iterate-until-correct loop.

Turns a single task into a verified diff. The loop is pure orchestration over
three injected callables, so its logic is independent of providers and the
filesystem:

    prepare_worktree() -> path
    run_agent(prompt, path) -> response          # agent edits files in the worktree
    run_tests(path) -> (output, returncode)      # 0 == pass

Each iteration the agent edits and the tests run; on failure the test output is
fed back into the next prompt, up to ``max_iterations``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, List, Optional


@dataclass(frozen=True)
class VerifyAttempt:
    """One pass through the loop."""

    iteration: int
    passed: bool
    test_output: str
    agent_response: str


@dataclass(frozen=True)
class WorkerResult:
    """Outcome of a VerifiedWorker run."""

    task: str
    passed: bool
    iterations: int
    attempts: tuple[VerifyAttempt, ...]
    worktree_path: str
    error: str = ""
    guardrail_fired: bool = False
    blocked: bool = False
    patch: str = ""


RunAgent = Callable[[str, str], str]
RunTests = Callable[[str], "tuple[str, int]"]
PrepareWorktree = Callable[[], str]
DescribeChanges = Callable[[str], str]


_INITIAL_PROMPT = """\
Brief:
{task}

Make the change directly in the workspace; the project's tests will be run to
verify it. End with the report your instructions describe.
"""

# A failing run is evidence, not an order to make the suite green by any means:
# a worker given an explicit way to say "this cannot be met" games the tests far
# less often than one told only to make them pass.
_RETRY_PROMPT = """\
Brief:
{task}

Your previous attempt did not pass the project's tests. The failing output:

{failure}

Fix the cause in the code, not in the tests. If the failure shows the brief
cannot be met as written, report that part as blocked instead of working around
it. End with the report your instructions describe.
"""

_CHANGES_PREFIX = """\
You have already started this task in this workspace. Files changed so far:

{changes}

Build on this work -- do not start from scratch.

"""


_TEST_SECTION_RE = re.compile(r"^=+ (FAILURES|ERRORS) =+$", re.MULTILINE)


def _compact_test_output(output: str, cap: int = 4000) -> str:
    """Trim verbose runner output to the salient part so feedback stays small.

    Short output passes through unchanged. Otherwise returns the pytest
    ``FAILURES``/``ERRORS`` section through the end when it fits within *cap*,
    else the final *cap* characters -- which still carry the summary line. This
    only shapes what the agent is shown; pass/fail is decided elsewhere.
    """
    if len(output) <= cap:
        return output
    last = None
    for match in _TEST_SECTION_RE.finditer(output):
        last = match
    if last is not None and len(output) - last.start() <= cap:
        return output[last.start():]
    return output[-cap:]


class VerifiedWorker:
    """Run one task to a verified diff via a test-gated retry loop."""

    def __init__(
        self,
        run_agent: RunAgent,
        run_tests: RunTests,
        prepare_worktree: PrepareWorktree,
        max_iterations: int = 3,
        describe_changes: Optional[DescribeChanges] = None,
        context: str = "",
        keep_searching: bool = False,
    ) -> None:
        if max_iterations < 1:
            raise ValueError("max_iterations must be >= 1")
        self._run_agent = run_agent
        self._run_tests = run_tests
        self._prepare_worktree = prepare_worktree
        self._max_iterations = max_iterations
        self._describe_changes = describe_changes
        self._context = context
        self._keep_searching = keep_searching

    def run(
        self,
        task: str,
        on_attempt: Optional[Callable[[VerifyAttempt], None]] = None,
    ) -> WorkerResult:
        """Drive the loop until tests pass or iterations are exhausted.

        ``on_attempt`` is invoked with each VerifyAttempt as it completes, for
        progress reporting.
        """
        path = self._prepare_worktree()
        attempts: List[VerifyAttempt] = []

        for i in range(1, self._max_iterations + 1):
            prompt = self._build_prompt(task, attempts, path)
            response = self._run_agent(prompt, path)
            output, returncode = self._run_tests(path)
            attempt = VerifyAttempt(
                iteration=i,
                passed=returncode == 0,
                test_output=output,
                agent_response=response,
            )
            attempts.append(attempt)
            if on_attempt is not None:
                on_attempt(attempt)
            if returncode == 0 and not self._keep_searching:
                break

        return WorkerResult(
            task=task,
            passed=attempts[-1].passed,
            iterations=len(attempts),
            attempts=tuple(attempts),
            worktree_path=path,
        )

    def _build_prompt(self, task: str, attempts: "List[VerifyAttempt]", path: str) -> str:
        if not attempts:
            prompt = _INITIAL_PROMPT.format(task=task)
        else:
            failure = _compact_test_output(attempts[-1].test_output)
            if self._keep_searching:
                prompt = (
                    f"Brief:\n{task}\n\nPrevious attempt:\n{failure}\n\n"
                    "Look for another strict improvement while preserving correctness. "
                    "End with the report your instructions describe.\n"
                )
            else:
                prompt = _RETRY_PROMPT.format(task=task, failure=failure)
            changes = self._changes_note(path)
            if changes:
                prompt = _CHANGES_PREFIX.format(changes=changes) + prompt
        # Conversation context (if any) leads every iteration so a referential
        # task keeps its referent through retries, not just the first attempt.
        if self._context:
            return f"{self._context}\n\n{prompt}"
        return prompt

    def _changes_note(self, path: str) -> str:
        """Describe what already changed in the worktree, or '' (best-effort)."""
        if self._describe_changes is None:
            return ""
        try:
            return self._describe_changes(path) or ""
        except Exception:
            return ""
