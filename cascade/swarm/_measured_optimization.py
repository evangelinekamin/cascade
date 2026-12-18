"""Evaluate immutable candidate patches and retain the best measured change."""

from __future__ import annotations

import re
import subprocess
import tempfile
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import TYPE_CHECKING

from .artifacts import is_debris
from .lifecycle import RunCancelled, run_cancellable_shell
from .verification import _git, check_candidate
from .verify_loop import VerifyAttempt, WorkerResult
from .worktree import GENERATED_EXCLUDES

if TYPE_CHECKING:
    from .goal_benchmark import GoalBenchmark
    from .lifecycle import CancellationToken


_NUMBER = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
_GIT_ERRORS = (OSError, RuntimeError, ValueError, subprocess.SubprocessError)


class EvaluationFailed(RuntimeError):
    """A test or benchmark result cannot qualify a candidate."""


class SearchStopped(RuntimeError):
    """A model error that further attempts cannot recover from."""


class MeasuredOptimization:
    """Compare every verified patch against the baseline and current winner."""

    def __init__(
        self,
        path: str,
        benchmark: GoalBenchmark,
        timeout: int,
        token: CancellationToken | None,
        measurements: list[str],
    ) -> None:
        root = Path(path).resolve()
        if not (root / ".git").is_file() or _git(
            root, "rev-parse", "--show-toplevel"
        ).decode().strip() != str(root):
            raise EvaluationFailed("Measured goals require an isolated worktree")
        if benchmark.direction not in ("minimize", "maximize") or not benchmark.command.strip():
            raise EvaluationFailed(
                "Configure a benchmark command and a minimize or maximize direction"
            )
        self.path = path
        self.benchmark = benchmark
        self.timeout = timeout
        self.token = token
        self.measurements = measurements
        self.baseline_ref = _git(path, "rev-parse", "HEAD").decode().strip()
        self.best_score: Decimal | None = None
        self.best_iteration = 0
        self.best_patch = b""
        self.best_receipt = ""

    def protected_paths(self, is_test_file) -> tuple[str, ...]:
        files = _git(self.path, "ls-tree", "-r", "--name-only", "-z", self.baseline_ref)
        tests = (name for name in files.decode().split("\0") if name and is_test_file(Path(name)))
        return tuple(sorted(set(tests) | set(self.benchmark.protected_paths(self.path))))

    def _assert_head(self) -> None:
        if _git(self.path, "rev-parse", "HEAD").decode().strip() != self.baseline_ref:
            raise EvaluationFailed("Worker changed Git history")

    @staticmethod
    def _diff(path: str, ref: str, *specs: str) -> bytes:
        return _git(path, "diff", "--binary", "--no-ext-diff", "--no-textconv", ref, "--", *specs)

    def candidate_patch(self, protected: tuple[str, ...]) -> bytes:
        self._assert_head()
        _git(self.path, "add", "-N", ".")
        if protected:
            literal_specs = [f":(literal){path}" for path in protected]
            changed = _git(
                self.path, "diff", "--name-only", self.baseline_ref, "--", *literal_specs
            )
            if changed:
                raise EvaluationFailed(
                    "Changed protected tests or benchmark inputs: "
                    + ", ".join(changed.decode(errors="replace").splitlines())
                )
        paths = _git(self.path, "diff", "--name-only", "-z", self.baseline_ref)
        debris_excludes = [
            f":(exclude,literal){name}"
            for name in paths.decode().split("\0")
            if name and is_debris(name)
        ]
        return self._diff(self.path, self.baseline_ref, ".", *GENERATED_EXCLUDES, *debris_excludes)

    def evaluate(self, patch: bytes, run_tests) -> Decimal:
        """Run both checks against a fresh checkout of the exact landing patch."""
        if self.token is not None:
            self.token.checkpoint()
        try:
            with tempfile.TemporaryDirectory(prefix="cascade-measure-") as tmp:
                checkout = str(Path(tmp) / "checkout")
                _git(self.path, "worktree", "add", "--detach", checkout, self.baseline_ref)
                try:
                    if patch:
                        _git(checkout, "apply", "--binary", "--whitespace=nowarn", "-", data=patch)
                    _git(checkout, "add", "-N", ".")
                    original = self._diff(checkout, self.baseline_ref)
                    output, code = run_tests(checkout)
                    if code:
                        raise EvaluationFailed(f"Correctness verification failed\n{output}")
                    score = self._score(checkout)
                    _git(checkout, "add", "-N", ".")
                    if self._diff(checkout, self.baseline_ref) != original:
                        raise EvaluationFailed("The checks changed the evaluated patch")
                    return score
                finally:
                    _git(self.path, "worktree", "remove", "--force", checkout)
        except RunCancelled:
            raise
        except _GIT_ERRORS as exc:
            raise EvaluationFailed(str(exc)) from exc

    def _score(self, checkout: str) -> Decimal:
        def run():
            output, code, timed_out = run_cancellable_shell(
                self.benchmark.command,
                checkout,
                self.timeout,
                self.token,
            )
            if timed_out:
                return f"Benchmark timed out after {self.timeout}s", 1
            return output.strip(), code

        output, code = check_candidate(checkout, run)
        if code:
            raise EvaluationFailed(f"Benchmark exited with status {code}\n{output}")
        if not _NUMBER.fullmatch(output) or len(output) > 128:
            raise EvaluationFailed(
                f"Benchmark must print one finite number. Output: {output[-300:]!r}"
            )
        try:
            score = Decimal(output)
        except InvalidOperation as exc:
            raise EvaluationFailed(
                "Benchmark score is outside the supported numeric range"
            ) from exc
        if not score.is_finite():
            raise EvaluationFailed("Benchmark must print a finite number")
        return score

    def set_baseline(self, score: Decimal) -> str:
        self.best_score = score
        line = f"Baseline: {score} ({self.benchmark.direction})"
        self.measurements.append(line)
        return line

    def record(self, iteration: int, patch: bytes, score: Decimal) -> str:
        from .goal_benchmark import write_benchmark_best

        assert self.best_score is not None
        improved = (
            score < self.best_score
            if self.benchmark.direction == "minimize"
            else score > self.best_score
        )
        if patch and improved:
            line = f"Attempt {iteration}: {score} (new best)"
            receipt = write_benchmark_best(
                self.path,
                benchmark=self.benchmark,
                baseline=self.baseline_ref,
                patch=patch,
                score=str(score),
                iteration=iteration,
                measurements=(*self.measurements, line),
            )
            self.best_patch, self.best_score, self.best_iteration = patch, score, iteration
            self.best_receipt = receipt
            self.measurements.append(line)
            return line
        line = f"Attempt {iteration}: {score} (no eligible improvement, best {self.best_score})"
        self.measurements.append(line)
        return line

    def fail(self, iteration: int, error: str) -> str:
        detail = error.strip() or "Unknown evaluation failure"
        line = f"Attempt {iteration}: failed ({detail.splitlines()[0]})"
        self.measurements.append(line)
        return f"{line}\n{detail[-4000:]}\nCurrent best score: {self.best_score}"

    def restore_best(self) -> None:
        """Reset only the dedicated worker and reconstruct the measured winner."""
        _git(self.path, "reset", "--hard", self.baseline_ref)
        _git(self.path, "clean", "-fd", "-q")
        if self.best_patch:
            _git(self.path, "apply", "--binary", "--whitespace=nowarn", "-", data=self.best_patch)
            _git(self.path, "add", "-N", ".")
            if self._diff(self.path, self.baseline_ref) != self.best_patch:
                raise EvaluationFailed("Could not reconstruct the winning patch for review")

    def run(self, task, context, max_iterations, edit, check, *, protected, on_progress):
        attempts = []
        try:
            score = self.evaluate(b"", check)
        except EvaluationFailed as exc:
            reason = f"Baseline failed: {exc}"
            self.measurements.append(reason)
            return WorkerResult(task, False, 0, (), self.path, reason)
        baseline = self.set_baseline(score)
        feedback = baseline
        if on_progress:
            on_progress("benchmark", baseline)
        try:
            for iteration in range(1, max_iterations + 1):
                prompt = (
                    f"{context}\n\n{task}\n{baseline}. Benchmark: {self.benchmark.command}\n"
                    f"Improve the best correct score ({self.best_score}). The workspace starts "
                    f"from the best measured version. Keep the evaluator fixed.\n{feedback}"
                ).strip()
                response = ""
                stop = False
                try:
                    response = edit(prompt, self.path)
                    patch = self.candidate_patch(protected)
                    score = self.evaluate(patch, check)
                    feedback = self.record(iteration, patch, score)
                    verified = True
                except (SearchStopped, EvaluationFailed) as exc:
                    feedback = self.fail(iteration, str(exc))
                    verified = False
                    stop = isinstance(exc, SearchStopped)
                attempts.append(VerifyAttempt(iteration, verified, feedback, response))
                if on_progress:
                    on_progress("benchmark", feedback)
                if stop:
                    break
                if iteration < max_iterations:
                    self.restore_best()
        finally:
            self.restore_best()
            best = f"attempt {self.best_iteration}" if self.best_iteration else "baseline"
            self.measurements.append(f"Best: {self.best_score} ({best})")
            if self.best_receipt:
                self.measurements.append(f"Saved best: {self.best_receipt}")
        passed = bool(self.best_patch)
        error = "" if passed else "No verified candidate improved the baseline."
        return WorkerResult(task, passed, len(attempts), tuple(attempts), self.path, error)
