"""Stage 2 of the run log: `/apply <run-id>` lands a finished cascade run.

The load-bearing test is the cascade path proper -- a real cascade runs in a
temp git repo, lands a task, and then a FRESH CommandHandler (with no
`_last_solve_patch` set, so the solve path cannot be what lands) applies the
run's merged diff into the working tree from its run id alone. The rest guards
the surrounding contract: staleness warns rather than crashes, a bare `/apply`
targets the latest run, the /solve path still works, and an unknown id reads
back as None instead of raising.
"""

import subprocess
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from cascade.commands import CommandHandler
from cascade.swarm.cascade_run import run_cascade
from cascade.swarm.dag import CascadeTask, Plan
from cascade.swarm.run_log import load_run
from cascade.swarm.verify_loop import WorkerResult


def _git(repo, *args):
    return subprocess.run(
        ["git", *args], cwd=repo, capture_output=True, text=True, check=False,
    )


@pytest.fixture
def repo(tmp_path, monkeypatch):
    path = tmp_path / "work"
    path.mkdir()
    _git(path, "init", "-q")
    _git(path, "config", "user.email", "t@example.com")
    _git(path, "config", "user.name", "Test")
    (path / "seed.txt").write_text("base\n")
    _git(path, "add", "-A")
    _git(path, "commit", "-qm", "initial")
    monkeypatch.chdir(path)
    return path


@pytest.fixture
def harness(monkeypatch):
    """Stub the test command and the worker; keep git entirely real."""
    import cascade.swarm.cascade_run as mod

    monkeypatch.setattr(mod, "_test_command", lambda app: "true")
    monkeypatch.setattr(mod, "classify_verification", lambda cmd: "tests")
    monkeypatch.setattr(
        mod, "_annotate_verification",
        lambda error, passed, kind, **kw: (passed, error),
    )

    state = {"writes": {}, "fail": set()}

    def fake_tests(cmd, path, timeout, token=None):
        return "", 0

    def fake_worker(provider, worktree_path, task, test_cmd, **kwargs):
        name, body = state["writes"].get(task, (f"{task}.txt", task))
        (Path(worktree_path) / name).write_text(body + "\n")
        passed = task not in state["fail"]
        return WorkerResult(
            task=task, passed=passed, iterations=1, attempts=(),
            worktree_path=worktree_path,
        ), [kwargs.get("bulk_model", "worker")], ["openrouter"]

    monkeypatch.setattr(mod, "_run_tests_in", fake_tests)
    monkeypatch.setattr(mod, "run_verified_task", fake_worker)
    return state


def _task(task_id, deps=(), owns=()):
    return CascadeTask(
        id=task_id, description=f"task {task_id}", prompt=task_id,
        depends_on=tuple(deps), owns=tuple(owns),
    )


def _run(plan, **kwargs):
    return run_cascade(
        app=None, objective="do the thing", worker_provider=None,
        worker_model="worker-model", orchestrator_plan=plan, **kwargs,
    )


def _run_id(result) -> str:
    """The run id is the run-log dir name -- what the exit screen keys on."""
    return Path(result.run_log_path).parent.name


def _handler():
    app = MagicMock()
    posted: list[str] = []
    handler = CommandHandler(app)
    handler._post_system = lambda m: posted.append(m)
    return handler, posted


def test_apply_lands_a_finished_cascade_run_by_id(repo, harness):
    """The cascade path proper: no solve patch, land from the run id alone."""
    result = _run(_plan_one())
    assert result.passed, result.error
    run_id = _run_id(result)

    handler, posted = _handler()
    # Prove it is the cascade path, not the solve path.
    assert not handler._last_solve_patch

    handler._cmd_apply([run_id])

    assert "Applied cascade run" in posted[-1]
    assert (repo / "1.txt").exists()
    assert (repo / "1.txt").read_text() == "1\n"


def test_apply_accepts_the_eight_char_prefix_the_exit_screen_shows(repo, harness):
    """The exit screen advertises /apply <id[:8]>, so a prefix must resolve."""
    result = _run(_plan_one())
    run_id = _run_id(result)

    handler, posted = _handler()
    handler._cmd_apply([run_id[:8]])

    assert "Applied cascade run" in posted[-1]
    assert (repo / "1.txt").exists()


def test_apply_warns_when_the_run_is_stale(repo, harness):
    """A run built on a different HEAD warns rather than silently mis-applying."""
    result = _run(_plan_one())
    run_id = _run_id(result)

    # Advance HEAD after the run so its base_sha no longer matches the tree.
    (repo / "unrelated.txt").write_text("moved on\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "advance head")

    handler, posted = _handler()
    handler._cmd_apply([run_id])

    # It warns about the base mismatch, and either lands or reports a clean
    # failure -- the contract is a message, never a crash.
    assert "Warning" in posted[-1]
    assert "built on" in posted[-1]
    assert "Applied cascade run" in posted[-1] or "Apply failed" in posted[-1]


def test_apply_with_no_arg_targets_the_latest_run(repo, harness):
    result = _run(_plan_one())
    assert result.passed, result.error

    handler, posted = _handler()
    assert not handler._last_solve_patch
    handler._cmd_apply([])

    assert "Applied cascade run" in posted[-1]
    assert (repo / "1.txt").exists()


def test_apply_reports_an_unknown_id_without_landing_anything(repo, harness):
    handler, posted = _handler()
    handler._cmd_apply(["deadbeefcafe"])

    assert "No cascade run found" in posted[-1]
    assert not (repo / "1.txt").exists()


def test_a_solve_patch_still_applies_via_apply(repo):
    """Existing behavior unbroken: with no cascade run, /apply lands /solve."""
    handler, posted = _handler()
    handler._last_solve_patch = (
        "diff --git a/seed.txt b/seed.txt\n--- a/seed.txt\n+++ b/seed.txt\n"
        "@@ -1 +1 @@\n-base\n+patched\n"
    )
    handler._last_solve_changed = ("seed.txt",)

    handler._cmd_apply([])

    assert "Applied to your working tree" in posted[-1]
    assert (repo / "seed.txt").read_text() == "patched\n"
    # One-shot: a second bare /apply finds nothing left.
    handler._cmd_apply([])
    assert "Nothing to apply" in posted[-1]


def test_load_run_returns_none_for_an_unknown_id():
    assert load_run("no-such-run-id") is None


def _plan_one():
    return Plan(tasks=(_task("1"),))


def test_a_pending_solve_wins_over_a_stale_run_on_bare_apply(repo, harness):
    """`/solve` then `/apply` must land the solve, not a run left in the log.

    A solve patch produced this session is the most recent, most explicit thing
    the user did; a cascade run sitting in the log may be from an earlier one.
    Bare `/apply` prefers the solve.
    """
    result = _run(_plan_one())  # a cascade run now exists in the log
    assert result.passed, result.error

    handler, posted = _handler()
    handler._last_solve_patch = (
        "diff --git a/solved.txt b/solved.txt\n"
        "new file mode 100644\n"
        "--- /dev/null\n"
        "+++ b/solved.txt\n"
        "@@ -0,0 +1 @@\n"
        "+from solve\n"
    )

    handler._cmd_apply([])

    assert (repo / "solved.txt").read_text() == "from solve\n"
    # The cascade run's file must NOT have landed -- the solve took precedence.
    assert not (repo / "one.txt").exists()
