"""The no-op rule, in the lane the failure actually happened in.

The observed death -- a run whose first task was "clean the git tree and
establish a green baseline" reporting 0/1 -- came from a /cascade run, which
reaches ``run_cascade`` directly and shares no code with pipeline or fanout. So
the rule "a verified task that changed nothing is done, not failed" has to hold
here too, at the task level AND at the run level, without letting a run that DID
change things and netted to zero claim nothing was needed.
"""

import subprocess
from pathlib import Path

import pytest

from cascade.swarm.auto import (
    RouteDecision,
    WorkflowKind,
    announced_actual,
    no_change_note,
    route_decision_line,
)
from cascade.swarm.cascade_run import run_cascade
from cascade.swarm.dag import CascadeTask, Plan
from cascade.swarm.outcome import RunOutcome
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
    """Stub the test command and the worker; keep git entirely real.

    ``state["noop"]`` names the tasks whose worker verifies green while writing
    nothing -- the "establish a baseline on a clean tree" shape.
    """
    import cascade.swarm.cascade_run as mod

    monkeypatch.setattr(mod, "_test_command", lambda app: "true")
    monkeypatch.setattr(mod, "classify_verification", lambda cmd: "tests")
    monkeypatch.setattr(
        mod, "_annotate_verification",
        lambda error, passed, kind, **kw: (passed, error),
    )
    monkeypatch.setattr(mod, "_run_tests_in", lambda *a, **k: ("", 0))

    state = {"noop": set()}

    def fake_worker(provider, worktree_path, task, test_cmd, **kwargs):
        if task not in state["noop"]:
            (Path(worktree_path) / f"{task}.txt").write_text(task + "\n")
        return WorkerResult(
            task=task, passed=True, iterations=1, attempts=(),
            worktree_path=worktree_path,
        ), ["worker"], ["openrouter"]

    monkeypatch.setattr(mod, "run_verified_task", fake_worker)
    return state


def _task(task_id, deps=()):
    return CascadeTask(
        id=task_id, description=f"task {task_id}", prompt=task_id,
        depends_on=tuple(deps),
    )


def _run(plan):
    return run_cascade(
        app=None, objective="do the thing", worker_provider=None,
        worker_model="worker-model", orchestrator_plan=plan,
    )


def test_a_verified_cascade_task_that_changed_nothing_is_not_a_failure(repo, harness):
    """The 0/1 death: the baseline task was the work, already done."""
    harness["noop"].add("1")

    result = _run(Plan(tasks=(_task("1"), _task("2"))))

    by_id = {o.task.id: o for o in result.outcomes}
    assert by_id["1"].passed is True
    assert by_id["1"].changed_files == ()
    assert "no changes needed" in by_id["1"].error
    assert result.outcome is RunOutcome.SUCCEEDED, result.error


def test_an_all_noop_cascade_run_succeeds_over_an_empty_diff(repo, harness):
    """Nothing to land is a legitimate green run -- and must not be reported as
    "no task produced a change to verify"."""
    harness["noop"].update({"1", "2"})

    result = _run(Plan(tasks=(_task("1"), _task("2"))))

    assert result.passed is True
    assert result.outcome is RunOutcome.SUCCEEDED
    assert result.error == ""


def test_a_cascade_run_that_produced_work_still_owes_a_diff(repo, harness):
    """The carve-out belongs only to a run whose every task was itself a no-op."""
    result = _run(Plan(tasks=(_task("1"),)))

    assert result.passed is True
    assert result.changed_files


def test_no_change_note_needs_the_flag_not_an_empty_diff():
    """An empty diff cannot tell "nothing was needed" apart from "step 2 undid
    step 1"; only the run's own all_noop flag can."""
    from types import SimpleNamespace

    green = SimpleNamespace(
        outcome=RunOutcome.SUCCEEDED, changed_files=(), diff_stat="", all_noop=True,
    )
    net_zero = SimpleNamespace(
        outcome=RunOutcome.SUCCEEDED, changed_files=(), diff_stat="", all_noop=False,
    )
    assert "No changes were needed" in no_change_note(green)
    assert no_change_note(net_zero) == ""


def test_the_announced_route_admits_the_cascade_lane_runs_a_fanout():
    """The row that opens the run must name what will really happen."""
    decision = RouteDecision(WorkflowKind.CASCADE, "multi-part", 0.9, worker_tier="bulk")

    assert announced_actual(decision) is WorkflowKind.FANOUT
    assert announced_actual(RouteDecision(WorkflowKind.SOLVE, "r", 0.9)) is None
    row = route_decision_line(decision, actual=announced_actual(decision))
    assert row.startswith("route: cascade -> fanout")


def test_a_failed_optional_subtask_does_not_earn_the_no_op_line(monkeypatch):
    """all_noop is a claim about the whole run. An optional subtask that
    genuinely failed with no changes, sitting beside required no-ops, must not
    let the run say "every step verified green as it stood"."""
    from types import SimpleNamespace

    import cascade.swarm.fanout as fanout_mod
    from cascade.swarm.fanout import FanoutTask, run_fanout
    from tests.test_fanout import _fanout_app, _patch_manager

    app = _fanout_app()
    monkeypatch.setattr(
        fanout_mod,
        "plan_subtasks",
        lambda *a, **k: [
            FanoutTask("sub_1", "a", "a", ("a.py",)),
            FanoutTask("sub_2", "b", "b", ("b.py",), required=False),
        ],
    )
    _patch_manager(
        monkeypatch,
        subtask_changes={"task_01": (), "task_02": (), "_integration": ()},
    )
    monkeypatch.setattr(
        fanout_mod,
        "run_verified_task",
        lambda *a, **k: (
            SimpleNamespace(passed=k.get("task", "").endswith("a"), error=""),
            ["bulk"],
            ["p"],
        ),
    )
    monkeypatch.setattr(fanout_mod, "_run_tests_in", lambda *a: ("ok", 0))

    result = run_fanout(app, "x")

    assert any(not sub.passed for sub in result.subs)
    assert result.all_noop is False
    assert no_change_note(result) == ""
