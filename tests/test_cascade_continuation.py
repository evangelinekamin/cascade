"""Continuing a run until the objective is met, rather than until the plan ends.

The bound matters as much as the loop: these prove a run keeps going while the
orchestrator says there is more to do, and stops -- with a reason a user can
read -- the moment rounds, money, or progress runs out.
"""

import json
import subprocess
from pathlib import Path

import pytest

from cascade.swarm.cascade_run import run_cascade
from cascade.swarm.continuation import (
    max_rounds_for,
    namespaced,
    parse_follow_up,
)
from cascade.swarm.dag import CascadeTask, Plan
from cascade.swarm.events import RunPhase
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
    """Stub the test command and the worker; keep git entirely real."""
    import cascade.swarm.cascade_run as mod

    monkeypatch.setattr(mod, "_test_command", lambda app, **kwargs: "true")
    monkeypatch.setattr(mod, "classify_verification", lambda cmd: "tests")
    monkeypatch.setattr(
        mod, "_annotate_verification",
        lambda error, passed, kind, **kw: (passed, error),
    )

    state = {"seen": {}, "fail": set(), "cost": 0.0}

    def fake_tests(cmd, path, timeout, token=None):
        return "", 0

    def fake_worker(provider, worktree_path, task, test_cmd, **kwargs):
        state["seen"][task] = sorted(
            p.name for p in Path(worktree_path).iterdir() if p.is_file()
        )
        passed = task not in state["fail"]
        if passed:
            (Path(worktree_path) / f"{task}.txt").write_text(task + "\n")
        on_cost = kwargs.get("on_cost")
        if on_cost and state["cost"]:
            on_cost(state["cost"], "measured")
        return WorkerResult(
            task=task, passed=passed, iterations=1, attempts=(),
            worktree_path=worktree_path,
        ), ["worker"], ["openrouter"]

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


class FakeOrchestrator:
    """Answers each follow-up turn with the next canned response."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.requests: list[str] = []

    def ask_single(self, prompt, system=""):
        self.requests.append(prompt)
        if not self.responses:
            return json.dumps({"tasks": [], "done": True})
        return self.responses.pop(0)


def test_supervisor_receives_recoverable_merged_failure(repo, harness, monkeypatch, tmp_path):
    import re
    from cascade.swarm.workspace import WorkspaceTools

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    output = "FIRST_FAILURE: integration contract\n" + "details\n" * 1000 + "LAST_FAILURE"
    def verify(cmd, path, *args):
        return (output, 1) if (Path(path) / "1.txt").exists() else ("baseline passed", 0)

    monkeypatch.setattr("cascade.swarm.cascade_run._run_tests_in", verify)
    orchestrator = FakeOrchestrator()
    result = _run(Plan(tasks=(_task("1"),)), orchestrator=orchestrator)
    request = orchestrator.requests[0]
    assert "FIRST_FAILURE" in request and "LAST_FAILURE" in request
    artifact_id = re.search(r'artifact_id="([a-f0-9]+)"', request)[1]
    tools = WorkspaceTools(result.worktree_path).build_read_only()
    assert "read_command_output" in tools
    page = WorkspaceTools(result.worktree_path).read_command_output(artifact_id)
    assert "FIRST_FAILURE" in page
    assert not result.objective_complete
    log_dir = Path(result.run_log_path).parent
    assert (log_dir / "attempts" / "merged-1.txt").read_text() == output


def test_failed_candidate_is_saved_without_integrating(repo, harness, monkeypatch):
    from cascade.swarm.run_log_tool import _digest

    def failed_worker(provider, path, task, command, **kwargs):
        (Path(path) / "unfinished.txt").write_text("recoverable work\n")
        return WorkerResult(task=task, passed=False, iterations=1, attempts=(),
                            worktree_path=path, error="transport interrupted"), ["worker"], ["openrouter"]

    monkeypatch.setattr("cascade.swarm.cascade_run.run_verified_task", failed_worker)
    result = _run(Plan(tasks=(_task("1"),)))
    assert not result.passed
    assert not (Path(result.worktree_path) / "unfinished.txt").exists()
    log_dir = Path(result.run_log_path).parent
    patches = list((log_dir / "patches").glob("*.diff"))
    assert len(patches) == 1 and "recoverable work" in patches[0].read_text()
    assert "Unverified candidates retained" in _digest(log_dir.name)


def _follow_up(*task_ids):
    return json.dumps({
        "tasks": [
            {"id": tid, "description": f"task {tid}", "prompt": tid}
            for tid in task_ids
        ],
        "notes": "",
    })


def test_a_failed_task_is_replanned_into_a_second_round(repo, harness):
    """(a) Round one lands half, round two lands the rest, the run SUCCEEDS."""
    harness["fail"].add("2")
    orchestrator = FakeOrchestrator(_follow_up_with(["2"], "2b"))
    events = []

    result = _run(
        Plan(tasks=(_task("1"), _task("2"))),
        orchestrator=orchestrator,
        on_event=events.append,
    )

    assert result.rounds == 2
    assert result.outcome is RunOutcome.SUCCEEDED, result.error
    assert result.stop_reason == ""
    integrated = Path(result.worktree_path)
    assert (integrated / "1.txt").exists()
    assert (integrated / "2b.txt").exists()
    # The follow-up worker branched from the merged result, not from base.
    assert "1.txt" in harness["seen"]["2b"]
    # The orchestrator was told what landed and what did not, and why.
    assert "task 1" in orchestrator.requests[0]
    assert "task 2" in orchestrator.requests[0]
    # The dock is told which round is running.
    phases = [e.phase for e in events if isinstance(e, RunPhase)]
    assert "round 2 of 3" in phases


def test_an_objective_the_orchestrator_calls_met_takes_one_round(repo, harness):
    """(b) No follow-up plan means no follow-up round."""
    harness["fail"].add("2")
    orchestrator = FakeOrchestrator(json.dumps({"tasks": [], "notes": "good enough"}))

    result = _run(
        Plan(tasks=(_task("1"), _task("2"))),
        orchestrator=orchestrator,
    )

    assert result.rounds == 1
    assert len(orchestrator.requests) == 1
    assert result.stop_reason == "good enough"


def test_a_round_that_lands_nothing_new_stops_the_run(repo, harness):
    """(c) Motion is not progress: a barren round ends the run with a reason."""
    harness["fail"].update({"2", "2b"})
    orchestrator = FakeOrchestrator(_follow_up("2b"), _follow_up("2c"))

    result = _run(
        Plan(tasks=(_task("1"), _task("2"))),
        orchestrator=orchestrator,
        max_rounds=5,
    )

    assert result.rounds == 2
    assert "landed nothing new" in result.stop_reason
    # It did not go on to ask for a third round.
    assert len(orchestrator.requests) == 1


def test_an_exhausted_cost_budget_stops_the_rounds(repo, harness):
    """(d) The tier's ceiling outranks the orchestrator's opinion."""
    harness["fail"].add("2")
    harness["cost"] = 99.0
    orchestrator = FakeOrchestrator(_follow_up("2b"))

    result = _run(
        Plan(tasks=(_task("1"), _task("2"))),
        orchestrator=orchestrator,
        budget_tier="quick",
    )

    assert result.rounds == 1
    assert "budget" in result.stop_reason
    assert orchestrator.requests == []


def test_the_round_allowance_stops_a_run_that_never_converges(repo, harness):
    # Each round lands something new -- so only the allowance can stop it.
    harness["fail"].update({"2", "2c"})
    orchestrator = FakeOrchestrator(_follow_up("2b", "2c"), _follow_up("2d"))

    result = _run(
        Plan(tasks=(_task("1"), _task("2"))),
        orchestrator=orchestrator,
        max_rounds=2,
    )

    assert result.rounds == 2
    assert "2 round(s)" in result.stop_reason


def test_without_an_orchestrator_a_run_is_exactly_one_round(repo, harness):
    harness["fail"].add("2")

    result = _run(Plan(tasks=(_task("1"), _task("2"))))

    assert result.rounds == 1
    assert result.outcome is RunOutcome.PARTIAL


def test_a_follow_up_plan_is_filed_under_its_own_round(repo):
    plan = Plan(tasks=(_task("a"), _task("b", ["a"])))
    scoped = namespaced(plan, 2)

    assert [t.id for t in scoped] == ["r2.a", "r2.b"]
    assert scoped.tasks[1].depends_on == ("r2.a",)


def test_an_unreadable_follow_up_never_becomes_a_task():
    """parse_plan's single-task fallback would be a runaway here."""
    follow_up = parse_follow_up("do the thing", "I think we are done!")

    assert follow_up.plan is None
    assert follow_up.error


def test_the_round_allowance_falls_back_rather_than_failing():
    assert max_rounds_for("quick") == 2
    assert max_rounds_for("nonsense") == max_rounds_for("standard")


def _follow_up_with(supersedes, *task_ids):
    """A follow-up that names the ids it takes responsibility for."""
    payload = json.loads(_follow_up(*task_ids))
    payload["supersedes"] = list(supersedes)
    return json.dumps(payload)


def test_a_failure_the_follow_up_abandons_keeps_the_run_partial(repo, harness):
    """Silence is not absolution: an undeclared failure still counts."""
    harness["fail"].add("2")
    orchestrator = FakeOrchestrator(_follow_up("3"))

    result = _run(
        Plan(tasks=(_task("1"), _task("2"))),
        orchestrator=orchestrator,
    )

    assert result.outcome is RunOutcome.PARTIAL
    assert "task 2" in result.error


def test_a_declared_supersede_clears_the_failure_it_names(repo, harness):
    harness["fail"].add("2")
    orchestrator = FakeOrchestrator(_follow_up_with(["2"], "2b"))

    result = _run(
        Plan(tasks=(_task("1"), _task("2"))),
        orchestrator=orchestrator,
    )

    assert result.outcome is RunOutcome.SUCCEEDED, result.error
    # Every task the run actually executed is in the plan it reports.
    assert len(result.plan) == 3


def test_a_supersede_of_something_that_did_not_fail_forgives_nothing(repo, harness):
    harness["fail"].add("2")
    orchestrator = FakeOrchestrator(_follow_up_with(["nonesuch"], "2b"))

    result = _run(
        Plan(tasks=(_task("1"), _task("2"))),
        orchestrator=orchestrator,
    )

    assert result.outcome is RunOutcome.PARTIAL
    assert "task 2" in result.error


def test_a_follow_up_of_unusable_tasks_never_becomes_a_task():
    """parse_plan's fallback would re-run the whole objective as one worker."""
    for response in ('{"tasks": ["fix the rest"]}', '{"tasks": [{"description": ""}]}'):
        follow_up = parse_follow_up("do the thing", response)
        assert follow_up.plan is None, response
        assert follow_up.error, response


def test_a_run_that_dies_mid_round_still_reports_the_round_it_died_in(repo, harness):
    """The counters are what the summary reads; a crash must not reset them."""
    import cascade.swarm.cascade_run as mod

    calls = {"n": 0}

    def exploding_tests(cmd, path, timeout, token=None):
        calls["n"] += 1
        if calls["n"] >= 3:  # base check, round one, then round two's merge
            raise RuntimeError("the disk filled up")
        return "", 0

    harness["fail"].add("2")
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(mod, "_run_tests_in", exploding_tests)
    try:
        result = _run(
            Plan(tasks=(_task("1"), _task("2"))),
            orchestrator=FakeOrchestrator(_follow_up_with(["2"], "2b")),
        )
    finally:
        monkeypatch.undo()

    assert result.rounds == 2
    assert "disk filled up" in result.stop_reason


def test_the_orchestrators_own_planning_turns_are_billed_to_the_run(repo, harness):
    """A bound on worker spend alone is not a bound on the run's spend."""
    from cascade.providers.usage import Usage

    orchestrator = FakeOrchestrator(_follow_up_with(["2"], "2b"))
    orchestrator.last_usage = Usage(input=1000, output=200, cost=0.25)

    harness["fail"].add("2")
    result = _run(
        Plan(tasks=(_task("1"), _task("2"))),
        orchestrator=orchestrator,
    )

    assert result.spend.input_tokens >= 1000
    assert result.spend.cost >= 0.25
    assert result.planning_spend.cost == pytest.approx(0.50)


def test_green_plan_checks_for_missing_deliverables(repo, harness):
    orchestrator = FakeOrchestrator(_follow_up("missing"))
    result = _run(Plan(tasks=(_task("first"),)), orchestrator=orchestrator)
    assert result.passed
    assert result.objective_complete is True
    assert result.rounds == 2
    assert (Path(result.worktree_path) / "missing.txt").exists()
    assert len(orchestrator.requests) == 2


def test_entirely_failed_round_can_be_replanned(repo, harness):
    harness["fail"].add("first")
    orchestrator = FakeOrchestrator(_follow_up_with(["first"], "recovery"))
    result = _run(Plan(tasks=(_task("first"),)), orchestrator=orchestrator)
    assert result.passed
    assert result.rounds == 2
    assert (Path(result.worktree_path) / "recovery.txt").exists()


@pytest.mark.parametrize("response", ['{}', '{"tasks": []}', 'not json'])
def test_green_tests_do_not_hide_missing_objective_acceptance(repo, harness, response):
    result = _run(Plan(tasks=(_task("first"),)), orchestrator=FakeOrchestrator(response))
    assert not result.passed
    assert result.outcome is RunOutcome.PARTIAL
    assert result.objective_complete is False
    assert result.error


def test_final_round_can_be_accepted_but_cannot_launch_more_work(repo, harness):
    result = _run(Plan(tasks=(_task("first"),)), orchestrator=FakeOrchestrator(), max_rounds=1)
    assert result.passed
    result = _run(Plan(tasks=(_task("first"),)),
                  orchestrator=FakeOrchestrator(_follow_up("missing")), max_rounds=1)
    assert not result.passed
    assert "1 round(s)" in result.stop_reason
