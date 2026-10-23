"""A worker's final report reaches the orchestrator instead of being discarded.

The report is the only place a worker can say what the tests cannot: that it
stubbed something, skipped a part, or assumed a fact the brief left open. It
rides on the task's finished/failed event, so the run log keeps it, the live
round digest shows it, and `read_run_log` shows it when a later session resumes.
"""

from types import SimpleNamespace

from cascade.swarm.cascade_run import _REPORT_CAP, _worker_report
from cascade.swarm.continuation import round_digest
from cascade.swarm.events import TaskDeclared, TaskFailed, TaskFinished, fold
from cascade.swarm.run_log import RunLog, event_from_record, event_record
from cascade.swarm.run_log_tool import build_read_run_log_tool

_LANDED_REPORT = "Changed: limiter.py\nRan: pytest -q -> 41 passed\nNot done: the docs"
_FAILED_REPORT = "Blocked: the middleware needs a Redis URL the brief did not give"


def _events():
    return [
        TaskDeclared(task_id="t1", description="write the limiter"),
        TaskDeclared(task_id="t2", description="wire the middleware"),
        TaskFinished(task_id="t1", seconds=2.0, report=_LANDED_REPORT),
        TaskFailed(task_id="t2", reason="tests failed", report=_FAILED_REPORT),
    ]


def test_fold_keeps_each_tasks_report():
    view = fold(_events())

    reports = {task.task_id: task.report for task in view.tasks}
    assert reports == {"t1": _LANDED_REPORT, "t2": _FAILED_REPORT}


def test_the_report_survives_the_run_log_round_trip():
    event = TaskFailed(task_id="t2", reason="tests failed", report=_FAILED_REPORT)

    assert event_from_record(event_record(event)) == event


def test_a_log_written_before_reports_existed_still_reads_back():
    record = event_record(TaskFinished(task_id="t1", seconds=1.0))
    del record["data"]["report"]

    assert event_from_record(record).report == ""


def test_the_live_round_digest_shows_every_report():
    digest = round_digest(
        "add rate limiting", _events(), round_index=1, merged_green=True,
    )

    assert "Ran: pytest -q -> 41 passed" in digest
    assert "Not done: the docs" in digest
    assert "needs a Redis URL" in digest


def test_read_run_log_shows_the_reports_of_a_finished_run():
    log = RunLog("run-reports000000000000")
    log.append(kind="run_started", body="add rate limiting",
               data={"objective": "add rate limiting", "base_sha": "abc123"})
    for event in _events():
        log.append_event(event)
    log.append(kind="run_finished", data={"passed": False, "outcome": "partial"})

    digest = build_read_run_log_tool().handler(run_id=log.run_id)

    assert "Not done: the docs" in digest
    assert "needs a Redis URL" in digest


def test_a_task_with_no_report_adds_no_report_block():
    events = [
        TaskDeclared(task_id="t1", description="write the limiter"),
        TaskFinished(task_id="t1", seconds=2.0),
    ]

    digest = round_digest("x", events, round_index=1, merged_green=True)

    assert "report" not in digest.lower()


def _result(*responses):
    return SimpleNamespace(
        attempts=[SimpleNamespace(agent_response=text) for text in responses],
    )


def test_the_report_is_the_final_attempts_reply():
    result = _result("first try, tests failed", "  Changed: a.py\nRan: pytest  ")

    assert _worker_report(result) == "Changed: a.py\nRan: pytest"


def test_a_runaway_report_is_capped_and_says_so():
    report = _worker_report(_result("x" * (_REPORT_CAP * 3)))

    assert len(report) < _REPORT_CAP + 100
    assert f"of {_REPORT_CAP * 3} chars" in report


def test_a_result_without_attempts_has_no_report():
    assert _worker_report(SimpleNamespace()) == ""
    assert _worker_report(_result()) == ""


# -- the worker is told what its report is, in the same words as a chat helper --


def test_the_cascade_worker_runs_the_shared_contract_in_a_worktree():
    from cascade.prompts.contract import IN_WORKTREE, worker_contract
    from cascade.swarm.solve import worker_system_for

    system = worker_system_for("xiaomi/mimo-v2.6-flash")

    assert system.startswith(worker_contract(IN_WORKTREE))
    for field in ("Status:", "Changed:", "Checked:", "Not done:", "Assumptions:", "Notes:"):
        assert field in system, field


def test_a_retry_offers_blocked_instead_of_gaming_the_tests():
    from cascade.swarm.verify_loop import _RETRY_PROMPT

    assert "not in the tests" in _RETRY_PROMPT
    assert "blocked" in _RETRY_PROMPT


def test_the_cascade_planner_writes_briefs_and_reads_reports_as_accounts():
    from cascade.prompts.contract import BRIEF_GUIDE
    from cascade.swarm.continuation import _FOLLOW_UP_SYSTEM
    from cascade.swarm.plan_session import _PLANNING_SYSTEM

    assert BRIEF_GUIDE in _PLANNING_SYSTEM
    assert "ends with a report" in _PLANNING_SYSTEM
    assert "not as proof" in _FOLLOW_UP_SYSTEM
