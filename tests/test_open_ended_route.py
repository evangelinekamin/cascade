"""An open-ended ask is not a fan-out, and a one-subtask fan-out is not a fan-out.

The observed failure: "feel free to figure out what we need to do next and just
finish it" was routed to cascade -> fanout, the planner emitted ONE subtask whose
prompt was the user's whole message (apology and "lmk" included), and that ran in
an isolated worktree until the provider died. Two independent defects: a request
whose objective must first be DISCOVERED must not reach a worktree lane, and a
plan that did not decompose anything must not be executed as one.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

import cascade.swarm.auto as auto
import cascade.swarm.fanout as fanout_mod
from cascade.swarm.auto import RouteDecision, WorkflowKind
from cascade.swarm.fanout import FanoutResult, FanoutTask, _validate_subtasks
from cascade.swarm.outcome import RunOutcome
from cascade.swarm.planner import degenerate_plan_reason

OPEN_ENDED = (
    "right sorry that this got caught up in me fixing this coding agent. feel "
    "free to figure out what we need to do next and just finish it so that this "
    "is a good enough tool to actually use. lmk if you need anything from me to "
    "do that."
)


def _route(prompt):
    return auto._local_route(prompt, "build")


# --- routing -----------------------------------------------------------------


def test_the_open_ended_ask_never_reaches_a_worktree_lane():
    decision = _route(OPEN_ENDED)
    assert decision is not None
    assert decision.workflow == WorkflowKind.CHAT
    assert decision.workflow not in auto._ISOLATED_WORKFLOWS


@pytest.mark.parametrize(
    "prompt",
    [
        "figure out what we need to do next and just finish it",
        "work out what needs doing and get it done",
        "make this good enough to actually use",
        "decide what to do next here",
    ],
)
def test_discovery_asks_route_to_chat(prompt):
    decision = _route(prompt)
    assert decision is not None, prompt
    assert decision.workflow == WorkflowKind.CHAT, prompt


def test_yesterdays_rules_still_hold():
    listed = (
        "Work the backlog end to end:\n"
        "- fix the composer autogrow\n"
        "- add a session cost indicator\n"
    )
    assert _route(listed).workflow == WorkflowKind.CASCADE
    assert _route("fix the ledger UI and add provider lanes across every provider").workflow == (
        WorkflowKind.CASCADE
    )
    assert _route("fix the parser and add a test for it") is None
    assert _route("read the codebase").workflow == WorkflowKind.RECON


def test_router_is_told_a_worktree_lane_needs_nameable_deliverables():
    system = auto._ROUTER_SYSTEM.lower()
    assert "discover" in system
    assert "concrete" in system
    schema_desc = auto._ROUTE_SCHEMA["properties"]["workflow"]["description"].lower()
    assert "discover" in schema_desc


# --- the degenerate-plan guard -----------------------------------------------


def test_degenerate_plan_reason_flags_a_verbatim_prompt():
    reason = degenerate_plan_reason(OPEN_ENDED, [OPEN_ENDED])
    assert reason
    assert "not a decomposition" not in reason.lower()  # the caller adds the prefix
    assert "restat" in reason.lower() or "verbatim" in reason.lower()


def test_degenerate_plan_reason_flags_a_single_task_when_decomposition_required():
    assert degenerate_plan_reason("build A and B", ["add A to a.py"], require_split=True)
    assert not degenerate_plan_reason("build A and B", ["add A to a.py"])


def test_degenerate_plan_reason_accepts_a_real_split():
    assert not degenerate_plan_reason(
        "build A and B", ["add A to a.py", "add B to b.py"], require_split=True
    )


def test_validate_subtasks_rejects_the_verbatim_single_task():
    _tasks, error = _validate_subtasks(
        [FanoutTask("sub_1", OPEN_ENDED, OPEN_ENDED, ())], objective=OPEN_ENDED
    )
    assert error.startswith(fanout_mod.NOT_A_DECOMPOSITION)


def test_validate_subtasks_still_accepts_a_genuine_split():
    tasks, error = _validate_subtasks(
        [
            FanoutTask("sub_1", "add A", "add A to a.py", ("a.py",)),
            FanoutTask("sub_2", "add B", "add B to b.py", ("b.py",)),
        ],
        objective="build A and B",
    )
    assert error == ""
    assert len(tasks) == 2


def _fanout_app():
    app = MagicMock()
    prov = MagicMock()
    prov.config = SimpleNamespace(model="frontier")
    app.providers = {"openrouter": prov}
    app.config.get_default_provider.return_value = "openrouter"
    app.config.get_model_for.return_value = "frontier"
    app.config.get_bulk_model.return_value = "bulk"
    app.config.get_escalation_target.return_value = None
    app.config.data = {}
    app.hook_runner = None
    return app


def test_run_fanout_aborts_a_degenerate_plan_before_any_worktree(monkeypatch):
    app = _fanout_app()
    monkeypatch.setattr(
        fanout_mod,
        "plan_subtasks",
        lambda *a, **k: [FanoutTask("sub_1", OPEN_ENDED, OPEN_ENDED, ())],
    )

    def _no_worktrees():
        raise AssertionError("a degenerate plan must not create a worktree")

    monkeypatch.setattr(fanout_mod, "WorktreeManager", lambda *a, **k: _no_worktrees())

    result = fanout_mod.run_fanout(app, OPEN_ENDED, require_decomposition=True)

    assert result.outcome == RunOutcome.BLOCKED
    assert result.worktree_path == ""
    assert result.subs == ()
    assert result.error.startswith(fanout_mod.NOT_A_DECOMPOSITION)


# --- the chat fallback -------------------------------------------------------


def test_execute_auto_falls_back_to_chat_on_a_degenerate_plan(monkeypatch):
    app = _fanout_app()
    app.ask.return_value = "Here is what I found and did."
    blocked = FanoutResult(
        objective=OPEN_ENDED,
        provider="openrouter",
        worktree_path="",
        subs=(),
        passed=False,
        outcome=RunOutcome.BLOCKED,
        error=f"{fanout_mod.NOT_A_DECOMPOSITION}: the plan restated the request",
    )
    monkeypatch.setattr(auto, "run_fanout", lambda *a, **k: blocked)
    monkeypatch.setattr(
        auto, "run_pipeline",
        lambda *a, **k: pytest.fail("a degenerate plan must not become a pipeline"),
    )
    decision = RouteDecision(
        workflow=WorkflowKind.CASCADE, reason="model router", confidence=0.8,
    )

    result = auto.execute_auto(app, OPEN_ENDED, "openrouter", decision, mode="build")

    assert result.outcome == RunOutcome.SUCCEEDED
    assert "Here is what I found and did." in result.text
    assert "not a decomposition" in result.text.lower()
    assert result.worktree_path == ""
    app.ask.assert_called_once()
