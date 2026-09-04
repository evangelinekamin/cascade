"""Routing a multi-part objective to the cascade lane.

The observed failure: a big objective ("fix A, add B, wire C across the
providers") was routed to the single-worker pipeline lane, whose first step was
"clean the git tree and establish a green baseline" -- correctly a no-op on a
clean tree -- and the whole run died 0/1. A request that names more than one
substantial deliverable belongs to the plan-and-fan-out lane; pipeline keeps the
explicitly sequential chain.
"""

from types import SimpleNamespace

import cascade.swarm.auto as auto
from cascade.swarm.auto import RouteDecision, WorkflowKind, route_decision_line


def _route(prompt):
    return auto._local_route(prompt, "build")


def test_cascade_is_a_first_class_route():
    assert WorkflowKind.CASCADE.value == "cascade"
    assert "cascade" in auto._ROUTE_SCHEMA["properties"]["workflow"]["enum"]
    assert "cascade:" in auto._ROUTER_SYSTEM


def test_multipart_objective_routes_to_cascade():
    for prompt in [
        "fix the ledger UI and add provider lanes across every provider",
        "implement the provider fixes across every provider and add independent tests",
        "refactor the auth handling across every provider",
        (
            "Work the backlog end to end:\n"
            "- fix the composer autogrow\n"
            "- add a session cost indicator\n"
            "- update the status bar\n"
        ),
    ]:
        decision = _route(prompt)
        assert decision is not None, prompt
        assert decision.workflow == WorkflowKind.CASCADE, prompt


def test_two_joined_verbs_in_one_sentence_abstain():
    """"fix the parser and add a test" is one small edit as often as it is two.

    A cascade run costs recon, a planning turn and a worktree per task, so
    the local router must not pick it on that shape; the model router weighs
    it instead.
    """
    for prompt in [
        "fix the parser and add a test for it",
        "update the README and fix the parser",
        "add a --verbose flag to the cli and update the help text",
    ]:
        assert _route(prompt) is None, prompt


def test_sequential_chain_still_routes_to_pipeline():
    for prompt in [
        "build the API and then update its dependent client",
        "add the parser, then wire it into the CLI",
    ]:
        decision = _route(prompt)
        assert decision is not None, prompt
        assert decision.workflow == WorkflowKind.PIPELINE, prompt


def test_a_simple_edit_is_still_chat_and_a_question_still_abstains():
    assert _route("fix the login bug").workflow == WorkflowKind.CHAT
    assert _route("Create a file calc.py with add(a,b) and a pytest, run it.").workflow == (
        WorkflowKind.CHAT
    )
    assert _route("should we fix the login bug and the parser?") is None


def test_route_line_says_cascade():
    line = route_decision_line(
        RouteDecision(WorkflowKind.CASCADE, "a multi-part objective", 0.9)
    )
    assert line.startswith("route: cascade")
    assert "isolated worktree" in line


def test_an_all_noop_pipeline_run_says_so_plainly():
    """A green run that changed nothing must say why, not just "SUCCEEDED":
    an empty result with no explanation reads as a silent failure."""
    from types import SimpleNamespace

    from cascade.swarm.outcome import RunOutcome

    result = SimpleNamespace(
        outcome=RunOutcome.SUCCEEDED,
        steps=(
            SimpleNamespace(
                id="s1", description="green baseline", passed=True,
                iterations=1, changed=False, error="no changes needed",
            ),
        ),
        error="", cost=0.0, diff_stat="", changed_files=(), all_noop=True,
        worktree_path="/tmp/wt", apply_ref="",
    )
    text = auto._format_pipeline(RouteDecision(WorkflowKind.PIPELINE, "r", 0.9), result)
    assert "No changes were needed" in text


def test_an_all_noop_fanout_run_says_so_plainly():
    from types import SimpleNamespace

    from cascade.swarm.outcome import RunOutcome

    result = SimpleNamespace(
        outcome=RunOutcome.SUCCEEDED,
        subs=(
            SimpleNamespace(
                id="sub_1", description="a", passed=True, integrated=True,
                changed_files=(), error="no changes needed",
            ),
        ),
        error="", cost=0.0, diff_stat="", changed_files=(), all_noop=True,
        worktree_path="/tmp/wt", apply_ref="", patch="",
    )
    text = auto._format_fanout(RouteDecision(WorkflowKind.FANOUT, "r", 0.9), result)
    assert "No changes were needed" in text


def test_one_mechanical_edit_stays_in_chat():
    """Precision over recall: a bare "every"/"each"/"across" describes the SCOPE
    of a single edit at least as often as it describes several, and paying for a
    worktree fan-out to add a docstring is the mis-route this router exists to
    avoid."""
    for prompt in [
        "rename every occurrence of foo to bar",
        "update the copyright year in every file",
        "add a docstring to each public function in cascade/theme.py",
        "fix the crash when multiple providers are configured",
        "update every reference to CascadeApp in cascade/cli.py",
        "rename the run_ledger field across cascade/state.py",
    ]:
        decision = _route(prompt)
        assert decision is not None, prompt
        assert decision.workflow == WorkflowKind.CHAT, (prompt, decision.workflow)


def test_a_bare_then_without_a_second_edit_is_not_a_pipeline():
    """"then run the tests" is not a second deliverable -- it is how the one
    edit gets checked, which the chat loop already does in-tree."""
    assert _route("fix the typo in README.md, then run the tests").workflow == (
        WorkflowKind.CHAT
    )


def test_the_route_row_admits_the_cascade_lane_runs_a_fanout():
    """No caller maps a routed CASCADE onto run_cascade, so the row that opens
    the run must say what will actually happen, not what the rule named."""
    line = route_decision_line(
        RouteDecision(WorkflowKind.CASCADE, "a multi-part objective", 0.9,
                      worker_tier="bulk"),
        actual=WorkflowKind.FANOUT,
    )
    assert line.startswith("route: cascade -> fanout")
    # The tier is meaningless for a cascade: the plan picks each worker's model.
    assert "bulk worker" not in line


def test_cascade_runs_feed_the_routing_history_hint():
    class _Ledger:
        def routing_summary(self, limit=100):
            return {"cascade": {"runs": 4, "succeeded": 3}}

    hint = auto._routing_history_hint(SimpleNamespace(run_ledger=_Ledger()))
    assert "cascade 3/4 succeeded" in hint


def test_the_no_change_note_is_a_public_helper():
    """Every caller of run_fanout/run_pipeline owes the user this line, and
    /fanout and /pipeline build their own result text."""
    assert callable(auto.no_change_note)
