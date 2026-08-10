"""Scouting the repository before the orchestrator plans against it."""

import pytest

from cascade.providers.base import ToolEvent
from cascade.swarm.recon import FINDINGS_CAP, ReconReport, recon_system, run_recon


class _Provider:
    """Stands in for a real provider's tool loop."""

    def __init__(self, response="notes", rounds=3, raises=None):
        self._response = response
        self._rounds = rounds
        self._raises = raises
        self.seen_system = ""
        self.seen_messages = None
        self.seen_tools = None
        self.seen_rounds = 0

    def ask_with_tools(self, messages, tools, system=None, max_rounds=5, **kwargs):
        if self._raises:
            raise self._raises
        self.seen_system = system or ""
        self.seen_messages = messages
        self.seen_tools = tools
        self.seen_rounds = max_rounds
        on_tool_event = kwargs.get("on_tool_event")
        if on_tool_event:
            # The real ToolEvent, not a stand-in: a mock answers to whatever
            # attribute the code asks for, so it would happily confirm a wrong
            # field name. It did -- the field is tool_name, not tool.
            for kind in ("tool_start", "tool_done"):
                on_tool_event(ToolEvent(
                    kind=kind, tool_name="read_file", round_num=1, max_rounds=5,
                    tool_input={"path": "cascade/app.py"},
                ))
        return self._response, [{}] * self._rounds


def test_recon_returns_bounded_findings(tmp_path):
    provider = _Provider(response="x" * (FINDINGS_CAP * 2))

    report = run_recon(provider, "add a flag", root=str(tmp_path))

    assert len(report.findings) <= FINDINGS_CAP + 40
    assert "truncated" in report.findings


def test_recon_is_given_read_only_tools(tmp_path):
    """Scouting must not be able to modify the tree it is describing."""
    provider = _Provider()

    run_recon(provider, "add a flag", root=str(tmp_path))

    names = set(provider.seen_tools)
    assert names
    assert not {"write_file", "edit_file", "run_command"} & names


def test_the_briefing_is_labelled_so_the_planner_can_tell_it_apart():
    report = ReconReport(findings="limiter lives in app/ratelimit/")

    briefing = report.as_briefing()
    assert "Reconnaissance" in briefing
    assert "app/ratelimit/" in briefing


def test_an_empty_report_produces_no_briefing():
    """Nothing found must not become an empty labelled section in the prompt."""
    assert ReconReport().as_briefing() == ""
    assert ReconReport(findings="   ").as_briefing() == ""
    assert not ReconReport().useful


def test_a_failed_scout_degrades_instead_of_failing_the_run(tmp_path):
    """Planning without a briefing is what the run did before recon existed."""
    provider = _Provider(raises=RuntimeError("upstream is down"))

    report = run_recon(provider, "add a flag", root=str(tmp_path))

    assert report.findings == ""
    assert "upstream is down" in report.error
    assert report.as_briefing() == ""


def test_no_provider_is_not_an_error(tmp_path):
    report = run_recon(None, "add a flag", root=str(tmp_path))

    assert report.findings == "" and report.error == ""


def test_tool_calls_are_reported_as_sub_activity(tmp_path):
    """A motionless 'reading the repository' for ninety seconds reads as a hang."""
    seen = []
    run_recon(
        _Provider(), "add a flag", root=str(tmp_path), on_action=seen.append,
    )

    assert seen == ["read_file cascade/app.py"]


def test_only_the_start_of_a_tool_call_is_reported(tmp_path):
    """Reporting the echo too makes the line flicker between call and result."""
    seen = []
    run_recon(
        _Provider(), "add a flag", root=str(tmp_path), on_action=seen.append,
    )

    assert len(seen) == 1  # one call fired tool_start AND tool_done


def test_the_round_budget_is_honoured(tmp_path):
    provider = _Provider()

    run_recon(provider, "add a flag", root=str(tmp_path), max_rounds=20)

    assert provider.seen_rounds == 20


def test_conversation_context_precedes_the_request(tmp_path):
    """A referential objective needs its referent before it is scouted."""
    provider = _Provider()

    run_recon(
        provider, "fix the errors it found", root=str(tmp_path),
        context="Earlier: codex reported 3 type errors",
    )

    body = provider.seen_messages[0]["content"]
    assert body.index("codex reported") < body.index("fix the errors it found")


def test_the_scout_is_told_not_to_plan():
    """Decomposition is the orchestrator's job, with context recon lacks."""
    system = recon_system().lower()

    assert "not proposing the change" in system or "do not propose" in system
    assert "task breakdown" in system


def test_the_scout_is_told_not_to_invent_paths():
    """A guessed path is handed to a worker as fact, so it is worse than none."""
    assert "guessed" in recon_system().lower()


def test_the_default_system_is_the_change_scouting_prompt(tmp_path):
    """Every existing caller must keep getting the change-scouting prompt."""
    provider = _Provider()

    run_recon(provider, "add a flag", root=str(tmp_path))

    assert provider.seen_system == recon_system()


def test_a_caller_can_override_the_system_prompt(tmp_path):
    """An open-ended investigator supplies its own prompt, not the scout's."""
    provider = _Provider()

    run_recon(
        provider, "why is it slow", root=str(tmp_path),
        system="You are an open-ended investigator.",
    )

    assert provider.seen_system == "You are an open-ended investigator."


@pytest.mark.parametrize("rounds", [0, 5])
def test_rounds_are_reported(tmp_path, rounds):
    report = run_recon(
        _Provider(rounds=rounds), "add a flag", root=str(tmp_path),
    )

    assert report.rounds == rounds


def test_activity_paths_are_shown_relative_to_the_repo(tmp_path):
    """The dock line is one row; an identical absolute prefix wastes most of it."""
    import os

    class _Absolute(_Provider):
        def ask_with_tools(self, messages, tools, system=None, max_rounds=5, **kwargs):
            on_tool_event = kwargs.get("on_tool_event")
            on_tool_event(ToolEvent(
                kind="tool_start", tool_name="read_file", round_num=1, max_rounds=5,
                tool_input={"path": os.path.join(str(tmp_path), "pkg", "mod.py")},
            ))
            return "notes", []

    seen = []
    run_recon(_Absolute(), "x", root=str(tmp_path), on_action=seen.append)

    assert seen == [os.path.join("read_file pkg", "mod.py")]


def test_a_path_outside_the_repo_is_left_alone(tmp_path):
    """Shortening it against an unrelated root would be a lie, not a shortening."""
    class _Outside(_Provider):
        def ask_with_tools(self, messages, tools, system=None, max_rounds=5, **kwargs):
            kwargs["on_tool_event"](ToolEvent(
                kind="tool_start", tool_name="read_file", round_num=1, max_rounds=5,
                tool_input={"path": "/etc/hosts"},
            ))
            return "notes", []

    seen = []
    run_recon(_Outside(), "x", root=str(tmp_path), on_action=seen.append)

    assert seen == ["read_file /etc/hosts"]
