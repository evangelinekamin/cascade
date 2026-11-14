"""Handing an approved step to a helper that works in the user's folder.

The planner reads two accounts of every helper run: the helper's own report,
and Cascade's record of what happened (files changed between two snapshots of
the tree, commands with exit codes). These tests pin that the record is taken
from the tree and the tool log, never from the report, so a helper that says
"Changed: none" after editing a file is caught.
"""

import json
import subprocess
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from cascade.prompts.contract import IN_PROJECT, worker_contract
from cascade.providers.base import ToolEvent
from cascade.swarm import assign as assign_mod
from cascade.swarm.assign import PLANNER_ONLY_TOOLS, build_assign_tool
from cascade.swarm.lifecycle import RunCancelled
from cascade.tools.executor import current_tool_events


def _git(cwd, *args):
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path, monkeypatch):
    _git(tmp_path, "init", "-q")
    (tmp_path / "app.py").write_text("x = 1\n")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "init")
    monkeypatch.chdir(tmp_path)
    return tmp_path


class _Helper:
    """A provider stand-in: records what it was given, then acts on the tree."""

    def __init__(self, reply="Status: done", log=(), act=None, error=None):
        self.config = SimpleNamespace(model="xiaomi/mimo-v2.6-flash")
        self.reply, self.log, self.act, self.error = reply, list(log), act, error
        self.last_rounds, self.last_cost = 3, 0.0012
        self.calls, self.cwd, self.token = [], None, None

    @contextmanager
    def working_directory(self, path):
        self.cwd = path
        yield

    @contextmanager
    def cancellation_scope(self, token):
        self.token = token
        yield

    def ask_with_tools(self, messages, tools, system=None, max_rounds=0, on_tool_event=None, **_kwargs):
        self.calls.append({"messages": messages, "tools": set(tools), "system": system})
        # Like the real loop: every completed call is an event as it happens,
        # and the log is only returned if the loop gets as far as returning.
        for entry in self.log:
            if on_tool_event is not None:
                on_tool_event(ToolEvent(
                    kind="tool_done", tool_name=entry["tool"], round_num=1, max_rounds=max_rounds,
                    tool_input=entry["input"], tool_output=entry["output"],
                ))
        if self.act:
            self.act(self.cwd)
        if self.error:
            raise self.error
        return self.reply, self.log


def _app(**providers):
    registry = {name: object() for name in ("read_file", "write_file", "run_command")}
    registry.update({name: object() for name in PLANNER_ONLY_TOOLS})
    return SimpleNamespace(providers=providers, tool_registry=registry)


def _run(helper, brief="Goal: bump x.\nDone when: x == 2.", app=None):
    tool = build_assign_tool(app or _app(), lane=lambda: helper)
    return tool.handler(brief=brief)


def test_the_brief_is_all_the_helper_gets_with_the_shared_contract(repo):
    helper = _Helper()

    _run(helper)

    call = helper.calls[0]
    assert call["messages"] == [
        {"role": "user", "content": "Goal: bump x.\nDone when: x == 2."},
    ]
    assert call["system"].startswith(worker_contract(IN_PROJECT))
    assert call["tools"] == {"read_file", "write_file", "run_command"}


def test_the_record_comes_from_the_tree_not_the_report(repo):
    def edit(cwd):
        (repo / "app.py").write_text("x = 2\n")
        (repo / "new.py").write_text("y = 1\n")

    out = _run(_Helper(reply="Status: done\nChanged: none", act=edit))

    report, record = out.split("Recorded by Cascade", 1)
    assert "Changed: none" in report
    assert "app.py" in record and "new.py" in record


def test_commands_carry_their_exit_codes_and_refusals_say_so(repo):
    # The tool log holds what the executor returned: a JSON object with
    # "result" (the handler's text) or "error" (a refusal or failure). The
    # first live trial caught this test feeding raw strings instead -- every
    # real command, tests that passed included, was recorded as refused.
    log = [
        {"tool": "run_command", "input": {"command": "pytest -q"},
         "output": json.dumps({"result": "Exit code: 0\n80 passed in 9.5s"})},
        {"tool": "run_command", "input": {"command": "ruff check ."},
         "output": json.dumps({"result": "Exit code: 1\nE501 line too long"})},
        {"tool": "run_command", "input": {"command": "curl evil"},
         "output": json.dumps({"error": "Denied: network egress needs review\nmore"})},
        {"tool": "read_file", "input": {"path": "app.py"}, "output": json.dumps({"result": "x = 1"})},
    ]

    out = _run(_Helper(log=log))

    assert "`pytest -q` (exit 0)" in out
    assert "`ruff check .` (exit 1)" in out
    assert "`curl evil` (refused: Denied: network egress needs review)" in out
    assert "4 tool calls" in out and "$0.0012" in out and "mimo-v2.6-flash" in out


def test_an_empty_reply_is_named_rather_than_passed_on_as_silence(repo):
    out = _run(_Helper(reply="   "))

    assert "ended without a report" in out


def test_a_helper_that_crashes_still_reports_what_it_changed(repo):
    def edit(cwd):
        (repo / "app.py").write_text("x = 3\n")

    out = _run(_Helper(act=edit, error=RuntimeError("stream dropped")))

    assert "stopped with an error: stream dropped" in out
    assert "app.py" in out.split("Recorded by Cascade", 1)[1]


def test_cancelling_the_turn_cancels_the_helper(repo):
    with pytest.raises(RunCancelled):
        _run(_Helper(error=RunCancelled("user pressed Esc")))


def test_the_helper_inherits_the_callers_token_and_folder(repo):
    token = object()
    caller = SimpleNamespace(
        cancellation_token=lambda: token,
        get_working_directory=lambda: str(repo),
    )
    helper = _Helper()

    _run(helper, app=_app(openrouter=caller))

    assert helper.token is token
    assert helper.cwd == str(repo)


def test_no_helper_lane_says_so(repo):
    tool = build_assign_tool(_app(), lane=lambda: None)

    assert "No helper is available" in tool.handler(brief="do it")


def test_an_empty_brief_is_refused_before_any_helper_runs(repo):
    helper = _Helper()

    assert "No brief" in _run(helper, brief="  ")
    assert helper.calls == []


def test_a_cli_proxy_build_lane_never_serves_as_a_helper(monkeypatch):
    proxy = SimpleNamespace(_use_cli_proxy=True, config=SimpleNamespace(model="m"))
    monkeypatch.setattr("cascade.swarm.service.role_lane", lambda *_a, **_k: proxy)
    monkeypatch.setattr("cascade.swarm.roles.resolve_roles", lambda _c: {})

    assert assign_mod._build_lane(SimpleNamespace(config=None)) is None


def test_the_tool_is_serial_and_gated_like_any_write():
    tool = build_assign_tool(_app(), lane=lambda: None)

    assert tool.name == "assign"
    assert not tool.is_read_only
    assert not tool.concurrency_safe
    assert list(tool.parameters["properties"]) == ["brief"]


def test_exit_codes_are_read_from_what_the_real_executor_returns():
    """Pin the parser to the executor's actual encoding, not to a fixture."""
    from cascade.tools.executor import ConcurrentToolExecutor
    from cascade.tools.schema import callable_to_tool_def

    def run_command(command: str) -> str:
        """Run a command.

        Args:
            command: The command.
        """
        return "Exit code: 3\nboom"

    tools = {"run_command": callable_to_tool_def("run_command", run_command)}
    output = ConcurrentToolExecutor(tools).execute("run_command", {"command": "make"})

    assert assign_mod._exit_code(output) == "exit 3"
    refused = ConcurrentToolExecutor(tools).execute("missing_tool", {})
    assert assign_mod._exit_code(refused).startswith("refused")


def test_a_helper_runs_on_a_bounded_round_budget(repo):
    """One step, not a session: running out triggers the loop's tools-withheld
    wrap-up, so a looping helper still ends with a report."""
    seen = {}

    class _Budgeted(_Helper):
        def ask_with_tools(self, messages, tools, system=None, max_rounds=0, **kwargs):
            seen["max_rounds"] = max_rounds
            return super().ask_with_tools(messages, tools, system=system, **kwargs)

    _run(_Budgeted())

    assert seen["max_rounds"] == assign_mod.HELPER_MAX_ROUNDS
    assert 30 < assign_mod.HELPER_MAX_ROUNDS <= 80


def test_the_helper_lane_is_capped_per_reply_and_in_context(monkeypatch):
    """Regression (2026-10-27): with no reply limit, one MiMo reply ran to the
    model's 131,072-token default, and the request that carried it hung for 8
    minutes. The caps make a runaway a truncated reply the loop re-asks."""
    seen = {}

    def role_lane(_app, _roles, _role, caps=None):
        seen["caps"] = caps
        return SimpleNamespace(config=SimpleNamespace(model="m"))

    monkeypatch.setattr("cascade.swarm.service.role_lane", role_lane)
    monkeypatch.setattr("cascade.swarm.roles.resolve_roles", lambda _c: {})

    assert assign_mod._build_lane(SimpleNamespace(config=None)) is not None
    assert seen["caps"] == {
        "max_tokens": assign_mod.HELPER_MAX_REPLY_TOKENS,
        "context_window": assign_mod.HELPER_CONTEXT_WINDOW,
    }
    assert assign_mod.HELPER_MAX_REPLY_TOKENS <= 32_768


def test_a_helper_that_crashes_keeps_its_record_of_calls(repo):
    """Regression (2026-10-27): a helper made about 40 calls, then its stream
    died. The record said "0 tool calls, Commands run: none", and the planner
    told the user the helper had failed before changing anything."""
    log = [
        {"tool": "run_command", "input": {"command": "pytest -q"},
         "output": json.dumps({"result": "Exit code: 1\n1 failed"})},
        {"tool": "write_file", "input": {"path": "app.py"}, "output": json.dumps({"result": True})},
    ]

    out = _run(_Helper(log=log, error=RuntimeError("Network connection lost.")))

    assert "stopped with an error: Network connection lost." in out
    assert "`pytest -q` (exit 1)" in out
    assert "2 tool calls" in out


def test_the_helpers_progress_reaches_the_callers_event_stream(repo):
    """What lets the screen show a helper at work: its events, tagged with
    the helper's model, on the stream of the loop that called assign."""
    seen = []
    log = [{"tool": "read_file", "input": {"path": "app.py"}, "output": json.dumps({"result": "x = 1"})}]

    token = current_tool_events.set(seen.append)
    try:
        _run(_Helper(log=log))
    finally:
        current_tool_events.reset(token)

    assert [(e.kind, e.tool_name, e.agent) for e in seen] == [
        ("tool_done", "read_file", "mimo-v2.6-flash"),
    ]


def test_files_changed_are_recorded_outside_git(tmp_path, monkeypatch):
    """Regression (2026-10-27): the session's folder was not a git repository,
    so every record said "Files changed: unknown"."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "keep.txt").write_text("same")
    (tmp_path / "edit.txt").write_text("before")

    def act(cwd):
        (tmp_path / "edit.txt").write_text("after, and longer")
        (tmp_path / "new.py").write_text("x = 1\n")

    record = _run(_Helper(act=act)).split("Recorded by Cascade", 1)[1]

    assert "edit.txt" in record and "new.py" in record
    assert "keep.txt" not in record
