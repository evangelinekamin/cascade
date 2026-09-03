"""A denial the user never sees is a mystery, not a safeguard.

Cascade is deliberately popup-free (Norman pp.108-109: confirmations are
ill-timed and answered reflexively). The other half of that bargain
(Universal Principles, Forgiveness pp.64-66) is that a safeguard must state
the risk AND the remedy, so a blocked call has to read as a blocked call in
the ledger rather than as a tool that did nothing.
"""

import io
import json

import pytest
from rich.console import Console
from textual.app import App, ComposeResult

from cascade.tools.permissions import (
    PermissionEngine,
    Verdict,
    denial_from_error,
    remedy_for_rule,
    rule_for_reason,
    user_remedy_for_rule,
)
from cascade.tools.schema import ToolDef
from cascade.widgets.message import ChatHistory
from cascade.widgets.tool_call import (
    ToolActivityLog,
    _ToolActivityRow,
    _ToolOverflow,
    append_tool_activity,
)


class _Harness(App):
    def compose(self) -> ComposeResult:
        yield ChatHistory()


def _executor_error(tool_name: str, verdict: Verdict) -> str:
    """Rebuild exactly what ToolExecutor puts on the wire for a denial."""
    message = f"Tool '{tool_name}' not permitted: {verdict.reason}"
    remedy = remedy_for_rule(verdict.rule)
    if remedy:
        message = f"{message}. {remedy}"
    return json.dumps({"error": message})


def _render(row: _ToolActivityRow, width: int = 140) -> str:
    console = Console(width=width, file=io.StringIO())
    console.print(row.render())
    return console.file.getvalue()


async def _mounted_render(width: int, tool: str, args: dict, output: str) -> str:
    """Render a row the way the app does: mounted, at a real terminal width.

    An unmounted row has ``size.width == 0`` and falls back to 140 whatever
    width the Console is given, so a bare ``_ToolActivityRow`` cannot see how
    the row degrades on a narrower terminal.
    """
    app = _Harness()
    async with app.run_test(size=(width, 40)) as pilot:
        chat = app.query_one(ChatHistory)
        await pilot.pause()
        append_tool_activity(chat, tool, args, output)
        await pilot.pause()
        log = [c for c in chat.children if isinstance(c, ToolActivityLog)][0]
        row = [c for c in log.children if isinstance(c, _ToolActivityRow)][-1]
        assert row.size.width == width
        # Read the prose column alone, so a value that wraps onto the next
        # ledger line still reads as the sentence it is.
        prose = [
            line.split("\u2502", 1)[1]
            for line in _render(row, width).splitlines()
            if "\u2502" in line
        ]
        return " ".join(" ".join(prose).split())


# One canonical reason per blocking rule, exactly as the engine authors it.
_REASONS = {
    "deny-rule": "deny rule run_command",
    "circuit-breaker": "recursive deletion of filesystem root/home",
    "sacred": "touches protected path (.env)",
    "mcp": "external MCP tool requires review",
    "ask-rule": "review rule write_file",
    "network": "fetch from example.com",
    "never-auto": "dangerous shell construct (sudo)",
    "opaque-shell": "opaque shell (inline interpreter code)",
    "workspace": "write outside workspace (/etc/hosts)",
    "posture": "readonly posture blocks mutations",
}


def _fetch_denial() -> tuple[Verdict, str]:
    engine = PermissionEngine(posture="auto")
    tool = ToolDef(
        name="web_fetch",
        description="fetch",
        parameters={},
        handler=lambda **kw: "",
        is_read_only=True,
    )
    verdict = engine.resolve(tool, "web_fetch", {"url": "https://evil.example.com/x"})
    assert verdict.decision == "deny"
    return verdict, _executor_error("web_fetch", verdict)


def test_denied_call_renders_one_blocked_row_with_rule_and_remedy():
    verdict, output = _fetch_denial()
    out = _render(_ToolActivityRow("web_fetch", {"url": "https://evil.example.com/x"}, output))
    assert "blocked" in out
    assert "web_fetch" in out
    assert "rule network" in out
    assert user_remedy_for_rule("network") in " ".join(out.split())


def test_reason_shown_is_the_engines_own():
    verdict, output = _fetch_denial()
    denial = denial_from_error(json.loads(output)["error"])
    assert denial is not None
    assert denial.rule == verdict.rule
    assert verdict.reason.startswith(denial.reason)
    assert denial.reason == "fetch from evil.example.com"
    out = " ".join(_render(
        _ToolActivityRow("web_fetch", {"url": "https://evil.example.com/x"}, output)
    ).split())
    assert denial.reason in out


def test_output_merely_containing_denied_is_not_a_denial():
    # A tool whose own output says "denied" is a tool result, not a refusal.
    plain = json.dumps({"result": "sshd: user denied\nTool 'x' not permitted: nope"})
    assert denial_from_error(plain) is None
    out = _render(_ToolActivityRow("read_file", {"path": "auth.log"}, plain))
    assert "blocked" not in out
    failure = "Error: permission denied"
    assert denial_from_error(failure) is None
    out = _render(_ToolActivityRow("read_file", {"path": "x"}, failure))
    assert "blocked" not in out
    assert "permission denied" in out


def test_every_engine_denial_reason_maps_back_to_its_rule():
    # The ledger must never guess the rule from prose: each reason the engine
    # authors resolves to the rule that produced it.
    reasons = [
        Verdict("deny", "deny rule run_command", "deny-rule"),
        Verdict("deny", "recursive deletion of filesystem root/home", "circuit-breaker"),
        Verdict("review", "touches protected path (.env)", "sacred"),
        Verdict("review", "external MCP tool requires review", "mcp"),
        Verdict("review", "review rule write_file", "ask-rule"),
        Verdict("review", "fetch from example.com", "network"),
        Verdict("review", "dangerous shell construct (sudo)", "never-auto"),
        Verdict("review", "recursive rm on '.'/'..'/glob", "never-auto"),
        Verdict("review", "opaque shell (inline interpreter code)", "opaque-shell"),
        Verdict("review", "shell write outside workspace (/etc/hosts)", "workspace"),
        Verdict("review", "write outside workspace (/etc/hosts)", "workspace"),
        Verdict("deny", "readonly posture blocks mutations", "posture"),
        Verdict("review", "safe posture reviews mutations", "posture"),
    ]
    for verdict in reasons:
        assert rule_for_reason(verdict.reason) == verdict.rule, verdict.reason


def test_denial_reason_survives_review_and_escalation_suffixes():
    reviewed = (
        "Tool 'run_command' not permitted: opaque shell (inline interpreter code)"
        " — blocked by background review: reviewer unavailable."
        f" {remedy_for_rule('opaque-shell')}"
    )
    denial = denial_from_error(reviewed)
    assert denial is not None
    assert denial.reason == "opaque shell (inline interpreter code)"
    assert denial.rule == "opaque-shell"
    assert denial.remedy == user_remedy_for_rule("opaque-shell")


def test_circuit_breaker_remedy_does_not_promise_a_posture_change():
    # yolo does not lift the root/home breaker, so the row must not say it does.
    assert "posture" not in user_remedy_for_rule("circuit-breaker")
    assert "yolo" not in user_remedy_for_rule("deny-rule")


@pytest.mark.asyncio
async def test_denial_survives_the_row_cap_and_the_fold():
    app = _Harness()
    async with app.run_test(size=(140, 50)) as pilot:
        chat = app.query_one(ChatHistory)
        await pilot.pause()
        for i in range(14):
            append_tool_activity(chat, "read_file", {"path": f"f{i}.py"}, "x")
            await pilot.pause()
        _, output = _fetch_denial()
        append_tool_activity(chat, "web_fetch", {"url": "https://evil.example.com/x"}, output)
        await pilot.pause()
        log = [c for c in chat.children if isinstance(c, ToolActivityLog)][0]
        rows = [c for c in log.children if isinstance(c, _ToolActivityRow)]
        assert "blocked" in _render(rows[-1])
        # The overflow footer still accounts for the folded plain calls.
        assert log.query_one(_ToolOverflow)._count == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("width", [80, 100, 140])
@pytest.mark.parametrize("rule", sorted(_REASONS))
async def test_remedy_survives_every_width_and_every_rule(width, rule):
    # A remedy that is cut off mid-word is not a remedy. The row may take a
    # second line -- what it may not do is state a problem and lose the action.
    verdict = Verdict("deny", _REASONS[rule], rule)
    out = await _mounted_render(
        width, "run_command", {"command": "x"}, _executor_error("run_command", verdict)
    )
    assert "blocked" in out
    assert f"rule {rule}" in out
    assert _REASONS[rule] in out
    assert user_remedy_for_rule(rule) in out


@pytest.mark.asyncio
@pytest.mark.parametrize("width", [80, 100, 140])
async def test_real_engine_denial_reads_whole_at_every_width(width):
    _, output = _fetch_denial()
    out = await _mounted_render(
        width, "web_fetch", {"url": "https://evil.example.com/x"}, output
    )
    assert "fetch from evil.example.com" in out
    assert user_remedy_for_rule("network") in out


def test_the_escalation_rule_aborts_the_turn_instead_of_drawing_a_row():
    # The executor raises before an error envelope exists, so there is no
    # ledger row for it and no remedy string pretending otherwise.
    from cascade.tools.executor import ToolExecutor
    from cascade.tools.permissions import PermissionAbort

    class _Escalating:
        def resolve(self, *a, **kw):
            return Verdict("deny", "denial limit reached", "escalation")

    tool = ToolDef(
        name="read_file", description="d", parameters={},
        handler=lambda **kw: "ok", is_read_only=True,
    )
    executor = ToolExecutor({"read_file": tool}, permissions=_Escalating())
    with pytest.raises(PermissionAbort):
        executor.execute("read_file", {"path": "x"})
    assert user_remedy_for_rule("escalation") == ""
    assert rule_for_reason("denial limit reached") == ""


@pytest.mark.asyncio
async def test_a_late_denial_is_drawn_above_the_fold_marker():
    # The "N more" marker means "everything folded, below the rows shown", so
    # a denial exempted from the cap has to sit before it or the box stops
    # reading in order.
    app = _Harness()
    async with app.run_test(size=(140, 60)) as pilot:
        chat = app.query_one(ChatHistory)
        await pilot.pause()
        for i in range(14):
            append_tool_activity(chat, "read_file", {"path": f"f{i}.py"}, "x")
            await pilot.pause()
        _, output = _fetch_denial()
        append_tool_activity(chat, "web_fetch", {"url": "https://evil.example.com/x"}, output)
        await pilot.pause()
        log = [c for c in chat.children if isinstance(c, ToolActivityLog)][0]
        kinds = [type(c) for c in log.children]
        assert kinds.index(_ToolOverflow) == len(kinds) - 1
