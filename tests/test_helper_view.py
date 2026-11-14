"""A helper at work, on screen while assign runs.

Regression (2026-10-27): a helper ran for 6 and then 20 minutes while the
screen said only "calling assign...", the dock's last-event figure climbed
into its warning ink, and nothing in the scrollback showed the helper at all.
"""

import json

import pytest

from cascade.providers.base import ToolEvent
from cascade.widgets.helper_view import HelperActivity


def _helper(kind, tool, tool_input=None, output="", round_num=1):
    return ToolEvent(
        kind=kind, tool_name=tool, round_num=round_num, max_rounds=60,
        tool_input=tool_input or {}, tool_output=output, agent="mimo-v2.6-flash",
    )


def _assign_done(output):
    return ToolEvent(
        kind="tool_done", tool_name="assign", round_num=3, max_rounds=400,
        tool_input={"brief": "Goal: add the scanner."}, tool_output=output,
    )


_REPORT = json.dumps({"result": (
    "Helper report:\nStatus: done\n\nChanged:\n- scanner.py\n\n"
    "Recorded by Cascade (what happened, independent of the report above):\n"
    "- Files changed: resume_builder/scanner.py, tests/test_scanner.py\n"
    "- Commands run: `pytest -q` (exit 0)\n"
    "- 2 tool calls, 2 rounds, 41s, $0.0021 on xiaomi/mimo-v2.6-flash"
)})


def test_the_view_counts_calls_and_keeps_the_latest_three():
    view = HelperActivity("mimo-v2.6-flash")
    for index in range(5):
        view.started(_helper("tool_start", "read_file", {"path": f"f{index}.py"}, round_num=index + 1))
        view.done(_helper(
            "tool_done", "read_file", {"path": f"f{index}.py"}, json.dumps({"result": "x"}),
            round_num=index + 1,
        ))

    text = view.render().plain

    assert "mimo-v2.6-flash" in text and "5 calls" in text and "round 5 of 60" in text
    assert "f4.py" in text and "f2.py" in text and "f1.py" not in text
    assert "2 earlier" in text


def test_a_call_in_flight_is_shown_before_it_finishes():
    view = HelperActivity("mimo-v2.6-flash")
    view.started(_helper("tool_start", "run_command", {"command": "python3 -m unittest discover"}))

    assert "… " in view.render().plain
    assert "python3 -m unittest discover" in view.render().plain


def test_the_finished_view_states_the_outcome_from_the_record():
    view = HelperActivity("mimo-v2.6-flash")
    view.done(_helper("tool_done", "run_command", {"command": "pytest -q"},
                      json.dumps({"result": "Exit code: 0"}), round_num=2))
    view.finish(_REPORT)

    text = view.render().plain

    assert "Status: done" in text
    assert "Files changed: resume_builder/scanner.py, tests/test_scanner.py" in text
    assert "1 call" in text and "round" not in text.splitlines()[0]


def test_a_helper_that_stopped_says_so():
    view = HelperActivity("mimo-v2.6-flash")
    view.finish(json.dumps({"result": "The helper stopped with an error: Network connection lost."}))

    assert "stopped with an error: Network connection lost." in view.render().plain


async def _boot(tmp_path, monkeypatch):
    from cascade.app import CascadeTUI
    from cascade.history import HistoryDB

    monkeypatch.setattr(
        "cascade.app.HistoryDB", lambda: HistoryDB(db_path=str(tmp_path / "h.db"))
    )
    return CascadeTUI(cli_app=None)


@pytest.mark.asyncio
async def test_helper_events_drive_one_view_and_the_dock(tmp_path, monkeypatch):
    from cascade.widgets.message import ChatHistory
    from cascade.widgets.tool_call import ToolActivityLog

    app = await _boot(tmp_path, monkeypatch)
    async with app.run_test(size=(140, 30)) as pilot:
        for _ in range(6):
            await pilot.pause()
        screen = app.screen
        chat = screen.query_one(ChatHistory)

        screen._on_tool_event(ToolEvent(
            kind="tool_start", tool_name="assign", round_num=3, max_rounds=400,
            tool_input={"brief": "Goal: add the scanner."},
        ))
        screen._on_tool_event(_helper("tool_start", "read_file", {"path": "docs/design.md"}))
        await pilot.pause()

        views = chat.query(HelperActivity)
        assert len(views) == 1
        # The dock names what the helper is doing, not just "calling assign".
        assert "mimo-v2.6-flash" in screen._thinking._label
        assert "docs/design.md" in screen._thinking._label

        screen._on_tool_event(_helper(
            "tool_done", "read_file", {"path": "docs/design.md"}, json.dumps({"result": "# Design"}),
        ))
        screen._on_tool_event(_helper("tool_start", "run_command", {"command": "pytest -q"}, round_num=2))
        await pilot.pause()
        # Still one view: the helper's calls never land in the turn's own table.
        assert len(chat.query(HelperActivity)) == 1
        assert not chat.query(ToolActivityLog)

        screen._on_tool_event(_assign_done(_REPORT))
        await pilot.pause()

        view = chat.query_one(HelperActivity)
        assert "Status: done" in view.render().plain
        # The view is the assign call's row; no second, generic one follows.
        assert not chat.query(ToolActivityLog)

        # The next assign opens a fresh view.
        screen._on_tool_event(_helper("tool_start", "read_file", {"path": "a.py"}))
        await pilot.pause()
        assert len(chat.query(HelperActivity)) == 2


def test_the_dock_spinner_turns_while_a_turn_runs():
    from cascade.widgets.run_panel import RunPanel

    panel = RunPanel()
    first = panel.render().plain.split()[0]
    panel._advance_spinner()
    second = panel.render().plain.split()[0]

    assert first != second


def test_rows_name_edits_and_writes_the_way_a_reader_does():
    """Rows go through the same summaries as the turn's own table, where a
    chat str_replace showed as a clipped "str_re…" and a write as "True"."""
    view = HelperActivity("mimo-v2.6-flash")
    view.done(_helper("tool_done", "write_file",
                      {"path": "scanner.py", "content": "x = 1\n" * 300}, json.dumps({"result": True})))
    view.done(_helper("tool_done", "str_replace",
                      {"path": "scanner.py", "old_string": "a", "new_string": "b\nc"},
                      json.dumps({"result": "replaced (exact match) in scanner.py"})))

    text = view.render().plain

    assert "300 lines" in text and "True" not in text
    assert "edit" in text and "+2 −1" in text and "str_re" not in text
