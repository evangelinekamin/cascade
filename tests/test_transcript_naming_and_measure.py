"""The transcript's two promises: a measured column, and a named speaker.

Prose stops at the measure however wide the terminal is (Bringhurst pp.26-27),
while a block whose width is DATA -- a fenced code panel, a markdown table --
keeps the whole ledger column. And every row names who spoke and when, from
the first frame of a live answer to a session restored a week later; a row must
never invent either fact.
"""

import datetime
import re
import time
from unittest.mock import MagicMock

import pytest
from textual.app import App, ComposeResult

from cascade.app import CascadeTUI
from cascade.commands import CommandHandler
from cascade.history.database import HistoryDB
from cascade.models import display_name
from cascade.ui.grid import fit
from cascade.widgets.message import (
    MEASURE,
    ChatHistory,
    GutterLabel,
    MessageMargin,
    MessageWidget,
)
from cascade.widgets.stream_message import StreamMessage, _ProseBody, _TableBody

WIDE = 200

TABLE_ANSWER = (
    "Here is the ledger, and this sentence runs on long enough that the "
    "measure has to bite: it must wrap before the column does.\n"
    "\n"
    "| model | provider | prompt | completion | cached | cost usd | notes column |\n"
    "| --- | --- | --- | --- | --- | --- | --- |\n"
    "| claude-opus-4-8 | anthropic | 1200000 | 43000 | 980000 | 12.25 | a tail note |\n"
    "\n"
    "And a closing paragraph, also long enough that its own wrapping is a "
    "visible fact rather than an accident of the sentence length.\n"
)


class _Harness(App):
    def compose(self) -> ComposeResult:
        yield ChatHistory()


def _rows(app) -> list[str]:
    strips = app.screen._compositor.render_strips()
    return ["".join(seg.text for seg in strip).rstrip() for strip in strips]


# ---------------------------------------------------------------------------
# The measure
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_streamed_table_keeps_the_column_while_its_prose_keeps_the_measure():
    """One answer, two widths: the table is data, the paragraphs are reading."""
    app = _Harness()
    async with app.run_test(size=(WIDE, 50)) as pilot:
        await pilot.pause()
        chat = app.query_one(ChatHistory)
        message = StreamMessage("openrouter", model="kimi-k3")
        chat.mount(message)
        await pilot.pause()
        message.feed(TABLE_ANSWER)
        message.finish()
        await pilot.pause()

        column = fit(WIDE).prose
        assert column > MEASURE, "the harness must be wider than the measure"

        prose = list(message.query(_ProseBody))
        assert prose, "the answer rendered no prose"
        assert [body.size.width for body in prose] == [MEASURE] * len(prose)

        tables = list(message.query(_TableBody))
        assert len(tables) == 1
        assert tables[0].size.width == column

        # The rule row is one row: a wrapped table splits it across two.
        rules = [row for row in _rows(app) if "───" in row]
        assert len(rules) == 1, rules


@pytest.mark.asyncio
async def test_a_code_terminated_turn_leaves_exactly_one_blank_row():
    """The closing row is the turn's, not a stray empty segment's."""
    app = _Harness()
    async with app.run_test(size=(120, 50)) as pilot:
        await pilot.pause()
        chat = app.query_one(ChatHistory)
        message = StreamMessage("openrouter", model="kimi-k3")
        chat.mount(message)
        await pilot.pause()
        message.feed("Intro.\n```python\nx = 1\n```\n")
        message.finish()
        await pilot.pause()
        chat.mount(MessageWidget("you", "Next question", timestamp="09:00"))
        await pilot.pause()

        rows = _rows(app)
        answer = next(i for i, row in enumerate(rows) if "Intro." in row)
        prompt = next(i for i, row in enumerate(rows) if "Next question" in row)
        between = rows[answer + 1:prompt]
        blanks = [row for row in between if not row.strip().strip("│")]
        assert len(blanks) == 1, between


# ---------------------------------------------------------------------------
# The speaker
# ---------------------------------------------------------------------------


@pytest.fixture
def tui(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "cascade.app.HistoryDB", lambda: HistoryDB(db_path=str(tmp_path / "h.db")),
    )
    app = CascadeTUI(cli_app=None)
    yield app
    app.db.close()


@pytest.mark.asyncio
async def test_a_live_answer_names_its_model_from_the_first_frame(tui, monkeypatch):
    """The gutter must never show a clipped billing lane while the answer runs."""
    async with tui.run_test(size=(140, 50)) as pilot:
        await pilot.pause()
        screen = tui.screen
        monkeypatch.setattr(screen, "run_worker", lambda *a, **k: None)
        monkeypatch.setattr(screen, "_start_activity_poll", lambda *a, **k: None)

        from types import SimpleNamespace
        screen._providers[screen._active_provider] = SimpleNamespace(
            config=SimpleNamespace(model="selected-chat-model"),
        )
        screen._send_to_provider("hello")
        await pilot.pause()

        # Submitting mounts nothing: a turn that streams no prose (a tool loop,
        # a cascade run) must not leave an empty labelled row under the prompt.
        assert screen._stream_msg is None

        screen._on_stream_chunk("Hello")
        await pilot.pause()

        stream = screen._stream_msg
        expected = display_name(screen._effective_provider(screen._active_provider)[1])
        assert expected
        assert stream.query_one(GutterLabel).render().plain.strip() == expected


def _resume_app(db, chat):
    """The resume harness of tests/test_tui_sessions.py, trimmed to the render."""
    from cascade.state import CascadeState

    screen = MagicMock()
    screen._header_visible = True
    screen.query_one.side_effect = lambda selector: (
        chat if selector is ChatHistory else MagicMock()
    )
    app = MagicMock()
    app.db = db
    app.state = CascadeState()
    app.screen = screen
    app.cli_app = None
    return app


def test_a_restored_row_names_its_stored_model_and_keeps_its_own_clock(tmp_path):
    """A week-old row must not be stamped with the resume moment's wall clock."""
    db = HistoryDB(db_path=str(tmp_path / "resume.db"))
    session = db.create_session(provider="openrouter", title="S")
    db.add_message(session["id"], role="user", content="Hello")
    db.add_message(
        session["id"],
        role="openrouter",
        content="An answer from last week.",
        token_count=12,
        metadata={"model": "kimi-k3"},
    )
    stored = db.get_session_messages(session["id"])

    chat = MagicMock()
    app = _resume_app(db, chat)
    handler = CommandHandler(app)
    handler._post_system = lambda text: None
    handler._cmd_resume([session["id"]])

    mounted = [
        call.args[0]
        for call in chat.mount.call_args_list
        if isinstance(call.args[0], MessageWidget)
    ]
    answers = [w for w in mounted if w._role != "you" and w._role != "system"]
    assert answers, mounted
    assert answers[0]._model == "kimi-k3"
    # Its clock is the one the row was written with, read back in local time.
    written = datetime.datetime.fromisoformat(stored[1]["timestamp"])
    assert answers[0]._timestamp == written.astimezone().strftime("%H:%M")
    db.close()


@pytest.mark.asyncio
async def test_a_row_with_no_recorded_clock_shows_none():
    """An unknown time is rendered as nothing, never as the current time."""
    app = _Harness()
    async with app.run_test(size=(140, 50)) as pilot:
        await pilot.pause()
        chat = app.query_one(ChatHistory)
        widget = MessageWidget("openrouter", "restored answer")
        chat.mount(widget)
        await pilot.pause()

        margin = widget.query_one(MessageMargin).render().plain
        assert time.strftime("%H:%M") not in margin


@pytest.mark.asyncio
async def test_a_live_prompt_is_stamped_with_the_moment_it_was_sent(tui, monkeypatch):
    """The clock a row shows must be put there by whoever knows the time."""
    async with tui.run_test(size=(140, 50)) as pilot:
        await pilot.pause()
        screen = tui.screen
        monkeypatch.setattr(screen, "_send_to_provider", lambda prompt: None)

        screen._dispatch_ready_prompt("a question")
        await pilot.pause()

        prompts = [
            w for w in screen.query(MessageWidget) if w._role == "you"
        ]
        assert prompts, "the prompt row never mounted"
        assert re.fullmatch(r"\d{2}:\d{2}", prompts[-1]._timestamp)


@pytest.mark.asyncio
async def test_a_row_restored_from_overflow_keeps_its_name_and_clock():
    """Trimming a row out of the scrollback must not anonymize it."""
    app = _Harness()
    async with app.run_test(size=(140, 50)) as pilot:
        chat = app.query_one(ChatHistory)
        chat._max_widgets = 2
        await pilot.pause()
        for i in range(6):
            chat.mount(MessageWidget(
                "openrouter", f"m{i}", model="kimi-k3", timestamp="09:0" + str(i),
            ))
        await chat.trim_overflow()
        await pilot.pause()
        await chat.restore_page()
        await pilot.pause()

        restored = [w for w in chat.query(MessageWidget) if w._content == "m0"]
        assert restored, "the oldest row never came back"
        assert restored[0]._model == "kimi-k3"
        assert restored[0]._timestamp == "09:00"
