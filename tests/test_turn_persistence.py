"""A tool-calling turn is persisted whole, not reduced to its last sentence.

Regression cover for the failure that made a 16M-token working session
restore as a handful of characters: only the final round's ``content`` was
recorded, and the tool calls that produced it were never stored at all.
"""

import json

import pytest

from cascade.history.database import HistoryDB
from cascade.providers.base import ToolEvent
from cascade.transcript import narration, text_part, tool_part


@pytest.fixture
def db(tmp_path):
    database = HistoryDB(str(tmp_path / "history.db"))
    yield database
    database.close() if hasattr(database, "close") else None


@pytest.fixture
def session(db):
    return db.create_session(title="port the parser", provider="openrouter")


def _working_turn() -> list[dict]:
    """The shape of a real multi-round turn."""
    return [
        text_part("Let me read the Python parser I need to port."),
        tool_part("read_file", {"path": "formats.py"}, "def parse(): ..."),
        text_part("Now the rewritten `src/index.ts`:"),
        tool_part("write_file", {"path": "src/index.ts"}, "wrote 212 lines"),
        text_part("Let me sync everything and verify the test suites:"),
        tool_part("run_command", {"command": "npm test"}, "42 passing"),
        text_part("Done -- the port is complete and the suite is green."),
    ]


# -- storage ---------------------------------------------------------------


def test_every_round_of_narration_survives_the_round_trip(db, session):
    parts = _working_turn()
    msg = db.add_message(session["id"], "openrouter", narration(parts))
    db.add_message_parts(msg["id"], parts)

    stored = db.get_session_messages(session["id"])[0]
    assert stored["parts"] == parts
    # The regression: the middle rounds used to vanish entirely.
    assert "Let me read the Python parser" in stored["content"]
    assert "Now the rewritten" in stored["content"]
    assert "Done -- the port is complete" in stored["content"]


def test_tool_calls_are_persisted_with_input_and_output(db, session):
    parts = _working_turn()
    msg = db.add_message(session["id"], "openrouter", narration(parts))
    db.add_message_parts(msg["id"], parts)

    tools = [p for p in db.get_message_parts(msg["id"]) if p["kind"] == "tool"]
    assert [t["tool"] for t in tools] == ["read_file", "write_file", "run_command"]
    assert tools[1]["input"] == {"path": "src/index.ts"}
    assert tools[2]["output"] == "42 passing"


def test_parts_keep_their_order(db, session):
    parts = _working_turn()
    msg = db.add_message(session["id"], "openrouter", "")
    db.add_message_parts(msg["id"], parts)
    assert [p["kind"] for p in db.get_message_parts(msg["id"])] == [
        "text", "tool", "text", "tool", "text", "tool", "text",
    ]


def test_a_message_without_parts_still_loads(db, session):
    """Turns recorded before the parts table existed must not break resume."""
    db.add_message(session["id"], "you", "hello")
    stored = db.get_session_messages(session["id"])[0]
    assert stored["parts"] == []
    assert stored["content"] == "hello"


def test_parts_are_replaced_not_appended_on_rewrite(db, session):
    msg = db.add_message(session["id"], "openrouter", "")
    db.add_message_parts(msg["id"], [text_part("first")])
    db.add_message_parts(msg["id"], [text_part("second")])
    assert db.get_message_parts(msg["id"]) == [text_part("second")]


def test_parts_are_scoped_per_message(db, session):
    first = db.add_message(session["id"], "openrouter", "a")
    second = db.add_message(session["id"], "openrouter", "b")
    db.add_message_parts(first["id"], [text_part("from first")])
    db.add_message_parts(second["id"], [text_part("from second")])

    loaded = {m["id"]: m["parts"] for m in db.get_session_messages(session["id"])}
    assert loaded[first["id"]] == [text_part("from first")]
    assert loaded[second["id"]] == [text_part("from second")]


def test_deleting_a_session_removes_its_parts(db, session):
    msg = db.add_message(session["id"], "openrouter", "")
    db.add_message_parts(msg["id"], _working_turn())
    db.delete_session(session["id"])
    assert db.get_message_parts(msg["id"]) == []


def test_non_serializable_tool_input_does_not_break_storage(db, session):
    msg = db.add_message(session["id"], "openrouter", "")
    db.add_message_parts(msg["id"], [tool_part("run", {"at": object()}, "ok")])
    assert db.get_message_parts(msg["id"])[0]["tool"] == "run"


def test_schema_upgrade_adds_parts_to_an_existing_database(tmp_path):
    """An older DB gains the table without losing its messages."""
    path = tmp_path / "old.db"
    first = HistoryDB(str(path))
    sess = first.create_session(title="old", provider="claude")
    first.add_message(sess["id"], "you", "pre-existing")
    first._conn.execute("DROP TABLE message_parts")
    first._conn.execute("ALTER TABLE messages DROP COLUMN status")
    first._conn.execute("PRAGMA user_version = 4")
    first._conn.commit()
    first._conn.close()

    reopened = HistoryDB(str(path))
    assert reopened._conn.execute("PRAGMA user_version").fetchone()[0] >= 5
    messages = reopened.get_session_messages(sess["id"])
    assert [m["content"] for m in messages] == ["pre-existing"]
    assert messages[0]["parts"] == []


# -- the provider event stream --------------------------------------------


def test_tool_event_carries_interstitial_narration():
    event = ToolEvent(
        kind="assistant_text", tool_name="", round_num=3, max_rounds=400,
        text="Now let me read the parser.",
    )
    assert event.kind == "assistant_text"
    assert event.text == "Now let me read the parser."


class _FakeResponse:
    def __init__(self, data):
        self._data = data

    def raise_for_status(self):
        return None

    def json(self):
        return self._data


class _FakeClient:
    def __init__(self, responses):
        self._responses = list(responses)

    def post(self, url, json=None, headers=None):
        return _FakeResponse(self._responses.pop(0))


def _round(text, call_id="", tool="", args=None):
    message = {"role": "assistant", "content": text}
    if call_id:
        message["tool_calls"] = [{
            "id": call_id, "type": "function",
            "function": {"name": tool, "arguments": json.dumps(args or {})},
        }]
    finish = "tool_calls" if call_id else "stop"
    return {"choices": [{"message": message, "finish_reason": finish}]}


def _read_file_tool():
    from cascade.tools.schema import callable_to_tool_def

    def read_file(path: str) -> str:
        """Read a file."""
        return "file contents"

    return {
        "read_file": callable_to_tool_def(
            "read_file", read_file, "read", read_only=True,
        )
    }


def test_openai_loop_emits_every_rounds_narration():
    """The bug in one test: prose from rounds 0 and 1 must not be discarded."""
    from cascade.providers._openai_tools import openai_ask_with_tools

    events: list[ToolEvent] = []
    client = _FakeClient([
        _round("First I will read the parser.", "c1", "read_file", {"path": "a.py"}),
        _round("Now the rewritten port.", "c2", "read_file", {"path": "b.py"}),
        _round("Done -- the suite is green."),
    ])

    content, tool_log = openai_ask_with_tools(
        client=client, url="http://x/v1/chat/completions", headers={},
        model="deepseek", temperature=0.0, max_tokens=None,
        messages=[{"role": "user", "content": "port it"}],
        tools=_read_file_tool(), system="SYS", max_rounds=6,
        on_tool_event=events.append,
    )

    assert [e.text for e in events if e.kind == "assistant_text"] == [
        "First I will read the parser.",
        "Now the rewritten port.",
    ]
    # The final round's answer stays the return value, not an event -- so the
    # UI renders it once, after the tool rows.
    assert content == "Done -- the suite is green."
    assert [entry["tool"] for entry in tool_log] == ["read_file", "read_file"]


def test_a_turn_reconstructed_from_events_keeps_all_its_prose():
    """End to end: events -> parts -> stored prose."""
    from cascade.providers._openai_tools import openai_ask_with_tools

    parts: list[dict] = []

    def collect(event: ToolEvent) -> None:
        if event.kind == "assistant_text":
            part = text_part(event.text)
            if part:
                parts.append(part)
        elif event.kind == "tool_done":
            parts.append(
                tool_part(event.tool_name, event.tool_input, event.tool_output)
            )

    client = _FakeClient([
        _round("Reading the parser.", "c1", "read_file", {"path": "a.py"}),
        _round("Porting it now.", "c2", "read_file", {"path": "b.py"}),
        _round("Finished."),
    ])
    content, _ = openai_ask_with_tools(
        client=client, url="http://x/v1/chat/completions", headers={},
        model="deepseek", temperature=0.0, max_tokens=None,
        messages=[{"role": "user", "content": "port it"}],
        tools=_read_file_tool(), system="SYS", max_rounds=6,
        on_tool_event=collect,
    )
    parts.append(text_part(content))

    assert narration(parts) == (
        "Reading the parser.\n\nPorting it now.\n\nFinished."
    )
    assert [p["kind"] for p in parts] == [
        "text", "tool", "text", "tool", "text",
    ]


# -- resume replays the turn ----------------------------------------------


@pytest.mark.asyncio
async def test_resume_replays_narration_and_tool_rows_in_order():
    """A resumed turn shows the work, not just its closing sentence."""
    from textual.app import App, ComposeResult

    from cascade.commands import CommandHandler
    from cascade.widgets.message import ChatHistory, MessageWidget
    from cascade.widgets.tool_call import ToolActivityLog

    class _Harness(App):
        def compose(self) -> ComposeResult:
            yield ChatHistory()

    app = _Harness()
    async with app.run_test() as pilot:
        chat = app.query_one(ChatHistory)
        await pilot.pause()

        handler = CommandHandler.__new__(CommandHandler)
        handler._replay_turn(chat, "openrouter", _working_turn())
        await pilot.pause()

        kinds = [
            "text" if isinstance(c, MessageWidget)
            else "tools" if isinstance(c, ToolActivityLog)
            else type(c).__name__
            for c in chat.children
        ]
        # Prose and tool activity alternate, in the order the turn ran.
        assert kinds[0] == "text"
        assert "tools" in kinds
        assert kinds.count("text") >= 3, kinds


@pytest.mark.asyncio
async def test_replay_survives_a_malformed_part():
    from textual.app import App, ComposeResult

    from cascade.commands import CommandHandler
    from cascade.widgets.message import ChatHistory, MessageWidget

    class _Harness(App):
        def compose(self) -> ComposeResult:
            yield ChatHistory()

    app = _Harness()
    async with app.run_test() as pilot:
        chat = app.query_one(ChatHistory)
        await pilot.pause()
        handler = CommandHandler.__new__(CommandHandler)
        handler._replay_turn(chat, "openrouter", [
            {"kind": "tool"},                      # no name, no input, no output
            text_part("survived the bad part"),
        ])
        await pilot.pause()
        texts = [c for c in chat.children if isinstance(c, MessageWidget)]
        assert len(texts) == 1, [type(c).__name__ for c in chat.children]


# -- the worker glue -------------------------------------------------------


def _drive_tool_worker(rounds, on_record, raise_after=None):
    """Run MainScreen._tool_worker against a fake provider, capturing records."""
    from unittest.mock import MagicMock

    from cascade.screens.main import MainScreen

    class _Prov:
        config = MagicMock(model="deepseek/deepseek-v4-flash-0731")
        last_usage = None
        last_round_usage = None
        last_served_by = None

        def ask_with_tools(self, messages, tools, system=None, max_rounds=5,
                           on_tool_event=None, on_pending_message=None):
            for kind, payload in rounds:
                if kind == "text":
                    on_tool_event(ToolEvent(
                        kind="assistant_text", tool_name="", round_num=0,
                        max_rounds=max_rounds, text=payload,
                    ))
                else:
                    on_tool_event(ToolEvent(
                        kind="tool_done", tool_name=payload[0], round_num=0,
                        max_rounds=max_rounds, tool_input=payload[1],
                        tool_output=payload[2],
                    ))
            if raise_after:
                raise RuntimeError(raise_after)
            return "Finished the port.", []

    screen = MainScreen.__new__(MainScreen)
    screen._emit_for_run = lambda run, cb, *a, **k: cb(*a)
    screen._providers = {"openrouter": _Prov()}
    screen._active_provider = "openrouter"
    screen._mode = "build"
    screen._CHAT_TOOL_MAX_ROUNDS = 400
    screen._pull_queued_prompt = lambda: None
    screen._on_tool_event = lambda event: None
    screen._on_tool_done = MainScreen._on_tool_done.__get__(screen)
    screen._record_partial_turn = MainScreen._record_partial_turn.__get__(screen)
    screen._stop_activity_poll = lambda: None
    screen._thinking = None
    screen._set_input_locked = lambda locked: None
    screen._refresh_context_display = lambda: None
    screen._on_stream_error = lambda msg: None
    screen._effective_provider = lambda p: (p, "deepseek/deepseek-v4-flash-0731")
    screen.query_one = MagicMock(side_effect=RuntimeError("no widgets in this test"))

    app = MagicMock()
    app.record_message = on_record
    # Emulate the real lifecycle: a row is opened up front, parts land as they
    # happen, and finish_turn closes it.
    app.begin_turn = lambda role: "turn-1"
    app.record_turn_part = lambda mid, seq, part: on_record(
        "part", mid, seq=seq, part=part,
    )
    app.finish_turn = lambda mid, content, token_count=0, metadata=None: on_record(
        "finish", content, token_count=token_count, metadata=metadata,
    )
    app.state = MagicMock()
    object.__setattr__(screen, "_MainScreen__app_override", None)
    type(screen).app = property(lambda self: app)

    cli_app = MagicMock()
    cli_app.hook_runner.emit = MagicMock()
    try:
        screen._tool_worker(
            cli_app, screen._providers["openrouter"],
            [{"role": "user", "content": "port the parser"}],
            "openrouter", "SYS", {},
        )
    finally:
        del type(screen).app


def test_worker_records_the_whole_turn_not_just_the_final_answer():
    records = []
    _drive_tool_worker(
        [
            ("text", "Reading the Python parser."),
            ("tool", ("read_file", {"path": "formats.py"}, "def parse(): ...")),
            ("text", "Now the rewritten `src/index.ts`:"),
            ("tool", ("write_file", {"path": "src/index.ts"}, "wrote 212 lines")),
        ],
        lambda *a, **k: records.append((a, k)),
    )

    # Parts are committed AS THEY HAPPEN, before the turn ends -- that is what
    # makes a killed turn survivable.
    streamed = [r for r in records if r[0][0] == "part"]
    assert [r[1]["part"]["kind"] for r in streamed] == [
        "text", "tool", "text", "tool", "text",
    ]
    assert [r[1]["seq"] for r in streamed] == [0, 1, 2, 3, 4]
    tools = [
        r[1]["part"]["tool"] for r in streamed if r[1]["part"]["kind"] == "tool"
    ]
    assert tools == ["read_file", "write_file"]

    # ...and the row is closed once, with every round's prose.
    finishes = [r for r in records if r[0][0] == "finish"]
    assert len(finishes) == 1
    content = finishes[0][0][1]
    assert "Reading the Python parser." in content
    assert "Now the rewritten" in content
    assert "Finished the port." in content


def test_worker_records_partial_work_when_the_turn_fails():
    """A turn that errors mid-flight still leaves its work in history."""
    records = []
    _drive_tool_worker(
        [
            ("text", "Rewriting the module."),
            ("tool", ("write_file", {"path": "src/index.ts"}, "wrote 212 lines")),
        ],
        lambda *a, **k: records.append((a, k)),
        raise_after="upstream returned 502",
    )

    # The work done before the failure was already committed part by part.
    streamed = [r for r in records if r[0][0] == "part"]
    assert [r[1]["part"]["kind"] for r in streamed] == ["text", "tool"]

    finishes = [r for r in records if r[0][0] == "finish"]
    assert len(finishes) == 1
    content = finishes[0][0][1]
    assert "Rewriting the module." in content
    assert "502" in content  # the reason is on the record


def _stalling_rounds():
    """Four identical calls -- enough to trip the doom-loop guard."""
    return [
        _round(f"Attempt {i}: rewriting the module.", f"c{i}", "read_file",
               {"path": "a.py"})
        for i in range(4)
    ]


def test_narration_is_not_both_emitted_and_returned_on_an_early_exit():
    """A published paragraph must not come back as the final answer too.

    Every early exit (a stall, a permission abort) happens after the round's
    prose is emitted, so returning it again would render and store the same
    paragraph twice.
    """
    from cascade.providers._openai_tools import openai_ask_with_tools

    events: list[ToolEvent] = []
    content, _ = openai_ask_with_tools(
        client=_FakeClient(_stalling_rounds()), url="http://x/v1/chat/completions",
        headers={}, model="deepseek", temperature=0.0, max_tokens=None,
        messages=[{"role": "user", "content": "go"}],
        tools=_read_file_tool(), system="SYS", max_rounds=8,
        on_tool_event=events.append,
    )

    published = [e.text for e in events if e.kind == "assistant_text"]
    assert published[-1] == "Attempt 3: rewriting the module."
    # The stall note stands alone -- the prose already went out as a part.
    assert "rewriting the module" not in content
    assert "stalled" in content


def test_a_caller_without_an_event_stream_still_gets_the_narration():
    """The headless CLI and agent runners have no listener to publish to."""
    from cascade.providers._openai_tools import openai_ask_with_tools

    content, _ = openai_ask_with_tools(
        client=_FakeClient(_stalling_rounds()), url="http://x/v1/chat/completions",
        headers={}, model="deepseek", temperature=0.0, max_tokens=None,
        messages=[{"role": "user", "content": "go"}],
        tools=_read_file_tool(), system="SYS", max_rounds=8,
    )
    assert "Attempt 3: rewriting the module." in content


# -- surviving a kill ------------------------------------------------------


def test_parts_are_readable_before_the_turn_finishes(db, session):
    """The whole point: a turn killed mid-flight leaves its work on disk."""
    msg = db.add_message(session["id"], "openrouter", "", status="running")
    for seq, part in enumerate(_working_turn()[:4]):
        db.append_message_part(msg["id"], seq, part)

    # Nothing called complete_message -- simulate the process dying here.
    reopened = HistoryDB(db.path)
    stored = [
        m for m in reopened.get_session_messages(session["id"])
        if m["id"] == msg["id"]
    ][0]
    assert stored["status"] == "running"
    assert len(stored["parts"]) == 4
    assert stored["parts"][0]["text"].startswith("Let me read")
    reopened.close()


def test_a_running_turn_is_marked_interrupted_on_resume(db, session):
    msg = db.add_message(session["id"], "openrouter", "", status="running")
    db.append_message_part(msg["id"], 0, text_part("half done"))

    assert db.abandon_running_messages(session["id"]) == 1
    stored = db.get_session_messages(session["id"])[0]
    assert stored["status"] == "interrupted"
    assert stored["parts"][0]["text"] == "half done"
    # Idempotent: a second resume must not re-flag anything.
    assert db.abandon_running_messages(session["id"]) == 0


def test_completing_a_turn_clears_the_running_status(db, session):
    msg = db.add_message(session["id"], "openrouter", "", status="running")
    db.append_message_part(msg["id"], 0, text_part("working"))
    db.complete_message(msg["id"], "working\n\nall done", token_count=42)

    stored = db.get_session_messages(session["id"])[0]
    assert stored["status"] == "done"
    assert stored["content"] == "working\n\nall done"
    assert stored["token_count"] == 42
    assert db.abandon_running_messages(session["id"]) == 0


def test_a_replayed_part_does_not_duplicate(db, session):
    """INSERT OR REPLACE keeps a retried seq idempotent."""
    msg = db.add_message(session["id"], "openrouter", "", status="running")
    db.append_message_part(msg["id"], 0, text_part("first try"))
    db.append_message_part(msg["id"], 0, text_part("retried"))
    assert db.get_message_parts(msg["id"]) == [text_part("retried")]


def test_default_status_is_done_for_ordinary_messages(db, session):
    db.add_message(session["id"], "you", "hello")
    assert db.get_session_messages(session["id"])[0]["status"] == "done"
