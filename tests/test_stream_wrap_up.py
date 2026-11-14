"""Stage 1 streaming: _stream_round transport equivalence, wired into _wrap_up.

Golden invariant (transport equivalence): driving the tool loop with a fake
STREAMING client fed the SSE serialization of a response produces the same
summary string -- and preserves the same payload markers (host pinning,
provider prefs, cache breakpoints) -- as the equivalent blocking body. These
tests exercise _stream_round directly, _wrap_up end-to-end, the pre-first-byte
retry discipline, and cancellation.
"""

import copy

import httpx
import pytest

from cascade.providers import _openai_tools
from cascade.providers._openai_tools import (
    ToolEvent,
    _stream_round,
    _wrap_up,
    openai_ask_with_tools,
)
from cascade.swarm.lifecycle import RunCancelled
from cascade.tools.schema import callable_to_tool_def

# Reuse the Stage 2 corpus serializer so one body replays as any fragmentation.
from tests.test_stream_tool_assembly import load_body, to_sse


# --------------------------------------------------------------------------- #
# Fakes: a client that streams SSE (and can also blocking-POST for the rounds
# that precede the streamed wrap-up).
# --------------------------------------------------------------------------- #

class _FakeStreamContext:
    """The duck type client.stream() returns: a context manager over SSE lines."""

    def __init__(self, lines, *, status_code=200, headers=None, raise_after=None):
        self._lines = list(lines)
        self.status_code = status_code
        self.headers = headers or {}
        # An exception to raise from iter_lines AFTER yielding this many lines,
        # to model a mid-stream transport drop.
        self._raise_after = raise_after
        self.closed = False

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False

    def read(self):
        return b""

    def raise_for_status(self):
        if self.status_code >= 400:
            request = httpx.Request("POST", "http://x/v1/chat/completions")
            response = httpx.Response(self.status_code, request=request)
            raise httpx.HTTPStatusError(
                f"HTTP {self.status_code}", request=request, response=response
            )

    def close(self):
        self.closed = True

    def iter_lines(self):
        for i, line in enumerate(self._lines):
            if self._raise_after is not None and i == self._raise_after:
                raise self._raise_after_exc
            yield line

    # Set by tests that pass raise_after.
    _raise_after_exc = None


class _FakeBlockingResponse:
    def __init__(self, data):
        self._data = data

    def raise_for_status(self):
        return None

    def json(self):
        return self._data


class _FakeStreamClient:
    """Supports both .post() (blocking rounds) and .stream() (wrap-up SSE)."""

    def __init__(self, *, post_responses=None, stream_contexts=None):
        self._post = list(post_responses or [])
        self._stream = list(stream_contexts or [])
        self.post_payloads = []
        self.stream_payloads = []

    def post(self, url, json=None, headers=None):
        self.post_payloads.append(copy.deepcopy(json))
        return _FakeBlockingResponse(self._post.pop(0))

    def stream(self, method, url, json=None, headers=None):
        # Deep-copy so a by-reference capture cannot show a later-mutated dict.
        self.stream_payloads.append(copy.deepcopy(json))
        return self._stream.pop(0)


# --------------------------------------------------------------------------- #
# Fixtures / helpers
# --------------------------------------------------------------------------- #

def _text_body(content="All set -- the entry point is repl.py.",
               usage=None, gen_id="gen-1"):
    body = {
        "id": gen_id,
        "choices": [{"index": 0, "message": {"role": "assistant",
                     "content": content}, "finish_reason": "stop"}],
    }
    if usage is not None:
        body["usage"] = usage
    return body


def _sse_context(body, *, split="per_char", headers=None):
    return _FakeStreamContext(to_sse(body, split=split), headers=headers)


# --------------------------------------------------------------------------- #
# _stream_round: transport equivalence + payload immutability
# --------------------------------------------------------------------------- #

def test_stream_round_synthesizes_blocking_response_shape():
    """The dict _stream_round returns matches what response.json() would carry."""
    body = _text_body(usage={"prompt_tokens": 41, "completion_tokens": 12,
                             "total_tokens": 53})
    client = _FakeStreamClient(
        stream_contexts=[_sse_context(body, headers={"X-Generation-Id": "gen-1"})]
    )
    deltas = []
    result = _stream_round(
        client, "http://x/v1/chat/completions", {"model": "m", "messages": []},
        {}, None, None, deltas.append,
    )

    assert result["choices"][0]["message"] == {
        "role": "assistant", "content": body["choices"][0]["message"]["content"],
    }
    assert result["choices"][0]["finish_reason"] == "stop"
    assert result["usage"] == body["usage"]
    assert result["id"] == "gen-1"
    # on_delta saw the content, in >= 2 fragments (per_char split).
    assert "".join(deltas) == body["choices"][0]["message"]["content"]
    assert len(deltas) >= 2


def test_stream_round_copies_payload_and_preserves_pinning_markers():
    """stream/stream_options are added to a COPY; session/provider/cache survive."""
    payload = {
        "model": "anthropic/claude-3",
        "messages": [{"role": "user", "content": "hi",
                      "cache_control": {"type": "ephemeral"}}],
        "provider": {"order": ["Anthropic"], "allow_fallbacks": True},
        "session_id": "sess-abc",
    }
    original = copy.deepcopy(payload)
    client = _FakeStreamClient(stream_contexts=[_sse_context(_text_body())])

    _stream_round(client, "http://x", payload, {}, None, None, None)

    # The caller's dict is untouched -- no stream keys leaked back in.
    assert payload == original
    sent = client.stream_payloads[0]
    assert sent["stream"] is True
    assert sent["stream_options"] == {"include_usage": True}
    assert sent["session_id"] == "sess-abc"
    assert sent["provider"] == {"order": ["Anthropic"], "allow_fallbacks": True}
    assert sent["messages"][0]["cache_control"] == {"type": "ephemeral"}


def test_stream_round_retries_before_first_byte_and_emits_notice(monkeypatch):
    """A 524 with no data streamed yet is retried; the retry emits a notice."""
    monkeypatch.setattr(_openai_tools, "_sleep_cancellably", lambda *a, **k: None)
    body = _text_body()
    client = _FakeStreamClient(stream_contexts=[
        _FakeStreamContext([], status_code=524),   # fails before any data:
        _sse_context(body),                         # succeeds on retry
    ])
    notices = []
    result = _stream_round(
        client, "http://x", {"model": "m", "messages": []}, {}, None,
        lambda attempt, delay, reason: notices.append(reason), None,
    )

    assert result["choices"][0]["message"]["content"] == \
        body["choices"][0]["message"]["content"]
    assert notices and notices[0] == "HTTP 524"
    assert len(client.stream_payloads) == 2  # one retry happened


def test_stream_round_does_not_retry_after_first_displayed_byte(monkeypatch):
    """A transport drop after a DISPLAYED data: line raises -- never replayed.

    The guard is about display, not billing: once a delta reached a listener,
    replaying the generation could show the user the same prose twice. A
    headless round (no listeners) retries instead -- covered by
    test_headless_truncated_stream_is_retried in test_transport_equivalence.
    """
    monkeypatch.setattr(_openai_tools, "_sleep_cancellably", lambda *a, **k: None)
    ctx = _FakeStreamContext([
        'data: {"choices":[{"index":0,"delta":{"content":"partial"}}]}',
        'data: {"choices":[{"index":0,"delta":{"content":" more"}}]}',
    ], raise_after=1)
    ctx._raise_after_exc = httpx.ReadError("connection reset")
    client = _FakeStreamClient(stream_contexts=[ctx])

    with pytest.raises(httpx.ReadError):
        _stream_round(client, "http://x", {"model": "m", "messages": []},
                      {}, None, None, lambda fragment: None)
    # No second attempt: the partially-displayed generation is not re-POSTed.
    assert len(client.stream_payloads) == 1


def test_stream_round_cancellation_propagates_unwrapped_and_closes(monkeypatch):
    """check_cancelled raising mid-stream surfaces RunCancelled and closes the socket."""
    ctx = _FakeStreamContext([
        'data: {"choices":[{"index":0,"delta":{"content":"a"}}]}',
        'data: {"choices":[{"index":0,"delta":{"content":"b"}}]}',
        'data: {"choices":[{"index":0,"delta":{"content":"c"}}]}',
        "data: [DONE]",
    ])
    client = _FakeStreamClient(stream_contexts=[ctx])

    calls = {"n": 0}

    def check_cancelled():
        calls["n"] += 1
        # 1 at attempt start, then one per line: raise on the 3rd SSE line.
        if calls["n"] >= 4:
            raise RunCancelled("user interrupted")

    with pytest.raises(RunCancelled):
        _stream_round(client, "http://x", {"model": "m", "messages": []},
                      {}, check_cancelled, None, None)
    assert ctx.closed is True


# --------------------------------------------------------------------------- #
# _wrap_up: streamed, same summary, usage captured, deltas fired
# --------------------------------------------------------------------------- #

def test_wrap_up_streams_same_summary_and_captures_usage():
    """_wrap_up returns the blocking body's summary; on_delta fires; usage captured."""
    content = "Refactored parser.py and added tests; two edge cases remain."
    body = _text_body(content=content,
                      usage={"prompt_tokens": 100, "completion_tokens": 20,
                             "total_tokens": 120})
    client = _FakeStreamClient(stream_contexts=[_sse_context(body, split="per_char")])

    deltas = []
    captured = []
    summary = _wrap_up(
        client, "http://x", {}, "anthropic/claude-3",
        [{"role": "user", "content": "x" * 3000}],  # long enough to be marked
        None, None,
        {"order": ["Anthropic"]}, "sess-1", 5, None,
        on_delta=deltas.append, capture_usage=captured.append,
    )

    assert summary == content            # a real close-out stands alone
    assert "Paused after" not in summary  # no dead-end note, no "/solve" nag
    assert "".join(deltas) == content    # streamed the whole thing
    assert len(deltas) >= 2
    assert captured and captured[0]["usage"] == body["usage"]
    # Payload equivalence: host pinning + provider prefs reached the wire intact.
    # (cache_control marker preservation is proven directly in the _stream_round
    # copy test above; apply_cache_breakpoints only marks a >=2048-char last
    # message, and the wrap-up prompt is short, so none is added on this path.)
    sent = client.stream_payloads[0]
    assert sent["stream"] is True
    assert sent["session_id"] == "sess-1"
    assert sent["provider"] == {"order": ["Anthropic"]}


def test_wrap_up_headless_return_matches_streaming(monkeypatch):
    """With no on_delta (headless), the summary is byte-identical to streaming."""
    content = "Done: wired the loop, one test outstanding."
    body = _text_body(content=content)
    streamed = _FakeStreamClient(stream_contexts=[_sse_context(body)])
    headless = _FakeStreamClient(stream_contexts=[_sse_context(body)])

    with_deltas = _wrap_up(streamed, "http://x", {}, "m", [{"role": "user",
                           "content": "hi"}], None, None, None, None, 3, None,
                           on_delta=lambda _f: None)
    without = _wrap_up(headless, "http://x", {}, "m", [{"role": "user",
                       "content": "hi"}], None, None, None, None, 3, None,
                       on_delta=None)
    assert with_deltas == without
    assert content in without


# --------------------------------------------------------------------------- #
# End-to-end: the loop exhausts its rounds, wrap-up streams text_delta events.
# --------------------------------------------------------------------------- #

def _tools(calls):
    def read_file(path: str) -> str:
        """Read a file."""
        calls.append(path)
        return "contents"
    return {"read_file": callable_to_tool_def("read_file", read_file, "read",
                                              read_only=True)}


def _tool_call_body(call_id, name, args):
    import json
    return {"choices": [{"message": {"role": "assistant", "content": "",
            "tool_calls": [{"id": call_id, "type": "function",
            "function": {"name": name, "arguments": json.dumps(args)}}]},
            "finish_reason": "tool_calls"}]}


def test_loop_exhaustion_streams_wrap_up_as_text_deltas():
    """Round budget exhausted -> wrap-up streams, emitting text_delta events."""
    summary = "Read a.py; nothing else was changed. Next: run the tests."
    wrap_body = _text_body(content=summary,
                           usage={"prompt_tokens": 200, "completion_tokens": 30,
                                  "total_tokens": 230})
    client = _FakeStreamClient(
        stream_contexts=[
            _sse_context(_tool_call_body("c1", "read_file", {"path": "a.py"})),
            _sse_context(wrap_body, split="per_char"),
        ],
    )
    events = []
    usages = []
    calls = []
    text, log = openai_ask_with_tools(
        client=client, url="http://x/v1/chat/completions", headers={},
        model="deepseek", temperature=0.0, max_tokens=None,
        messages=[{"role": "user", "content": "read a.py"}],
        tools=_tools(calls), system="SYS", max_rounds=1,
        on_tool_event=events.append,
        on_usage=usages.append,
        session_id="sess-xyz",
        provider_preferences={"order": ["Fireworks"]},
        stream=True,
    )

    assert summary in text
    assert calls == ["a.py"]                    # the one round ran its tool
    deltas = [e for e in events if e.kind == "text_delta"]
    assert deltas, "wrap-up produced no text_delta events"
    assert summary == "".join(e.text for e in deltas)
    # Accounting fix: the wrap-up round's tokens reach on_usage.
    assert usages and usages[-1].total >= 230
    # The streamed wrap-up payload kept the host pinning + prefs.
    sent = client.stream_payloads[1]
    assert sent["session_id"] == "sess-xyz"
    assert sent["provider"] == {"order": ["Fireworks"]}
    assert sent["stream"] is True


def test_loop_exhaustion_headless_has_no_events_and_same_text():
    """No listener: no events fire and the return still carries the summary."""
    summary = "All reads done; tests still pending."
    wrap_body = _text_body(content=summary)
    client = _FakeStreamClient(
        stream_contexts=[
            _sse_context(_tool_call_body("c1", "read_file", {"path": "a.py"})),
            _sse_context(wrap_body),
        ],
    )
    text, _log = openai_ask_with_tools(
        client=client, url="http://x/v1/chat/completions", headers={},
        model="deepseek", temperature=0.0, max_tokens=None,
        messages=[{"role": "user", "content": "read a.py"}],
        tools=_tools([]), system="SYS", max_rounds=1,
        on_tool_event=None, stream=True,
    )
    assert summary in text
    # on_delta was None, so the streamed payload carries no delta side effects;
    # the summary flows out purely through the return value.
    assert client.stream_payloads[1]["stream"] is True


def test_loop_exhaustion_blocking_wrap_up_when_streaming_is_off():
    """stream_tool_loop: false -> the wrap-up POSTs; an endpoint that cannot
    SSE must not lose the close-out summary."""
    summary = "Read a.py; the refactor itself has not started yet."
    client = _FakeStreamClient(
        post_responses=[
            _tool_call_body("c1", "read_file", {"path": "a.py"}),
            _text_body(content=summary),
        ],
    )
    calls = []
    text, _log = openai_ask_with_tools(
        client=client, url="http://x/v1/chat/completions", headers={},
        model="deepseek", temperature=0.0, max_tokens=None,
        messages=[{"role": "user", "content": "read a.py"}],
        tools=_tools(calls), system="SYS", max_rounds=1,
        stream=False,
    )
    assert summary in text
    assert calls == ["a.py"]
    # Nothing touched the SSE transport; the wrap-up went over the same
    # blocking POST as the loop's rounds, tools withheld.
    assert client.stream_payloads == []
    assert len(client.post_payloads) == 2
    assert "tools" not in client.post_payloads[1]


# --------------------------------------------------------------------------- #
# UI discipline: streamed text_delta fragments append to ONE open widget.
# --------------------------------------------------------------------------- #

async def _boot(tmp_path, monkeypatch):
    from cascade.app import CascadeTUI
    from cascade.history import HistoryDB

    monkeypatch.setattr(
        "cascade.app.HistoryDB", lambda: HistoryDB(db_path=str(tmp_path / "h.db"))
    )
    return CascadeTUI(cli_app=None)


def _delta(text):
    return ToolEvent(kind="text_delta", tool_name="", round_num=1,
                     max_rounds=1, text=text)


# --------------------------------------------------------------------------- #
# Stage 4: tool_pending -- announce a tool the moment its name is known, while
# its arguments (for a write, the file body) still stream.
# --------------------------------------------------------------------------- #

def test_stream_round_reports_tool_name_once_before_return():
    """Name in the first fragment, arguments across later ones -> fires once."""
    body = _tool_call_body(
        "c1", "write_file", {"path": "big.py", "content": "x" * 40}
    )
    client = _FakeStreamClient(
        stream_contexts=[_sse_context(body, split="per_char")]
    )
    pending = []
    result = _stream_round(
        client, "http://x", {"model": "m", "messages": []}, {}, None, None, None,
        on_tool_pending=pending.append,
    )
    # Fired exactly once with the name, even though arguments spanned many
    # fragments -- and by return time it has already been reported.
    assert pending == ["write_file"]
    assert result["choices"][0]["message"]["tool_calls"][0]["function"][
        "name"
    ] == "write_file"


def test_stream_round_reports_each_parallel_call_once():
    """Two interleaved calls report once per distinct index, each with its name."""
    body = load_body("two_parallel_calls.json")
    names = [c["function"]["name"]
             for c in body["choices"][0]["message"]["tool_calls"]]
    client = _FakeStreamClient(
        stream_contexts=[_sse_context(body, split="interleaved")]
    )
    pending = []
    _stream_round(
        client, "http://x", {"model": "m", "messages": []}, {}, None, None, None,
        on_tool_pending=pending.append,
    )
    # One announcement per index (not per arguments fragment), in index order.
    assert pending == names


def test_stream_round_headless_no_pending_and_return_unchanged():
    """No listener (on_tool_pending default None): nothing fires, return identical."""
    body = _tool_call_body("c1", "write_file", {"path": "a.py"})
    listened = _FakeStreamClient(stream_contexts=[_sse_context(body)])
    headless = _FakeStreamClient(stream_contexts=[_sse_context(body)])
    seen = []
    with_listener = _stream_round(
        listened, "http://x", {"model": "m", "messages": []}, {}, None, None,
        None, on_tool_pending=seen.append,
    )
    without = _stream_round(
        headless, "http://x", {"model": "m", "messages": []}, {}, None, None, None,
    )
    assert with_listener == without           # return is listener-independent
    assert seen == ["write_file"]             # the listener still saw the name


def test_streamed_tool_round_emits_tool_pending_before_tool_start():
    """End to end: a streamed tool round fires tool_pending, then tool_start."""
    call_body = _tool_call_body("c1", "read_file", {"path": "a.py"})
    final = _text_body(content="Done reading a.py.")
    client = _FakeStreamClient(stream_contexts=[
        _sse_context(call_body, split="per_char"),
        _sse_context(final, split="per_char"),
    ])
    events = []
    calls = []
    text, _log = openai_ask_with_tools(
        client=client, url="http://x/v1/chat/completions", headers={},
        model="deepseek", temperature=0.0, max_tokens=None,
        messages=[{"role": "user", "content": "read a.py"}],
        tools=_tools(calls), system="SYS", max_rounds=3,
        on_tool_event=events.append, stream=True,
    )
    assert calls == ["a.py"]
    kinds = [e.kind for e in events]
    # Exactly one tool_pending for the single streamed call, carrying the name...
    assert kinds.count("tool_pending") == 1
    pend = next(e for e in events if e.kind == "tool_pending")
    assert pend.tool_name == "read_file"
    # ...and it precedes the tool_start that fires when the call executes.
    pend_i = kinds.index("tool_pending")
    start_i = kinds.index("tool_start")
    assert pend_i < start_i


def test_streamed_tool_round_headless_has_no_tool_pending():
    """No listener: the streamed tool round runs but emits no tool_pending."""
    call_body = _tool_call_body("c1", "read_file", {"path": "a.py"})
    final = _text_body(content="Done.")
    client = _FakeStreamClient(stream_contexts=[
        _sse_context(call_body, split="per_char"),
        _sse_context(final, split="per_char"),
    ])
    calls = []
    text, _log = openai_ask_with_tools(
        client=client, url="http://x/v1/chat/completions", headers={},
        model="deepseek", temperature=0.0, max_tokens=None,
        messages=[{"role": "user", "content": "read a.py"}],
        tools=_tools(calls), system="SYS", max_rounds=3,
        on_tool_event=None, stream=True,
    )
    assert calls == ["a.py"]
    assert "Done." in text


def _pending(tool_name):
    return ToolEvent(kind="tool_pending", tool_name=tool_name, round_num=1,
                     max_rounds=1)


@pytest.mark.asyncio
async def test_tool_pending_labels_thinking_and_keeps_narration_open(
    tmp_path, monkeypatch
):
    """tool_pending sets the verb label and does NOT seal an open narration."""
    from cascade.widgets.message import ChatHistory
    from cascade.widgets.stream_message import StreamMessage

    app = await _boot(tmp_path, monkeypatch)
    async with app.run_test(size=(140, 30)) as pilot:
        for _ in range(6):
            await pilot.pause()
        screen = app.screen
        chat = screen.query_one(ChatHistory)
        assert screen._thinking is not None

        # Open a live narration widget with a streamed fragment.
        screen._on_tool_event(_delta("Writing the file now: "))
        assert screen._live_narration is not None
        assert len(chat.query(StreamMessage)) == 1

        # A pending write: the label maps to the friendly verb, and the open
        # narration widget is untouched (pre-tool, not a result).
        screen._on_tool_event(_pending("write_file"))
        await pilot.pause()
        assert screen._thinking._label == "writing file..."
        assert screen._live_narration is not None
        assert len(chat.query(StreamMessage)) == 1

        # An unmapped tool falls back to "preparing <name>".
        screen._on_tool_event(_pending("some_tool"))
        await pilot.pause()
        assert screen._thinking._label == "preparing some_tool..."
        assert screen._live_narration is not None


@pytest.mark.asyncio
async def test_two_text_deltas_then_tool_start_render_one_prose_block(
    tmp_path, monkeypatch
):
    """Two fragments open+append one live widget; tool_start seals it -- one block."""
    from cascade.widgets.message import ChatHistory
    from cascade.widgets.stream_message import StreamMessage

    app = await _boot(tmp_path, monkeypatch)
    async with app.run_test(size=(140, 30)) as pilot:
        for _ in range(6):
            await pilot.pause()
        screen = app.screen
        chat = screen.query_one(ChatHistory)

        screen._on_tool_event(_delta("Hello "))
        screen._on_tool_event(_delta("world."))
        # One live widget is open mid-stream, holding both fragments.
        assert screen._live_narration is not None
        assert len(chat.query(StreamMessage)) == 1

        screen._on_tool_event(ToolEvent(kind="tool_start", tool_name="read_file",
                                        round_num=1, max_rounds=1))
        await pilot.pause()

        # tool_start sealed the narration: still exactly ONE prose block, and the
        # live reference is cleared so the next fragment would open a fresh one.
        assert screen._live_narration is None
        blocks = chat.query(StreamMessage)
        assert len(blocks) == 1, f"expected one prose block, got {len(blocks)}"

        strips = app.screen._compositor.render_strips()
        rendered = "\n".join("".join(s.text for s in strip) for strip in strips)
        assert "Hello world." in rendered
