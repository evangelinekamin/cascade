"""A turn must survive a transient upstream failure, and never act on a
truncated tool call.

Both failures were found by comparing Cascade's loop against pi, hermes,
codex, opencode and crush: every one of them retries transport errors, and
every one of them refuses tool calls from an output-truncated response.
"""

import copy
import json

import httpx
import pytest

from cascade.providers._openai_tools import (
    _RETRY_ATTEMPTS,
    _TRUNCATION_ABORT,
    openai_ask_with_tools,
)
from cascade.providers.base import ToolEvent
from cascade.tools.schema import callable_to_tool_def

# Wrap-up follows the loop's transport flag, so the fake client speaks SSE too,
# serializing the same blocking body the round loop would have received.
from tests.test_stream_tool_assembly import to_sse


def _tools():
    def write_file(path: str, content: str = "") -> str:
        """Write a file."""
        return f"wrote {path}"

    return {"write_file": callable_to_tool_def("write_file", write_file, "write")}


def _read_tools():
    from cascade.tools.schema import callable_to_tool_def

    def read_file(path: str) -> str:
        """Read a file."""
        return "content"

    return {
        "read_file": callable_to_tool_def(
            "read_file", read_file, "read", read_only=True,
        )
    }


def _round(text="", call_id="", tool="", args=None, finish=None):
    message = {"role": "assistant", "content": text}
    if call_id:
        message["tool_calls"] = [{
            "id": call_id, "type": "function",
            "function": {"name": tool, "arguments": json.dumps(args or {})},
        }]
    return {"choices": [{
        "message": message,
        "finish_reason": finish or ("tool_calls" if call_id else "stop"),
    }]}


class _Response:
    def __init__(self, data):
        self._data = data

    def raise_for_status(self):
        return None

    def json(self):
        return self._data


class _StreamCtx:
    """The context manager client.stream() returns, serializing a body as SSE."""

    def __init__(self, body=None, exc=None):
        self._body = body
        self._exc = exc
        self.status_code = 200
        self.headers = {}
        self.closed = False

    def __enter__(self):
        # A queued Exception models a connect failure before any byte streams.
        if self._exc is not None:
            raise self._exc
        return self

    def __exit__(self, exc_type, exc, tb):
        self.closed = True
        return False

    def read(self):
        return b""

    def raise_for_status(self):
        return None

    def close(self):
        self.closed = True

    def iter_lines(self):
        yield from to_sse(self._body, split="whole")


class _Client:
    """Yields queued items; an Exception instance is raised instead of returned.

    Speaks both transports: ``post`` for the blocking round loop, ``stream`` for
    the streamed wrap-up, so one queued body drives whichever the loop uses.
    """

    def __init__(self, items):
        self._items = list(items)
        self.calls = 0

    def post(self, url, json=None, headers=None):
        self.calls += 1
        item = self._items.pop(0)
        if isinstance(item, Exception):
            raise item
        return _Response(item)

    def stream(self, method, url, json=None, headers=None):
        self.calls += 1
        item = self._items.pop(0)
        if isinstance(item, Exception):
            return _StreamCtx(exc=item)
        return _StreamCtx(body=item)


class _RecordingClient(_Client):
    """Captures each request's messages, whichever transport carries it."""

    def __init__(self, items):
        super().__init__(items)
        self.sent = []

    def post(self, url, json=None, headers=None):
        self.sent.append(copy.deepcopy(json["messages"]))
        return super().post(url, json=json, headers=headers)

    def stream(self, method, url, json=None, headers=None):
        self.sent.append(copy.deepcopy(json["messages"]))
        return super().stream(method, url, json=json, headers=headers)


def _call(client, **kw):
    return openai_ask_with_tools(
        client=client, url="http://x/v1/chat/completions", headers={},
        model="deepseek", temperature=0.0, max_tokens=None,
        messages=[{"role": "user", "content": "go"}],
        tools=_tools(), system="SYS", max_rounds=12, **kw,
    )


def _no_wait(monkeypatch):
    monkeypatch.setattr(
        "cascade.providers._openai_tools._sleep_cancellably",
        lambda seconds, check: None,
    )


def _status_error(code):
    request = httpx.Request("POST", "http://x/v1/chat/completions")
    return httpx.HTTPStatusError(
        str(code), request=request, response=httpx.Response(code, request=request),
    )


# -- transient failures ----------------------------------------------------


def test_a_transport_error_no_longer_kills_the_turn(monkeypatch):
    _no_wait(monkeypatch)
    client = _Client([
        httpx.ConnectError("connection reset"),
        _round("recovered"),
    ])
    text, _ = _call(client)
    assert text == "recovered"
    assert client.calls == 2


def test_a_500_is_retried(monkeypatch):
    _no_wait(monkeypatch)
    client = _Client([_status_error(500), _round("recovered")])
    assert _call(client)[0] == "recovered"


def test_retries_are_bounded(monkeypatch):
    _no_wait(monkeypatch)
    client = _Client([_status_error(500)] * (_RETRY_ATTEMPTS + 2))
    with pytest.raises(RuntimeError):
        _call(client)
    assert client.calls == _RETRY_ATTEMPTS


def test_a_400_is_never_retried(monkeypatch):
    """A context overflow returns the same way every time; waiting is waste."""
    _no_wait(monkeypatch)
    client = _Client([_status_error(400), _round("unreachable")])
    with pytest.raises(RuntimeError):
        _call(client)
    assert client.calls == 1


@pytest.mark.parametrize("status", [429, 502, 503])
@pytest.mark.parametrize("stream", [False, True])
def test_transient_status_retries_without_replaying_completed_tools(monkeypatch, status, stream):
    """The same pending round is retried, preserving earlier tool evidence."""
    _no_wait(monkeypatch)
    client = _RecordingClient([
        _round(call_id="write1", tool="write_file", args={"path": "result.txt", "content": "ok"}),
        _status_error(status),
        _round("recovered"),
    ])
    text, log = _call(client, stream=stream)
    assert text == "recovered"
    assert len(log) == 1
    assert client.calls == 3
    assert client.sent[1] == client.sent[2]


def test_a_retry_is_announced(monkeypatch):
    """An invisible wait is indistinguishable from a hang."""
    _no_wait(monkeypatch)
    events: list[ToolEvent] = []
    client = _Client([_status_error(500), _round("ok")])
    _call(client, on_tool_event=events.append)
    notices = [e.text for e in events if e.kind == "notice"]
    assert len(notices) == 1
    assert "retrying" in notices[0] and "HTTP 500" in notices[0]


def test_retry_after_header_is_honoured(monkeypatch):
    slept = []
    monkeypatch.setattr(
        "cascade.providers._openai_tools._sleep_cancellably",
        lambda seconds, check: slept.append(seconds),
    )
    request = httpx.Request("POST", "http://x/v1/chat/completions")
    response = httpx.Response(500, request=request, headers={"retry-after": "7"})
    client = _Client([
        httpx.HTTPStatusError("500", request=request, response=response),
        _round("ok"),
    ])
    _call(client)
    assert slept == [pytest.approx(7.0)]


def test_backoff_is_exponential_without_a_header(monkeypatch):
    slept = []
    monkeypatch.setattr(
        "cascade.providers._openai_tools._sleep_cancellably",
        lambda seconds, check: slept.append(seconds),
    )
    client = _Client([_status_error(500), _status_error(500), _round("ok")])
    _call(client)
    # Jittered, so assert the shape: each wait doubles, and both sit inside the
    # base..base*1.25 spread that keeps concurrent lanes from re-colliding.
    assert len(slept) == 2
    assert slept[1] == pytest.approx(slept[0] * 2)
    assert 1.0 <= slept[0] <= 1.25


# -- truncated tool calls --------------------------------------------------
#
# Each runs on both transports: streaming is the production default, and it
# used to raise on a cut-off batch -- killing the turn -- where blocking
# refused the batch and carried on.

_TRANSPORTS = pytest.mark.parametrize("stream", [False, True], ids=["blocking", "streaming"])

# What a cut at the output limit leaves of a write: a JSON prefix that won't parse.
_CUT_ARGS = '{"path": "a.py", "content": "ha'


def _cut_round(call_id, finish="length"):
    return {"choices": [{
        "message": {"role": "assistant", "content": "writing", "tool_calls": [{
            "id": call_id, "type": "function",
            "function": {"name": "write_file", "arguments": _CUT_ARGS},
        }]},
        "finish_reason": finish,
    }]}


@_TRANSPORTS
def test_a_truncated_tool_call_is_not_executed(stream):
    """The data-loss case: repair can complete a cut-off write into a short file."""
    client = _Client([
        _round("writing", "c1", "write_file",
               {"path": "a.py", "content": "half"}, finish="length"),
        _round("re-issued and done"),
    ])
    text, tool_log = _call(client, stream=stream)
    assert tool_log == []          # nothing ran
    assert text == "re-issued and done"


@_TRANSPORTS
def test_the_model_is_told_to_re_issue_the_truncated_call(stream):
    client = _RecordingClient([
        _round("writing", "c1", "write_file", {"path": "a.py"}, finish="length"),
        _round("done"),
    ])
    _call(client, stream=stream)
    tool_messages = [m for m in client.sent[-1] if m.get("role") == "tool"]
    assert len(tool_messages) == 1
    assert "output token limit" in tool_messages[0]["content"]
    assert "NOT" in tool_messages[0]["content"]
    assert tool_messages[0]["tool_call_id"] == "c1"


@_TRANSPORTS
def test_repeated_truncation_stops_instead_of_looping(stream):
    """A max_tokens too small for the work would otherwise re-issue forever."""
    client = _Client([
        _round("writing", f"c{i}", "write_file", {"path": "a.py"}, finish="length")
        for i in range(_TRUNCATION_ABORT + 2)
    ])
    text, tool_log = _call(client, stream=stream)
    assert tool_log == []
    assert "token limit" in text and "handing off" in text
    assert client.calls == _TRUNCATION_ABORT


@_TRANSPORTS
@pytest.mark.parametrize("content", ["", "I will update the parser"])
def test_output_limit_without_tool_calls_reports_limit_without_narration_retry(stream, content):
    body = _round(content, finish="length")
    body["usage"] = {"prompt_tokens": 100, "completion_tokens": 512}
    client = _Client([body])
    usage = []
    text, tool_log = _call(client, stream=stream, on_usage=usage.append)
    assert "output token limit" in text and "max_tokens" in text
    assert "described the edit" not in text
    assert client.calls == 1 and tool_log == []
    assert usage[-1].output == 512


@_TRANSPORTS
def test_a_refused_call_is_replayed_with_valid_json_arguments(stream):
    """A strict upstream rejects a replayed tool_call whose arguments don't parse.

    Anthropic models behind OpenRouter do, and the cut-off prefix never parses.
    The call keeps its id so the refusal still pairs with it.
    """
    client = _RecordingClient([_cut_round("c1"), _round("re-issued and done")])
    text, tool_log = _call(client, stream=stream)
    assert (text, tool_log) == ("re-issued and done", [])
    replayed = [c for m in client.sent[1] for c in m.get("tool_calls") or ()]
    assert [c["id"] for c in replayed] == ["c1"]
    for call in replayed:
        json.loads(call["function"]["arguments"])


@_TRANSPORTS
def test_a_content_filtered_tool_call_ends_the_turn_unexecuted(stream):
    """The filter cut the response, so the batch is as partial as a length cut.

    Unlike a length cut there is nothing for the model to fix by re-issuing:
    the same content trips the same filter. So the turn ends, plainly.
    """
    client = _Client([
        _round("writing", "c1", "write_file",
               {"path": "a.py", "content": "half"}, finish="content_filter"),
        _round("unreachable"),
    ])
    text, tool_log = _call(client, stream=stream)
    assert tool_log == []
    assert "content filter" in text
    assert client.calls == 1


@_TRANSPORTS
def test_a_complete_tool_call_still_runs(stream):
    """The guard must not fire on an ordinary finished round."""
    client = _Client([
        _round("writing", "c1", "write_file", {"path": "a.py", "content": "x"}),
        _round("done"),
    ])
    text, tool_log = _call(client, stream=stream)
    assert [entry["tool"] for entry in tool_log] == ["write_file"]
    assert text == "done"


# -- the Anthropic lane ----------------------------------------------------


def _claude_provider(base_url=None):
    from cascade.providers.claude import ClaudeProvider
    from cascade.providers.base import ProviderConfig

    return ClaudeProvider(ProviderConfig(
        api_key="k", model="claude-opus-5", base_url=base_url,
    ))


def _anthropic_round(text, stop_reason, tool_use=True):
    content = [{"type": "text", "text": text}]
    if tool_use:
        content.append({
            "type": "tool_use", "id": "t1", "name": "write_file",
            "input": {"path": "a.py", "content": "half"},
        })
    return {"content": content, "stop_reason": stop_reason, "usage": {}}


def test_real_anthropic_refuses_a_truncated_tool_use(monkeypatch):
    prov = _claude_provider()
    client = _Client([
        _anthropic_round("writing", "max_tokens"),
        {"content": [{"type": "text", "text": "re-issued"}],
         "stop_reason": "end_turn", "usage": {}},
    ])
    monkeypatch.setattr(prov, "client", client)
    text, tool_log = prov.ask_with_tools(
        [{"role": "user", "content": "go"}], _tools(), max_rounds=6,
    )
    assert tool_log == []
    assert text == "re-issued"


def test_a_compat_endpoint_still_runs_its_tool_use(monkeypatch):
    """z.ai/GLM and Moonshot mislabel a COMPLETE response as max_tokens."""
    prov = _claude_provider(base_url="https://api.z.ai/api/anthropic/v1")
    client = _Client([
        _anthropic_round("writing", "max_tokens"),
        {"content": [{"type": "text", "text": "done"}],
         "stop_reason": "end_turn", "usage": {}},
    ])
    monkeypatch.setattr(prov, "client", client)
    _text, tool_log = prov.ask_with_tools(
        [{"role": "user", "content": "go"}], _tools(), max_rounds=6,
    )
    assert [e["tool"] for e in tool_log] == ["write_file"]


def test_the_anthropic_loop_no_longer_ends_silently(monkeypatch):
    """Exhaustion used to return "" -- an empty bubble with no explanation."""
    prov = _claude_provider()
    client = _Client([_anthropic_round("working", "tool_use") for _ in range(4)])
    monkeypatch.setattr(prov, "client", client)
    text, _ = prov.ask_with_tools(
        [{"role": "user", "content": "go"}], _tools(), max_rounds=3,
    )
    assert "Paused after 3 tool steps" in text


def test_the_anthropic_lane_retries_an_overload(monkeypatch):
    """529 overloaded_error is how a long Opus turn most often dies.

    This lane has no same-provider model fallback to absorb it, so unlike the
    OpenRouter lane it must retry the status itself.
    """
    prov = _claude_provider()
    monkeypatch.setattr(
        "cascade.providers._openai_tools._sleep_cancellably",
        lambda seconds, check: None,
    )
    client = _Client([
        _status_error(529),
        {"content": [{"type": "text", "text": "recovered"}],
         "stop_reason": "end_turn", "usage": {}},
    ])
    monkeypatch.setattr(prov, "client", client)
    text, _ = prov.ask_with_tools(
        [{"role": "user", "content": "go"}], _tools(), max_rounds=4,
    )
    assert text == "recovered"
    assert client.calls == 2


def test_the_anthropic_lane_still_fails_a_400(monkeypatch):
    prov = _claude_provider()
    monkeypatch.setattr(
        "cascade.providers._openai_tools._sleep_cancellably",
        lambda seconds, check: None,
    )
    client = _Client([_status_error(400), {"content": [], "usage": {}}])
    monkeypatch.setattr(prov, "client", client)
    with pytest.raises(RuntimeError):
        prov.ask_with_tools([{"role": "user", "content": "go"}], _tools(), max_rounds=4)
    assert client.calls == 1


# -- read de-duplication polarity ------------------------------------------


def test_a_file_changed_outside_cascade_is_re_read_not_stubbed():
    """The polarity bug: the model must never be handed content that is gone.

    Nothing Cascade does invalidates the dedup here -- the file changes under
    it, the way a user edit, a git checkout, a formatter or a test run would.
    """
    from cascade.tools.schema import callable_to_tool_def

    versions = iter(["ORIGINAL " + "x" * 3000, "CHANGED " + "y" * 3000])

    def read_file(path: str) -> str:
        """Read a file."""
        return next(versions)

    tools = {
        "read_file": callable_to_tool_def(
            "read_file", read_file, "read", read_only=True,
        )
    }
    client = _Client([
        _round("first look", "c1", "read_file", {"path": "a.py"}),
        _round("second look", "c2", "read_file", {"path": "a.py"}),
        _round("done"),
    ])
    _text, tool_log = openai_ask_with_tools(
        client=client, url="http://x/v1/chat/completions", headers={},
        model="deepseek", temperature=0.0, max_tokens=None,
        messages=[{"role": "user", "content": "go"}],
        tools=tools, system="SYS", max_rounds=6,
    )
    # Results are envelope-wrapped ({"result": ...}), so match on content.
    assert "CHANGED" in tool_log[1]["output"], (
        "the repeat read must return the file as it is NOW"
    )
    assert "ORIGINAL" not in tool_log[1]["output"]


def test_the_retired_copy_does_not_double_the_context():
    """Superseding is what pays for always re-reading."""
    from cascade.tools.schema import callable_to_tool_def

    def read_file(path: str) -> str:
        """Read a file."""
        return "z" * 5000

    tools = {
        "read_file": callable_to_tool_def(
            "read_file", read_file, "read", read_only=True,
        )
    }

    captured = {}

    class _Recording(_Client):
        def post(self, url, json=None, headers=None):
            captured["messages"] = [dict(m) for m in json["messages"]]
            return super().post(url, json=json, headers=headers)

    client = _Recording([
        _round("a", "c1", "read_file", {"path": "a.py"}),
        _round("b", "c2", "read_file", {"path": "a.py"}),
        _round("c", "c3", "read_file", {"path": "a.py"}),
        _round("done"),
    ])
    openai_ask_with_tools(
        client=client, url="http://x/v1/chat/completions", headers={},
        model="deepseek", temperature=0.0, max_tokens=None,
        messages=[{"role": "user", "content": "go"}],
        tools=tools, system="SYS", max_rounds=8,
    )
    bodies = [
        m for m in captured["messages"]
        if m.get("role") == "tool" and len(m.get("content") or "") > 1000
    ]
    assert len(bodies) == 1, "three reads of one path must leave one full body"


# -- how a turn ends -------------------------------------------------------


def test_an_exhausted_turn_ends_with_a_real_answer():
    """The '[Paused after N tool steps]' dead-end is what forced re-prompting.

    A bracket note says work happened but not what, so the only way to find
    out is another message -- which re-sends the whole context.
    """
    client = _Client(
        [_round("working", f"c{i}", "read_file", {"path": f"{i}.py"}) for i in range(3)]
        + [_round("I rewrote src/index.ts and the suite passes. Remaining: docs.")]
    )
    text, _ = openai_ask_with_tools(
        client=client, url="http://x/v1/chat/completions", headers={},
        model="deepseek", temperature=0.0, max_tokens=None,
        messages=[{"role": "user", "content": "go"}],
        tools=_read_tools(), system="SYS", max_rounds=3,
    )
    assert "I rewrote src/index.ts" in text
    assert "Paused after" not in text  # a real close-out needs no dead-end note


def test_the_wrap_up_call_withholds_tools():
    """It must not be able to start work it has no budget to finish."""
    captured = {}

    class _Recording(_Client):
        # Wrap-up follows the loop's transport; these calls run blocking
        # (stream defaults off here), so capture the payload handed to post().
        def post(self, url, json=None, headers=None):
            captured["last"] = json
            return super().post(url, json=json, headers=headers)

    client = _Recording(
        [_round("working", "c0", "read_file", {"path": "a.py"})]
        + [_round("summary")]
    )
    openai_ask_with_tools(
        client=client, url="http://x/v1/chat/completions", headers={},
        model="deepseek", temperature=0.0, max_tokens=None,
        messages=[{"role": "user", "content": "go"}],
        tools=_read_tools(), system="SYS", max_rounds=1,
    )
    assert "tools" not in captured["last"]
    assert "Do not call any more tools" in captured["last"]["messages"][-1]["content"]


def test_a_failed_wrap_up_still_reports_the_pause():
    """A failed summary must not also lose the turn."""
    client = _Client(
        [_round("working", "c0", "read_file", {"path": "a.py"})]
        + [httpx.ConnectError("gone")] * 5
    )
    text, _ = openai_ask_with_tools(
        client=client, url="http://x/v1/chat/completions", headers={},
        model="deepseek", temperature=0.0, max_tokens=None,
        messages=[{"role": "user", "content": "go"}],
        tools=_read_tools(), system="SYS", max_rounds=1,
    )
    assert "Paused after 1 tool steps" in text


def test_no_wrap_up_when_the_model_already_answered():
    """An ordinary finished turn must not pay for an extra request."""
    client = _Client([
        _round("reading", "c0", "read_file", {"path": "a.py"}),
        _round("all done"),
    ])
    text, _ = openai_ask_with_tools(
        client=client, url="http://x/v1/chat/completions", headers={},
        model="deepseek", temperature=0.0, max_tokens=None,
        messages=[{"role": "user", "content": "go"}],
        tools=_read_tools(), system="SYS", max_rounds=8,
    )
    assert text == "all done"
    assert client.calls == 2


@_TRANSPORTS
def test_cancelled_wrap_up_keeps_usage_and_reasoning_policy(stream):
    from cascade.swarm.lifecycle import RunCancelled
    body = _round("editing", "one", "write_file", {"path":"a.py"})
    body["usage"] = {"prompt_tokens":100,"completion_tokens":40,"cost":0.01}
    client = _RecordingClient([body, RunCancelled("deadline")])
    usages=[]
    with pytest.raises(RunCancelled):
        openai_ask_with_tools(client=client,url="http://x",headers={},model="mimo",
            temperature=0,max_tokens=8192,messages=[{"role":"user","content":"edit"}],
            tools=_tools(),max_rounds=1,stream=stream,on_usage=usages.append,
            extra_payload={"reasoning":{"enabled":False}})
    assert usages[-1].output==40 and usages[-1].cost==.01
    # RecordingClient saves messages only; a dedicated payload capture checks
    # wrap-up settings in the model-settings tests.
