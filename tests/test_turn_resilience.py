"""A turn must survive a transient upstream failure, and never act on a
truncated tool call.

Both failures were found by comparing Cascade's loop against pi, hermes,
codex, opencode and crush: every one of them retries transport errors, and
every one of them refuses tool calls from an output-truncated response.
"""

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


def _tools():
    def write_file(path: str, content: str = "") -> str:
        """Write a file."""
        return f"wrote {path}"

    return {"write_file": callable_to_tool_def("write_file", write_file, "write")}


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


class _Client:
    """Yields queued items; an Exception instance is raised instead of returned."""

    def __init__(self, items):
        self._items = list(items)
        self.calls = 0

    def post(self, url, json=None, headers=None):
        self.calls += 1
        item = self._items.pop(0)
        if isinstance(item, Exception):
            raise item
        return _Response(item)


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


def test_503_is_left_to_the_model_fallback(monkeypatch):
    """Switching models beats sleeping, and two remedies must not race."""
    _no_wait(monkeypatch)
    client = _Client([_status_error(503), _round("unreachable")])
    with pytest.raises(RuntimeError):
        _call(client)
    assert client.calls == 1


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
    assert slept == [1.0, 2.0]


# -- truncated tool calls --------------------------------------------------


def test_a_truncated_tool_call_is_not_executed():
    """The data-loss case: repair can complete a cut-off write into a short file."""
    client = _Client([
        _round("writing", "c1", "write_file",
               {"path": "a.py", "content": "half"}, finish="length"),
        _round("re-issued and done"),
    ])
    text, tool_log = _call(client)
    assert tool_log == []          # nothing ran
    assert text == "re-issued and done"


def test_the_model_is_told_to_re_issue_the_truncated_call():
    captured = {}

    class _Recording(_Client):
        def post(self, url, json=None, headers=None):
            captured["messages"] = [dict(m) for m in json["messages"]]
            return super().post(url, json=json, headers=headers)

    client = _Recording([
        _round("writing", "c1", "write_file", {"path": "a.py"}, finish="length"),
        _round("done"),
    ])
    _call(client)
    tool_messages = [m for m in captured["messages"] if m.get("role") == "tool"]
    assert len(tool_messages) == 1
    assert "output token limit" in tool_messages[0]["content"]
    assert "NOT" in tool_messages[0]["content"]
    assert tool_messages[0]["tool_call_id"] == "c1"


def test_repeated_truncation_stops_instead_of_looping():
    """A max_tokens too small for the work would otherwise re-issue forever."""
    client = _Client([
        _round("writing", f"c{i}", "write_file", {"path": "a.py"}, finish="length")
        for i in range(_TRUNCATION_ABORT + 2)
    ])
    text, tool_log = _call(client)
    assert tool_log == []
    assert "token limit" in text and "handing off" in text
    assert client.calls == _TRUNCATION_ABORT


def test_a_complete_tool_call_still_runs():
    """The guard must not fire on an ordinary finished round."""
    client = _Client([
        _round("writing", "c1", "write_file", {"path": "a.py", "content": "x"}),
        _round("done"),
    ])
    text, tool_log = _call(client)
    assert [entry["tool"] for entry in tool_log] == ["write_file"]
    assert text == "done"
