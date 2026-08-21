"""Three provider-layer improvements to the OpenAI-family tool loop.

1. ``_strip_stale_reasoning`` -- a reasoning model's raw assistant message
   carries its thinking; re-POSTing every prior round's is quadratic, induces
   reasoning, and decays the prefix cache. Only the most recent round's is kept.
2. ``CacheProbe`` wiring -- a prefix-cache collapse is attributed to whatever
   request component changed, on both the blocking and streaming round paths.
3. ``last_rounds`` -- the number of tool-loop rounds a turn took, exposed for
   the turn-count cost metric.
"""

import json
from contextlib import contextmanager

from cascade.context.cache_probe import CacheProbe
from cascade.providers._openai_tools import (
    _strip_stale_reasoning,
    openai_ask_with_tools,
)
from cascade.tools.schema import callable_to_tool_def


# --------------------------------------------------------------------------- #
# Fakes: a blocking client and a streaming client over the same response shape
# --------------------------------------------------------------------------- #


class _FakeResponse:
    def __init__(self, data: dict):
        self._data = data

    def raise_for_status(self):
        return None

    def json(self):
        return self._data


class _FakeClient:
    def __init__(self, responses: list[dict]):
        self._responses = list(responses)
        self.payloads: list[dict] = []

    def post(self, url, json=None, headers=None):
        self.payloads.append(json)
        return _FakeResponse(self._responses.pop(0))


class _StreamHandle:
    def __init__(self, lines: list[str]):
        self._lines = lines
        self.status_code = 200
        self.headers = {}

    def iter_lines(self):
        yield from self._lines

    def read(self):
        return b""

    def raise_for_status(self):
        return None


class _FakeStreamClient:
    """Serves each blocking response body as an SSE stream of ``data:`` lines."""

    def __init__(self, responses: list[dict]):
        self._responses = list(responses)
        self.payloads: list[dict] = []

    @contextmanager
    def stream(self, method, url, json=None, headers=None):
        self.payloads.append(json)
        yield _StreamHandle(_to_sse(self._responses.pop(0)))


def _to_sse(body: dict) -> list[str]:
    """Turn a blocking chat-completion body into streamed ``data:`` lines."""
    choice = body["choices"][0]
    message = choice["message"]
    lines: list[str] = []
    if message.get("content"):
        lines.append(
            "data: "
            + json.dumps({"id": "g1", "choices": [
                {"index": 0, "delta": {"content": message["content"]},
                 "finish_reason": None}]})
        )
    for i, call in enumerate(message.get("tool_calls") or []):
        lines.append("data: " + json.dumps({"choices": [
            {"index": 0, "delta": {"tool_calls": [
                {"index": i, "id": call["id"], "type": "function",
                 "function": {"name": call["function"]["name"],
                              "arguments": call["function"]["arguments"]}}]},
             "finish_reason": None}]}))
    lines.append("data: " + json.dumps({"choices": [
        {"index": 0, "delta": {}, "finish_reason": choice["finish_reason"]}]}))
    if body.get("usage"):
        lines.append("data: " + json.dumps({"choices": [], "usage": body["usage"]}))
    lines.append("data: [DONE]")
    return lines


def _final(text: str, *, cached: int | None = None) -> dict:
    body: dict = {
        "choices": [{"message": {"role": "assistant", "content": text,
                                 "tool_calls": []}, "finish_reason": "stop"}]
    }
    if cached is not None:
        body["usage"] = {
            "prompt_tokens": 100 + cached,
            "completion_tokens": 5,
            "prompt_tokens_details": {"cached_tokens": cached},
        }
    return body


def _tool_call(call_id: str, name: str, args: dict, *, reasoning: str = "") -> dict:
    message: dict = {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"id": call_id, "type": "function",
                        "function": {"name": name, "arguments": json.dumps(args)}}],
    }
    if reasoning:
        message["reasoning_content"] = reasoning
    return {"choices": [{"message": message, "finish_reason": "tool_calls"}]}


def _read_tools(reworded: bool = False) -> dict:
    if reworded:
        def read_file(path: str) -> str:
            """Reads a file from disk, returning its full text."""
            return "content"
    else:
        def read_file(path: str) -> str:
            """Read a file."""
            return "content"

    return {"read_file": callable_to_tool_def(
        "read_file", read_file, "read", read_only=True)}


def _run(client, tools, *, responses_len=None, max_rounds=6, **kwargs):
    return openai_ask_with_tools(
        client=client,
        url="http://x/v1/chat/completions",
        headers={},
        model="qwen",
        temperature=0.0,
        max_tokens=None,
        messages=[{"role": "user", "content": "go"}],
        tools=tools,
        system="SYS",
        max_rounds=max_rounds,
        context_window=1_000_000,
        **kwargs,
    )


# --------------------------------------------------------------------------- #
# Fix 1: strip stale reasoning
# --------------------------------------------------------------------------- #


def test_strip_keeps_last_reasoning_and_drops_older():
    msgs = [
        {"role": "user", "content": "go"},
        {"role": "assistant", "content": "a", "reasoning_content": "R0",
         "tool_calls": [{"id": "c1"}]},
        {"role": "tool", "tool_call_id": "c1", "content": "r1"},
        {"role": "assistant", "content": "b", "reasoning": "R1"},
    ]
    out = _strip_stale_reasoning(msgs, keep_recent=1)
    # Older assistant lost reasoning; its content and tool_calls are untouched.
    assert "reasoning_content" not in out[1]
    assert out[1]["content"] == "a"
    assert out[1]["tool_calls"] == [{"id": "c1"}]
    # Most recent assistant keeps its reasoning.
    assert out[3]["reasoning"] == "R1"
    # Non-assistant messages are passed through by identity.
    assert out[0] is msgs[0]
    assert out[2] is msgs[2]


def test_strip_is_noop_without_stale_reasoning():
    msgs = [
        {"role": "user", "content": "go"},
        {"role": "assistant", "content": "b", "reasoning": "R1"},
    ]
    # Only one assistant -> nothing older to strip -> same list object back.
    assert _strip_stale_reasoning(msgs, keep_recent=1) is msgs


def test_strip_does_not_mutate_input():
    msgs = [
        {"role": "assistant", "content": "a", "reasoning_content": "R0"},
        {"role": "assistant", "content": "b", "reasoning_content": "R1"},
    ]
    _strip_stale_reasoning(msgs, keep_recent=1)
    assert msgs[0]["reasoning_content"] == "R0"  # caller's dict intact


def test_loop_strips_reasoning_from_older_rounds_only():
    responses = [
        _tool_call("c1", "read_file", {"path": "a.py"}, reasoning="R0"),
        _tool_call("c2", "read_file", {"path": "b.py"}, reasoning="R1"),
        _final("done"),
    ]
    client = _FakeClient(responses)
    text, _log = _run(client, _read_tools())
    assert text == "done"

    # The third request (round 2) carries both prior assistant messages.
    sent = client.payloads[2]["messages"]
    assistants = [m for m in sent if m.get("role") == "assistant"]
    assert len(assistants) == 2
    # Oldest round's reasoning stripped; its tool_calls and content untouched.
    assert "reasoning_content" not in assistants[0]
    assert assistants[0]["tool_calls"][0]["id"] == "c1"
    # Most recent round's reasoning retained for working continuity.
    assert assistants[1]["reasoning_content"] == "R1"


# --------------------------------------------------------------------------- #
# Fix 2: CacheProbe wiring (blocking + streaming)
# --------------------------------------------------------------------------- #


def _notices(events):
    return [e.text for e in events if e.kind == "notice"]


def test_cache_break_is_attributed_on_the_blocking_path():
    probe = CacheProbe()
    # Turn 1: healthy read of 50k cached tokens seeds the probe.
    events1: list = []
    _run(_FakeClient([_final("ok", cached=50_000)]), _read_tools(),
         on_tool_event=events1.append, cache_probe=probe)
    assert _notices(events1) == []  # first turn cannot break anything

    # Turn 2: a reworded tool description collapses the cache to 0.
    events2: list = []
    _run(_FakeClient([_final("ok", cached=0)]), _read_tools(reworded=True),
         on_tool_event=events2.append, cache_probe=probe)
    notices = _notices(events2)
    assert len(notices) == 1, notices
    assert "tool schemas/descriptions" in notices[0]
    assert "50,000" in notices[0]


def test_cache_break_is_attributed_on_the_streaming_path():
    probe = CacheProbe()
    events1: list = []
    _run(_FakeStreamClient([_final("ok", cached=50_000)]), _read_tools(),
         on_tool_event=events1.append, cache_probe=probe, stream=True)
    assert _notices(events1) == []

    events2: list = []
    _run(_FakeStreamClient([_final("ok", cached=0)]), _read_tools(reworded=True),
         on_tool_event=events2.append, cache_probe=probe, stream=True)
    notices = _notices(events2)
    assert len(notices) == 1, notices
    assert "tool schemas/descriptions" in notices[0]


def test_no_notice_on_a_healthy_growing_cache():
    probe = CacheProbe()
    for cached in (20_000, 40_000, 60_000):
        events: list = []
        _run(_FakeClient([_final("ok", cached=cached)]), _read_tools(),
             on_tool_event=events.append, cache_probe=probe)
        assert _notices(events) == []


# --------------------------------------------------------------------------- #
# Fix 3: last_rounds exposure
# --------------------------------------------------------------------------- #


def test_on_rounds_reports_the_number_of_tool_rounds():
    seen: dict = {}
    responses = [
        _tool_call("c1", "read_file", {"path": "a.py"}),
        _tool_call("c2", "read_file", {"path": "b.py"}),
        _final("done"),
    ]
    _run(_FakeClient(responses), _read_tools(),
         on_rounds=lambda n: seen.update(rounds=n))
    # Two tool rounds plus the final answering round = 3.
    assert seen["rounds"] == 3


def test_on_rounds_reports_one_for_an_immediate_answer():
    seen: dict = {}
    _run(_FakeClient([_final("done")]), _read_tools(),
         on_rounds=lambda n: seen.update(rounds=n))
    assert seen["rounds"] == 1


def test_provider_exposes_last_rounds():
    from cascade.providers.base import ProviderConfig
    from cascade.providers.openai_compatible import OpenAICompatibleProvider

    prov = OpenAICompatibleProvider(ProviderConfig(api_key="", model="qwen"))
    responses = [
        _tool_call("c1", "read_file", {"path": "a.py"}),
        _final("done"),
    ]
    # The provider's default tool loop streams, so serve SSE.
    prov.client = _FakeStreamClient(responses)
    prov.ask_with_tools([{"role": "user", "content": "go"}], _read_tools())
    assert prov.last_rounds == 2
