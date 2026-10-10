"""Stage 3 differential test: the streaming and blocking transports agree.

Golden invariant -- **transport equivalence**: for any generation, driving
``openai_ask_with_tools`` with a fake STREAMING client fed the SSE serialization
of a response produces byte-identical ``(final_text, tool_log)`` AND an identical
captured payload SEQUENCE to driving it with a fake BLOCKING client fed the same
response as one JSON body.

The payload-sequence half is the load-bearing one: it is what proves host
pinning (``session_id`` stable across rounds), OpenRouter ``provider`` prefs,
Anthropic ``cache_control`` breakpoints and the compaction/dedup bookkeeping all
survive the switch to SSE, without a separate test per concern. Two differences
are expected and normalized away, because they are documented contracts rather
than regressions:

  * ``stream``/``stream_options`` -- the only keys ``_stream_round`` adds, to a
    COPY of the payload; and
  * a pure tool-call assistant message carries ``content: null`` on the wire
    (the accumulator's honest form) where the blocking body carried ``""``.
    Downstream both coerce with ``... or ""``, so they are interchangeable.

The strict runs drive the loop headless (``on_tool_event is None``): that is the
CRITICAL INVARIANT -- swarm workers, recon, agents/runner and the CLI must get a
return bit-identical to the blocking path, because nothing is published so no
delta ever fires. A second pass adds a listener to prove that when deltas DO
stream, ``carry`` still drains and the return is unchanged (no double render).
"""

import copy
import json

import pytest

from cascade.providers._openai_tools import openai_ask_with_tools
from cascade.tools.schema import callable_to_tool_def

# Reuse the Stage 2 corpus serializer so one body replays as any fragmentation.
from tests.test_stream_tool_assembly import to_sse


# --------------------------------------------------------------------------- #
# Fakes: a blocking client (.post) and a streaming client (.stream), each
# capturing every request payload by deep copy (the loop mutates one
# api_messages list in place, so a by-reference capture would show only the
# final state on every round).
# --------------------------------------------------------------------------- #

class _FakeBlockingResponse:
    def __init__(self, data):
        self._data = data

    def raise_for_status(self):
        return None

    def json(self):
        return self._data


class _FakeBlockingClient:
    def __init__(self, responses):
        self._responses = list(responses)
        self.payloads = []

    def post(self, url, json=None, headers=None):
        self.payloads.append(copy.deepcopy(json))
        return _FakeBlockingResponse(self._responses.pop(0))


class _FakeStreamContext:
    """The duck type client.stream() returns: a context manager over SSE lines."""

    def __init__(self, lines):
        self._lines = list(lines)
        self.status_code = 200
        self.headers = {}
        self.closed = False

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False

    def read(self):
        return b""

    def raise_for_status(self):
        return None

    def close(self):
        self.closed = True

    def iter_lines(self):
        yield from self._lines


class _FakeStreamClient:
    """Serialize each queued response body to SSE under one fragmentation split."""

    def __init__(self, responses, split):
        self._responses = list(responses)
        self._split = split
        self.payloads = []

    def stream(self, method, url, json=None, headers=None):
        self.payloads.append(copy.deepcopy(json))
        body = self._responses.pop(0)
        return _FakeStreamContext(to_sse(body, split=self._split))


# --------------------------------------------------------------------------- #
# Response builders (mirror the blocking fixtures used across the loop tests)
# --------------------------------------------------------------------------- #

def _tool_call(call_id, name, args, *, content="", finish="tool_calls"):
    return {"choices": [{"message": {
        "role": "assistant", "content": content,
        "tool_calls": [{"id": call_id, "type": "function",
                        "function": {"name": name, "arguments": json.dumps(args)}}]},
        "finish_reason": finish}]}


def _parallel_calls(calls, *, content=""):
    tool_calls = [
        {"id": cid, "type": "function",
         "function": {"name": name, "arguments": json.dumps(args)}}
        for cid, name, args in calls
    ]
    return {"choices": [{"message": {
        "role": "assistant", "content": content, "tool_calls": tool_calls},
        "finish_reason": "tool_calls"}]}


def _final(text):
    return {"choices": [{"message": {"content": text, "tool_calls": []},
                         "finish_reason": "stop"}]}


def _cut_batch(*, finish="length", content=""):
    """A complete call beside one cut off mid-arguments, as an output limit leaves it.

    The cut call's arguments are a JSON prefix that does not parse; the SSE
    serializer fragments it like any other string.
    """
    return {"choices": [{"message": {
        "role": "assistant", "content": content,
        "tool_calls": [
            {"id": "c1", "type": "function",
             "function": {"name": "read_file", "arguments": json.dumps({"path": "a.py"})}},
            {"id": "c2", "type": "function",
             "function": {"name": "read_file", "arguments": '{"path": "src/deep/mod'}},
        ]},
        "finish_reason": finish}]}


def _read_tools(calls):
    def read_file(path: str) -> str:
        """Read a file from the workspace."""
        calls.append(path)
        return "FILECONTENT " + "X" * 20000

    return {"read_file": callable_to_tool_def(
        "read_file", read_file, "read", read_only=True)}


# --------------------------------------------------------------------------- #
# Normalization + the differential driver
# --------------------------------------------------------------------------- #

def _norm_payloads(payloads):
    """Drop the two documented transport-only differences before comparing.

    ``stream``/``stream_options`` are the sole keys the streaming transport adds;
    a pure tool-call assistant message is ``content: null`` streamed vs ``""``
    blocking. Everything else -- messages, tools, temperature, provider prefs,
    session_id, cache_control markers -- must match byte for byte.
    """
    out = []
    for payload in payloads:
        clean = {k: v for k, v in payload.items()
                 if k not in ("stream", "stream_options")}
        messages = clean.get("messages")
        if isinstance(messages, list):
            clean["messages"] = [
                {**m, "content": "" if m.get("content") is None else m["content"]}
                if isinstance(m, dict) else m
                for m in messages
            ]
        out.append(clean)
    return out


def _run(responses, tools, *, on_tool_event=None, stream, split, **kwargs):
    client = (_FakeStreamClient(responses, split) if stream
              else _FakeBlockingClient(responses))
    result = openai_ask_with_tools(
        client=client,
        url="http://x/v1/chat/completions",
        headers={},
        model=kwargs.pop("model", "qwen"),
        temperature=0.0,
        max_tokens=None,
        messages=[{"role": "user", "content": "do the task"}],
        tools=tools,
        system="SYS",
        max_rounds=kwargs.pop("max_rounds", 8),
        on_tool_event=on_tool_event,
        provider_preferences={"order": ["HostA"], "allow_fallbacks": False},
        session_id="sess-abc",
        stream=stream,
        **kwargs,
    )
    return result, client.payloads


def assert_transport_equivalent(make_responses, make_tools, *, split,
                                model="qwen", max_rounds=8, **kwargs):
    """Drive one scenario both ways headless and assert full equivalence.

    Fresh responses/tools per run: the response list is consumed by ``pop`` and
    the tool closures record their calls, so a shared instance would leak state
    between the two transports.
    """
    blk_calls, str_calls = [], []
    (blk_text, blk_log), blk_payloads = _run(
        make_responses(), make_tools(blk_calls),
        stream=False, split=split, model=model, max_rounds=max_rounds, **kwargs)
    (str_text, str_log), str_payloads = _run(
        make_responses(), make_tools(str_calls),
        stream=True, split=split, model=model, max_rounds=max_rounds, **kwargs)

    assert str_text == blk_text, "final_text diverged between transports"
    assert str_log == blk_log, "tool_log diverged between transports"
    assert str_calls == blk_calls, "tool side effects diverged between transports"
    assert _norm_payloads(str_payloads) == _norm_payloads(blk_payloads), (
        "captured payload SEQUENCE diverged -- pinning/prefs/cache/compaction "
        "did not survive the transport switch"
    )
    return blk_text, blk_log, blk_payloads


# --------------------------------------------------------------------------- #
# The representative scenario matrix, each run under BOTH transports
# --------------------------------------------------------------------------- #

def _sc_text_only():
    return [_final("The entry point is repl.py.")]


def _sc_single_then_final():
    return [_tool_call("c1", "read_file", {"path": "a.py"}), _final("done")]


def _sc_multi_round():
    return [
        _tool_call("c1", "read_file", {"path": "a.py"}),
        _tool_call("c2", "read_file", {"path": "b.py"}),
        _tool_call("c3", "read_file", {"path": "c.py"}),
        _final("summarized all three"),
    ]


def _sc_parallel():
    return [
        _parallel_calls([("c1", "read_file", {"path": "a.py"}),
                         ("c2", "read_file", {"path": "b.py"})]),
        _final("read both in parallel"),
    ]


def _sc_content_and_call():
    return [
        _tool_call("c1", "read_file", {"path": "a.py"},
                   content="Let me read that file first."),
        _final("done reading"),
    ]


def _sc_narration_bounce():
    # A text-only round that reads as an intended-but-untaken action gets bounced
    # once (nudge appended), then the model actually finishes. deepseek is
    # registry-flagged for narration nudging.
    return [
        _final("I'll now read the config and fix it."),
        _final("Fixed the config."),
    ]


def _sc_length_then_reissue():
    # The whole cut-off batch is refused (the complete call too) and replayed;
    # the model re-issues both and they run.
    return [
        _cut_batch(content="Reading both modules."),
        _parallel_calls([("c3", "read_file", {"path": "a.py"}),
                         ("c4", "read_file", {"path": "src/deep/mod.py"})]),
        _final("read both after the re-issue"),
    ]


def _sc_length_streak():
    # Cut off every time: refused twice, then handed off on the third.
    return [_cut_batch() for _ in range(5)]


def _sc_content_filter():
    return [_cut_batch(finish="content_filter", content="Reading both modules."),
            _final("unreachable")]


SCENARIOS = {
    "text_only": dict(make_responses=_sc_text_only, split="whole"),
    "length_then_reissue": dict(make_responses=_sc_length_then_reissue, split="adversarial"),
    "length_streak": dict(make_responses=_sc_length_streak, split="per_char"),
    "content_filter": dict(make_responses=_sc_content_filter, split="whole"),
    "single_then_final": dict(make_responses=_sc_single_then_final, split="per_char"),
    "multi_round": dict(make_responses=_sc_multi_round, split="per_char"),
    "parallel": dict(make_responses=_sc_parallel, split="interleaved"),
    "content_and_call": dict(make_responses=_sc_content_and_call, split="adversarial"),
    "narration_bounce": dict(
        make_responses=_sc_narration_bounce, split="whole", model="deepseek"),
    # A tiny context window forces _compact_messages_to_budget to elide old tool
    # results every round; the payload-sequence assertion proves the compaction
    # bookkeeping is transport-invariant.
    "compaction": dict(
        make_responses=_sc_multi_round, split="per_char", context_window=8000),
}


@pytest.mark.parametrize("scenario", sorted(SCENARIOS))
def test_transport_equivalence(scenario):
    spec = dict(SCENARIOS[scenario])
    make_responses = spec.pop("make_responses")
    assert_transport_equivalent(
        make_responses, _read_tools, **spec)


def test_both_transports_refuse_a_cut_off_batch_the_same_way():
    """Equivalence alone would also pass if both did the wrong thing.

    Pin the shared behaviour: nothing in the cut batch runs, it is replayed with
    arguments every upstream accepts, each call gets its own refusal, and only
    the re-issued calls execute.
    """
    text, log, payloads = assert_transport_equivalent(
        _sc_length_then_reissue, _read_tools, split="per_char")
    assert text == "read both after the re-issue"
    assert [entry["input"]["path"] for entry in log] == ["a.py", "src/deep/mod.py"]
    replay = payloads[1]["messages"]
    refused = next(m for m in replay if m.get("tool_calls"))
    assert [c["id"] for c in refused["tool_calls"]] == ["c1", "c2"]
    assert [c["function"]["arguments"] for c in refused["tool_calls"]] == ["{}", "{}"]
    results = [m for m in replay if m.get("role") == "tool"]
    assert [m["tool_call_id"] for m in results] == ["c1", "c2"]
    assert all("NOT executed" in m["content"] for m in results)


def test_both_transports_end_the_turn_on_a_content_filter():
    text, log, payloads = assert_transport_equivalent(
        _sc_content_filter, _read_tools, split="per_char")
    assert log == []
    assert len(payloads) == 1
    assert "content filter" in text


# --------------------------------------------------------------------------- #
# The listener pass: with a live event stream, streaming DOES publish deltas.
# Prove the return is still identical to blocking and that carry does not double
# render (no assistant_text repeats what the deltas already carried).
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("scenario", sorted(SCENARIOS))
def test_streaming_with_listener_matches_blocking_return(scenario):
    spec = dict(SCENARIOS[scenario])
    make_responses = spec.pop("make_responses")
    split = spec.pop("split")
    model = spec.pop("model", "qwen")

    blk_events, str_events = [], []
    blk_calls, str_calls = [], []
    (blk_text, blk_log), _ = _run(
        make_responses(), _read_tools(blk_calls), on_tool_event=blk_events.append,
        stream=False, split=split, model=model, **spec)
    (str_text, str_log), _ = _run(
        make_responses(), _read_tools(str_calls), on_tool_event=str_events.append,
        stream=True, split=split, model=model, **spec)

    # The return value is transport-invariant even with a listener attached.
    assert str_text == blk_text
    assert str_log == blk_log

    # Any prose the round produced streams as text_delta events under streaming.
    # A round with content ("content_and_call", "narration_bounce") must have
    # produced at least one; and streaming must NOT also emit that same prose as
    # an assistant_text block (that would double-render it).
    produced_prose = any(
        (r["choices"][0]["message"].get("content") or "")
        for r in make_responses()
        if r["choices"][0].get("finish_reason") != "stop"
    )
    str_kinds = [e.kind for e in str_events]
    if produced_prose:
        assert "text_delta" in str_kinds
        assert "assistant_text" not in str_kinds, (
            "streaming must not re-emit streamed prose as assistant_text")


# --------------------------------------------------------------------------- #
# Headless truncation retry: a cut transport on a lane with no listeners
# (swarm workers, recon, agents) retries from scratch instead of failing the
# task -- nothing was displayed, so replay is safe. A lane that showed deltas
# keeps the strict no-replay rule.
# --------------------------------------------------------------------------- #

class _FlakyStreamClient:
    """First stream is cut before any finish_reason; later ones are whole."""

    def __init__(self, body):
        self._body = body
        self.calls = 0

    def stream(self, method, url, json=None, headers=None):
        self.calls += 1
        if self.calls == 1:
            lines = to_sse(self._body, split="whole", done=False, include_finish=False)
        else:
            lines = to_sse(self._body, split="whole")
        return _FakeStreamContext(lines)


def test_headless_truncated_stream_is_retried(monkeypatch):
    from cascade.providers import _openai_tools as ot

    monkeypatch.setattr(ot, "_sleep_cancellably", lambda seconds, check: None)
    client = _FlakyStreamClient(_final("recovered"))

    result = ot._stream_round(
        client, "url", {"model": "m", "messages": []}, {}, None, None, None,
    )

    assert client.calls == 2
    assert result["choices"][0]["message"]["content"] == "recovered"


def test_displayed_truncated_stream_still_raises(monkeypatch):
    from cascade.providers import _openai_tools as ot

    monkeypatch.setattr(ot, "_sleep_cancellably", lambda seconds, check: None)
    client = _FlakyStreamClient(_final("shown"))

    with pytest.raises(ot.StreamAssemblyError):
        ot._stream_round(
            client, "url", {"model": "m", "messages": []}, {}, None, None,
            lambda fragment: None,
        )
    assert client.calls == 1  # partially-displayed output is never replayed
