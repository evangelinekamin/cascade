"""One response cannot run, or replay, thousands of tool calls.

In a 96-run eval, xiaomi/mimo-v2.6-flash (OpenRouter, streaming) twice
degenerated inside a single response: about 7,000 tool calls, the same few
repeated, ~140k output tokens over ~4.5 minutes. Every call ran, and every
call plus its result was replayed on each later round -- 69% of that model's
spend. Within one response an identical call now runs once, at most
_MAX_CALLS_PER_RESPONSE distinct calls run, the rest never reach the replayed
message, and a stream that has clearly run away is abandoned early.
"""

import copy
import json
from collections import Counter

import pytest

from cascade.providers._openai_tools import (
    _MAX_CALLS_PER_RESPONSE,
    _RUNAWAY_STREAM_CALLS,
    _dropped_calls_summary,
    _trim_tool_calls,
    _MAX_NEAR_REPEATS,
    openai_ask_with_tools,
)
from cascade.tools.schema import callable_to_tool_def
from tests.test_stream_tool_assembly import to_sse
from tests.test_turn_resilience import _RecordingClient

_TRANSPORTS = pytest.mark.parametrize("stream", [False, True], ids=["blocking", "streaming"])


def _tool_call(name, args, call_id, raw=None):
    arguments = raw if raw is not None else json.dumps(args)
    return {"id": call_id, "type": "function",
            "function": {"name": name, "arguments": arguments}}


def _cycling(n, paths=("a.py", "b.py", "c.py")):
    """The runaway shape: the same few reads, over and over."""
    return [_tool_call("read_file", {"path": paths[i % len(paths)]}, f"call_{i}")
            for i in range(n)]


def _response(calls, finish="tool_calls"):
    return {"choices": [{"message": {"role": "assistant", "content": "",
                                     "tool_calls": calls},
                         "finish_reason": finish}]}


def _final(text):
    return {"choices": [{"message": {"role": "assistant", "content": text},
                         "finish_reason": "stop"}]}


def _tools(ran):
    def read_file(path: str) -> str:
        """Read a file."""
        ran.append(("read_file", path))
        return f"contents of {path}"

    def write_file(path: str, content: str = "") -> str:
        """Write a file."""
        ran.append(("write_file", path))
        return f"wrote {path}"

    return {
        "read_file": callable_to_tool_def("read_file", read_file, "read", read_only=True),
        "write_file": callable_to_tool_def("write_file", write_file, "write"),
    }


def _ask(client, ran, **kw):
    return openai_ask_with_tools(
        client=client, url="http://x/v1/chat/completions", headers={},
        model="qwen", temperature=0.0, max_tokens=None,
        messages=[{"role": "user", "content": "go"}],
        tools=_tools(ran), system="SYS", max_rounds=8, **kw,
    )


def _replayed_ids(messages):
    return [c["id"] for m in messages for c in m.get("tool_calls") or ()]


def _results(messages):
    return [m for m in messages if m.get("role") == "tool"]


# -- the decision: which calls of one response run -------------------------


def test_an_identical_call_runs_once_and_the_first_is_kept():
    calls = [_tool_call("read_file", {"path": "a.py"}, "first"),
             _tool_call("read_file", {"path": "a.py"}, "second")]
    assert _trim_tool_calls(calls) == ([calls[0]], 1, 0)


def test_identity_is_the_parsed_arguments_not_their_spelling():
    calls = [_tool_call("read_file", None, "x", raw='{"path": "a.py", "limit": 5}'),
             _tool_call("read_file", None, "y", raw='{"limit":5,"path":"a.py"}')]
    assert _trim_tool_calls(calls) == ([calls[0]], 1, 0)


def test_unparseable_arguments_compare_as_written():
    same = [_tool_call("write_file", None, f"c{i}", raw='{"path": "a.py", "con')
            for i in range(2)]
    other = _tool_call("write_file", None, "c2", raw='{"path": "b.py", "con')
    assert _trim_tool_calls([*same, other]) == ([same[0], other], 1, 0)


def test_the_same_arguments_to_another_tool_are_another_call():
    calls = [_tool_call("read_file", {"path": "a.py"}, "r"),
             _tool_call("write_file", {"path": "a.py"}, "w")]
    assert _trim_tool_calls(calls) == (calls, 0, 0)


def test_shell_commands_that_differ_only_in_numbers_are_near_repeats():
    """2026-10-22 live trial: a MiMo helper sent 32 calls per response for 100
    rounds, `grep -rn "def emit" -A 2803 runner.py` with the number counting up.
    Each was distinct, so neither the dedupe nor the doom guard saw it."""
    calls = [_tool_call("run_command", {"command": f'grep -rn "def emit" -A {2800 + i} r.py'}, f"g{i}")
             for i in range(10)]
    kept, repeats, excess = _trim_tool_calls(calls)
    assert kept == calls[:_MAX_NEAR_REPEATS]
    assert (repeats, excess) == (10 - _MAX_NEAR_REPEATS, 0)


def test_numbered_files_are_still_distinct_reads():
    """Reading test_01.py .. test_09.py at once is ordinary work, not a loop."""
    calls = [_tool_call("read_file", {"path": f"tests/test_0{i}.py"}, f"r{i}") for i in range(9)]
    assert _trim_tool_calls(calls) == (calls, 0, 0)


def test_distinct_shell_commands_are_untouched():
    calls = [_tool_call("run_command", {"command": c}, c)
             for c in ("pytest -q", "ruff check .", "git status", "git diff --stat")]
    assert _trim_tool_calls(calls) == (calls, 0, 0)


def test_at_most_the_cap_of_distinct_calls_are_kept_in_order():
    calls = [_tool_call("read_file", {"path": f"{i}.py"}, f"c{i}")
             for i in range(_MAX_CALLS_PER_RESPONSE + 8)]
    assert _trim_tool_calls(calls) == (calls[:_MAX_CALLS_PER_RESPONSE], 0, 8)


def test_every_call_is_kept_repeated_or_past_the_cap():
    distinct = _MAX_CALLS_PER_RESPONSE + 3
    calls = [_tool_call("read_file", {"path": f"{i % distinct}.py"}, f"c{i}")
             for i in range(7000)]
    kept, repeats, excess = _trim_tool_calls(calls)
    assert (len(kept), repeats, excess) == (_MAX_CALLS_PER_RESPONSE, 7000 - distinct, 3)


def test_a_response_with_nothing_to_drop_is_untouched():
    calls = _cycling(3)
    assert _trim_tool_calls(calls) == (calls, 0, 0)


def test_the_summary_counts_only_what_was_dropped():
    both = _dropped_calls_summary(6997, 68, stopped=False)
    assert "6,997" in both and "re-run" in both
    assert "68" in both and str(_MAX_CALLS_PER_RESPONSE) in both
    assert "limit" not in _dropped_calls_summary(5, 0, stopped=False)
    assert "repeated" not in _dropped_calls_summary(0, 5, stopped=False)
    assert "stopped" not in both
    assert str(_RUNAWAY_STREAM_CALLS) in _dropped_calls_summary(125, 0, stopped=True)


# -- the loop, on both transports -------------------------------------------


@_TRANSPORTS
def test_a_runaway_response_runs_each_distinct_call_once(stream):
    ran, events, recorded = [], [], []
    client = _RecordingClient([_response(_cycling(30)), _final("done")])
    text, log = _ask(client, ran, stream=stream,
                     on_tool_event=events.append, on_conversation=recorded.append)

    assert text == "done"
    assert Counter(ran) == Counter(("read_file", p) for p in ("a.py", "b.py", "c.py"))
    assert len(log) == 3
    # The replay carries the first occurrence of each, each paired with its own
    # result, and one note on the last result says what was dropped.
    replay = client.sent[1]
    assert _replayed_ids(replay) == ["call_0", "call_1", "call_2"]
    results = _results(replay)
    assert [m["tool_call_id"] for m in results] == ["call_0", "call_1", "call_2"]
    assert "27" in results[-1]["content"] and "Re-issue" in results[-1]["content"]
    assert not any("Re-issue" in m["content"] for m in results[:-1])
    notices = [e.text for e in events if e.kind == "notice"]
    assert len(notices) == 1 and "27" in notices[0]
    # Same-model replay of the saved turn carries the trimmed form too.
    assert _replayed_ids(recorded[-1]) == ["call_0", "call_1", "call_2"]
    assert len(_results(recorded[-1])) == 3


@_TRANSPORTS
def test_distinct_calls_past_the_cap_do_not_run(stream):
    ran = []
    calls = [_tool_call("write_file", {"path": f"f{i}.py"}, f"call_{i}")
             for i in range(_MAX_CALLS_PER_RESPONSE + 8)]
    client = _RecordingClient([_response(calls), _final("done")])
    _ask(client, ran, stream=stream)

    kept = range(_MAX_CALLS_PER_RESPONSE)
    assert ran == [("write_file", f"f{i}.py") for i in kept]
    replay = client.sent[1]
    assert _replayed_ids(replay) == [f"call_{i}" for i in kept]
    results = _results(replay)
    assert [m["tool_call_id"] for m in results] == [f"call_{i}" for i in kept]
    assert "8 distinct calls" in results[-1]["content"]


@_TRANSPORTS
def test_a_cut_off_runaway_is_refused_and_replayed_trimmed(stream):
    ran = []
    client = _RecordingClient([_response(_cycling(30), finish="length"), _final("done")])
    text, log = _ask(client, ran, stream=stream)

    assert (text, ran, log) == ("done", [], [])
    replay = client.sent[1]
    assert _replayed_ids(replay) == ["call_0", "call_1", "call_2"]
    results = _results(replay)
    assert len(results) == 3
    assert "Re-issue any you still need" in results[-1]["content"]


@_TRANSPORTS
def test_a_call_repeated_in_a_later_response_runs_again(stream):
    """Re-running a check after an edit is legitimate: dedupe is per response."""
    ran = []
    client = _RecordingClient([
        _response([_tool_call("write_file", {"path": "a.py"}, "c1")]),
        _response([_tool_call("write_file", {"path": "a.py"}, "c2")]),
        _final("done"),
    ])
    _ask(client, ran, stream=stream)
    assert ran == [("write_file", "a.py"), ("write_file", "a.py")]


# -- streaming stops reading a runaway --------------------------------------


class _CountingStream:
    """The context client.stream() returns, recording how far it was read."""

    def __init__(self, lines):
        self._lines = lines
        self.read = 0
        self.closed = False
        self.status_code = 200
        self.headers = {}

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.closed = True
        return False

    def iter_lines(self):
        for line in self._lines:
            self.read += 1
            yield line


class _RunawayThenFinal(_RecordingClient):
    def __init__(self, lines):
        super().__init__([_final("done")])
        self.runaway = _CountingStream(lines)

    def stream(self, method, url, json=None, headers=None):
        if self.runaway.read == 0:
            self.sent.append(copy.deepcopy(json["messages"]))
            return self.runaway
        return super().stream(method, url, json=json, headers=headers)


def test_a_runaway_stream_is_abandoned_well_past_the_cap():
    ran, events = [], []
    client = _RunawayThenFinal(to_sse(_response(_cycling(7000)), split="whole"))
    text, _log = _ask(client, ran, stream=True, on_tool_event=events.append)

    assert text == "done"
    # One line per call here: reading stopped as the call past the threshold
    # opened, and the stream was closed so the upstream can stop generating.
    assert client.runaway.read == _RUNAWAY_STREAM_CALLS + 1
    assert client.runaway.closed
    assert Counter(ran) == Counter(("read_file", p) for p in ("a.py", "b.py", "c.py"))
    last = _results(client.sent[1])[-1]["content"]
    assert f"stopped after {_RUNAWAY_STREAM_CALLS}" in last
    assert f"{_RUNAWAY_STREAM_CALLS - 3:,}" in last
    assert any(str(_RUNAWAY_STREAM_CALLS) in e.text for e in events if e.kind == "notice")


def test_the_call_still_streaming_when_reading_stops_is_dropped():
    """Its arguments are a fragment, so it is never sealed, let alone run."""
    ran = []
    calls = _cycling(_RUNAWAY_STREAM_CALLS) + [
        _tool_call("write_file", {"path": "in_flight.py"}, "late")]
    client = _RunawayThenFinal(to_sse(_response(calls), split="per_char"))
    _ask(client, ran, stream=True)

    assert ("write_file", "in_flight.py") not in ran
    assert "late" not in _replayed_ids(client.sent[1])
    # The complete calls sealed before it still ran, each distinct one once.
    assert Counter(ran) == Counter(("read_file", p) for p in ("a.py", "b.py", "c.py"))
