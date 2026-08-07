"""Golden corpus for the streaming tool-call accumulator (streaming Stage 2).

Transport equivalence (the golden invariant): for every fixture and every
fragmentation strategy, driving ``_ToolCallAccumulator`` with the SSE
serialization of a non-streaming response body reconstructs a ``finalize()``
message byte-identical to that body's ``choices[0].message`` -- modulo the one
documented rule that empty content becomes ``None`` (the non-streaming wire form
for a call-only turn). ``tool_calls`` in particular are byte-identical: same
order, same ids, same concatenated ``arguments``.

The accumulator is pure and unwired here; this stage proves its correctness in
isolation. ``to_sse`` is the workhorse: it turns a blocking response body into
``data:``-prefixed SSE lines under a chosen fragmentation strategy, so a single
body can be replayed as ``whole``, ``per_char``, ``adversarial``, ``interleaved``
and every-single-offset streams and asserted identical each time.
"""

import copy
import json
import re
from pathlib import Path

import pytest

from cascade.providers._openai_tools import (
    StreamAssemblyError,
    _ToolCallAccumulator,
)

FIXTURE_DIR = Path(__file__).parent / "fixtures" / "sse"


def load_body(name: str) -> dict:
    return json.loads((FIXTURE_DIR / name).read_text())


# --------------------------------------------------------------------------- #
# SSE serialization: non-streaming body -> streamed data: lines
# --------------------------------------------------------------------------- #

def _split_args(s: str, split) -> list[str]:
    """Fragment an ``arguments`` string per strategy. An int splits once there."""
    if isinstance(split, int):
        # all_offsets: one cut at a single offset, exhaustively swept by caller.
        return [s[:split], s[split:]]
    if split in ("whole", "interleaved"):
        return [s]
    if split == "per_char":
        return list(s) or [""]
    if split == "adversarial":
        return _split_at(s, _adversarial_offsets(s))
    raise ValueError(f"unknown split strategy: {split!r}")


def _split_at(s: str, offsets) -> list[str]:
    cuts = [0, *offsets, len(s)]
    return [s[a:b] for a, b in zip(cuts, cuts[1:]) if a != b] or [s]


def _adversarial_offsets(s: str):
    """Cut points that land in the places a fragment-parsing bug would trip on.

    Inside a ``\\u`` escape, immediately after ``{``, just past a ``"``, and on
    both sides of every multibyte codepoint. Any accumulator that ``json.loads``
    a fragment -- or splits bytes mid-codepoint -- breaks on at least one of them.
    """
    offsets = set()
    for m in re.finditer(r"\{", s):
        offsets.add(m.end())
    for m in re.finditer(r'"', s):
        offsets.add(m.end())
    for m in re.finditer(r"\\u", s):  # mid-escape: after the u, before the hex
        offsets.add(m.end())
    for i, ch in enumerate(s):
        if ord(ch) > 127:  # a multibyte codepoint: split on both sides of it
            offsets.add(i)
            offsets.add(i + 1)
    return sorted(o for o in offsets if 0 < o < len(s))


def _content_chunks(content: str) -> list[dict]:
    if not content:
        return []
    mid = max(1, len(content) // 2)  # >=2 deltas so concatenation is exercised
    pieces = [content[:mid], content[mid:]] if len(content) > 1 else [content]
    return [
        {"choices": [{"index": 0, "delta": {"content": p}, "finish_reason": None}]}
        for p in pieces
    ]


def _fragment_chunk(inner: dict) -> dict:
    return {"choices": [{"index": 0, "delta": {"tool_calls": [inner]},
                         "finish_reason": None}]}


def _call_fragments(index: int, call: dict, pieces: list[str]) -> list[dict]:
    """The per-index fragment list: id/type/name only on the first fragment."""
    frags = []
    for j, piece in enumerate(pieces):
        if j == 0:
            frags.append({"index": index, "id": call["id"],
                          "type": call.get("type", "function"),
                          "function": {"name": call["function"]["name"],
                                       "arguments": piece}})
        else:
            frags.append({"index": index, "function": {"arguments": piece}})
    return frags


def _sequential_tool_chunks(tool_calls, split) -> list[dict]:
    chunks = []
    for index, call in enumerate(tool_calls):
        pieces = _split_args(call["function"]["arguments"], split)
        for inner in _call_fragments(index, call, pieces):
            chunks.append(_fragment_chunk(inner))
    return chunks


def _interleaved_tool_chunks(tool_calls) -> list[dict]:
    """Interleave two calls so index 1 opens before index 0's second fragment.

    This is the case that catches an accumulator keyed by list position instead
    of by ``index``: emitted column-by-column, the order is
    ``0.first, 1.first, 0.rest0, 1.rest0, ...`` so index 1's opening fragment
    precedes index 0's continuation.
    """
    if not tool_calls:
        return []
    per_call = []
    for index, call in enumerate(tool_calls):
        args = call["function"]["arguments"]
        pieces = list(args) if len(args) >= 2 else [args]  # per-char tail
        per_call.append(_call_fragments(index, call, pieces))
    chunks = []
    for column in range(max(len(f) for f in per_call)):
        for frags in per_call:
            if column < len(frags):
                chunks.append(_fragment_chunk(frags[column]))
    return chunks


def to_sse(body: dict, *, split, done: bool = True,
           include_finish: bool = True) -> list[str]:
    """Serialize a non-streaming response body into SSE ``data:`` lines.

    ``split`` picks the ``arguments`` fragmentation strategy (or an int offset
    for the exhaustive sweep). ``include_finish=False`` and ``done=False`` model
    a truncated transport: no seal chunk, no ``[DONE]``.
    """
    choice = body["choices"][0]
    message = choice["message"]
    tool_calls = message.get("tool_calls") or []

    chunks = _content_chunks(message.get("content") or "")
    if split == "interleaved":
        chunks += _interleaved_tool_chunks(tool_calls)
    else:
        chunks += _sequential_tool_chunks(tool_calls, split)
    if include_finish:
        chunks.append({"choices": [{"index": 0, "delta": {},
                                    "finish_reason": choice.get("finish_reason")}]})
    if body.get("usage"):  # terminal usage-only chunk, empty choices
        chunks.append({"choices": [], "usage": body["usage"]})

    lines = [f"data: {json.dumps(c)}" for c in chunks]
    if done:
        lines.append("data: [DONE]")
    return lines


def feed(acc: _ToolCallAccumulator, lines: list[str]) -> None:
    """Parse SSE ``data:`` lines the way the round loop will, and feed the acc."""
    for line in lines:
        if not line.startswith("data:"):
            continue
        payload = line[len("data:"):].lstrip()  # lenient: tolerate no space
        if payload == "[DONE]":
            break
        acc.add_chunk(json.loads(payload))


# --------------------------------------------------------------------------- #
# Golden comparison helpers
# --------------------------------------------------------------------------- #

def canonical(message: dict) -> dict:
    """Normalize a message for the golden compare: role fixed, empty content and
    empty tool_calls elided so the None/"" rule and the omit-when-empty rule do
    not create spurious diffs."""
    out = {"role": "assistant", "content": message.get("content") or None}
    calls = message.get("tool_calls") or []
    if calls:
        out["tool_calls"] = calls
    return out


TOOL_FIXTURES = [
    "single_tool_call.json",
    "two_parallel_calls.json",
    "content_and_tool_call.json",
    "stop_after_tool_calls.json",
    "adversarial_args.json",
    "short_args.json",
]
ALL_FIXTURES = TOOL_FIXTURES + ["text_only.json"]
STRATEGIES = ["whole", "per_char", "adversarial", "interleaved"]


# --------------------------------------------------------------------------- #
# The golden invariant, swept over the corpus x strategy matrix
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("fixture", ALL_FIXTURES)
@pytest.mark.parametrize("split", STRATEGIES)
def test_transport_equivalence(fixture, split):
    body = load_body(fixture)
    original = body["choices"][0]["message"]

    acc = _ToolCallAccumulator()
    feed(acc, to_sse(body, split=split))
    assembled = acc.finalize()

    # Whole message equal modulo the documented content/tool_calls elision.
    assert canonical(assembled) == canonical(original)
    # tool_calls byte-identical: order, ids, and concatenated arguments.
    assert json.dumps(assembled.get("tool_calls", [])) == \
        json.dumps(original.get("tool_calls") or [])


def test_all_offsets_exhaustive():
    """Every single split point of one short arguments string reconstructs it."""
    body = load_body("short_args.json")
    original = body["choices"][0]["message"]
    args = original["tool_calls"][0]["function"]["arguments"]

    for offset in range(len(args)):  # bounded + exhaustive beats random
        acc = _ToolCallAccumulator()
        feed(acc, to_sse(body, split=offset))
        assembled = acc.finalize()
        assert assembled["tool_calls"][0]["function"]["arguments"] == args
        assert canonical(assembled) == canonical(original)


# --------------------------------------------------------------------------- #
# Behavioral cases the matrix cannot express
# --------------------------------------------------------------------------- #

def test_content_and_tool_call_both_survive():
    """Many OpenRouter models narrate and call in one turn; drop neither."""
    body = load_body("content_and_tool_call.json")
    acc = _ToolCallAccumulator()
    feed(acc, to_sse(body, split="per_char"))
    message = acc.finalize()
    assert message["content"] == body["choices"][0]["message"]["content"]
    assert message["tool_calls"][0]["function"]["name"] == "read_file"


def test_stop_after_tool_calls_still_seals():
    """finish_reason 'stop' with calls present seals them (GLM/Qwen variance)."""
    body = load_body("stop_after_tool_calls.json")
    acc = _ToolCallAccumulator()
    feed(acc, to_sse(body, split="whole"))
    message = acc.finalize()
    assert acc.finish_reason == "stop"
    assert len(message["tool_calls"]) == 1


def test_interleaved_keys_by_index_not_position():
    """Index 1 opening before index 0 continues must not cross the buckets."""
    body = load_body("two_parallel_calls.json")
    acc = _ToolCallAccumulator()
    feed(acc, to_sse(body, split="interleaved"))
    message = acc.finalize()
    args = [c["function"]["arguments"] for c in message["tool_calls"]]
    assert json.loads(args[0])["path"] == "a.py"
    assert json.loads(args[1])["path"] == "b.py"


def test_terminal_usage_chunk_captured_not_corrupting():
    """The empty-choices usage chunk sets usage and disturbs nothing else."""
    body = load_body("single_tool_call.json")
    acc = _ToolCallAccumulator()
    feed(acc, to_sse(body, split="whole"))
    assert acc.usage == body["usage"]
    assert len(acc.finalize()["tool_calls"]) == 1


def test_length_mid_arguments_raises_no_half_object():
    """A length-truncated tool call must raise, never hand back partial args."""
    body = load_body("length_truncated_tool_call.json")
    acc = _ToolCallAccumulator()
    feed(acc, to_sse(body, split="per_char"))
    assert acc.has_tool_calls  # fragments accumulated...
    with pytest.raises(StreamAssemblyError):
        acc.finalize()  # ...but finalize refuses to seal them


def test_content_filter_with_calls_raises():
    """content_filter is the same unsealable class as length."""
    body = load_body("length_truncated_tool_call.json")
    body = copy.deepcopy(body)
    body["choices"][0]["finish_reason"] = "content_filter"
    acc = _ToolCallAccumulator()
    feed(acc, to_sse(body, split="whole"))
    with pytest.raises(StreamAssemblyError):
        acc.finalize()


def test_length_without_tool_calls_seals():
    """A length cut on a pure-text answer is sealable -- no call to mis-execute."""
    body = load_body("text_only.json")
    body = copy.deepcopy(body)
    body["choices"][0]["finish_reason"] = "length"
    acc = _ToolCallAccumulator()
    feed(acc, to_sse(body, split="whole"))
    assert acc.finalize()["content"] == body["choices"][0]["message"]["content"]


def test_truncated_stream_no_finish_no_done_raises():
    """No finish_reason and no [DONE]: a cut transport must raise, not seal."""
    body = load_body("single_tool_call.json")
    acc = _ToolCallAccumulator()
    feed(acc, to_sse(body, split="per_char", done=False, include_finish=False))
    assert acc.finish_reason is None
    with pytest.raises(StreamAssemblyError):
        acc.finalize()


def test_text_only_finalize_omits_tool_calls_key():
    """A pure-text turn emits no tool_calls key (not an empty list)."""
    body = load_body("text_only.json")
    acc = _ToolCallAccumulator()
    feed(acc, to_sse(body, split="whole"))
    message = acc.finalize()
    assert "tool_calls" not in message
    assert message["content"] == body["choices"][0]["message"]["content"]


def test_call_only_content_is_none():
    """An empty accumulated content finalizes to None, the wire form for a call."""
    body = load_body("single_tool_call.json")
    acc = _ToolCallAccumulator()
    feed(acc, to_sse(body, split="whole"))
    assert acc.finalize()["content"] is None


def test_add_chunk_reports_name_once_per_index():
    """add_chunk returns a newly-learned name only on the chunk that first sets it.

    This is the hook Stage 4 announces on: the name lands with the first
    fragment; every later arguments fragment for that index returns nothing, so
    the UI is told which tool is coming exactly once.
    """
    acc = _ToolCallAccumulator()
    first = acc.add_chunk({"choices": [{"index": 0, "delta": {"tool_calls": [
        {"index": 0, "id": "c", "type": "function",
         "function": {"name": "write_file", "arguments": '{"pa'}}]},
        "finish_reason": None}]})
    rest = acc.add_chunk({"choices": [{"index": 0, "delta": {"tool_calls": [
        {"index": 0, "function": {"arguments": 'th":"a.py"}'}}]},
        "finish_reason": None}]})
    assert first == ["write_file"]   # named on the opening fragment
    assert rest == []                # a bare arguments fragment names nothing


def test_add_chunk_reports_each_index_name_when_a_chunk_opens_two():
    """A single chunk opening two indices returns both names, in fragment order."""
    acc = _ToolCallAccumulator()
    learned = acc.add_chunk({"choices": [{"index": 0, "delta": {"tool_calls": [
        {"index": 0, "id": "a", "type": "function",
         "function": {"name": "read_file", "arguments": ""}},
        {"index": 1, "id": "b", "type": "function",
         "function": {"name": "run_command", "arguments": ""}}]},
        "finish_reason": None}]})
    assert learned == ["read_file", "run_command"]


def test_no_json_loads_of_fragments():
    """Fragments are only concatenated: a lone '{' fragment must not be parsed."""
    acc = _ToolCallAccumulator()
    acc.add_chunk({"choices": [{"index": 0, "delta": {"tool_calls": [
        {"index": 0, "id": "c", "type": "function",
         "function": {"name": "f", "arguments": "{"}}]}, "finish_reason": None}]})
    acc.add_chunk({"choices": [{"index": 0, "delta": {"tool_calls": [
        {"index": 0, "function": {"arguments": '"k":1}'}}]}, "finish_reason": None}]})
    acc.add_chunk({"choices": [{"index": 0, "delta": {},
                                "finish_reason": "tool_calls"}]})
    assert acc.finalize()["tool_calls"][0]["function"]["arguments"] == '{"k":1}'
