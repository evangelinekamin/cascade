"""Cache breakpoints for Anthropic models on the OpenAI-shaped lane.

Anthropic caches nothing without an explicit marker, so a missing breakpoint is
not a missed optimisation -- it is a 10x bill on the token category that
dominates a tool loop.
"""

from cascade.providers._anthropic_cache import (
    MIN_CACHEABLE_CHARS,
    apply_cache_breakpoints,
    is_anthropic_model,
)

BIG = "x" * (MIN_CACHEABLE_CHARS + 10)


def _payload(model="anthropic/claude-opus-5", messages=None):
    return {
        "model": model,
        "messages": messages if messages is not None else [
            {"role": "system", "content": BIG},
            {"role": "user", "content": BIG},
        ],
        "tools": [{"type": "function", "function": {"name": "read_file"}}],
    }


def _marks(payload):
    found = []
    for index, message in enumerate(payload["messages"]):
        content = message.get("content")
        if isinstance(content, list):
            for part in content:
                if "cache_control" in part:
                    found.append(index)
    return found


def test_anthropic_models_are_recognised():
    assert is_anthropic_model("anthropic/claude-opus-5")
    assert is_anthropic_model("anthropic/claude-opus-5-fast")
    assert not is_anthropic_model("z-ai/glm-5.2")
    assert not is_anthropic_model("openai/gpt-5.6-luna-pro")
    assert not is_anthropic_model("")


def test_a_non_anthropic_payload_is_returned_untouched():
    """OpenAI-family models cache on their own; a marker would be noise."""
    payload = _payload(model="z-ai/glm-5.2")

    assert apply_cache_breakpoints(payload) is payload


def test_the_system_prompt_and_the_last_message_are_both_marked():
    out = apply_cache_breakpoints(_payload())

    assert _marks(out) == [0, 1]


def test_the_rolling_breakpoint_follows_the_conversation():
    messages = [
        {"role": "system", "content": BIG},
        {"role": "user", "content": BIG},
        {"role": "assistant", "content": BIG},
        {"role": "user", "content": BIG},
    ]
    out = apply_cache_breakpoints(_payload(messages=messages))

    assert _marks(out) == [0, 3]  # anchor plus the newest message


def test_never_more_than_two_breakpoints():
    """Anthropic allows four; churning them costs write price for no reads."""
    messages = [{"role": "system", "content": BIG}] + [
        {"role": "user", "content": BIG} for _ in range(10)
    ]
    out = apply_cache_breakpoints(_payload(messages=messages))

    assert len(_marks(out)) == 2


def test_short_content_is_not_marked():
    """Below the minimum Anthropic will not cache, so a marker is pure noise."""
    messages = [
        {"role": "system", "content": "be helpful"},
        {"role": "user", "content": "hi"},
    ]
    out = apply_cache_breakpoints(_payload(messages=messages))

    assert _marks(out) == []
    assert out is not None


def test_the_callers_messages_are_not_mutated():
    """A marker written into the live list would still be there next round."""
    payload = _payload()
    original = payload["messages"][0]["content"]

    apply_cache_breakpoints(payload)

    assert payload["messages"][0]["content"] == original
    assert isinstance(payload["messages"][0]["content"], str)


def test_content_already_in_part_form_is_preserved():
    messages = [
        {"role": "system", "content": [{"type": "text", "text": BIG}]},
        {"role": "user", "content": BIG},
    ]
    out = apply_cache_breakpoints(_payload(messages=messages))

    system = out["messages"][0]["content"]
    assert system[-1]["text"] == BIG
    assert system[-1]["cache_control"] == {"type": "ephemeral"}


def test_a_payload_with_no_system_message_still_marks_the_tail():
    messages = [{"role": "user", "content": BIG}]
    out = apply_cache_breakpoints(_payload(messages=messages))

    assert _marks(out) == [0]


def test_an_empty_message_list_is_left_alone():
    payload = _payload(messages=[])

    assert apply_cache_breakpoints(payload) is payload


def test_a_single_message_is_marked_once_not_twice():
    """The system message is also the last one; it must not be double-marked."""
    messages = [{"role": "system", "content": BIG}]
    out = apply_cache_breakpoints(_payload(messages=messages))

    parts = out["messages"][0]["content"]
    assert sum(1 for p in parts if "cache_control" in p) == 1
