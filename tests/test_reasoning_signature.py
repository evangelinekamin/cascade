"""Gemini thought signatures must survive the OpenAI-shaped tool loop.

Google requires the encrypted ``reasoning_details`` block emitted alongside a
Gemini 3.x function call to be echoed back on that assistant message in every
later request of the same turn. Dropping it collapses the model's reasoning
(measured: 21,153 reasoning tokens -> 82) and turns a working agent into one
that reads the codebase and writes nothing. These tests pin both halves: the
streaming accumulator must CAPTURE the block, and the anti-quadratic reasoning
strip must PRESERVE it while still dropping plain reasoning prose.
"""

from cascade.providers._openai_tools import (
    _ToolCallAccumulator,
    _strip_stale_reasoning,
)


def _signature(data: str = "encrypted-blob") -> dict:
    return {
        "type": "reasoning.encrypted",
        "format": "google-gemini-v1",
        "data": data,
        "index": 0,
    }


def _assistant_with_call(call_id: str, **extra) -> dict:
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": call_id,
                "type": "function",
                "function": {"name": "read_file", "arguments": "{}"},
            }
        ],
        **extra,
    }


class TestAccumulatorCapturesReasoningDetails:
    def test_streamed_signature_lands_on_the_assistant_message(self):
        acc = _ToolCallAccumulator()
        acc.add_chunk({
            "choices": [{"delta": {"reasoning_details": [_signature("abc")]}}]
        })
        acc.add_chunk({
            "choices": [{
                "delta": {
                    "tool_calls": [{
                        "index": 0,
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": "{}"},
                    }]
                },
                "finish_reason": "tool_calls",
            }]
        })
        message = acc.finalize()
        assert message["reasoning_details"] == [_signature("abc")]

    def test_incremental_fragments_concatenate_in_index_order(self):
        acc = _ToolCallAccumulator()
        acc.add_chunk({"choices": [{"delta": {"reasoning_details": [
            {"type": "reasoning.text", "text": "he", "index": 1},
        ]}}]})
        acc.add_chunk({"choices": [{"delta": {"reasoning_details": [
            {"type": "reasoning.encrypted", "format": "google-gemini-v1",
             "data": "sig", "index": 0},
            {"text": "llo", "index": 1},
        ]}}]})
        acc.add_chunk({"choices": [{"delta": {}, "finish_reason": "stop"}]})
        details = acc.finalize()["reasoning_details"]
        assert [d["index"] for d in details] == [0, 1]
        assert details[0]["data"] == "sig"
        assert details[1]["text"] == "hello"

    def test_no_reasoning_details_leaves_the_message_shape_unchanged(self):
        acc = _ToolCallAccumulator()
        acc.add_chunk({"choices": [{"delta": {"content": "hi"},
                                    "finish_reason": "stop"}]})
        assert acc.finalize() == {"role": "assistant", "content": "hi"}


class TestStripIsSignatureAware:
    def test_older_round_keeps_the_encrypted_signature(self):
        messages = [
            {"role": "user", "content": "go"},
            _assistant_with_call(
                "call_1", reasoning="long prose", reasoning_details=[_signature()],
            ),
            {"role": "tool", "tool_call_id": "call_1", "content": "ok"},
            _assistant_with_call("call_2", reasoning="fresh prose"),
        ]
        out = _strip_stale_reasoning(messages, keep_recent=1)
        # Plain prose is still stripped from the stale round...
        assert "reasoning" not in out[1]
        # ...but the signature Google requires echoed survives.
        assert out[1]["reasoning_details"] == [_signature()]
        assert out[1]["tool_calls"] == messages[1]["tool_calls"]
        # The most recent assistant message is untouched.
        assert out[3] is messages[3]

    def test_plain_reasoning_details_are_still_dropped(self):
        text_block = {"type": "reasoning.text", "text": "thinking out loud"}
        messages = [
            _assistant_with_call("call_1", reasoning_details=[text_block]),
            {"role": "tool", "tool_call_id": "call_1", "content": "ok"},
            {"role": "assistant", "content": "done"},
        ]
        out = _strip_stale_reasoning(messages, keep_recent=1)
        assert "reasoning_details" not in out[0]

    def test_signature_without_tool_calls_is_dropped(self):
        # Nothing to echo it for: the requirement is per function-call turn.
        messages = [
            {"role": "assistant", "content": "hm", "reasoning_details": [_signature()]},
            {"role": "user", "content": "again"},
            {"role": "assistant", "content": "done"},
        ]
        out = _strip_stale_reasoning(messages, keep_recent=1)
        assert "reasoning_details" not in out[0]

    def test_signature_survives_many_rounds(self):
        messages = [{"role": "user", "content": "go"}]
        for n in range(4):
            messages.append(_assistant_with_call(
                f"call_{n}",
                reasoning=f"round {n} prose",
                reasoning_details=[_signature(f"sig-{n}")],
            ))
            messages.append(
                {"role": "tool", "tool_call_id": f"call_{n}", "content": "ok"}
            )
        out = _strip_stale_reasoning(messages, keep_recent=1)
        assistants = [m for m in out if m.get("role") == "assistant"]
        assert [m["reasoning_details"][0]["data"] for m in assistants] == [
            "sig-0", "sig-1", "sig-2", "sig-3",
        ]
        assert [("reasoning" in m) for m in assistants] == [
            False, False, False, True,
        ]

    def test_unchanged_anti_quadratic_behaviour_for_plain_reasoning(self):
        messages = [
            {"role": "assistant", "content": "a", "reasoning": "one"},
            {"role": "assistant", "content": "b", "reasoning_content": "two"},
            {"role": "assistant", "content": "c", "reasoning": "three"},
        ]
        out = _strip_stale_reasoning(messages, keep_recent=1)
        assert out[0] == {"role": "assistant", "content": "a"}
        assert out[1] == {"role": "assistant", "content": "b"}
        assert out[2] is messages[2]

    def test_nothing_to_strip_returns_the_same_list(self):
        messages = [{"role": "assistant", "content": "a"}]
        assert _strip_stale_reasoning(messages) is messages


class TestGeminiTemperatureOmission:
    """Google recommends leaving Gemini 3 at its own default (1.0)."""

    def _provider(self, model: str):
        from cascade.providers.openrouter import OpenRouterProvider
        from cascade.providers.base import ProviderConfig

        return OpenRouterProvider(
            ProviderConfig(api_key="k", model=model, temperature=0.7)
        )

    def test_gemini_3_omits_temperature(self):
        assert self._provider("google/gemini-3.7-flash")._temperature_to_send() is None

    def test_other_models_still_send_it(self):
        assert self._provider("openai/gpt-5.6-luna")._temperature_to_send() == 0.7

    def test_gemini_2_is_unaffected(self):
        assert self._provider("google/gemini-2.5-pro")._temperature_to_send() == 0.7
