"""Per-model settings, and that reasoning reaches the payload only when gated in."""

import copy
import json

from cascade.providers._openai_tools import openai_ask_with_tools
from cascade.providers.model_settings import settings_for


def test_reasoning_is_set_for_gpt5_and_absent_by_default():
    assert settings_for("openai/gpt-5.6-terra-pro").reasoning == {"effort": "low"}
    assert settings_for("openai/gpt-5.6-luna-pro").reasoning == {"effort": "low"}
    # A model with no reasoning entry sends nothing, so require_parameters can
    # never filter out its endpoints over an unsupported reasoning field.
    assert settings_for("deepseek/deepseek-v4-flash").reasoning is None
    assert settings_for("z-ai/glm-5.2").reasoning is None
    assert settings_for("").reasoning is None


class _Ctx:
    def __init__(self, body):
        self._body = body

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    @property
    def status_code(self):
        return 200

    @property
    def headers(self):
        return {}

    def raise_for_status(self):
        return None

    def read(self):
        return b""

    def iter_lines(self):
        yield "data: " + json.dumps(self._body)
        yield "data: [DONE]"

    def close(self):
        return None


class _FakeClient:
    """Captures the payload of the single round it answers."""

    def __init__(self, body):
        self._body = body
        self.payloads = []

    def post(self, url, json=None, headers=None):
        self.payloads.append(copy.deepcopy(json))

        class _Resp:
            status_code = 200

            def json(self_inner):
                return self._body

            def raise_for_status(self_inner):
                return None

        return _Resp()

    def stream(self, method, url, json=None, headers=None):
        self.payloads.append(copy.deepcopy(json))
        return _Ctx(self._body)


def _final_answer():
    return {
        "choices": [{"message": {"role": "assistant", "content": "done"},
                     "finish_reason": "stop"}],
        "usage": {},
    }


def _run(model):
    client = _FakeClient(_final_answer())
    openai_ask_with_tools(
        client=client, url="http://x/v1/chat/completions", headers={},
        model=model, temperature=0.0, max_tokens=None,
        messages=[{"role": "user", "content": "hi"}], tools={},
        max_rounds=1,
    )
    return client.payloads[0]


def test_a_gpt5_payload_carries_reasoning():
    assert _run("openai/gpt-5.6-terra-pro").get("reasoning") == {"effort": "low"}


def test_a_non_reasoning_model_sends_no_reasoning_field():
    assert "reasoning" not in _run("deepseek/deepseek-v4-flash")


def test_explicit_generation_allowance_and_reasoning_are_preserved():
    assert "max_tokens" not in _run("xiaomi/mimo-v2.6-flash")
    client = _FakeClient(_final_answer())
    openai_ask_with_tools(client=client, url="http://x", headers={},
        model="xiaomi/mimo-v2.6-flash", temperature=0, max_tokens=1234,
        messages=[{"role":"user","content":"hi"}], tools={},
        extra_payload={"reasoning":{"effort":"low"}})
    assert client.payloads[0]["max_tokens"] == 1234
    assert client.payloads[0]["reasoning"] == {"effort":"low"}


def test_wrap_up_keeps_explicit_reasoning_disabled():
    from cascade.providers._openai_tools import _wrap_up
    client=_FakeClient(_final_answer())
    _wrap_up(client,"http://x",{},"mimo",[],0,8192,None,None,1,None,
             stream=False,extra_payload={"reasoning":{"enabled":False}})
    assert client.payloads[0]["reasoning"]=={"enabled":False}
    assert "tools" not in client.payloads[0]
