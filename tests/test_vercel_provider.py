"""The Vercel AI Gateway lane: routing translation, failover, and cost."""

import json
from unittest.mock import MagicMock

from cascade.context.pricing import FREE_PROVIDERS, estimate_cost
from cascade.providers.base import ProviderConfig
from cascade.providers.usage import Usage
from cascade.providers.vercel import VercelProvider


def _config(**overrides) -> ProviderConfig:
    base = {"api_key": "vk-test", "model": "anthropic/claude-opus-5"}
    base.update(overrides)
    return ProviderConfig(**base)


def _provider(**overrides) -> VercelProvider:
    return VercelProvider(_config(**overrides))


class _Capture:
    """Records the payload of the single blocking round it answers."""

    def __init__(self, body: dict):
        self._body = body
        self.payloads: list[dict] = []
        self.headers: list[dict] = []

    def post(self, url, json=None, headers=None):
        self.payloads.append(json)
        self.headers.append(headers or {})
        response = MagicMock()
        response.status_code = 200
        response.json.return_value = self._body
        response.raise_for_status.return_value = None
        return response


def _final_answer(usage: dict | None = None) -> dict:
    return {
        "choices": [
            {"message": {"role": "assistant", "content": "done"}, "finish_reason": "stop"}
        ],
        "usage": usage if usage is not None else {},
    }


def _run(provider: VercelProvider, body: dict | None = None) -> _Capture:
    """Drive one blocking tool round and hand back the captured request."""
    capture = _Capture(body if body is not None else _final_answer())
    provider.client = capture
    provider.config.stream_tool_loop = False
    provider.ask_with_tools([{"role": "user", "content": "hi"}], {}, max_rounds=1)
    return capture


def test_base_url_defaults_to_the_gateway():
    assert _provider().base_url == "https://ai-gateway.vercel.sh/v1"


def test_an_explicit_base_url_still_wins():
    prov = _provider(base_url="https://proxy.internal/v1")
    assert prov.base_url == "https://proxy.internal/v1"


def test_validate_requires_a_key_and_an_explicit_model():
    assert _provider().validate()
    # No default model: this catalogue's slugs differ from every other lane's,
    # so an unset model must fail rather than resolve to a foreign default.
    assert not VercelProvider(_config(model="")).validate()
    assert not VercelProvider(_config(api_key="")).validate()


def test_routing_preferences_ride_the_provider_field():
    prov = _provider(provider_preferences={"sort": "cost"})
    payload = _run(prov).payloads[0]
    assert payload["provider"] == {"sort": "cost"}


def test_openrouter_only_preferences_are_dropped():
    # A preferences block copied from the OpenRouter lane must degrade to the
    # gateway's default routing, not fail the request on unknown keys.
    prov = _provider(
        provider_preferences={
            "allow_fallbacks": True,
            "require_parameters": True,
            "sort": "ttft",
        }
    )
    payload = _run(prov).payloads[0]
    assert payload["provider"] == {"sort": "ttft"}


def test_an_unknown_sort_value_is_dropped_entirely():
    prov = _provider(provider_preferences={"sort": "cheapest"})
    payload = _run(prov).payloads[0]
    assert "provider" not in payload


def test_only_and_order_slugs_pass_through():
    prov = _provider(
        provider_preferences={"only": ["bedrock", "anthropic"], "order": ["bedrock"]}
    )
    payload = _run(prov).payloads[0]
    assert payload["provider"] == {"only": ["bedrock", "anthropic"], "order": ["bedrock"]}


def test_no_preferences_omits_the_provider_field():
    payload = _run(_provider()).payloads[0]
    assert "provider" not in payload


def test_fallback_model_becomes_the_gateway_models_array():
    prov = _provider(fallback_model="google/gemini-3.6-flash")
    payload = _run(prov).payloads[0]
    assert payload["models"] == ["google/gemini-3.6-flash"]


def test_no_fallback_model_omits_the_models_array():
    assert "models" not in _run(_provider()).payloads[0]


def test_the_bearer_key_is_sent():
    headers = _run(_provider()).headers[0]
    assert headers["Authorization"] == "Bearer vk-test"


def test_a_tool_round_works_through_the_shared_loop():
    prov = _provider()
    prov.config.stream_tool_loop = False
    rounds = [
        {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "c1",
                                "type": "function",
                                "function": {"name": "ping", "arguments": "{}"},
                            }
                        ],
                    },
                    "finish_reason": "tool_calls",
                }
            ],
            "usage": {},
        },
        _final_answer(),
    ]

    class _Sequence:
        def __init__(self):
            self.payloads = []

        def post(self, url, json=None, headers=None):
            self.payloads.append(json)
            response = MagicMock()
            response.status_code = 200
            response.json.return_value = rounds[len(self.payloads) - 1]
            response.raise_for_status.return_value = None
            return response

    def ping() -> str:
        """Ping."""
        return "pong"

    from cascade.tools.schema import callable_to_tool_def

    prov.client = _Sequence()
    text, log = prov.ask_with_tools(
        [{"role": "user", "content": "hi"}],
        {"ping": callable_to_tool_def("ping", ping, read_only=True)},
        max_rounds=4,
    )
    assert text == "done"
    assert [entry["tool"] for entry in log] == ["ping"]
    # The turn-count metric sees both rounds.
    assert prov.last_rounds == 2


def test_last_cost_is_none_when_the_gateway_reports_none():
    prov = _provider()
    _run(prov, _final_answer({"prompt_tokens": 10, "completion_tokens": 2}))
    # None (not zero) so the caller prices it from the rate table instead of
    # recording a free turn on a metered gateway.
    assert prov.last_cost is None


def test_last_cost_is_used_when_the_gateway_reports_one():
    prov = _provider()
    _run(prov, _final_answer({"prompt_tokens": 10, "completion_tokens": 2, "cost": 0.0042}))
    assert prov.last_cost == 0.0042


def test_the_vercel_lane_is_never_priced_free():
    # It is a metered gateway; landing in FREE_PROVIDERS would silently zero
    # every bill on it.
    assert "vercel" not in FREE_PROVIDERS
    cost = estimate_cost("vercel", "claude-opus-5", Usage(input=1_000_000, output=0))
    assert cost is not None and cost > 0


def test_the_default_config_entry_is_disabled_and_keyed_to_the_gateway():
    import tempfile
    from pathlib import Path

    from cascade.config import ConfigManager

    with tempfile.TemporaryDirectory() as tmp:
        manager = ConfigManager(str(Path(tmp) / "config.yaml"))
        entry = manager.data["providers"]["vercel"]

    assert entry["enabled"] is False
    assert entry["base_url"] == "https://ai-gateway.vercel.sh/v1"
    assert entry["api_key"] == "${AI_GATEWAY_API_KEY}"
    assert entry["provider_preferences"] == {"sort": "cost"}


def test_a_plain_endpoint_sends_no_routing_or_extras():
    # The hooks default to None on the shared lane, so local/glm/kimi/deepseek
    # payloads are unchanged by this feature.
    from cascade.providers.openai_compatible import OpenAICompatibleProvider

    plain = OpenAICompatibleProvider(ProviderConfig(api_key="", model="qwen36"))
    assert plain._routing_preferences() is None
    assert plain._extra_payload() is None
    json.dumps(plain._headers())  # headers stay serializable/no auth without a key
