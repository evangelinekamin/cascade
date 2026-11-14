"""Live OpenRouter endpoint metadata: conservative window + quality-ranked order."""

from unittest.mock import MagicMock, patch

from cascade.providers import openrouter_meta as orm
from cascade.providers.openrouter_meta import Endpoint, ModelMeta, _analyze, model_meta
from cascade.providers.base import ProviderConfig
from cascade.providers.openrouter import OpenRouterProvider


def _ep(name, ctx, quant, price=0.0, tput=None, tools=True, cache_read=None, out=0.0, temp=True):
    return Endpoint(name, ctx, quant, price, out, tools, tput, cache_read, temp)


def test_analyze_flags_no_temperature_support_when_no_endpoint_accepts_it():
    # A reasoning model: none of its endpoints accept `temperature`.
    reasoning = [_ep("OpenAI", 1_000_000, "unknown", temp=False)]
    assert _analyze(reasoning).supports_temperature is False
    # A normal model with a temperature-capable endpoint.
    normal = [_ep("DeepInfra", 128000, "bf16", temp=True)]
    assert _analyze(normal).supports_temperature is True


def test_parse_endpoints_reads_temperature_support():
    eps = orm._parse_endpoints(
        {"data": {"endpoints": [
            {"provider_name": "OpenAI", "context_length": 1000000, "quantization": "unknown",
             "pricing": {"prompt": "0.000001", "completion": "0.000002"},
             "supported_parameters": ["tools", "tool_choice", "reasoning"]},
        ]}}
    )
    assert eps[0].supports_tools is True
    assert eps[0].supports_temperature is False


def test_analyze_ranks_unquantized_cheapest_first_and_keeps_quantized():
    # Unquantized StreamLake is cheapest per cache-weighted token, so it leads
    # despite being slowest. fp4/fp8 hosts are penalized, not excluded, so they
    # remain in the order -- and the window is the conservative min across the
    # pinned set (Novita's 64k), since a request could route there on fallback.
    eps = [
        _ep("StreamLake", 128000, "unknown", price=0.0002, tput=50),
        _ep("DeepInfra", 163840, "fp4", price=0.00032, tput=100),
        _ep("Novita", 64000, "fp8", price=0.0004, tput=200),
    ]
    meta = _analyze(eps)
    assert meta.recommended_order[0] == "StreamLake"
    assert set(meta.recommended_order) == {"StreamLake", "DeepInfra", "Novita"}
    assert meta.effective_context == 64000


def test_analyze_ranks_all_unquantized_by_composite_cost_and_speed():
    # All faithful, so the score reduces to cost (cache-weighted) and speed: C is
    # both cheapest and fastest, B next, A (priciest, slowest) last.
    eps = [
        _ep("A", 128000, "unknown", price=0.0003, tput=50),
        _ep("B", 200000, "bf16", price=0.0002, tput=100),
        _ep("C", 150000, "fp16", price=0.0001, tput=100),
    ]
    meta = _analyze(eps)
    assert meta.effective_context == 128000  # conservative min across pinned set
    assert meta.recommended_order == ("C", "B", "A")


def test_cache_read_price_dominates_ranking():
    # Groq lists a higher sticker (prompt) price but a deep cache-read discount;
    # the other host is cheaper on fresh prompts but never discounts cache reads.
    # For a 95%-cache workload Groq is far cheaper overall, so it must rank first.
    eps = [
        _ep("Groq", 131072, "unknown", price=0.0000005, cache_read=0.00000005, tput=500),
        _ep("Other", 131072, "unknown", price=0.0000002, cache_read=None, tput=500),
    ]
    meta = _analyze(eps)
    assert meta.recommended_order[0] == "Groq"


def test_quantization_is_a_soft_penalty_that_a_cheaper_host_can_overcome():
    # A much cheaper fp4 host outranks a pricier unquantized one -- the penalty is
    # weighed, not absolute -- but both are retained.
    eps = [
        _ep("Unq", 128000, "bf16", price=0.0003, tput=100),
        _ep("Quant", 128000, "fp4", price=0.0002, tput=100),
    ]
    meta = _analyze(eps)
    assert meta.recommended_order == ("Quant", "Unq")


def test_prefer_unquantized_flag_toggles_the_faithfulness_penalty():
    # Identical cost and speed: with the penalty the unquantized host wins; with it
    # disabled the two tie and input order stands -- proving the flag gates quant.
    eps = [
        _ep("Quant", 128000, "fp8", price=0.0002, tput=100),
        _ep("Unq", 128000, "bf16", price=0.0002, tput=100),
    ]
    assert _analyze(eps, prefer_unquantized=True).recommended_order == ("Unq", "Quant")
    assert _analyze(eps, prefer_unquantized=False).recommended_order == ("Quant", "Unq")


def test_parse_endpoints_reads_cache_read_price():
    eps = orm._parse_endpoints(
        {
            "data": {
                "endpoints": [
                    {
                        "provider_name": "Groq",
                        "context_length": 131072,
                        "quantization": "unknown",
                        "pricing": {
                            "prompt": "0.0000005",
                            "completion": "0.0000008",
                            "input_cache_read": "0.00000005",
                        },
                        "supported_parameters": ["tools"],
                    }
                ]
            }
        }
    )
    assert eps[0].cache_read_price == 5e-8
    assert eps[0].effective_input_price == 5e-8  # cache price wins when present


def test_analyze_falls_back_to_quantized_when_no_unquantized_exists():
    meta = _analyze([_ep("X", 64000, "fp8", tput=200)])
    assert meta.effective_context == 64000
    assert meta.recommended_order == ("X",)


def test_model_meta_is_best_effort_on_failure_and_caches_success():
    orm._cache.clear()
    with patch.object(orm.httpx, "get", side_effect=Exception("no net")):
        assert model_meta("deepseek/x") is None
    assert "deepseek/x" not in orm._cache  # transient failure is retryable

    resp = MagicMock()
    resp.raise_for_status.return_value = None
    resp.json.return_value = {
        "data": {
            "endpoints": [
                {
                    "provider_name": "StreamLake",
                    "context_length": 128000,
                    "quantization": "unknown",
                    "pricing": {"prompt": "0.0000002", "completion": "0.0000008"},
                    "supported_parameters": ["tools", "tool_choice"],
                    "throughput_last_30m": 50,
                }
            ]
        }
    }
    with patch.object(orm.httpx, "get", return_value=resp):
        meta = model_meta("deepseek/y")
    assert meta.effective_context == 128000
    assert "deepseek/y" in orm._cache


def test_apply_meta_sets_window_and_leaves_order_to_the_request():
    prov = OpenRouterProvider(ProviderConfig(api_key="k", model="deepseek/x"))
    fake = ModelMeta(128000, ("StreamLake",), ())
    with patch("cascade.providers.openrouter_meta.model_meta", return_value=fake):
        prov._apply_meta()
    assert prov.config.context_window == 128000
    prefs = prov.config.provider_preferences
    assert prefs["require_parameters"] is True
    # The order is deliberately NOT baked into the config here: one order
    # computed for one model is inert for every other model the lane runs.
    assert "order" not in prefs
    # It is resolved per request instead, against the model being called.
    with patch("cascade.providers.openrouter_meta.model_meta", return_value=fake):
        assert prov._prefs_for("deepseek/x")["order"] == ["StreamLake"]


def test_apply_meta_respects_explicit_config():
    prov = OpenRouterProvider(
        ProviderConfig(
            api_key="k",
            model="deepseek/x",
            context_window=999,
            provider_preferences={"order": ["Baidu"]},
        )
    )
    fake = ModelMeta(128000, ("StreamLake",), ())
    with patch("cascade.providers.openrouter_meta.model_meta", return_value=fake):
        prov._apply_meta()
    assert prov.config.context_window == 999  # explicit window not overridden
    assert prov.config.provider_preferences["order"] == ["Baidu"]  # explicit order kept


def test_apply_meta_disables_temperature_for_a_reasoning_model():
    prov = OpenRouterProvider(ProviderConfig(api_key="k", model="openai/gpt-5.6-luna"))
    fake = ModelMeta(1_000_000, ("OpenAI",), (), supports_temperature=False)
    with patch("cascade.providers.openrouter_meta.model_meta", return_value=fake):
        prov._apply_meta()
    assert prov._send_temperature is False
    assert prov._temperature_to_send() is None


def test_apply_meta_runs_once():
    prov = OpenRouterProvider(ProviderConfig(api_key="k", model="deepseek/x"))
    with patch("cascade.providers.openrouter_meta.model_meta", return_value=None) as mm:
        prov._apply_meta()
        prov._apply_meta()
    assert mm.call_count == 1


def test_switching_models_re_derives_metadata():
    """/model changes config.model on a LIVE provider.

    A one-shot latch left every derived fact computed for whichever model came
    first. Switching from a model that accepts `temperature` to a reasoning
    model that rejects it kept sending it, and with require_parameters that
    filters out every endpoint -- a 404 "No endpoints found that can handle
    the requested parameters", which is exactly what a mid-session switch to
    terra-pro produced.
    """
    prov = OpenRouterProvider(ProviderConfig(api_key="k", model="z-ai/glm-5.2"))

    takes_temp = ModelMeta(128000, ("Decart",), (), supports_temperature=True)
    with patch("cascade.providers.openrouter_meta.model_meta", return_value=takes_temp):
        prov._apply_meta()
    assert prov._temperature_to_send() is not None

    # The user runs /model and lands on a reasoning model.
    prov.config.model = "openai/gpt-5.6-terra-pro"
    rejects_temp = ModelMeta(1050000, ("OpenAI",), (), supports_temperature=False)
    with patch("cascade.providers.openrouter_meta.model_meta", return_value=rejects_temp):
        prov._apply_meta()
    assert prov._temperature_to_send() is None, (
        "temperature must be dropped for a model whose endpoints reject it"
    )

    # ...and back again: the suppression must not be sticky either.
    prov.config.model = "z-ai/glm-5.2"
    with patch("cascade.providers.openrouter_meta.model_meta", return_value=takes_temp):
        prov._apply_meta()
    assert prov._temperature_to_send() is not None


def test_metadata_is_not_re_fetched_for_the_same_model():
    """Re-deriving per model must not mean re-deriving per request."""
    prov = OpenRouterProvider(ProviderConfig(api_key="k", model="z-ai/glm-5.2"))
    meta = ModelMeta(128000, ("Decart",), (), supports_temperature=True)
    with patch(
        "cascade.providers.openrouter_meta.model_meta", return_value=meta,
    ) as fetch:
        prov._apply_meta()
        prov._apply_meta()
        prov._apply_meta()
    assert fetch.call_count == 1


def test_a_narrow_host_cannot_cap_the_window_for_every_other_host():
    """The real GLM 5.2 shape: three 1M hosts and one that serves 96k.

    Taking the window as the min across the pinned set let AkashML's 96,890
    drag GLM's usable window down from 1,024,000 -- a 10x cut -- so compaction
    fired roughly ten times earlier than the serving host required and turns
    lost context that was never close to the real limit. A host that cannot
    hold what the leader holds is a bad fallback, not a reason to shrink
    everyone.
    """
    eps = [
        _ep("StreamLake", 1_024_000, "fp8", price=0.0000005824, cache_read=0.00000010816),
        _ep("Novita", 1_048_576, "fp8", price=0.0000005838, cache_read=0.00000010842),
        _ep("Decart", 1_048_576, "fp4", price=0.0000006, cache_read=0.0000001),
        _ep("AkashML", 96_890, "fp8", price=0.00000077, cache_read=0.000000143),
    ]
    meta = _analyze(eps)

    assert meta.effective_context == 1_024_000
    assert "AkashML" not in meta.recommended_order
    # The hosts that can actually serve the window are all still routable.
    assert set(meta.recommended_order) == {"StreamLake", "Novita", "Decart"}


def test_the_leading_host_is_never_dropped_by_the_context_floor():
    """Whatever the leader serves defines the window, so it always survives."""
    eps = [
        _ep("Cheap", 64_000, "unknown", price=0.0000001, cache_read=0.00000001),
        _ep("Roomy", 1_000_000, "unknown", price=0.001, cache_read=0.001),
    ]
    meta = _analyze(eps)

    assert meta.recommended_order[0] == "Cheap"
    assert meta.effective_context == 64_000


def test_comparable_windows_are_all_retained():
    """The floor targets outliers, not ordinary variation between hosts."""
    eps = [
        _ep("A", 200_000, "unknown", price=0.0000001, cache_read=0.00000001),
        _ep("B", 163_840, "unknown", price=0.0000002, cache_read=0.00000002),
        _ep("C", 131_072, "unknown", price=0.0000003, cache_read=0.00000003),
    ]
    meta = _analyze(eps)

    assert set(meta.recommended_order) == {"A", "B", "C"}
    assert meta.effective_context == 131_072


# -- health and operator pins ---------------------------------------------------
#
# 2026-10-22: OpenRouter stopped publishing throughput, so the ranking became
# cost-only and put GMICloud first for mimo-v2.6-flash while its status was -2
# (degraded, 64% uptime): 8-10 s to first token and ~38 tok/s at a 25k prompt,
# against Makora's 1.3 s and ~145 tok/s. A pinned order -- the one way to say
# "use Makora" -- was discarded per request.


def test_parse_endpoints_reads_health_from_status():
    eps = orm._parse_endpoints({"data": {"endpoints": [
        {"provider_name": "GMICloud", "context_length": 1000, "status": -2, "pricing": {}},
        {"provider_name": "Makora", "context_length": 1000, "status": 0, "pricing": {}},
        {"provider_name": "Quiet", "context_length": 1000, "pricing": {}},
    ]}})
    assert [e.healthy for e in eps] == [False, True, True]


def test_an_unhealthy_endpoint_ranks_behind_every_healthy_one():
    degraded = _ep("GMICloud", 1_000_000, "bf16", price=0.1, cache_read=0.001)
    degraded = Endpoint(**{**degraded.__dict__, "healthy": False})
    healthy = _ep("Makora", 1_000_000, "fp8", price=0.2, cache_read=0.002)

    assert _analyze([degraded, healthy]).recommended_order == ("Makora", "GMICloud")


def _served_by(*names):
    return ModelMeta(1_000_000, names[:2], tuple(_ep(n, 1_000_000, "fp8") for n in names))


def test_a_configured_order_leads_for_the_hosts_that_serve_the_model():
    prov = OpenRouterProvider(ProviderConfig(
        api_key="k", model="xiaomi/mimo",
        provider_preferences={"order": ["Makora", "NotServing"]},
    ))
    meta = _served_by("GMICloud", "Io Net", "Makora")
    with patch("cascade.providers.openrouter_meta.model_meta", return_value=meta):
        order = prov._prefs_for("xiaomi/mimo")["order"]

    # The pin leads, a host that does not serve this model is dropped, and the
    # computed ranking fills in behind it without repeating the pin.
    assert order == ["Makora", "GMICloud", "Io Net"]


def test_a_pin_for_another_model_leaves_this_models_ranking_alone():
    prov = OpenRouterProvider(ProviderConfig(
        api_key="k", model="openai/sol", provider_preferences={"order": ["Makora"]},
    ))
    meta = _served_by("OpenAI", "Azure")
    with patch("cascade.providers.openrouter_meta.model_meta", return_value=meta):
        assert prov._prefs_for("openai/sol")["order"] == ["OpenAI", "Azure"]
