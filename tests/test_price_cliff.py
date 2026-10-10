"""Price-cliff awareness: compaction prefers to stay under a 2x pricing step.

Some models (openai/gpt-5.6-luna) double their prompt AND cache-read price
above a prompt-token threshold, published per endpoint in OpenRouter's
``pricing.overrides``. Cache reads are ~96% of this workload's volume, so
drifting past that cliff doubles the dominant cost term for no capacity
reason. The cliff is a COST boundary, never a capacity one: compaction is
allowed to lower its threshold to it, never to forbid crossing.
"""

import pytest

from cascade.context.budget import (
    _CLIFF_BUFFER,
    _MIN_CLIFF_WORKING_CONTEXT,
    cliff_governs,
    compact_threshold,
    warn_threshold,
)
from cascade.context.pricing import Rate, estimate_cost, rate_for
from cascade.context.cost_source import ESTIMATED, FREE, REPORTED, UNKNOWN
from cascade.providers import openrouter_meta as orm
from cascade.providers.base import ProviderConfig
from cascade.providers.usage import Usage


def _ep(name, ctx, quant="unknown", price=0.0002, tput=100, cliff=None):
    return orm.Endpoint(
        name, ctx, quant, price, price * 6, True, tput, price / 10, True, cliff
    )


# --------------------------------------------------------------------------
# 1. Discovering the cliff from endpoint metadata
# --------------------------------------------------------------------------


def _payload(*endpoints: dict) -> dict:
    return {"data": {"endpoints": list(endpoints)}}


def _raw(name, ctx, overrides=None):
    pricing = {
        "prompt": "0.0000002",
        "completion": "0.0000012",
        "input_cache_read": "0.00000002",
    }
    if overrides is not None:
        pricing["overrides"] = overrides
    return {
        "provider_name": name,
        "context_length": ctx,
        "quantization": "unknown",
        "pricing": pricing,
        "supported_parameters": ["tools", "temperature"],
    }


def test_parse_endpoints_reads_the_price_cliff_from_overrides():
    eps = orm._parse_endpoints(
        _payload(
            _raw(
                "OpenAI",
                1_050_000,
                [{"min_prompt_tokens": 272000, "prompt": "0.0000004"}],
            )
        )
    )
    assert eps[0].price_cliff_tokens == 272_000


def test_parse_endpoints_reports_no_cliff_without_overrides():
    eps = orm._parse_endpoints(_payload(_raw("OpenAI", 1_050_000)))
    assert eps[0].price_cliff_tokens is None


def test_parse_endpoints_takes_the_lowest_of_several_overrides():
    eps = orm._parse_endpoints(
        _payload(
            _raw(
                "OpenAI",
                1_050_000,
                [
                    {"min_prompt_tokens": 500000, "prompt": "0.0000008"},
                    {"min_prompt_tokens": 272000, "prompt": "0.0000004"},
                ],
            )
        )
    )
    assert eps[0].price_cliff_tokens == 272_000


def test_parse_endpoints_ignores_malformed_overrides():
    eps = orm._parse_endpoints(
        _payload(_raw("OpenAI", 1_050_000, ["nonsense", {"prompt": "0.1"}]))
    )
    assert eps[0].price_cliff_tokens is None


def test_analyze_exposes_no_cliff_when_no_routable_endpoint_has_one():
    meta = orm._analyze([_ep("A", 1_000_000), _ep("B", 900_000)])
    assert meta.price_cliff_tokens is None


def test_analyze_takes_the_conservative_cliff_across_the_pinned_set():
    # Both hosts are routable, so a request can land on either: honor the
    # lower cliff rather than the one the leader happens to publish.
    meta = orm._analyze(
        [
            _ep("Leader", 1_000_000, price=0.0001, cliff=400_000),
            _ep("Fallback", 1_000_000, price=0.0002, cliff=272_000),
        ]
    )
    assert meta.recommended_order[0] == "Leader"
    assert meta.price_cliff_tokens == 272_000


def test_analyze_ignores_a_cliff_on_an_endpoint_we_would_not_route_to():
    # The narrow host is dropped by the context floor, so its cliff cannot
    # bind us -- we would never send a request there.
    meta = orm._analyze(
        [
            _ep("Leader", 1_000_000, price=0.0001),
            _ep("Narrow", 96_890, price=0.0004, cliff=8_000),
        ]
    )
    assert "Narrow" not in meta.recommended_order
    assert meta.price_cliff_tokens is None


# --------------------------------------------------------------------------
# 2. The budget authority honors it
# --------------------------------------------------------------------------


class TestCompactThresholdWithCliff:
    WINDOW = 1_050_000

    def test_no_cliff_is_unchanged(self):
        assert compact_threshold(self.WINDOW, cliff=None) == compact_threshold(
            self.WINDOW
        )

    def test_cliff_below_the_window_threshold_lowers_it(self):
        assert compact_threshold(self.WINDOW, cliff=272_000) == (
            272_000 - _CLIFF_BUFFER
        )

    def test_cliff_never_raises_the_threshold(self):
        # A cliff above what the window rules already allow is inert.
        plain = compact_threshold(self.WINDOW)
        assert compact_threshold(self.WINDOW, cliff=plain + 500_000) == plain

    def test_too_small_a_cliff_is_ignored(self):
        # An 8k cliff on a 1M model would thrash, not save money.
        assert compact_threshold(self.WINDOW, cliff=8_000) == compact_threshold(
            self.WINDOW
        )

    def test_the_floor_is_the_boundary(self):
        just_under = _MIN_CLIFF_WORKING_CONTEXT + _CLIFF_BUFFER - 1
        assert compact_threshold(self.WINDOW, cliff=just_under) == compact_threshold(
            self.WINDOW
        )
        just_over = _MIN_CLIFF_WORKING_CONTEXT + _CLIFF_BUFFER
        assert compact_threshold(self.WINDOW, cliff=just_over) == (
            just_over - _CLIFF_BUFFER
        )

    def test_warn_threshold_tracks_the_lowered_compaction_point(self):
        warn = warn_threshold(self.WINDOW, cliff=272_000)
        assert warn < compact_threshold(self.WINDOW, cliff=272_000)
        assert warn < warn_threshold(self.WINDOW)

    def test_cliff_governs_predicate(self):
        assert cliff_governs(self.WINDOW, cliff=272_000) is True
        assert cliff_governs(self.WINDOW, cliff=None) is False
        assert cliff_governs(self.WINDOW, cliff=8_000) is False
        assert cliff_governs(128_000, cliff=272_000) is False


def test_should_compact_fires_at_the_cliff():
    from cascade.conversation import should_compact
    from cascade.state import ChatMessage

    msgs = [ChatMessage(role="you", content="hi")]
    anchor = Usage(input=300_000, output=0)
    assert should_compact(msgs, "openrouter", configured_window=1_050_000) is False
    assert (
        should_compact(
            msgs, "openrouter", configured_window=1_050_000, anchor=anchor
        )
        is False
    )
    assert (
        should_compact(
            msgs,
            "openrouter",
            configured_window=1_050_000,
            anchor=anchor,
            cliff=272_000,
        )
        is True
    )


# --------------------------------------------------------------------------
# 3. Config: threading and the escape hatch
# --------------------------------------------------------------------------


def test_provider_config_defaults_to_respecting_the_cliff():
    cfg = ProviderConfig(api_key="k", model="m")
    assert cfg.respect_price_cliff is True
    assert cfg.price_cliff_tokens is None
    assert cfg.effective_price_cliff is None


def test_effective_price_cliff_honors_the_toggle():
    on = ProviderConfig(api_key="k", model="m", price_cliff_tokens=272_000)
    assert on.effective_price_cliff == 272_000
    off = ProviderConfig(
        api_key="k",
        model="m",
        price_cliff_tokens=272_000,
        respect_price_cliff=False,
    )
    assert off.effective_price_cliff is None


def _config_with(**provider_fields):
    from cascade.config import ConfigManager

    cfg = ConfigManager.__new__(ConfigManager)
    cfg.data = {
        "providers": {
            "openrouter": {
                "enabled": True,
                "api_key": "sk-test",
                "model": "openai/gpt-5.6-luna",
                **provider_fields,
            }
        }
    }
    return cfg


def test_config_reads_the_cliff_toggle():
    assert _config_with().get_provider_config("openrouter").respect_price_cliff is True
    disabled = _config_with(respect_price_cliff=False).get_provider_config(
        "openrouter"
    )
    assert disabled.respect_price_cliff is False
    pinned = _config_with(price_cliff_tokens=200_000).get_provider_config("openrouter")
    assert pinned.price_cliff_tokens == 200_000


class _Meta:
    effective_context = 1_050_000
    recommended_order = ()
    endpoints = ()
    supports_temperature = True
    price_cliff_tokens = 272_000


def _provider(**fields):
    from unittest.mock import patch

    from cascade.providers.openrouter import OpenRouterProvider

    cfg = ProviderConfig(api_key="k", model="openai/gpt-5.6-luna", **fields)
    prov = OpenRouterProvider(cfg)
    with patch(
        "cascade.providers.openrouter_meta.model_meta", return_value=_Meta()
    ), patch("cascade.providers.openrouter._META_ENABLED", True):
        prov._apply_meta()
    return prov


def test_apply_meta_adopts_the_discovered_cliff():
    assert _provider().config.price_cliff_tokens == 272_000


def test_apply_meta_leaves_the_cliff_alone_when_disabled():
    prov = _provider(respect_price_cliff=False)
    assert prov.config.price_cliff_tokens is None
    assert prov.config.effective_price_cliff is None


def test_apply_meta_does_not_override_a_configured_cliff():
    assert _provider(price_cliff_tokens=150_000).config.price_cliff_tokens == 150_000


# --------------------------------------------------------------------------
# 4. Pricing: an estimate above the cliff is not the below-cliff rate
# --------------------------------------------------------------------------


LUNA = Rate(0.2, 1.2, cliff_tokens=272_000, cliff_input=0.4, cliff_output=1.8)


def test_rate_below_the_cliff_prices_at_the_base_rate():
    usage = Usage(input=0, cache_read=100_000, output=1_000)
    assert LUNA.cost(usage) == pytest.approx(
        (100_000 * 0.2 * 0.1 + 1_000 * 1.2) / 1_000_000
    )


def test_rate_above_the_cliff_prices_at_the_raised_rate():
    usage = Usage(input=0, cache_read=300_000, output=1_000)
    assert LUNA.cost(usage) == pytest.approx(
        (300_000 * 0.4 * 0.1 + 1_000 * 1.8) / 1_000_000
    )


def test_the_cliff_doubles_the_dominant_cache_read_term():
    below = LUNA.cost(Usage(cache_read=271_000))
    above = LUNA.cost(Usage(cache_read=273_000))
    assert above / below == pytest.approx(2.0, rel=0.02)


def test_a_rate_without_a_cliff_is_flat():
    flat = Rate(1.0, 6.0)
    assert flat.cost(Usage(input=10_000_000)) == pytest.approx(10.0)


def test_luna_is_priced_from_its_endpoint_metadata():
    rate = rate_for("openai/gpt-5.6-luna")
    assert rate is not None
    assert rate.cliff_tokens == 272_000
    assert rate.input == 0.2
    assert rate.cliff_input == 0.4


def test_provenance_is_unaffected_by_the_cliff():
    from cascade.context.pricing import priced_cost

    above = Usage(input=300_000, output=100)
    assert priced_cost("openrouter", "openai/gpt-5.6-luna", above)[1] == ESTIMATED
    assert priced_cost("local", "openai/gpt-5.6-luna", above)[1] == FREE
    reported = Usage(input=300_000, output=100, cost=1.23)
    assert priced_cost("openrouter", "openai/gpt-5.6-luna", reported) == (
        1.23,
        REPORTED,
    )
    assert priced_cost("openrouter", "who-knows", above) == (None, UNKNOWN)


def test_estimate_cost_above_the_cliff_is_not_the_below_cliff_number():
    cheap = estimate_cost(
        "openrouter", "openai/gpt-5.6-luna", Usage(cache_read=200_000)
    )
    dear = estimate_cost(
        "openrouter", "openai/gpt-5.6-luna", Usage(cache_read=400_000)
    )
    assert dear > 2 * cheap


class TestChainRatesAreReal:
    """The live chain's models price from verified numbers, not a substring guess.

    Each was read from OpenRouter's /models/{slug}/endpoints on 2026-08-28. A
    wrong rate here is invisible: it produces a confident ESTIMATED figure that
    is simply incorrect, which is the failure cost_source exists to prevent.
    """

    def test_luna_pro_is_not_priced_as_a_generic_gpt5(self):
        from cascade.context.pricing import rate_for

        rate = rate_for("openai/gpt-5.6-luna-pro")
        # Pro differs in how much it thinks, not in what a token costs.
        assert (rate.input, rate.output) == (0.2, 1.2)
        assert rate.cliff_tokens == 272_000

    def test_sol_carries_its_own_cliff(self):
        from cascade.context.pricing import rate_for

        rate = rate_for("openai/gpt-5.6-sol")
        assert (rate.input, rate.output) == (2.0, 10.0)
        # Sol raises completion 1.5x above the cliff rather than doubling it.
        assert (rate.cliff_tokens, rate.cliff_input, rate.cliff_output) == (
            272_000, 4.0, 15.0,
        )

    def test_the_bulk_worker_lane_has_a_rate_at_all(self):
        from cascade.context.pricing import rate_for

        # mimo had no entry, so every cost on the highest-volume lane resolved
        # to UNKNOWN -- honest, but useless for the lane that dominates the bill.
        rate = rate_for("xiaomi/mimo-v2.5")
        assert rate is not None
        # OpenRouter's list price on 2026-10-10 (it was 0.12/0.24 in August).
        assert (rate.input, rate.output) == (0.14, 0.28)
        # Its endpoints publish no pricing.overrides: there is no cliff to cross.
        assert rate.cliff_tokens is None

    def test_a_prompt_over_the_cliff_costs_more_than_one_under_it(self):
        from cascade.context.pricing import rate_for
        from cascade.providers.usage import Usage

        rate = rate_for("openai/gpt-5.6-luna")
        under = rate.cost(Usage(input=200_000, output=1_000))
        over = rate.cost(Usage(input=400_000, output=1_000))
        # Twice the prompt at twice the rate is more than twice the cost.
        assert over > under * 2
