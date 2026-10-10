"""Cache-aware cost estimation.

The motivating case: a 3-turn Opus planning session recorded 4.01M prompt
tokens and 66k output. Priced naively that looks like ~$20; almost all of it
was cache reads billed at a tenth of fresh input, so the honest number is a
few dollars. These tests pin that distinction.
"""

import pytest

from cascade.context.pricing import (
    cache_hit_rate,
    estimate_cost,
    format_cost,
    full_price_cost,
    rate_for,
)
from cascade.providers.usage import Usage


def test_cache_reads_are_an_order_of_magnitude_cheaper():
    fresh = Usage(input=1_000_000, output=0)
    cached = Usage(input=0, cache_read=1_000_000, output=0)
    fresh_cost = estimate_cost("claude", "claude-opus-5", fresh)
    cached_cost = estimate_cost("claude", "claude-opus-5", cached)
    assert fresh_cost == pytest.approx(5.0)
    assert cached_cost == pytest.approx(0.5)


def test_the_real_amina_session_prices_honestly():
    # hot-brick: 4.01M prompt-side, 66k out, overwhelmingly cache reads.
    usage = Usage(
        input=140_000, cache_read=3_800_000, cache_write=70_000, output=66_000,
    )
    cost = estimate_cost("claude", "claude-opus-5", usage)
    naive = 4_010_000 / 1_000_000 * 5.0 + 66_000 / 1_000_000 * 25.0
    assert cost < naive / 2, "cache reads must not be billed as fresh input"
    assert 3.0 < cost < 12.0


def test_provider_reported_cost_wins_over_the_estimate():
    usage = Usage(input=1_000_000, output=1_000_000, cost=0.42)
    assert estimate_cost("openrouter", "deepseek/deepseek-v4-flash-0731", usage) == 0.42


def test_self_hosted_endpoints_are_free():
    usage = Usage(input=5_000_000, output=100_000)
    assert estimate_cost("deepseek", "whatever-local-model", usage) == 0.0
    assert estimate_cost("local", "qwen36", usage) == 0.0
    assert estimate_cost("kimi", "kimi-k3", usage) == 0.0


def test_a_free_lane_stays_free_even_if_a_cost_field_rode_along():
    # The exo deepseek lane is an OpenAI-compatible endpoint; a stray reported
    # cost (server-echoed or a proxy's estimate) must not make a genuinely free
    # self-hosted lane look billed. Live bug: a one-word reply "cost" $0.00033.
    usage = Usage(input=1_200, output=3, cost=0.00032765)
    assert estimate_cost("deepseek", "deepseek-v4-flash", usage) == 0.0


def test_glm_is_a_metered_lane_priced_from_the_rate_table():
    # z.ai glm is metered, not a free exo lane. It must estimate from the rate
    # table (a real number), never return None (untracked) or 0.0 (free).
    usage = Usage(input=200_000, output=5_000)
    cost = estimate_cost("glm", "glm-5.2", usage)
    assert cost is not None and cost > 0


def test_openrouter_deepseek_is_still_priced_as_real_money():
    # The SAME model id on the metered OpenRouter lane must NOT be zeroed.
    usage = Usage(input=200_000, output=5_000)
    cost = estimate_cost("openrouter", "deepseek/deepseek-v4-flash-0731", usage)
    assert cost is not None and cost > 0


def test_mimo_lanes_price_at_their_published_rates():
    # OpenRouter's list on 2026-10-10: v2.5 and v2.6-flash bill $0.14/$0.28 per
    # M with cache reads at $0.0028 -- 0.02x input, not the 0.1x default, on a
    # workload where cache reads are most of the prompt.
    usage = Usage(input=1_000_000, cache_read=1_000_000, output=1_000_000)
    for model in ("xiaomi/mimo-v2.5", "xiaomi/mimo-v2.6-flash"):
        assert estimate_cost("openrouter", model, usage) == pytest.approx(0.14 + 0.0028 + 0.28)
    for model in ("xiaomi/mimo-v2.5-pro", "xiaomi/mimo-v2.6-pro"):
        assert estimate_cost("openrouter", model, usage) == pytest.approx(0.435 + 0.0036 + 0.87)


def test_unknown_model_on_a_metered_lane_returns_none():
    assert estimate_cost("glm", "some-unlisted-model", Usage(input=10)) is None


def test_unknown_model_returns_none_rather_than_guessing():
    assert rate_for("some-model-nobody-has-heard-of") is None
    assert estimate_cost("openai", "some-model-nobody-has-heard-of", Usage(input=10)) is None


def test_vendor_prefixed_ids_resolve():
    assert rate_for("anthropic/claude-opus-5") is not None
    assert rate_for("openai/gpt-5.6-terra-pro").input == 1.0


def test_opus_fast_is_priced_at_double():
    assert rate_for("claude-opus-5-fast").input == 10.0
    assert rate_for("claude-opus-5").input == 5.0


def test_full_price_cost_is_the_no_cache_baseline():
    usage = Usage(input=100_000, cache_read=900_000, output=0)
    actual = estimate_cost("claude", "claude-opus-5", usage)
    baseline = full_price_cost("claude", "claude-opus-5", usage)
    assert baseline == pytest.approx(5.0)
    assert actual < baseline


def test_cache_hit_rate():
    assert cache_hit_rate(Usage(input=100, cache_read=900)) == pytest.approx(0.9)
    assert cache_hit_rate(Usage()) == 0.0


@pytest.mark.parametrize("value,expected", [
    (None, "$?"), (0, "$0.00"), (0.004, "<$0.01"), (1.239, "$1.24"),
])
def test_format_cost(value, expected):
    assert format_cost(value) == expected


def test_state_keeps_the_cache_split():
    from cascade.state import CascadeState

    state = CascadeState()
    state.update_tokens("claude", 1000, 50, cache_read=900, cache_write=40)
    row = state.provider_usage["claude"]
    assert row["input"] == 1000
    assert row["cache_read"] == 900
    assert row["cache_write"] == 40


def test_exit_receipt_reports_the_cache_share():
    from cascade.screens.exit import SessionReceipt

    receipt = SessionReceipt(
        session_id="s", uptime="01:00", messages_sent=3, messages_received=3,
        tokens={"claude": 4_076_000},
        usage={"claude": {
            "input": 4_010_000, "output": 66_000,
            "cache_read": 3_800_000, "cache_write": 70_000,
            "cost": 5.0, "model": "claude-opus-5",
        }},
    )
    row = receipt._cache_row(140)
    assert row is not None
    plain = row.plain
    assert "cache" in plain
    assert "95%" in plain  # 3.8M of 4.01M prompt tokens
    assert "saved" in plain


# -- the subscription lane -------------------------------------------------

def test_a_subscription_lane_is_not_metered_rather_than_unknown():
    """priced_cost must be TOLD; it never guesses at an OAuth CLI proxy.

    The provider knows it is proxying through `claude -p` on a subscription;
    the rate table does not and must not try to infer it from the model id.
    """
    from cascade.context.cost_source import FREE, SUBSCRIPTION, UNKNOWN
    from cascade.context.pricing import priced_cost

    usage = Usage(input=100_000, output=10_000)
    # Same call, one flag apart.
    assert priced_cost("claude", "claude-fable-5", usage) == (None, UNKNOWN)
    assert priced_cost("claude", "claude-fable-5", usage, subscription=True) == (
        None, SUBSCRIPTION,
    )
    # Even a model that HAS a rate is not metered when the lane is a proxy;
    # the table would otherwise invent a bill nobody was sent.
    assert priced_cost("claude", "claude-opus-5", usage, subscription=True) == (
        None, SUBSCRIPTION,
    )
    # A cost field riding along on the response is not a bill either.
    billed = Usage(input=10, output=10, cost=0.42)
    assert priced_cost("claude", "claude-opus-5", billed, subscription=True) == (
        None, SUBSCRIPTION,
    )
    # A keyless self-hosted lane still wins: it cannot be a subscription.
    assert priced_cost("local", "qwen36", usage, subscription=True) == (0.0, FREE)


def test_estimate_cost_passes_the_subscription_flag_through():
    from cascade.context.pricing import estimate_cost as estimate

    assert estimate("claude", "claude-opus-5", Usage(input=10), subscription=True) is None
