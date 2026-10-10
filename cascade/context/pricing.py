"""Cache-aware cost estimation.

Cascade already records the full prompt-side split (fresh input, cache reads,
cache writes, output) on every ``Usage``. What it could not do was price it:
a session that re-read 4M cached tokens looked identical to one that burned
4M fresh tokens, so the only visible number was alarming and meaningless.

Cache reads are an order of magnitude cheaper than fresh input, and cache
writes carry a premium -- pricing them separately is the difference between
"4M tokens" and "$0.31, 93% of it cache reads".

Rates are USD per million tokens. Providers that report real cost
(OpenRouter) always win over these estimates; this table is the fallback for
providers that do not, and for showing what a subscription-proxied session
WOULD have cost on the API.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..providers.usage import Usage
# The provenance vocabulary lives in a dependency-free leaf module so the run
# ledger can label a figure without importing this table; re-exported here so
# a caller that prices something also gets the words for what it got.
from .cost_source import (  # noqa: F401
    ESTIMATED,
    FREE,
    REPORTED,
    SUBSCRIPTION,
    UNKNOWN,
    CostSource,
    format_ledger_cost,
    format_money,
    is_measured,
    is_subscription,
    merge_cost_source,
    total_cost_source,
)


@dataclass(frozen=True)
class Rate:
    """USD per million tokens, by token kind."""

    input: float
    output: float
    # Anthropic: reads 0.1x input, 5m writes 1.25x, 1h writes 2x.
    # OpenAI/DeepSeek-family: reads ~0.1x, writes not billed separately.
    cache_read_multiplier: float = 0.1
    cache_write_multiplier: float = 1.25
    # Tiered pricing: above ``cliff_tokens`` prompt tokens the whole request
    # bills at ``cliff_input``/``cliff_output`` instead. The cache multipliers
    # are deliberately shared -- on the models that publish a cliff, the cached
    # rates step up by the same factor as fresh input, so the ratio holds.
    cliff_tokens: int | None = None
    cliff_input: float | None = None
    cliff_output: float | None = None

    def _tier(self, usage: Usage) -> tuple[float, float]:
        """The (input, output) rates this usage actually bills at."""
        above = (
            self.cliff_tokens is not None
            and usage.prompt_total > self.cliff_tokens
            and self.cliff_input is not None
            and self.cliff_output is not None
        )
        if above:
            return float(self.cliff_input), float(self.cliff_output)
        return self.input, self.output

    def cost(self, usage: Usage) -> float:
        """USD for *usage* under this rate."""
        million = 1_000_000
        rate_in, rate_out = self._tier(usage)
        return (
            usage.input * rate_in
            + usage.cache_read * rate_in * self.cache_read_multiplier
            + usage.cache_write * rate_in * self.cache_write_multiplier
            + usage.output * rate_out
        ) / million


# Exact model ids first; substring fallbacks below. Prices are list rates as
# of 2026-08; a provider-reported cost always overrides them.
MODEL_RATES: dict[str, Rate] = {
    "claude-opus-5": Rate(5.0, 25.0),
    "claude-opus-5-fast": Rate(10.0, 50.0),
    "claude-opus-4-8": Rate(5.0, 25.0),
    "claude-sonnet-5": Rate(3.0, 15.0),
    # Tiered: verified 2026-08-21 against OpenRouter's
    # /models/openai/gpt-5.6-luna/endpoints, whose pricing.overrides double
    # prompt, cache-read and cache-write above 272,000 prompt tokens (and
    # raise completion 1.5x). Kept in this static table rather than fed from
    # live metadata because pricing must stay pure and synchronous; the
    # budget layer reads the same cliff from the live API, so an out-of-date
    # entry here costs an estimate's accuracy, never a routing decision.
    "gpt-5.6-luna": Rate(
        0.2, 1.2, cliff_tokens=272_000, cliff_input=0.4, cliff_output=1.8
    ),
    # Same list price and the same cliff as plain luna -- pro differs in how
    # much it thinks, not what a token costs. Without this entry it fell
    # through to the gpt-5 substring at 1.25/10.0, overstating it ~6x.
    "gpt-5.6-luna-pro": Rate(
        0.2, 1.2, cliff_tokens=272_000, cliff_input=0.4, cliff_output=1.8
    ),
    # Verified with luna, same day, same endpoints API. Sol's cliff raises
    # completion 1.5x rather than doubling it, as luna's does.
    "gpt-5.6-sol": Rate(
        2.0, 10.0, cliff_tokens=272_000, cliff_input=4.0, cliff_output=15.0
    ),
    "gpt-5.6-sol-pro": Rate(
        2.0, 10.0, cliff_tokens=272_000, cliff_input=4.0, cliff_output=15.0
    ),
    "gpt-5.6-terra": Rate(1.0, 6.0),
    "gpt-5.6-terra-pro": Rate(1.0, 6.0),
    # The bulk worker lane, and so the largest single source of billed tokens.
    # It had no entry at all, which made every cost on it UNKNOWN -- an honest
    # answer, but a useless one for the lane that dominates the bill. Flat: its
    # endpoints publish no pricing.overrides, so there is no cliff to cross.
    # Cache reads bill $0.0028/M on flash and $0.0036/M on pro (OpenRouter,
    # 2026-10-10): far below the 0.1x default, and most of every prompt.
    "mimo-v2.5": Rate(0.14, 0.28, cache_read_multiplier=0.02),
    "mimo-v2.5-pro": Rate(0.435, 0.87, cache_read_multiplier=0.0036 / 0.435),
    "mimo-v2.6-flash": Rate(0.14, 0.28, cache_read_multiplier=0.02),
    "mimo-v2.6-pro": Rate(0.435, 0.87, cache_read_multiplier=0.0036 / 0.435),
}

# Matched against a lowercased model id when no exact entry exists.
SUBSTRING_RATES: tuple[tuple[str, Rate], ...] = (
    ("opus-5-fast", Rate(10.0, 50.0)),
    ("opus", Rate(5.0, 25.0)),
    ("sonnet", Rate(3.0, 15.0)),
    ("haiku", Rate(1.0, 5.0)),
    ("terra-pro", Rate(1.0, 6.0)),
    ("terra", Rate(1.0, 6.0)),
    ("gpt-5", Rate(1.25, 10.0)),
    ("deepseek-v4-flash", Rate(0.27, 1.1)),
    ("deepseek", Rate(0.27, 1.1)),
    # z-ai/glm-5.2 on OpenRouter, verified 2026-08-02 across 34 endpoints
    # (CoreWeave 0.76/2.42; the field spans 0.72-0.92 in).
    ("glm-5", Rate(0.76, 2.42)),
    ("glm", Rate(0.76, 2.42)),
    ("kimi", Rate(0.6, 2.5)),
    ("gemini-3.1-pro", Rate(1.25, 10.0)),
    ("gemini", Rate(0.3, 2.5)),
    ("step-3.7-flash", Rate(0.1, 0.4)),
    ("gpt-oss", Rate(0.05, 0.25)),
)

# Lanes that cost nothing per token: keyless, self-hosted models on hardware
# you (or a friend) already run and reach over the tailnet/localhost. Their
# tokens are real; their marginal price is 0. This is keyed on the LANE name,
# not the model id: the same model (e.g. deepseek-v4-flash) is served both by
# a metered OpenRouter lane and by the free exo lane, so only the lane can say
# which one produced the tokens. ``glm`` is deliberately absent -- it is a
# metered z.ai lane and must be priced from the rate table, not zeroed.
FREE_PROVIDERS = frozenset({"local", "deepseek", "kimi"})


def rate_for(model: str) -> Rate | None:
    """The billing rate for *model*, or None when it is unknown."""
    key = (model or "").strip()
    if not key:
        return None
    if key in MODEL_RATES:
        return MODEL_RATES[key]
    lowered = key.lower()
    # Strip an "openrouter-style" vendor prefix: "anthropic/claude-opus-5".
    tail = lowered.rsplit("/", 1)[-1]
    if tail in MODEL_RATES:
        return MODEL_RATES[tail]
    for needle, rate in SUBSTRING_RATES:
        if needle in lowered:
            return rate
    return None


def priced_cost(
    provider: str,
    model: str,
    usage: Usage,
    subscription: bool = False,
) -> tuple[float | None, str]:
    """USD for *usage* AND where that figure came from.

    A self-hosted/keyless lane is free, full stop -- checked first so a cost
    field that rode along on an OpenAI-compatible response (some inference
    servers echo a computed price) cannot make a genuinely free lane look
    billed. Then *subscription*: the CALLER says whether this lane proxies
    through a flat-rate CLI (``claude -p`` and friends), because the provider
    knows about its OAuth proxy and this table must never guess it from a model
    id. Such a lane has no per-token bill at all, so it returns no figure --
    pricing it from the table would invent a charge nobody was sent, and
    calling it unknown would let it render as $0.00.

    Otherwise a provider-reported cost is authoritative and returned as-is.
    Failing that, the rate table prices the four token kinds separately; None
    means the model's price is unknown (never guess).

    The source is the half that makes the number honest downstream: only
    ``reported`` and ``free`` are measurements, and everything else must be
    displayed as the arithmetic -- or the absence -- that it is.
    """
    if provider in FREE_PROVIDERS:
        return 0.0, FREE
    if subscription:
        return None, SUBSCRIPTION
    if usage.cost is not None:
        return float(usage.cost), REPORTED
    rate = rate_for(model)
    if rate is None:
        return None, UNKNOWN
    return rate.cost(usage), ESTIMATED


def estimate_cost(
    provider: str,
    model: str,
    usage: Usage,
    subscription: bool = False,
) -> float | None:
    """The figure alone, for callers that do not carry provenance."""
    return priced_cost(provider, model, usage, subscription)[0]


def full_price_cost(provider: str, model: str, usage: Usage) -> float | None:
    """What *usage* would have cost with NO caching -- the savings baseline."""
    if provider in FREE_PROVIDERS:
        return 0.0
    rate = rate_for(model)
    if rate is None:
        return None
    uncached = Usage(input=usage.prompt_total, output=usage.output)
    return rate.cost(uncached)


def cache_hit_rate(usage: Usage) -> float:
    """Share of prompt-side tokens served from cache, 0.0-1.0."""
    if usage.prompt_total <= 0:
        return 0.0
    return usage.cache_read / usage.prompt_total


def format_cost(cost: float | None) -> str:
    """Compact USD for a figure with no provenance attached.

    Superseded by ``format_money``, which needs the source and can therefore
    tell "we were billed nothing" from "we do not know". Kept for the couple of
    callers that hold a bare float (the cache-savings baseline), and left with
    its own contract -- "$?" and "<$0.01" -- rather than re-expressed through
    format_money, which renders neither.
    """
    if cost is None:
        return "$?"
    if cost <= 0:
        return "$0.00"
    if cost < 0.01:
        return "<$0.01"
    return f"${cost:.2f}"
