"""Token accounting: the single authority for windows, thresholds, and fill.

Every consumer of "how big is the context window", "how full are we", or
"should we compact" resolves through this module, so the number the user
sees, the number the compactor fires on, and the number the ledger
records are the same function. (Claude Code's statusline famously
disagrees with its own compactor; do not reintroduce that bug by
computing occupancy anywhere else.)

Anchoring rule: the last provider response's ``Usage.total`` already
accounts for the entire conversation the model saw plus its reply —
never sum usage across turns. Only the messages appended since that
response are estimated, at ~4 chars/token.
"""

from __future__ import annotations

import os
import re

from ..providers.usage import Usage

# Environment override: hard cap on any resolved window (tokens).
ENV_WINDOW_CAP = "CASCADE_MAX_CONTEXT_TOKENS"

DEFAULT_WINDOW = 128_000

# Per-provider fallback windows, keyed by config-level provider name.
PROVIDER_WINDOWS: dict[str, int] = {
    "claude": 200_000,
    "gemini": 1_000_000,
    # The input a request may carry, not the advertised 400K: the GPT-5-family
    # models on these lanes hold much of that for output, and the Codex lane
    # refuses a payload past 0.7x of it. Compaction and the history budget
    # read this same number, so they stop short of the refusal.
    "openai": 280_000,
    "openrouter": 128_000,
}

# Exact (provider, model) overrides. Grows as models with known windows
# are adopted; checked before the provider fallback. The "claude" provider
# fallback stays 200k for older Opus/Sonnet, so newer large-window models are
# listed explicitly here rather than by moving the fallback.
MODEL_WINDOWS: dict[tuple[str, str], int] = {
    ("claude", "claude-opus-4-8"): 1_000_000,
    ("claude", "claude-opus-5"): 1_000_000,
}

# Substring windows for models reached DIRECT (the endpoint serves the model's
# full window). NOT applied to OpenRouter: there the serving endpoint enforces
# its own context_length -- many host DeepSeek/MiMo at 64-128k -- so trusting the
# model's 1M there risks a hard context-length-exceeded error, where the
# conservative default merely compacts earlier (safe). For a full-window
# OpenRouter endpoint, set the provider's context_window in config.
MODEL_SUBSTRING_WINDOWS: tuple[tuple[str, int], ...] = (
    ("deepseek-v4", 1_000_000),
    ("mimo-v2", 1_000_000),
)

_MILLION_SUFFIX = re.compile(r"\[1m\]", re.IGNORECASE)

_CHARS_PER_TOKEN = 4

# Reserved for the model's reply (and a compaction summary, which must fit
# in the same request). Scaled down for small local windows.
_MAX_OUTPUT_RESERVE = 16_000

# Safety buffer below the effective window at which compaction fires.
_COMPACT_BUFFER = 13_000

# Warning band above the compaction threshold for UI coloring.
_WARN_BAND = 20_000

# A price cliff is a COST boundary, not a capacity one: some models (e.g.
# openai/gpt-5.6-luna) double their prompt AND cache-read price above a prompt
# token count, published per endpoint in OpenRouter's pricing overrides. Cache
# reads are the dominant token kind in agent traffic, so drifting past the cliff
# doubles the bill for no capacity reason. Compaction therefore PREFERS to stay
# under it -- crossing stays possible, it just costs more, and compaction is
# already soft (it summarizes what it can and proceeds).

# Compact just BEFORE the cliff rather than just after it: the round that
# triggers compaction is still sent, so firing exactly at the cliff would pay
# the doubled rate on the very request that noticed.
_CLIFF_BUFFER = 4_000

# Smallest working context a cliff may leave us with. Below this, honoring the
# cliff would compact more often than it saves: a system prompt, the tool
# schemas, and one large file read already run into the tens of thousands of
# tokens, so a lower threshold would summarize the same turns over and over.
# 272k of a 1.05M window is far above this and is honored; a hypothetical 8k
# cliff is ignored.
_MIN_CLIFF_WORKING_CONTEXT = 32_000


def window_for(
    provider: str,
    model: str = "",
    configured: int | None = None,
) -> int:
    """Resolve the context window for a (provider, model) pair.

    Precedence: explicit configuration > [1m] model suffix > exact
    (provider, model) entry > direct-provider substring window (not OpenRouter,
    whose endpoint window varies) > provider fallback > DEFAULT_WINDOW. The
    CASCADE_MAX_CONTEXT_TOKENS environment variable caps the result.
    """
    provider = (provider or "").lower()
    model_l = (model or "").lower()
    substring = next(
        (w for needle, w in MODEL_SUBSTRING_WINDOWS if needle in model_l), None
    )
    if configured:
        window = configured
    elif model and _MILLION_SUFFIX.search(model):
        window = 1_000_000
    elif (provider, model) in MODEL_WINDOWS:
        window = MODEL_WINDOWS[(provider, model)]
    elif substring is not None and provider != "openrouter":
        window = substring
    else:
        window = PROVIDER_WINDOWS.get(provider, DEFAULT_WINDOW)

    cap = os.environ.get(ENV_WINDOW_CAP)
    if cap:
        try:
            window = min(window, int(cap))
        except ValueError:
            pass
    return window


def output_reserve(window: int, max_output: int | None = None) -> int:
    """Tokens held back for the model's reply (never more than 1/4 window)."""
    return min(max_output or _MAX_OUTPUT_RESERVE, _MAX_OUTPUT_RESERVE, window // 4)


def effective_window(window: int, max_output: int | None = None) -> int:
    """Usable context after the output reserve."""
    return window - output_reserve(window, max_output)


def compact_threshold(
    window: int,
    max_output: int | None = None,
    cliff: int | None = None,
) -> int:
    """Token count at which compaction fires (buffer below effective).

    ``cliff`` is the model's price cliff in prompt tokens, when it has one. It
    can only LOWER the threshold, never raise it: the window rules are a
    capacity limit and stay authoritative. A cliff that would leave less than
    ``_MIN_CLIFF_WORKING_CONTEXT`` to work in is ignored rather than thrashed
    against.
    """
    base = effective_window(window, max_output) - min(_COMPACT_BUFFER, window // 8)
    if not cliff:
        return base
    candidate = cliff - _CLIFF_BUFFER
    if candidate < _MIN_CLIFF_WORKING_CONTEXT:
        return base
    return min(base, candidate)


def warn_threshold(
    window: int,
    max_output: int | None = None,
    cliff: int | None = None,
) -> int:
    """Token count at which the UI shifts to its warning band."""
    return compact_threshold(window, max_output, cliff) - min(_WARN_BAND, window // 8)


def cliff_governs(
    window: int,
    max_output: int | None = None,
    cliff: int | None = None,
) -> bool:
    """True when the price cliff -- not the window -- set the threshold.

    Lets a compaction event say honestly why it fired.
    """
    return compact_threshold(window, max_output, cliff) < compact_threshold(
        window, max_output
    )


def estimate_tokens_from_chars(chars: int) -> int:
    """~4 chars/token heuristic — for the un-sent tail only, never the whole."""
    return max(chars, 0) // _CHARS_PER_TOKEN


def current_tokens(anchor: Usage | None, trailing_chars: int = 0) -> int:
    """Context occupancy: last real usage total + estimate of the tail.

    ``anchor`` is the most recent provider response's Usage (its input
    already contains all prior context). ``trailing_chars`` counts only
    content appended after that response.
    """
    anchored = anchor.total if anchor is not None else 0
    return anchored + estimate_tokens_from_chars(trailing_chars)
