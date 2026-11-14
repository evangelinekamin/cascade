"""Every default model name in Cascade, in one place.

Swap a model here and every consumer follows: the mode bindings, the
generated default config, CLI-credential auto-enable, the setup flow, and
orchestration routing. A live install overrides any of these per user in
~/.config/cascade/config.yaml; this module only defines what ships.

This module also owns the labeling grammar, because a name is a model fact and
not a rendering detail. Three functions carry it:

``display_name(model_id, width)``
    What the model is CALLED. The speaker in a transcript is the model; the
    provider it billed through is a separate, quieter fact. Names fit the
    ledger gutter by construction, at either width the grid hands out.
``model_family(model_id)``
    Which family the model belongs to (anthropic, openai, moonshot, ...),
    derived from the model name rather than the lane, so kimi-k3 is kimi
    whether it arrives via openrouter, a mesh host, or a bare local id.
``model_supports_vision(model_id)``
    What the model can be handed.

Colour is the theme's business: ``cascade.theme.family_tint`` maps a family
from here onto a hue.
"""

from __future__ import annotations

import re


# Frontier model per provider -- what a provider runs unless a mode or the
# user's config says otherwise.
DEFAULT_MODELS: dict[str, str] = {
    "claude": "claude-opus-5",
    "openai": "gpt-5.6-terra",
    "openrouter": "z-ai/glm-5.2",
    "gemini": "gemini-3.1-pro-preview",
    "kimi": "kimi-k3",
    "local": "qwen36",
    "glm": "pipenetwork/GLM-5.2-MLX-8bit",
    # Self-hosted DeepSeek on a mesh endpoint; openrouter runs the same model
    # as its latency fallback (see LATENCY_FALLBACKS).
    "deepseek": "deepseek-v4-flash-ga-0731-dspark-abliterated-32-32",
}

# Speed tier (/fast, /ultrafast). Never /solve's builder -- see get_bulk_model.
FAST_MODELS: dict[str, str] = {
    "claude": "claude-sonnet-5",
    "gemini": "gemini-3-flash-preview",
    "openrouter": "stepfun/step-3.7-flash",
}

# Same-provider fallback when the primary model errors.
FALLBACK_MODELS: dict[str, str] = {
    "openrouter": "minimax/minimax-m2.5",
}

# Cross-provider handoff when a /solve run keeps failing. Escalation must
# reach a genuinely STRONGER model: with openrouter itself now running GLM
# 5.2, the old "glm" target pointed at the same model in 8-bit with a 32K
# window -- a downgrade dressed as an escalation.
ESCALATION_TARGETS: dict[str, str] = {
    "openrouter": "claude",
    "deepseek": "glm",
}

# Transport-level fallback: when the primary endpoint has produced NOTHING
# (connection refused, or no first token within its deadline), the request
# reruns on this provider. Distinct from escalation, which is about model
# strength after a verified failure.
LATENCY_FALLBACKS: dict[str, str] = {
    "deepseek": "openrouter",
}

# Mode -> provider/model bindings. Data, not literals: user-configurable via
# the config's `modes:` section and the per-mode /model picker.
MODE_BINDINGS: dict[str, dict[str, str]] = {
    "plan": {"provider": "claude", "model": DEFAULT_MODELS["claude"]},
    "build": {"provider": "openrouter", "model": DEFAULT_MODELS["openrouter"]},
    "test": {"provider": "openrouter", "model": "openai/gpt-5.6-terra-pro"},
}

# Orchestration lanes: the per-prompt route classifier and the recon scout.
# Two knobs, not one -- the workloads only look alike. The router makes a single
# non-streaming call with no tools and a ~600-token input, so it needs
# `structured_outputs` and low tail latency and costs nothing whatever it runs.
# Recon drives a read-only tool loop for up to `recon_max_rounds`, re-sending a
# growing transcript each round, so it needs `tools`, a real usable window, and
# a cheap cache read.
#
# Both were `openai/gpt-oss-120b`, which measured badly at each: 71% router
# accuracy with 8/47 misroutes across capability classes, and 38% recon
# completion over 39 trials. Its recon failure is an empty stop -- valid tool
# calls, then `finish_reason: stop` with null content -- reproduced outside
# Cascade on all six hosts and at three temperatures, so it is the model, not
# our loop.
ROUTER_MODEL = "openai/gpt-5.6-luna-pro"
RECON_MODEL = "openai/gpt-5.6-luna-pro"


# --- Naming -----------------------------------------------------------------
#
# Kholmatova, Design Systems pp.38-40: naming brings a thing into existence; an
# object with no proper name is not recognized. A model that renders as
# "openrout..." has been denied a name -- the reader is shown a clipped billing
# lane instead of the participant that spoke. So every model gets a short name
# that fits the ledger gutter, and clipping becomes the last resort rather than
# the normal case.
#
# The gutter has two widths, not one: cascade.ui.grid gives the label nine
# cells at 100 columns and up, and seven below that. The grammar has to know
# both, or a name that fits the wide ledger overflows the narrow one and wraps
# onto a second line. The two constants below must equal grid.GUTTER and
# grid.fit(80).gutter; tests/test_display_names.py binds them, so this module
# stays free of any dependency on the UI layer.
NAME_WIDTH = 9
NARROW_WIDTH = 7

# Ids whose shape the rules below cannot shorten honestly: a redundant vendor
# repeat, a size or quantization qualifier, or a suffix that carries the tier
# rather than the identity. Keyed on the id as written and on the id with its
# vendor prefix removed, both lowercased.
NAME_OVERRIDES: dict[str, str] = {
    # "minimax-m2.5" restates its own vendor and still overruns; the family is
    # the recognizable half.
    "minimax-m2.5": "minimax",
    # The tier suffix is what does not fit, not the model: step-3.7 is the one
    # step model in play, and "voyage-4" the one voyage.
    "step-3.7-flash": "step-3.7",
    "voyage-4-large": "voyage-4",
    # Gemini spends its width on a version and a preview tag; keep the version
    # and compress the tier to its initial (p = pro, f = flash).
    "gemini-3.1-pro-preview": "gemini-3p",
    "gemini-3-flash-preview": "gemini-3f",
    # The mesh-hosted 8-bit GLM must not read as the hosted glm-5.2: the
    # quantization is the difference worth showing.
    "glm-5.2-mlx-8bit": "glm5.2-8b",
}

# Families whose ids carry a volatile build suffix (dates, ablation tags, rank
# pairs). Matched by prefix so a rebuild does not need a new override.
NAME_PREFIXES: tuple[tuple[str, str], ...] = (
    # The self-hosted deepseek id is a build string, not a name. The tier
    # ("-flash") is dropped rather than clipped: nine cells cannot hold both.
    ("deepseek-v4", "dsv4"),
    ("deepseek", "deepseek"),
)

# Names the two shortening rules below cannot reach, needed only when the
# gutter narrows to seven cells. Keyed on the wide name rather than the id: a
# narrow label is a shorter way of saying the same name, not a second naming
# scheme. Without these, "gemini-3p" and "gemini-3f" both clip to "gemini..."
# -- two models under one label -- and the 8-bit mesh GLM loses the
# quantization that is the whole reason it is named apart from glm-5.2.
NARROW_NAMES: dict[str, str] = {
    "gemini-3p": "gem-3p",
    "gemini-3f": "gem-3f",
    "glm5.2-8b": "glm-8b",
}

# Narrow-gutter rule 1: compress a tier suffix to its initial, the same move
# the gemini overrides make (p = pro, f = flash). "terra-pro" and "terra" stay
# distinct where a clip would have shown "terra-..." beside "terra".
_NARROW_TIER = re.compile(r"-(pro|flash)$")

# Narrow-gutter rule 2: drop the hyphen before a version number. Nothing is
# lost -- "sonnet5" says everything "sonnet-5" says -- and it buys the cell
# that keeps sonnet-5, mimo-2.5 and step-3.7 out of the clip.
_NARROW_VERSION = re.compile(r"-(?=\d)")

# Family prefixes the name does not need: the remainder still identifies the
# model, and the family is carried by colour (see cascade.theme.family_tint).
_FAMILY_PREFIX = re.compile(r"^(?:claude-|gpt-\d+(?:\.\d+)?-)")

# "mimo-v2.5" and "mimo-2.5" are the same model; the v buys nothing.
_VERSION_V = re.compile(r"-v(?=\d)")

# Ordered family tokens. Substring, not prefix: a gateway or mesh host may sit
# in front of the model name, and the FAMILY is a property of the model, never
# of the lane that delivered it.
FAMILY_TOKENS: tuple[tuple[str, str], ...] = (
    ("claude", "anthropic"),
    ("gpt-", "openai"),
    ("kimi", "moonshot"),
    ("mimo", "xiaomi"),
    ("gemini", "google"),
    ("glm", "zhipu"),
    ("deepseek", "deepseek"),
    ("minimax", "minimax"),
    ("step-", "stepfun"),
    ("voyage", "voyage"),
    ("qwen", "qwen"),
)


def _bare(model: str) -> str:
    """The model id with any vendor or gateway prefix removed, lowercased."""
    return str(model or "").strip().lower().rpartition("/")[2]


def _full_name(model: str) -> str:
    """The name *model* answers to, before any gutter width is applied."""
    raw = str(model or "").strip().lower()
    if not raw:
        return ""
    bare = _bare(raw)
    for key in (raw, bare):
        if key in NAME_OVERRIDES:
            return NAME_OVERRIDES[key]
    for prefix, name in NAME_PREFIXES:
        if bare.startswith(prefix):
            return name
    return _VERSION_V.sub("-", _FAMILY_PREFIX.sub("", bare)) or bare


def display_name(model: str | None, width: int = NAME_WIDTH) -> str:
    """Return the short name *model* is shown under, at most *width* cells.

    Rule-based with an override table, so an unknown id degrades to a clipped
    label instead of raising or rendering as its lane. Callers that own less
    than the full gutter pass the width they actually have: a name is only a
    name while it fits its box, and one that overflows wraps or is cut in
    silence.
    """
    name = _full_name(model)
    if not name or len(name) <= width:
        return name
    shortened = NARROW_NAMES.get(name) or _NARROW_VERSION.sub(
        "", _NARROW_TIER.sub(lambda m: f"-{m.group(1)[0]}", name)
    )
    if len(shortened) <= width:
        return shortened
    return shortened[:max(1, width - 1)] + "\u2026"


def model_family(model: str | None) -> str:
    """Return the family *model* belongs to, or "" when unrecognized.

    Keyed on the model name rather than the provider: the lane is a billing
    attribute, and the same model reached through two lanes is one identity.
    """
    lowered = str(model or "").strip().lower()
    for token, family in FAMILY_TOKENS:
        if token in lowered:
            return family
    return ""


# Vision-capable model families. A model whose id contains one of these tags
# can accept image inputs; everything else (deepseek, local qwen, kimi, glm,
# gpt-oss) is treated as text-only. An allowlist, not a denylist: sending an
# image to a text-only model wastes tokens or errors, so the default when a
# family is unconfirmed is OFF. glm/kimi are deliberately excluded until their
# current chat models are confirmed multimodal.
VISION_MODEL_TAGS: tuple[str, ...] = (
    "claude",   # every modern Claude (opus/sonnet/fable) is multimodal
    "gpt-5",    # gpt-5.x terra/luna families
    "gpt-6",    # gpt-6.x sol (OpenRouter input_modalities: image, checked 2026-10-28)
    "gemini",   # gemini 3.x pro/flash
    "mimo-v2.6",  # Xiaomi MiMo v2.6 (same check; earlier MiMo is not confirmed)
)


def model_supports_vision(model: str) -> bool:
    """True when *model* names a known vision-capable family (substring match)."""
    if not model:
        return False
    lowered = model.lower()
    return any(tag in lowered for tag in VISION_MODEL_TAGS)


def is_subscription_lane(provider_obj) -> bool:
    """True when this live lane rides a flat-rate CLI rather than a meter.

    ``claude -p``, ``gemini -p`` and codex bill a subscription, not tokens, so
    a turn they serve has no per-token price at all. Only the provider object
    knows this -- it follows from how the lane authenticates, never from the
    model id -- so pricing must be told rather than left to guess. Duck-typed
    so it needs no provider import.
    """
    return bool(
        getattr(provider_obj, "_use_codex_oauth", False)
        or getattr(provider_obj, "_use_acp", False)
        or getattr(provider_obj, "_use_cli_proxy", False)
        or getattr(provider_obj, "_use_oauth_cli", False)
    )


def lane_supports_vision(provider_obj) -> bool:
    """True when this live provider lane can actually deliver an image.

    Two ways a lane cannot: the model is text-only (see model_supports_vision),
    or the lane proxies through a subscription CLI (``claude -p`` / ``gemini
    -p`` / codex), which flattens the whole turn to a text prompt and silently
    drops any attached image. Duck-typed so it needs no provider import.
    """
    if provider_obj is None:
        return False
    if getattr(provider_obj, "_use_cli_proxy", False):
        return False
    model = getattr(getattr(provider_obj, "config", None), "model", "") or ""
    return model_supports_vision(model)
