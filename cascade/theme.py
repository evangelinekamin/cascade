"""Canonical palette, provider identity, and mode bindings for Cascade.

No other Cascade module defines a color. Palette values encode their intended
brightness directly; callers must not layer Rich's ``dim`` modifier on them.

Two identity systems live here and they answer different questions. A LANE is
where a request was billed (PROVIDER_TINT, get_provider_tint) and is rendered
only as a one-cell ``▌`` or in the provider table. A FAMILY is who the model is
(family_tint), and it is what a transcript labels a speaker with: kimi-k3 looks
like kimi whether openrouter or a mesh host delivered it. Names for the same
grammar live in cascade.models (display_name, model_family).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Collection

from .models import MODE_BINDINGS, model_family


@dataclass(frozen=True)
class Palette:
    """Graphite surfaces, readable text levels, and semantic colors.

    The text tiers are a contract about legibility, not a free dimmer. Measured
    against ``bg``: bright 16.7:1, text 11.0:1, text_dim 5.9:1, muted 4.6:1,
    faint 3.0:1, ghost 1.8:1. WCAG 2.2 SC 1.4.3 asks 4.5:1 of text, and reading
    speed collapses below a contrast threshold rather than degrading smoothly
    (Mansfield, Legge & Bane 1996), so the last two tiers are not text tiers:

    * ``bright`` -- the thing itself: the value the row exists to show.
    * ``text``   -- body prose.
    * ``text_dim`` -- data and secondary values.
    * ``muted``  -- the quietest a readable value may be set; the audited
      #767D79 measured 4.49:1, one notch short, so it sits one step up at
      4.56:1 -- the threshold is a floor, not a target to land near.
    * ``faint``  -- genuine hints only: keyboard affordances, "open in EDITOR".
    * ``ghost``  -- NON-TEXT ink only: empty bar cells, fold dashes, rules.

    Data never goes below ``muted``, and nothing a user must read goes into
    ``faint`` or ``ghost``.
    """

    # Surface
    bg: str = "#0F1110"
    surface: str = "#171A19"
    rule: str = "#2B302E"
    edge: str = "#262A29"

    # Text
    bright: str = "#EEF2EC"
    text: str = "#C2C7C0"
    text_dim: str = "#8A918C"
    muted: str = "#777E7A"
    faint: str = "#5A615D"
    ghost: str = "#3A3F3C"

    # Focus / now / you
    accent: str = "#C8F24D"

    # Semantics
    ok: str = "#74C98D"
    warn: str = "#D9B25A"
    err: str = "#E0655A"

    # Diff row fills
    diff_add_bg: str = "#121D16"
    diff_del_bg: str = "#1D1412"


PALETTE = Palette()


# Provider identity occupies one luminance band. These colors are never state.
PROVIDER_TINT: dict[str, str] = {
    "claude": "#C9906D",
    "openai": "#6FC396",
    "openrouter": "#CD7182",
    "glm": "#5FA9A1",
    "kimi": "#6F9AD6",
    "local": "#808EC0",
    "gemini": "#9D7FD6",
    "deepseek": "#5FB6C9",
    "vercel": "#BFA96C",
}
UNCONFIGURED_TINT = PALETTE.ghost
PROVIDER_ORDER = tuple(PROVIDER_TINT)


# Model identity, keyed by family rather than by lane. Same hues as the lane
# table -- a family that has a lane of its own keeps that lane's colour, so
# nothing changes hue -- extended to the families that only ever arrive through
# a gateway. Two peripheral pairs share a hue rather than inventing one:
# stepfun and qwen are both small worker-tier models, and voyage is an
# embedding model that never speaks in a transcript, so it takes the neutral.
FAMILY_TINT: dict[str, str] = {
    "anthropic": PROVIDER_TINT["claude"],
    "openai": PROVIDER_TINT["openai"],
    "moonshot": PROVIDER_TINT["kimi"],
    "google": PROVIDER_TINT["gemini"],
    "zhipu": PROVIDER_TINT["glm"],
    "deepseek": PROVIDER_TINT["deepseek"],
    "xiaomi": PROVIDER_TINT["openrouter"],
    "minimax": PROVIDER_TINT["vercel"],
    "stepfun": PROVIDER_TINT["local"],
    "qwen": PROVIDER_TINT["local"],
    "voyage": PALETTE.text_dim,
}


# Bindings are data so setup and /model can make them user-configurable.
# Defined in cascade.models (the one place model names live); re-exported here
# because the widget layer historically imports them from the theme.
CASCADE_MODE = "cascade"

# Cascade is a mode, but never one of the three you cycle between: /cascade
# toggles into it and while it is on it is the *only* mode, so Shift+Tab still
# opens the strip and the strip visibly offers one thing. It binds to the plan
# model because in a run that is the orchestrator -- the participant the user is
# actually addressing. Keeping it out of MODE_CYCLE is what stops it appearing
# in the ordinary rotation.
MODES: dict[str, dict[str, str]] = {
    **MODE_BINDINGS,
    CASCADE_MODE: dict(MODE_BINDINGS["plan"]),
}
MODE_CYCLE = tuple(MODE_BINDINGS)


def get_provider_tint(name: str) -> str:
    """Return the single-cell identity tint for *name*."""
    return PROVIDER_TINT.get(str(name or "").lower(), UNCONFIGURED_TINT)


def family_tint(model: str) -> str:
    """Return the identity tint for the model *model*, by family not by lane."""
    return FAMILY_TINT.get(model_family(model), UNCONFIGURED_TINT)


def get_default_mode(provider: str) -> str:
    """Return the first mode bound to *provider*, or build as a fallback."""
    for mode, binding in MODES.items():
        if binding["provider"] == provider:
            return mode
    return "build"


def get_available_modes(
    available_providers: Collection[str] | None = None,
) -> tuple[str, ...]:
    """Return the mode cycle, skipping providers unavailable this session."""
    if not available_providers:
        return MODE_CYCLE
    available = set(available_providers)
    return tuple(
        mode
        for mode in MODE_CYCLE
        if MODES[mode]["provider"] in available
    )


def theme_variables() -> dict[str, str]:
    """Textual CSS variables derived from the canonical palette."""
    p = PALETTE
    return {
        "bg": p.bg,
        "surface": p.surface,
        "rule": p.rule,
        "edge": p.edge,
        "bright": p.bright,
        "text": p.text,
        "text-dim": p.text_dim,
        "muted": p.muted,
        "faint": p.faint,
        "ghost": p.ghost,
        "accent": p.accent,
        "ok": p.ok,
        "warn": p.warn,
        "err": p.err,
        "diff-add-bg": p.diff_add_bg,
        "diff-del-bg": p.diff_del_bg,
    }
