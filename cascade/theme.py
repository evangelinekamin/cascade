"""Canonical palette, provider identity, and mode bindings for Cascade.

No other Cascade module defines a color. Palette values encode their intended
brightness directly; callers must not layer Rich's ``dim`` modifier on them.
Provider colors identify a lane and are rendered only as a one-cell ``▌``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Collection

from .models import MODE_BINDINGS


@dataclass(frozen=True)
class Palette:
    """Graphite surfaces, readable text levels, and semantic colors."""

    # Surface
    bg: str = "#0F1110"
    surface: str = "#171A19"
    rule: str = "#2B302E"
    edge: str = "#262A29"

    # Text
    bright: str = "#EEF2EC"
    text: str = "#C2C7C0"
    text_dim: str = "#8A918C"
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
        "faint": p.faint,
        "ghost": p.ghost,
        "accent": p.accent,
        "ok": p.ok,
        "warn": p.warn,
        "err": p.err,
        "diff-add-bg": p.diff_add_bg,
        "diff-del-bg": p.diff_del_bg,
    }
