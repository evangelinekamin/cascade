"""Contract tests for Cascade's canonical visual system."""

from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest
from rich.cells import cell_len

from cascade.models import MODE_BINDINGS
from cascade.theme import (
    CASCADE_MODE,
    MODE_CYCLE,
    MODES,
    PALETTE,
    PROVIDER_TINT,
    get_available_modes,
    get_default_mode,
    get_provider_tint,
    theme_variables,
)
from cascade.ui.grid import GUTTER, MARGIN, PROSE, SPINE, TOTAL, fit


def _luminance(color: str) -> float:
    channels = [int(color[index:index + 2], 16) / 255 for index in (1, 3, 5)]
    linear = [
        channel / 12.92
        if channel <= 0.04045
        else ((channel + 0.055) / 1.055) ** 2.4
        for channel in channels
    ]
    return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]


def _contrast(left: str, right: str) -> float:
    lighter, darker = sorted((_luminance(left), _luminance(right)), reverse=True)
    return (lighter + 0.05) / (darker + 0.05)


def test_contrast_floor():
    """Every color used for readable values clears WCAG AA on the app bg.

    Structural surfaces, rules, folds, and intentionally non-essential faint
    hints are excluded because they are not text roles.
    """
    foregrounds = {
        "bright": PALETTE.bright,
        "text": PALETTE.text,
        "text_dim": PALETTE.text_dim,
        "accent": PALETTE.accent,
        "ok": PALETTE.ok,
        "warn": PALETTE.warn,
        "err": PALETTE.err,
        **{f"provider.{name}": color for name, color in PROVIDER_TINT.items()},
    }
    failures = {
        name: _contrast(color, PALETTE.bg)
        for name, color in foregrounds.items()
        if _contrast(color, PALETTE.bg) < 4.5
    }
    assert not failures


def test_palette_is_frozen_and_css_variables_are_derived():
    with pytest.raises(FrozenInstanceError):
        PALETTE.bg = "invalid"
    variables = theme_variables()
    assert variables["bg"] == PALETTE.bg
    assert variables["text-dim"] == PALETTE.text_dim
    assert variables["diff-add-bg"] == PALETTE.diff_add_bg


def test_duplicate_theme_module_is_gone():
    package = Path(__file__).parents[1] / "cascade" / "ui"
    assert not (package / "theme.py").exists()


def test_provider_identity_and_mode_bindings_are_data():
    assert get_provider_tint("openai") == PROVIDER_TINT["openai"]
    assert get_provider_tint("missing") == PALETTE.ghost
    # MODES is a projection of the single source in cascade.models, not a
    # second place to edit when a model changes -- including the cascade entry,
    # which borrows plan's binding rather than naming a model of its own.
    assert MODES[CASCADE_MODE] == MODE_BINDINGS["plan"]
    assert {k: v for k, v in MODES.items() if k != CASCADE_MODE} == MODE_BINDINGS
    assert set(MODES) == {"plan", "build", "test", CASCADE_MODE}
    assert all({"provider", "model"} == set(m) for m in MODES.values())
    # Cascade is reachable only via /cascade, never by cycling.
    assert CASCADE_MODE not in MODE_CYCLE
    assert get_available_modes({"claude", "openrouter"}) == ("plan", "build", "test")


def test_mode_cycle_is_plan_build_test():
    """Design is gone: the user-facing cycle is exactly three modes."""
    assert MODE_CYCLE == ("plan", "build", "test")
    assert "design" not in MODES
    # Cycling the reduced set still wraps cleanly from the last mode to the first.
    order = [MODE_CYCLE[(MODE_CYCLE.index("plan") + step) % len(MODE_CYCLE)]
             for step in range(4)]
    assert order == ["plan", "build", "test", "plan"]
    # A session with only one mode's provider still offers that mode, and one
    # with none falls back to the whole cycle rather than an empty strip.
    assert get_available_modes({"claude"}) == ("plan",)
    assert get_available_modes(set()) == MODE_CYCLE


def test_default_mode_falls_back_to_build_for_an_unbound_provider():
    """kimi lost its binding with design; resolution must not name a dead mode."""
    assert get_default_mode("claude") == "plan"
    assert get_default_mode("kimi") == "build"


def test_ledger_breakpoints_and_single_cell_glyphs():
    assert (GUTTER, SPINE, PROSE, MARGIN, TOTAL) == (9, 3, 96, 32, 140)
    assert fit(140).total == 140
    assert fit(100).total == 100 and fit(100).margin >= 24
    assert fit(99).margin == 0 and fit(99).gutter == 7
    assert all(cell_len(glyph) == 1 for glyph in "▁▔▚▌█▓░│┄❯⏵↑↵O")


def test_muted_is_an_honest_reading_tier():
    """Data that must be read gets a tier that actually clears WCAG AA.

    Contrast is the WCAG 2.x formula: (L1 + 0.05) / (L2 + 0.05) over relative
    luminance, computed in _contrast above. faint and ghost stay where they are
    -- they are hints and non-text ink, not readable data -- so muted is the
    quietest step a value may be set in.
    """
    assert _contrast(PALETTE.muted, PALETTE.bg) >= 4.5
    # The tiers stay ordered: muted sits between text_dim and faint.
    ladder = [PALETTE.bright, PALETTE.text, PALETTE.text_dim, PALETTE.muted,
              PALETTE.faint, PALETTE.ghost]
    ratios = [_contrast(color, PALETTE.bg) for color in ladder]
    assert ratios == sorted(ratios, reverse=True)
    # Every token stays reachable from Textual CSS, muted included.
    variables = theme_variables()
    assert variables["muted"] == PALETTE.muted
    assert {"bright", "text", "text-dim", "faint", "ghost"} <= set(variables)


def test_highlighted_code_is_readable_on_the_code_row():
    """Every colour the syntax theme can paint clears AA on the code fill.

    Code rows sit on PALETTE.surface and the token's own background is
    stripped (see code_block._ink_only), so a token's legibility is decided
    against the ledger, not against the pygments theme's assumed backdrop.
    Whitespace is excluded because it paints no glyph to read.
    """
    from cascade.widgets.code_block import LedgerSyntaxStyle

    failures = {
        str(token): _contrast(f"#{style['color']}", PALETTE.surface)
        for token, style in LedgerSyntaxStyle
        if style.get("color") and "Whitespace" not in str(token)
        and _contrast(f"#{style['color']}", PALETTE.surface) < 4.5
    }
    assert not failures, failures
