"""The labeling grammar: what a model is called, and what colour it wears.

The speaker in the transcript gutter is the MODEL -- the lane it billed
through is a separate, quieter fact. So every model has to have a name at all,
and that name has to fit the gutter by construction.

The gutter has TWO widths: nine cells at 100 columns and up, seven below
(cascade.ui.grid.fit). A suite that only ever measures the wide one certifies
the single width at which the narrow bug cannot appear, so every width
assertion here runs against both.
"""

from pathlib import Path

import pytest
import yaml
from rich.cells import cell_len

from cascade.models import (
    DEFAULT_MODELS,
    ESCALATION_TARGETS,
    FALLBACK_MODELS,
    FAST_MODELS,
    MODE_BINDINGS,
    NAME_WIDTH,
    NARROW_WIDTH,
    RECON_MODEL,
    ROUTER_MODEL,
    display_name,
    model_family,
)
from cascade.theme import PALETTE, PROVIDER_TINT, family_tint
from cascade.ui.grid import GUTTER, fit


def _shipped_model_ids() -> set[str]:
    """Every model id cascade.models itself names."""
    ids = set(DEFAULT_MODELS.values())
    ids |= set(FAST_MODELS.values())
    ids |= set(FALLBACK_MODELS.values())
    ids |= {binding["model"] for binding in MODE_BINDINGS.values()}
    ids |= {ROUTER_MODEL, RECON_MODEL}
    # Escalation targets name providers, not models -- resolve through defaults.
    ids |= {DEFAULT_MODELS[target] for target in ESCALATION_TARGETS.values()}
    return ids


def _configured_model_ids() -> set[str]:
    """Every model id in the live install's config, read but never written."""
    path = Path.home() / ".config" / "cascade" / "config.yaml"
    if not path.exists():
        return set()
    data = yaml.safe_load(path.read_text()) or {}
    ids: set[str] = set()

    def _collect(node) -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                if isinstance(value, str) and key.endswith("model"):
                    # Empty overrides inherit a model; they are not model ids.
                    if value.strip():
                        ids.add(value.strip())
                else:
                    _collect(value)
        elif isinstance(node, list):
            for item in node:
                _collect(item)

    _collect(data)
    return ids


def _known_model_ids() -> set[str]:
    return _shipped_model_ids() | _configured_model_ids() | {
        "anthropic/claude-opus-5",
        "voyageai/voyage-4-large",
        "openai/gpt-5.6-luna-pro",
        "z-ai/glm-5.2",
    }


def test_the_grammar_knows_both_widths_the_grid_hands_out():
    """The naming constants and the grid must not drift apart.

    models.py owns the grammar and must not import the UI layer, so the bind
    happens here: NAME_WIDTH is the wide gutter, NARROW_WIDTH the one below
    100 columns. A name written against nine cells and rendered into seven
    wraps onto a second row.
    """
    assert NAME_WIDTH == GUTTER == fit(140).gutter
    assert NARROW_WIDTH == fit(80).gutter == fit(60).gutter


@pytest.mark.parametrize("width", [GUTTER, fit(80).gutter])
def test_every_known_model_has_a_name_that_fits_the_gutter(width):
    known = _known_model_ids()
    assert known, "no model ids discovered -- the fixture is broken, not the code"
    oversized = {
        model: display_name(model, width)
        for model in known
        if cell_len(display_name(model, width)) > width
    }
    assert not oversized
    # A name is a name: nothing degrades to an empty label or a bare ellipsis.
    assert all(display_name(model, width).strip(" …") for model in known)


@pytest.mark.parametrize("width", [GUTTER, fit(80).gutter])
def test_no_two_known_models_answer_to_the_same_label(width):
    """A shared label is a denied name as surely as a clipped one.

    Shortening for the narrow gutter is where this breaks: gemini-3p and
    gemini-3f both clip to "gemini…", and the mesh 8-bit GLM clips back onto
    the hosted glm-5.2 it was named apart from.
    """
    seen: dict[str, str] = {}
    collisions: dict[str, tuple[str, str]] = {}
    for model in sorted(_known_model_ids()):
        name = display_name(model, width)
        first = seen.setdefault(name, model)
        if display_name(first) != display_name(model):
            collisions[name] = (first, model)
    assert not collisions


def test_a_narrow_gutter_shortens_the_name_rather_than_cutting_it():
    """Seven cells still buy a name for every model that ships."""
    expected = {
        "openai/gpt-5.6-terra-pro": "terra-p",
        "openai/gpt-5.6-luna-pro": "luna-p",
        "gemini-3.1-pro-preview": "gem-3p",
        "gemini-3-flash-preview": "gem-3f",
        "pipenetwork/GLM-5.2-MLX-8bit": "glm-8b",
        "xiaomi/mimo-v2.5": "mimo2.5",
        "claude-sonnet-5": "sonnet5",
        "stepfun/step-3.7-flash": "step3.7",
        # Already short enough: nothing is shortened for its own sake.
        "moonshotai/kimi-k3": "kimi-k3",
        "z-ai/glm-5.2": "glm-5.2",
        "claude-opus-5": "opus-5",
    }
    narrow = {model: display_name(model, NARROW_WIDTH) for model in expected}
    assert narrow == expected


def test_named_models_read_as_themselves():
    expected = {
        "anthropic/claude-opus-5": "opus-5",
        "claude-opus-5": "opus-5",
        "claude-fable-5": "fable-5",
        "claude-sonnet-5": "sonnet-5",
        "moonshotai/kimi-k3": "kimi-k3",
        "kimi-k3": "kimi-k3",
        "xiaomi/mimo-v2.5": "mimo-2.5",
        "openai/gpt-5.6-luna": "luna",
        "openai/gpt-5.6-luna-pro": "luna-pro",
        "openai/gpt-5.6-sol": "sol",
        "openai/gpt-5.6-terra": "terra",
        "gpt-5.6-terra": "terra",
        "openai/gpt-5.6-terra-pro": "terra-pro",
        "z-ai/glm-5.2": "glm-5.2",
        "glm-5.2": "glm-5.2",
        "voyageai/voyage-4-large": "voyage-4",
        "stepfun/step-3.7-flash": "step-3.7",
        "qwen36": "qwen36",
    }
    assert {model: display_name(model) for model in expected} == expected


def test_an_unknown_id_degrades_instead_of_raising():
    assert display_name("") == ""
    assert display_name(None) == ""
    # A vendor prefix still comes off, and the clip is the last resort.
    assert display_name("someco/an-extremely-long-experimental-model") == "an-extre…"
    assert cell_len(display_name("someco/an-extremely-long-experimental-model")) == GUTTER
    assert display_name("newmodel") == "newmodel"
    # And the clip follows the width down rather than overflowing it.
    clipped = display_name("someco/an-extremely-long-experimental-model", NARROW_WIDTH)
    assert cell_len(clipped) == NARROW_WIDTH
    assert display_name("newmodel", NARROW_WIDTH) == "newmod…"


def test_family_is_the_model_not_the_lane():
    # kimi-k3 is kimi whichever lane delivers it: openrouter, a mesh host, or
    # the bare id from a local config.
    assert (
        model_family("moonshotai/kimi-k3")
        == model_family("kimi-k3")
        == model_family("mesh-node-2/kimi-k3")
        == "moonshot"
    )
    assert model_family("anthropic/claude-opus-5") == "anthropic"
    assert model_family("openai/gpt-5.6-luna") == "openai"
    assert model_family("pipenetwork/GLM-5.2-MLX-8bit") == "zhipu"
    assert model_family("someco/unheard-of") == ""


def test_family_tint_groups_by_family_and_ghosts_the_unknown():
    assert (
        family_tint("moonshotai/kimi-k3")
        == family_tint("mesh-node-2/kimi-k3")
        == PROVIDER_TINT["kimi"]
    )
    assert family_tint("anthropic/claude-opus-5") == PROVIDER_TINT["claude"]
    assert family_tint("openai/gpt-5.6-luna") == PROVIDER_TINT["openai"]
    assert family_tint("z-ai/glm-5.2") == PROVIDER_TINT["glm"]
    assert family_tint("someco/unheard-of") == PALETTE.ghost
    assert family_tint("") == PALETTE.ghost
    # Every family a shipped or configured model belongs to is actually tinted.
    for model in _shipped_model_ids() | _configured_model_ids():
        assert family_tint(model) != PALETTE.ghost, model
