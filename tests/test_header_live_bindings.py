"""Every surface that names a mode's provider or model reads the live binding.

``theme.MODES`` is frozen at import from repo defaults; the user's config.yaml
rebinds modes underneath it. Commit ff5a15b fixed cascade mode reading the
frozen table; this pins the three remaining surfaces of the same bug class --
the mode strip, the composer rule's cascade tints, and the header's provider
table -- which showed ``plan: claude / claude-opus-5`` while the status bar and
the run itself used the configured ``plan: openrouter / moonshotai/kimi-k3``.

One fixture, one rebinding, three surfaces. Plus the fallback: with no core
behind the UI (unit tests, the render sweep) the static table is the truth.
"""

from unittest.mock import MagicMock

import pytest
import yaml

from cascade.app import CascadeTUI
from cascade.commands import live_mode_bindings
from cascade.config import ConfigManager
from cascade.history import HistoryDB
from cascade.providers.registry import discover_providers, get_registry
from cascade.theme import MODES, PROVIDER_TINT, get_provider_tint
from cascade.widgets.header import ProviderGhostTable, WelcomeHeader
from cascade.widgets.input_frame import ComposerRule, ModeSwitcher

LIVE_PLAN = {"provider": "openrouter", "model": "moonshotai/kimi-k3"}
FROZEN_PLAN_MODEL = MODES["plan"]["model"]


def _config(tmp_path, modes=None, default_provider="openrouter") -> ConfigManager:
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump({
        "defaults": {"provider": default_provider},
        "modes": modes if modes is not None else {"plan": dict(LIVE_PLAN)},
    }))
    return ConfigManager(str(path))


def _provider(model: str) -> MagicMock:
    provider = MagicMock()
    provider.config.model = model
    return provider


# -- the resolver ------------------------------------------------------------


def test_the_live_table_carries_the_rebinding_and_leaves_the_rest(tmp_path):
    core = MagicMock()
    core.config = _config(tmp_path)

    bindings = live_mode_bindings(core)

    assert bindings["plan"] == LIVE_PLAN
    assert bindings["build"] == MODES["build"]
    # Cascade is defined as the plan binding, so it follows the rebinding too.
    assert bindings["cascade"] == LIVE_PLAN


def test_no_core_means_the_static_table():
    assert live_mode_bindings(None) is MODES


def test_a_stand_in_core_never_leaks_non_strings_into_the_table():
    """A MagicMock config answers every call with a MagicMock; the widgets
    would then try to render one."""
    assert live_mode_bindings(MagicMock()) == MODES


# -- the three surfaces, in a running app over a fake core --------------------


@pytest.fixture
def make_tui(tmp_path, monkeypatch):
    """Boot a TUI over a fake core whose config is written for the test."""
    db_path = tmp_path / "history.db"
    monkeypatch.setattr("cascade.app.HistoryDB", lambda: HistoryDB(db_path=str(db_path)))
    built = []

    def build(config, providers):
        core = MagicMock()
        core.config = config
        core.providers = providers
        application = CascadeTUI(cli_app=core)
        built.append(application)
        return application

    yield build
    for application in built:
        application.db.close()


@pytest.fixture
def tui(tmp_path, make_tui):
    return make_tui(
        _config(tmp_path),
        {
            "claude": _provider(FROZEN_PLAN_MODEL),
            "openrouter": _provider("openai/gpt-5.6-luna"),
        },
    )


@pytest.mark.asyncio
async def test_the_mode_strip_shows_the_live_plan_binding(tui):
    async with tui.run_test(size=(140, 50)) as pilot:
        await pilot.pause()
        await pilot.press("shift+tab")
        await pilot.pause()
        strip = tui.screen.query_one(ModeSwitcher)
        assert strip.has_class("open")

        plain = strip.render().plain
        # A 16-cell column shows "moonshotai/kim..." -- the head is the identity.
        assert "moonshotai/" in plain
        assert FROZEN_PLAN_MODEL not in plain


@pytest.mark.asyncio
async def test_the_composer_rule_tints_with_the_live_providers(tui):
    async with tui.run_test(size=(140, 50)) as pilot:
        await pilot.pause()
        rule = tui.screen.query_one(ComposerRule)
        rule.set_cascade(True)
        for _ in range(ComposerRule._SWEEP_FRAMES + 2):
            rule._advance()

        tints = {str(span.style) for span in rule.render().spans}
        assert get_provider_tint("openrouter") in tints
        assert get_provider_tint("claude") not in tints


@pytest.mark.asyncio
async def test_the_header_table_lists_plan_under_the_live_provider(tui):
    async with tui.run_test(size=(140, 50)) as pilot:
        await pilot.pause()
        rows = tui.screen.query_one(WelcomeHeader).render().plain.splitlines()

        [openrouter_row] = [row for row in rows if "openrouter" in row]
        [claude_row] = [row for row in rows if "claude" in row]
        assert "plan" in openrouter_row
        assert "plan" not in claude_row


# -- the fallback, with no app at all ----------------------------------------


def test_the_strip_renders_the_static_table_without_an_app():
    plain = ModeSwitcher("build").render().plain
    assert FROZEN_PLAN_MODEL in plain


def test_the_table_renders_the_static_bindings_without_an_app():
    table = ProviderGhostTable(
        providers={"claude": _provider(FROZEN_PLAN_MODEL)}, active_provider="claude",
    )
    [claude_row] = [row for row in table.render().plain.splitlines() if "claude" in row]
    assert "plan" in claude_row


# -- what the live table must not cost the header ----------------------------


@pytest.mark.asyncio
async def test_the_active_provider_says_so_with_every_mode_bound_elsewhere(
    tmp_path, make_tui,
):
    """The active row's state cell is the only place the header names the
    session's provider in words. Under repo defaults claude always owned a
    mode, so "active" rode along with a mode label; a config that rebinds
    every mode leaves the active provider with none, and it must still say so.
    """
    elsewhere = {
        mode: {"provider": "openrouter", "model": f"vendor/{mode}"}
        for mode in ("plan", "build", "test")
    }
    application = make_tui(
        _config(tmp_path, modes=elsewhere, default_provider="claude"),
        {
            "claude": _provider(FROZEN_PLAN_MODEL),
            "openrouter": _provider("openai/gpt-5.6-luna"),
        },
    )
    async with application.run_test(size=(140, 50)) as pilot:
        await pilot.pause()
        rows = application.screen.query_one(WelcomeHeader).render().plain.splitlines()

        [claude_row] = [row for row in rows if "claude" in row]
        assert "active" in claude_row


@pytest.mark.asyncio
async def test_a_mode_bound_outside_the_theme_order_still_gets_a_row(
    tmp_path, make_tui,
):
    """A lane may be bound to any registered provider. The rows are seeded
    from the theme's order, so one bound outside it would otherwise drop its
    mode label silently -- the lane would belong to no provider at all.
    """
    application = make_tui(
        _config(tmp_path, modes={"build": {"provider": "vercel", "model": "v0-1.5"}}),
        {"openrouter": _provider("openai/gpt-5.6-luna")},
    )
    async with application.run_test(size=(140, 50)) as pilot:
        await pilot.pause()
        rows = application.screen.query_one(WelcomeHeader).render().plain.splitlines()

        [vercel_row] = [row for row in rows if "vercel" in row]
        assert "build" in vercel_row


def test_every_registered_provider_owns_an_identity_tint():
    """A mode bound to a provider missing from the tint table renders in the
    ghost color reserved for "not configured" -- state wearing identity's slot.
    """
    discover_providers()

    assert set(get_registry()) <= set(PROVIDER_TINT)
