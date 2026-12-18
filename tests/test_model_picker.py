"""Model selection goes through the TUI and metadata-only APIs."""

from types import SimpleNamespace

import httpx
import pytest
from textual.app import App
from textual.widgets import Input, OptionList, Static

from cascade.commands import CommandHandler
from cascade.config import ConfigManager
from cascade.providers.base import ProviderConfig
from cascade.providers.openai_compatible import OpenAICompatibleProvider
from cascade.screens.model_picker import ModelPickerScreen
from cascade.state import CascadeState


class CatalogProvider:
    def __init__(self, model, rows=(), *, error=False):
        self.config = ProviderConfig(api_key="", model=model)
        self.rows = list(rows)
        self.error = error
        self.calls = 0

    def model_choices(self):
        self.calls += 1
        if self.error:
            raise RuntimeError("private endpoint details")
        return self.rows


class PickerApp(App):
    def __init__(self, tmp_path, providers, mode):
        super().__init__()
        self.state = CascadeState()
        self.state.set_provider(next(iter(providers)), mode)
        self.cli_app = SimpleNamespace(
            providers=providers,
            config=ConfigManager(str(tmp_path / "cascade.yaml")),
        )
        self.handler = CommandHandler(self)
        self.messages = []
        self.handler._post_system = self.messages.append


async def load_picker(app, pilot, command="/model"):
    app.handler.handle(command)
    await pilot.pause()
    screen = app.screen
    assert isinstance(screen, ModelPickerScreen)
    await screen.workers.wait_for_complete()
    await pilot.pause()
    return screen


@pytest.mark.asyncio
async def test_search_and_select_custom_catalog_preserves_work_mode(tmp_path):
    first = CatalogProvider("general-model")
    custom = CatalogProvider("old", [("new_X", "First release"), ("new_Y", "Second release")])
    app = PickerApp(tmp_path, {"openai": first, "custom": custom}, "cascade")
    async with app.run_test() as pilot:
        screen = await load_picker(app, pilot)
        screen.query_one(Input).value = "custom release"
        await pilot.pause()
        groups = screen.query_one(OptionList)
        assert groups.option_count == 1
        assert "custom" in str(groups.get_option_at_index(0).prompt)
        await pilot.press("enter")
        assert screen.query_one(OptionList).option_count == 2
        await pilot.press("down", "enter")
        await pilot.pause()
        assert app.state.active_provider == "custom"
        assert app.state.mode == "cascade"
        assert custom.config.model == "new_Y"
        assert "General / Goal model" in app.messages[-1]


@pytest.mark.asyncio
async def test_provider_and_openrouter_publisher_groups_allow_back_and_selection(
    tmp_path, monkeypatch
):
    monkeypatch.setattr("cascade.commands.live_mode_bindings", lambda app: {})
    routed = CatalogProvider(
        "acme/a", [("acme/b", "B"), ("~acme/latest", "Latest"), ("other/c", "C")]
    )
    local = CatalogProvider("current", [("acme/b", "Local copy")])
    app = PickerApp(tmp_path, {"openrouter": routed, "local": local}, "general")
    async with app.run_test() as pilot:
        screen = await load_picker(app, pilot)
        results = screen.query_one(OptionList)

        def labels():
            return [str(results.get_option_at_index(i).prompt) for i in range(results.option_count)]

        assert labels() == ["▸ openrouter  4 models  ·  acme/a", "▸ local  2 models"]
        await pilot.press("enter")
        assert labels() == ["▸ acme  3", "▸ other  1"]
        await pilot.press("down", "enter")
        assert labels() == ["other/c  C"]
        await pilot.press("escape")
        assert results.highlighted == 1
        await pilot.press("escape")
        assert results.option_count == 2
        screen.query_one(Input).value = "acme/b"
        await pilot.pause()
        assert labels() == ["▸ openrouter  1 model  ·  acme/a", "▸ local  1 model"]
        await pilot.press("enter")
        assert labels() == ["acme/b  B"]
        await pilot.press("enter")
        assert routed.config.model == "acme/b"


@pytest.mark.asyncio
async def test_offline_catalog_keeps_declared_models_and_escape_cancels(tmp_path):
    provider = CatalogProvider("current", error=True)
    provider.config.models = {"new-custom": "My declared option"}
    app = PickerApp(tmp_path, {"local": provider}, "general")
    async with app.run_test() as pilot:
        screen = await load_picker(app, pilot, "/model pick local")
        assert "Catalog unavailable for local" in str(
            screen.query_one("#model-discovery", Static).render()
        )
        screen.query_one(Input).value = "declared"
        await pilot.pause()
        assert screen.query_one(OptionList).option_count == 1
        await pilot.press("escape")
        assert provider.config.model == "current"
        app.handler.handle("/model set new-explicit")
        assert provider.config.model == "new-explicit"


@pytest.mark.asyncio
async def test_picker_ignores_choice_for_replaced_provider(tmp_path):
    original = CatalogProvider("original")
    replacement = CatalogProvider("replacement")
    app = PickerApp(tmp_path, {"local": original}, "general")
    async with app.run_test() as pilot:
        await load_picker(app, pilot)
        app.cli_app.providers["local"] = replacement
        await pilot.press("enter")
        await pilot.pause()
        assert original.config.model == "original"
        assert replacement.config.model == "replacement"
        assert "Provider changed while the picker was open" in app.messages[-1]


@pytest.mark.asyncio
async def test_fresh_acp_catalog_removes_stale_cached_choices(tmp_path):
    provider = CatalogProvider("current", [("new", "Recently released")])
    provider.last_acp_models = [{"modelId": "retired", "name": "Previous release"}]
    app = PickerApp(tmp_path, {"gemini": provider}, "general")
    async with app.run_test() as pilot:
        screen = await load_picker(app, pilot)
        screen.query_one(Input).value = "release"
        await pilot.pause()
        results = screen.query_one(OptionList)
        assert results.option_count == 1
        assert "Recently released" in str(results.get_option_at_index(0).prompt)


@pytest.mark.asyncio
async def test_picker_respects_discovery_opt_out(tmp_path):
    provider = CatalogProvider("current", [("new", "Recently released")])
    provider.config.discover_models = False
    provider.config.models = ["declared"]
    app = PickerApp(tmp_path, {"local": provider}, "goal")
    async with app.run_test() as pilot:
        screen = await load_picker(app, pilot)
        assert provider.calls == 0
        assert screen.query_one(OptionList).option_count == 2
        await pilot.press("down", "enter")
        assert provider.config.model == "declared"
        assert app.state.mode == "goal"


def test_openai_compatible_catalog_uses_metadata_only():
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(200, json={"data": [{"id": "future/model", "name": "Future"}]})

    provider = OpenAICompatibleProvider(
        ProviderConfig(api_key="local-key", model="old", base_url="https://custom.invalid/v1"),
    )
    provider.client.close()
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        provider.client = client
        assert provider.model_choices() == [("future/model", "Future")]
    assert len(requests) == 1
    assert requests[0].method == "GET"
    assert requests[0].url.path == "/v1/models"
    assert requests[0].headers["authorization"] == "Bearer local-key"
