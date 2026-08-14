"""Per-model steering reaches the chat tool loop, not just isolated solves.

worker_guidance_for() counters a model's known failure modes (e.g. DeepSeek
rewriting whole files instead of surgical edits). It was applied only in the
verified-solve worker; _build_system_prompt now also injects it for the chat
loop, since that is where the model calls the same edit tools -- but only for
tool-capable providers (the guidance is about tool behavior).
"""

import tempfile
from pathlib import Path
from types import SimpleNamespace

from cascade.cli import CascadeCore
from cascade.config import ConfigManager
from cascade.screens.main import MainScreen

_GUIDANCE_MARKER = "replace_in_file"  # a distinctive phrase from _DEEPSEEK_GUIDANCE


_CHAT_TOOLS = ["read_file", "write_file", "list_files", "append_file"]


def _cli_app(providers):
    tmp = tempfile.mkdtemp()
    manager = ConfigManager(str(Path(tmp) / "config.yaml"))
    return SimpleNamespace(
        prompt_pipeline=CascadeCore._build_prompt_pipeline(
            SimpleNamespace(config=manager, project=SimpleNamespace(found=False))
        ),
        config=manager,
        context_builder=SimpleNamespace(source_count=0),
        providers=providers,
        # Shaped like the real thing: a plain dict of tool name -> ToolDef.
        tool_registry={name: object() for name in _CHAT_TOOLS},
    )


def _provider(model, **flags):
    return SimpleNamespace(config=SimpleNamespace(model=model), **flags)


def test_guidance_drops_tools_absent_from_the_active_toolset():
    # Exercise the filter mechanism directly: a line naming a tool absent from the
    # active set is dropped, a line naming an available tool is kept, and a line
    # that names no tool always survives. (The registered deepseek steer is now
    # phrased by concept and names only the universal write_file, so it is not a
    # useful example of a dropped line -- test the mechanism itself.)
    from cascade.swarm.solve import _filter_guidance_to_tools

    guidance = (
        "- Prefer `replace_in_file` for targeted edits.\n"
        "- Act using the tools; do not merely narrate what you would do."
    )
    chat_tools = {"read_file", "write_file"}
    filtered = _filter_guidance_to_tools(guidance, chat_tools)
    assert "replace_in_file" not in filtered
    assert "narrate" in filtered.lower()
    # ...but the line is kept when its tool IS in the active set.
    assert "replace_in_file" in _filter_guidance_to_tools(
        guidance, chat_tools | {"replace_in_file"}
    )


def test_deepseek_chat_gets_guidance_but_not_the_missing_tool():
    cli_app = _cli_app({"openrouter": _provider("deepseek/deepseek-v4-flash")})
    screen = MainScreen(active_provider="openrouter", mode="build")
    system = screen._build_system_prompt(cli_app, "add a helper", "openrouter")
    # Guidance is present (the universal steering) but not the chat-absent tool.
    assert "narrate" in system.lower()
    assert _GUIDANCE_MARKER not in system  # replace_in_file filtered out for chat


def test_non_deepseek_chat_gets_no_guidance():
    cli_app = _cli_app({"openai": _provider("gpt-5.6-terra")})
    screen = MainScreen(active_provider="openai", mode="build")
    system = screen._build_system_prompt(cli_app, "add a helper", "openai") or ""
    assert _GUIDANCE_MARKER not in system


def test_cli_proxy_provider_gets_no_guidance():
    # A CLI-proxy provider runs its own tool set, so our steering does not apply.
    cli_app = _cli_app({"claude": _provider("deepseek/deepseek-v4-flash", _use_cli_proxy=True)})
    screen = MainScreen(active_provider="claude", mode="build")
    system = screen._build_system_prompt(cli_app, "add a helper", "claude") or ""
    assert _GUIDANCE_MARKER not in system


def test_missing_providers_attr_does_not_crash():
    # The design-gating fixture builds a cli_app without providers; the guidance
    # step must degrade to a no-op rather than raise.
    tmp = tempfile.mkdtemp()
    manager = ConfigManager(str(Path(tmp) / "config.yaml"))
    cli_app = SimpleNamespace(
        prompt_pipeline=CascadeCore._build_prompt_pipeline(
            SimpleNamespace(config=manager, project=SimpleNamespace(found=False))
        ),
        config=manager,
        context_builder=SimpleNamespace(source_count=0),
    )
    screen = MainScreen(active_provider="openrouter", mode="build")
    # Should not raise despite no `providers` attribute.
    screen._build_system_prompt(cli_app, "hi", "openrouter")


def test_build_system_prompt_survives_a_tool_capable_provider():
    """Regression: the dict registry has no .tool_names(); a direct-API
    provider (deepseek/openrouter/local) reaching the guidance branch must
    not crash the whole turn worker."""
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from cascade.screens.main import MainScreen
    from cascade.tools import build_tool_registry

    screen = MainScreen(active_provider="deepseek", mode="build", providers={})
    prov = SimpleNamespace(
        config=SimpleNamespace(model="mlx-community/DeepSeek-V4-Flash"),
        _use_cli_proxy=False,
        _use_oauth_cli=False,
    )
    cli_app = MagicMock()
    cli_app.tool_registry = build_tool_registry()
    cli_app.providers = {"deepseek": prov}
    cli_app.prompt_pipeline = __import__(
        "cascade.prompts.layers", fromlist=["PromptPipeline"]
    ).PromptPipeline()
    cli_app.config.get_prompt_config.return_value = {}
    cli_app.context_builder.source_count = 0

    out = screen._build_system_prompt(cli_app, "hello", "deepseek")
    assert out is None or isinstance(out, str)
