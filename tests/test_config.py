"""Tests for configuration system."""

import tempfile
from pathlib import Path
from unittest.mock import patch

from cascade.auth import DetectedCredential
from cascade.config import ConfigManager
from cascade.models import (
    DEFAULT_MODELS,
    ESCALATION_TARGETS,
    MODE_BINDINGS,
    ROUTER_MODEL,
)


def _fake_cred(provider: str, token: str) -> DetectedCredential:
    return DetectedCredential(
        provider=provider, source="test", token=token, email="", plan="",
    )


def test_config_creation():
    """Test config file creation."""
    with tempfile.TemporaryDirectory() as tmpdir:
        config_path = Path(tmpdir) / "config.yaml"
        manager = ConfigManager(str(config_path))
        
        assert config_path.exists()
        assert "providers" in manager.data


def test_get_default_provider():
    """Test getting default provider."""
    with tempfile.TemporaryDirectory() as tmpdir:
        config_path = Path(tmpdir) / "config.yaml"
        manager = ConfigManager(str(config_path))
        
        default = manager.get_default_provider()
        assert default == "kimi"


def test_mode_config_defaults_follow_builtin_mapping():
    """Mode config should default to the builtin provider mapping."""
    with tempfile.TemporaryDirectory() as tmpdir:
        config_path = Path(tmpdir) / "config.yaml"
        manager = ConfigManager(str(config_path))

        assert manager.get_mode_provider("plan") == "claude"
        assert manager.get_mode_provider("build") == "openrouter"
        assert manager.get_mode_provider("test") == "openrouter"


def test_get_model_for_respects_mode_override():
    """Mode-level model override should beat the provider default model."""
    with tempfile.TemporaryDirectory() as tmpdir:
        config_path = Path(tmpdir) / "config.yaml"
        manager = ConfigManager(str(config_path))

        manager.data["modes"]["plan"]["provider"] = "openrouter"
        manager.data["modes"]["plan"]["model"] = "kwaipilot/kat-coder-pro-v2"

        assert manager.get_model_for("openrouter", "plan") == "kwaipilot/kat-coder-pro-v2"
        assert manager.get_model_for("openrouter", "test") == MODE_BINDINGS["test"]["model"]


def test_openrouter_default_exposes_ultrafast_fast_model():
    """OpenRouter ships a fast_model so /ultrafast and /fast reach step-3.7-flash."""
    with tempfile.TemporaryDirectory() as tmpdir:
        config_path = Path(tmpdir) / "config.yaml"
        manager = ConfigManager(str(config_path))

        assert (
            manager.data["providers"]["openrouter"]["fast_model"]
            == "stepfun/step-3.7-flash"
        )
        assert (
            manager.get_model_for("openrouter", "test", fast=True)
            == "stepfun/step-3.7-flash"
        )


def test_apply_credential_openrouter_sets_ultrafast_fast_model():
    """Syncing an OpenRouter credential seeds the ultrafast fast_model."""
    with tempfile.TemporaryDirectory() as tmpdir:
        config_path = Path(tmpdir) / "config.yaml"
        manager = ConfigManager(str(config_path))

        manager.apply_credential("openrouter", "sk-or-test-token")

        entry = manager.data["providers"]["openrouter"]
        assert entry["fast_model"] == "stepfun/step-3.7-flash"


def test_get_available_modes_uses_configured_mode_providers():
    """Mode availability should follow configured mode providers, not hardcoded defaults."""
    with tempfile.TemporaryDirectory() as tmpdir:
        config_path = Path(tmpdir) / "config.yaml"
        manager = ConfigManager(str(config_path))

        manager.data["modes"]["plan"]["provider"] = "claude"

        available = manager.get_available_modes({"openrouter"})

        assert available == ("build", "test")


def test_leftover_design_keys_still_load():
    """An older user config keeps a modes.design block and prompts.design_md_path.

    Design was removed; parsing must ignore the leftovers rather than raise, so
    a config file that predates the removal still opens.
    """
    import yaml

    with tempfile.TemporaryDirectory() as tmpdir:
        config_path = Path(tmpdir) / "config.yaml"
        config_path.write_text(yaml.safe_dump({
            "defaults": {"provider": "claude"},
            "modes": {
                "design": {"provider": "kimi", "model": "kimi-k2.5-thinking"},
                "plan": {"provider": "claude"},
            },
            "prompts": {
                "use_default_system_prompt": True,
                "design_md_path": "/tmp/design.md",
                "include_design_language": True,
            },
            "orchestration": {"modes": ["design", "plan", "build", "test"]},
        }))

        manager = ConfigManager(str(config_path))

        assert manager.get_default_provider() == "claude"
        assert manager.get_mode_provider("plan") == "claude"
        assert manager.get_available_modes({"claude"}) == ("plan",)
        assert manager.get_default_mode_for_provider("claude") == "plan"
        # An unbound provider resolves to build, never to the removed mode.
        assert manager.get_default_mode_for_provider("kimi") == "build"
        # The stale keys survive untouched but drive nothing.
        assert manager.get_prompt_config()["use_default_system_prompt"] is True
        assert "design" not in dict(MODE_BINDINGS)


def test_env_var_resolution():
    """Test environment variable resolution."""
    import os
    os.environ["TEST_KEY"] = "test_value"
    
    with tempfile.TemporaryDirectory() as tmpdir:
        config_path = Path(tmpdir) / "config.yaml"
        manager = ConfigManager(str(config_path))
        
        resolved = manager._resolve_env_var("${TEST_KEY}")
        assert resolved == "test_value"


def test_non_env_var_passthrough():
    """Test that non-env-var values pass through."""
    with tempfile.TemporaryDirectory() as tmpdir:
        config_path = Path(tmpdir) / "config.yaml"
        manager = ConfigManager(str(config_path))

        value = manager._resolve_env_var("plain_value")
        assert value == "plain_value"


def test_apply_credential_enables_provider():
    """apply_credential enables a provider and resolves its live token read-through."""
    with tempfile.TemporaryDirectory() as tmpdir:
        config_path = Path(tmpdir) / "config.yaml"
        manager = ConfigManager(str(config_path))

        # gemini starts disabled in default config
        assert manager.get_provider_config("gemini") is None

        manager.apply_credential("gemini", "fake-gemini-token")
        # The live secret is never written to config; a sentinel is.
        assert manager.data["providers"]["gemini"]["api_key"] == "@gemini-cli"

        with patch("cascade.auth.detect_gemini",
                   return_value=_fake_cred("gemini", "fake-gemini-token")):
            config = manager.get_provider_config("gemini")
        assert config is not None
        assert config.api_key == "fake-gemini-token"
        # Model comes from the default config (already set before apply_credential)
        assert config.model == "gemini-3.1-pro-preview"


def test_apply_credential_does_not_overwrite_existing():
    """Test that apply_credential skips already-configured providers."""
    with tempfile.TemporaryDirectory() as tmpdir:
        config_path = Path(tmpdir) / "config.yaml"
        manager = ConfigManager(str(config_path))

        # Manually enable with a key
        manager.data["providers"]["gemini"]["enabled"] = True
        manager.data["providers"]["gemini"]["api_key"] = "my-real-key"

    manager.apply_credential("gemini", "ya29.should-be-ignored")
    config = manager.get_provider_config("gemini")
    assert config.api_key == "my-real-key"


def test_apply_credential_overwrite_updates_existing():
    """Overwriting a stale inlined token replaces it with the sentinel."""
    with tempfile.TemporaryDirectory() as tmpdir:
        config_path = Path(tmpdir) / "config.yaml"
        manager = ConfigManager(str(config_path))

        manager.data["providers"]["gemini"]["enabled"] = True
        manager.data["providers"]["gemini"]["api_key"] = "old-inlined-token"

        manager.apply_credential("gemini", "fresh-gemini-token", overwrite=True)
        assert manager.data["providers"]["gemini"]["api_key"] == "@gemini-cli"

        with patch("cascade.auth.detect_gemini",
                   return_value=_fake_cred("gemini", "fresh-gemini-token")):
            config = manager.get_provider_config("gemini")
        assert config.api_key == "fresh-gemini-token"


def test_apply_credential_new_provider():
    """apply_credential works for a provider not in default config."""
    with tempfile.TemporaryDirectory() as tmpdir:
        config_path = Path(tmpdir) / "config.yaml"
        manager = ConfigManager(str(config_path))

        manager.apply_credential("openai", "fake-openai-token")
        assert manager.data["providers"]["openai"]["api_key"] == "@codex-cli"

        with patch("cascade.auth.detect_codex",
                   return_value=_fake_cred("openai", "fake-openai-token")):
            config = manager.get_provider_config("openai")
        assert config is not None
        assert config.api_key == "fake-openai-token"


def test_get_provider_config_allows_keyless_when_requires_key_false():
    """A provider marked requires_key: false works with no API key (self-hosted)."""
    with tempfile.TemporaryDirectory() as tmpdir:
        config_path = Path(tmpdir) / "config.yaml"
        manager = ConfigManager(str(config_path))

        manager.data["providers"]["local"] = {
            "enabled": True,
            "requires_key": False,
            "base_url": "http://example.local/v1",
            "model": "some/model",
        }

        config = manager.get_provider_config("local")
        assert config is not None
        assert config.api_key == ""
        assert config.base_url == "http://example.local/v1"
        assert config.model == "some/model"


def test_get_provider_config_still_requires_key_by_default():
    """Keyless is opt-in: without requires_key: false, a missing key still gates."""
    with tempfile.TemporaryDirectory() as tmpdir:
        config_path = Path(tmpdir) / "config.yaml"
        manager = ConfigManager(str(config_path))

        manager.data["providers"]["custom"] = {
            "enabled": True,
            "model": "some/model",
        }

        assert manager.get_provider_config("custom") is None


def test_provider_config_context_window_defaults_to_none():
    """No explicit context_window means None: resolved via context.budget."""
    with tempfile.TemporaryDirectory() as tmpdir:
        config_path = Path(tmpdir) / "config.yaml"
        manager = ConfigManager(str(config_path))

        manager.data["providers"]["openai"]["enabled"] = True
        manager.data["providers"]["openai"]["api_key"] = "literal-key"
        config = manager.get_provider_config("openai")
        assert config.context_window is None


def test_provider_config_reads_explicit_context_window():
    """An explicit context_window in provider_data is threaded onto the config."""
    with tempfile.TemporaryDirectory() as tmpdir:
        config_path = Path(tmpdir) / "config.yaml"
        manager = ConfigManager(str(config_path))

        manager.data["providers"]["custom"] = {
            "enabled": True,
            "requires_key": False,
            "base_url": "http://example.local/v1",
            "model": "some/model",
            "context_window": 8192,
        }
        config = manager.get_provider_config("custom")
        assert config.context_window == 8192


def test_default_template_gives_local_and_glm_small_windows():
    """Self-hosted local/glm providers ship with a 32K window in the template."""
    with tempfile.TemporaryDirectory() as tmpdir:
        config_path = Path(tmpdir) / "config.yaml"
        manager = ConfigManager(str(config_path))

        assert manager.data["providers"]["local"]["context_window"] == 32768
        assert manager.data["providers"]["glm"]["context_window"] == 32768


def test_default_template_leaves_big_api_providers_at_default_window():
    """Large API providers do not pin a small window in the template."""
    with tempfile.TemporaryDirectory() as tmpdir:
        config_path = Path(tmpdir) / "config.yaml"
        manager = ConfigManager(str(config_path))

        for name in ("claude", "gemini", "openai", "openrouter"):
            assert "context_window" not in manager.data["providers"][name]


def test_default_template_leaves_host_order_to_live_metadata():
    """The openrouter template pins good-quant fast upstream hosts."""
    with tempfile.TemporaryDirectory() as tmpdir:
        config_path = Path(tmpdir) / "config.yaml"
        manager = ConfigManager(str(config_path))

        prefs = manager.data["providers"]["openrouter"]["provider_preferences"]
        assert prefs["allow_fallbacks"] is True
        assert prefs["require_parameters"] is True
        # No static host order: it is computed per request from live endpoint
        # metadata, because one order is only right for one model and this
        # lane runs several. A baked-in list goes stale and, worse, goes inert
        # for every model its hosts do not serve.
        assert "order" not in prefs


def test_get_provider_config_reads_provider_preferences():
    """provider_preferences from provider_data is threaded onto the config."""
    with tempfile.TemporaryDirectory() as tmpdir:
        config_path = Path(tmpdir) / "config.yaml"
        manager = ConfigManager(str(config_path))

        manager.data["providers"]["openrouter"]["enabled"] = True
        manager.data["providers"]["openrouter"]["api_key"] = "sk-test"

        config = manager.get_provider_config("openrouter")
        assert config is not None
        assert (
            config.provider_preferences
            == manager.data["providers"]["openrouter"]["provider_preferences"]
        )


def test_provider_config_defaults_provider_preferences_to_none():
    """A provider without provider_preferences leaves the field as None."""
    with tempfile.TemporaryDirectory() as tmpdir:
        config_path = Path(tmpdir) / "config.yaml"
        manager = ConfigManager(str(config_path))

        manager.data["providers"]["openai"]["enabled"] = True
        manager.data["providers"]["openai"]["api_key"] = "literal-key"
        config = manager.get_provider_config("openai")
        assert config.provider_preferences is None


def test_get_bulk_model_defaults_to_frontier_model_not_fast_model():
    """/solve's bulk tier uses the provider model, never the /ultrafast fast_model.

    A fresh openrouter config ships fast_model=stepfun/step-3.7-flash for /ultrafast;
    that speed tier must not silently become /solve's builder.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        config_path = Path(tmpdir) / "config.yaml"
        manager = ConfigManager(str(config_path))

        assert manager.data["providers"]["openrouter"]["fast_model"] == "stepfun/step-3.7-flash"
        assert manager.get_bulk_model("openrouter") == DEFAULT_MODELS["openrouter"]


def test_get_bulk_model_prefers_explicit_bulk_model():
    """An explicit bulk_model wins, giving /solve a cheap first tier below model."""
    with tempfile.TemporaryDirectory() as tmpdir:
        config_path = Path(tmpdir) / "config.yaml"
        manager = ConfigManager(str(config_path))

        manager.data["providers"]["openrouter"]["bulk_model"] = "deepseek/deepseek-v4-flash"
        assert manager.get_bulk_model("openrouter") == "deepseek/deepseek-v4-flash"


def test_get_escalation_target_reads_provider_escalate_to():
    """/solve's cross-provider escalation target comes from providers.<name>.escalate_to."""
    with tempfile.TemporaryDirectory() as tmpdir:
        config_path = Path(tmpdir) / "config.yaml"
        manager = ConfigManager(str(config_path))

        # openrouter ships with a cross-provider handoff; other providers are
        # unset -> None (escalate within the same provider)
        assert (
            manager.get_escalation_target("openrouter")
            == (ESCALATION_TARGETS["openrouter"], "")
        )
        assert manager.get_escalation_target("claude") is None
        # a provider name -> the cross-provider handoff target
        manager.data["providers"]["openrouter"]["escalate_to"] = "gemini"
        assert manager.get_escalation_target("openrouter") == ("gemini", "")


def test_memory_config_defaults():
    """Memory config should expose safe defaults."""
    with tempfile.TemporaryDirectory() as tmpdir:
        config_path = Path(tmpdir) / "config.yaml"
        manager = ConfigManager(str(config_path))
        cfg = manager.get_memory_config()
        assert cfg["cross_model_memory"] == "summary"
        assert cfg["summary_turn_interval"] >= 1
        assert cfg["summary_max_chars"] >= 400


def test_memory_config_invalid_values_are_sanitized():
    """Invalid memory config values should fall back to sane values."""
    with tempfile.TemporaryDirectory() as tmpdir:
        config_path = Path(tmpdir) / "config.yaml"
        manager = ConfigManager(str(config_path))
        manager.data["memory"] = {
            "cross_model_memory": "totally-invalid",
            "summary_turn_interval": 0,
            "summary_max_chars": 1,
        }
        cfg = manager.get_memory_config()
        assert cfg["cross_model_memory"] == "summary"
        assert cfg["summary_turn_interval"] == 1
        assert cfg["summary_max_chars"] == 400
        assert "summary_provider" not in cfg


def test_permission_config_defaults_to_popup_free_auto():
    with tempfile.TemporaryDirectory() as tmpdir:
        manager = ConfigManager(str(Path(tmpdir) / "config.yaml"))

        cfg = manager.get_permissions_config()

        assert cfg["posture"] == "auto"
        # The reviewer is pinned to a fast, always-reachable model. Left
        # empty it resolved through whatever provider the user was running,
        # and when that was unreachable the auto posture's whole middle tier
        # collapsed into "deny everything ambiguous".
        assert cfg["reviewer"] == {
            "enabled": True,
            "provider": "openrouter",
            "model": ROUTER_MODEL,
            "timeout": 25.0,
        }


def test_permission_config_accepts_yolo_and_sanitizes_reviewer():
    with tempfile.TemporaryDirectory() as tmpdir:
        manager = ConfigManager(str(Path(tmpdir) / "config.yaml"))
        manager.data["permissions"] = {
            "posture": "YOLO",
            "allow": "not-a-list",
            "reviewer": {
                "enabled": 0,
                "provider": 123,
                "model": None,
                "timeout": 999,
            },
        }

        cfg = manager.get_permissions_config()

        assert cfg["posture"] == "yolo"
        assert cfg["allow"] == []
        assert cfg["reviewer"] == {
            "enabled": False,
            "provider": "123",
            "model": "",
            "timeout": 60.0,
        }


def test_orchestration_defaults_route_through_openrouter():
    """Models come from cascade/models.py; restating them here just rots."""
    from cascade.models import FAST_MODELS, RECON_MODEL, ROUTER_MODEL

    with tempfile.TemporaryDirectory() as tmpdir:
        manager = ConfigManager(str(Path(tmpdir) / "config.yaml"))

        cfg = manager.get_orchestration_config()

        assert cfg["enabled"] is True
        assert cfg["modes"] == ["plan", "build", "test"]
        assert cfg["router_provider"] == "openrouter"
        assert cfg["router_model"] == ROUTER_MODEL
        assert cfg["recon_provider"] == "openrouter"
        assert cfg["recon_model"] == RECON_MODEL
        assert cfg["fast_provider"] == "openrouter"
        assert cfg["fast_model"] == FAST_MODELS["openrouter"]
        assert cfg["fast_provider_preferences"] == {
            "allow_fallbacks": True,
            "require_parameters": True,
        }
        # No pinned `order`: _prefs_for computes it per request from live
        # endpoint metadata, so anything set here would be silently overwritten.
        assert cfg["provider_preferences"] == {
            "allow_fallbacks": True,
            "require_parameters": True,
        }


def test_orchestration_config_sanitizes_modes_preferences_and_rounds():
    with tempfile.TemporaryDirectory() as tmpdir:
        manager = ConfigManager(str(Path(tmpdir) / "config.yaml"))
        manager.data["orchestration"] = {
            "modes": ["BUILD", "invalid"],
            "provider_preferences": "bad",
            "recon_max_rounds": 999,
        }

        cfg = manager.get_orchestration_config()

        assert cfg["modes"] == ["build"]
        # A malformed preferences value falls back to the built-in default,
        # which deliberately carries no host pin: it backstops every lane
        # without its own preferences, and a pinned host would follow models
        # it was never chosen for.
        assert cfg["provider_preferences"] == {
            "allow_fallbacks": True,
            "require_parameters": True,
        }
        assert cfg["recon_max_rounds"] == 40  # clamped to the ceiling


def test_stream_tool_loop_defaults_on():
    """The streaming tool loop is the out-of-box transport for every
    OpenAI-compatible lane: transport equivalence is differential-tested, so
    streaming is the safe default and it closes the 524 window."""
    from cascade.providers.base import ProviderConfig

    assert ProviderConfig(api_key="k", model="m").stream_tool_loop is True


def test_get_provider_config_defaults_stream_tool_loop_on():
    with tempfile.TemporaryDirectory() as tmpdir:
        manager = ConfigManager(str(Path(tmpdir) / "config.yaml"))
        # local is keyless (requires_key False); enable it so a config resolves.
        manager.data["providers"]["local"]["enabled"] = True

        cfg = manager.get_provider_config("local")

        assert cfg is not None
        assert cfg.stream_tool_loop is True


def test_get_provider_config_honors_explicit_stream_tool_loop_off():
    with tempfile.TemporaryDirectory() as tmpdir:
        manager = ConfigManager(str(Path(tmpdir) / "config.yaml"))
        manager.data["providers"]["local"]["enabled"] = True
        manager.data["providers"]["local"]["stream_tool_loop"] = False

        cfg = manager.get_provider_config("local")

        assert cfg is not None
        assert cfg.stream_tool_loop is False


def test_mcp_servers_empty_by_default():
    """A fresh config exposes no MCP servers -- the client stays inert."""
    with tempfile.TemporaryDirectory() as tmpdir:
        manager = ConfigManager(str(Path(tmpdir) / "config.yaml"))
        assert manager.get_mcp_servers_config() == {}


def test_mcp_servers_returns_configured_specs():
    """Configured servers come back as a name -> spec mapping."""
    with tempfile.TemporaryDirectory() as tmpdir:
        manager = ConfigManager(str(Path(tmpdir) / "config.yaml"))
        manager.data["mcp_servers"] = {
            "homelab": {"command": "homelab-mcp", "args": ["--stdio"]},
            "bogus": "not-a-dict",
        }
        servers = manager.get_mcp_servers_config()
        assert servers["homelab"]["command"] == "homelab-mcp"
        # Non-dict specs are dropped rather than handed to the registry.
        assert "bogus" not in servers


def test_lane_routing_defaults_split_latency_from_throughput():
    """Short lanes sort for latency; long-output lanes for throughput."""
    with tempfile.TemporaryDirectory() as tmpdir:
        manager = ConfigManager(str(Path(tmpdir) / "config.yaml"))
        orchestration = manager.get_orchestration_config()

    # A router round emits a few dozen tokens, so time-to-first-token is its
    # whole latency -- and a tool loop pays that again every round.
    assert orchestration["router_provider_preferences"]["sort"] == "latency"
    # Recon emits a briefing, so throughput dominates.
    assert orchestration["recon_provider_preferences"]["sort"] == "throughput"


def test_an_unset_lane_inherits_the_global_routing_block():
    import yaml

    with tempfile.TemporaryDirectory() as tmpdir:
        config_path = Path(tmpdir) / "config.yaml"
        config_path.write_text(yaml.safe_dump({
            "orchestration": {"provider_preferences": {"order": ["novita"]}},
        }))
        orchestration = ConfigManager(str(config_path)).get_orchestration_config()

    # Never configured a worker block, so it follows the global one.
    assert orchestration["worker_provider_preferences"] == {"order": ["novita"]}


def test_an_explicit_global_outranks_the_builtin_lane_default():
    """Setting provider_preferences must not be silently ignored by a lane."""
    import yaml

    with tempfile.TemporaryDirectory() as tmpdir:
        config_path = Path(tmpdir) / "config.yaml"
        config_path.write_text(yaml.safe_dump({
            "orchestration": {"provider_preferences": {"sort": "price"}},
        }))
        orchestration = ConfigManager(str(config_path)).get_orchestration_config()

    assert orchestration["router_provider_preferences"] == {"sort": "price"}


def test_a_lane_block_beats_both():
    import yaml

    with tempfile.TemporaryDirectory() as tmpdir:
        config_path = Path(tmpdir) / "config.yaml"
        config_path.write_text(yaml.safe_dump({
            "orchestration": {
                "provider_preferences": {"sort": "price"},
                "router_provider_preferences": {"sort": "latency"},
            },
        }))
        orchestration = ConfigManager(str(config_path)).get_orchestration_config()

    assert orchestration["router_provider_preferences"] == {"sort": "latency"}
    # ...and the lanes that were not named still follow the global.
    assert orchestration["worker_provider_preferences"] == {"sort": "price"}


def test_every_routing_lane_resolves_to_a_dict():
    from cascade.config import ROUTING_LANES

    with tempfile.TemporaryDirectory() as tmpdir:
        manager = ConfigManager(str(Path(tmpdir) / "config.yaml"))
        orchestration = manager.get_orchestration_config()

    for lane in ROUTING_LANES:
        assert isinstance(orchestration[f"{lane}_provider_preferences"], dict), lane


def _lane_config(orchestration, provider_block=None):
    from cascade.config import ConfigManager

    config = ConfigManager.__new__(ConfigManager)
    config.data = {
        "providers": {"openrouter": {"model": "frontier", **(provider_block or {})}},
        "orchestration": orchestration,
    }
    return config


def test_get_escalation_lane_prefers_orchestration():
    config = _lane_config(
        {"escalation_provider": "openrouter", "escalation_model": "openai/gpt-5.6-luna"},
        provider_block={"escalate_to": "claude"},
    )
    assert config.get_escalation_lane("openrouter") == ("openrouter", "openai/gpt-5.6-luna")


def test_get_escalation_lane_falls_back_to_escalate_to():
    config = _lane_config({}, provider_block={"escalate_to": "claude"})
    assert config.get_escalation_lane("openrouter") == ("claude", "")


def test_get_escalation_lane_is_none_when_unconfigured():
    assert _lane_config({}).get_escalation_lane("openrouter") is None


def test_get_escalation_lane_model_only_defaults_to_openrouter():
    config = _lane_config({"escalation_model": "openai/gpt-5.6-luna"})
    assert config.get_escalation_lane("openrouter") == ("openrouter", "openai/gpt-5.6-luna")
