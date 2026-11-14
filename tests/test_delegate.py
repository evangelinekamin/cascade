"""Delegating a read-only investigation to a fresh sub-agent."""

from dataclasses import dataclass, field

from cascade.swarm import delegate as delegate_mod
from cascade.swarm.delegate import _DELEGATE_SYSTEM, build_delegate_tool
from cascade.swarm.recon import ReconReport


@dataclass(frozen=True)
class _FakeConfig:
    model: str = "recon-model"
    provider_preferences: dict = field(default_factory=dict)


# A module-level ledger the freshly-cloned providers write to: _lane_provider
# mints a NEW instance per call, so instance state cannot be inspected after the
# fact -- the clone records where it landed here instead.
_CALLS: list[dict] = []


class _FakeProvider:
    """Stands in for a real provider, constructed from a config like the real ones."""

    def __init__(self, config):
        self.config = config
        self.hook_runner = None
        self.permission_engine = None

    def ask_with_tools(self, messages, tools, system=None, max_rounds=16, **kwargs):
        _CALLS.append(
            {"model": self.config.model, "system": system, "messages": messages},
        )
        return f"digest from {self.config.model}", [{}]


class _CliProxyProvider(_FakeProvider):
    """A provider that drives a native CLI agent -- ignores the read-only tool set."""

    def __init__(self, config):
        super().__init__(config)
        self._use_cli_proxy = True


class _AcpProvider(_FakeProvider):
    """A provider hosting an ACP agent (Antigravity) that has native tools of its own."""

    def __init__(self, config):
        super().__init__(config)
        self._use_acp = True


class _FakeConfigManager:
    def __init__(self, orchestration, default="kimi"):
        self._orchestration = orchestration
        self._default = default

    def get_orchestration_config(self):
        return dict(self._orchestration)

    def get_default_provider(self):
        return self._default


class _FakeApp:
    def __init__(self, providers, orchestration, default="kimi"):
        self.providers = providers
        self.config = _FakeConfigManager(orchestration, default)


def _app(**overrides):
    orchestration = {
        "recon_provider": "openrouter",
        "recon_model": "recon-model",
        "provider_preferences": {"order": ["cerebras"]},
    }
    orchestration.update(overrides.pop("orchestration", {}))
    providers = overrides.pop(
        "providers",
        {"openrouter": _FakeProvider(_FakeConfig(model="recon-model"))},
    )
    return _FakeApp(providers, orchestration, overrides.pop("default", "kimi"))


def setup_function(_fn):
    _CALLS.clear()


def test_the_tool_is_named_delegate_read_only_and_concurrent():
    tool = build_delegate_tool(_app())

    assert tool.name == "delegate"
    assert tool.is_read_only
    assert tool.is_concurrent
    assert tool.concurrency_safe


def test_task_is_required_and_focus_is_optional():
    tool = build_delegate_tool(_app())

    props = tool.parameters["properties"]
    assert "task" in props and "focus" in props
    assert tool.parameters["required"] == ["task"]


def test_the_handler_investigates_and_returns_the_findings():
    tool = build_delegate_tool(_app())

    out = tool.handler("map the auth flow")

    assert out == "digest from recon-model"
    assert len(_CALLS) == 1
    body = _CALLS[0]["messages"][0]["content"]
    assert "map the auth flow" in body
    assert _CALLS[0]["system"] == _DELEGATE_SYSTEM


def test_focus_steers_the_investigation_as_leading_context():
    tool = build_delegate_tool(_app())

    tool.handler("find the slow fixtures", focus="look under tests/")

    body = _CALLS[0]["messages"][0]["content"]
    assert body.index("look under tests/") < body.index("find the slow fixtures")


def test_the_investigation_runs_at_the_working_directory(monkeypatch):
    import os

    seen = {}

    def _fake_run_recon(provider, objective, **kwargs):
        seen.update(kwargs)
        seen["objective"] = objective
        return ReconReport(findings="ok")

    monkeypatch.setattr(delegate_mod, "run_recon", _fake_run_recon)
    tool = build_delegate_tool(_app())

    tool.handler("trace it")

    assert seen["root"] == os.getcwd()
    assert seen["system"] == _DELEGATE_SYSTEM
    assert seen["objective"] == "trace it"


def test_an_erroring_investigation_returns_a_string_never_raises(monkeypatch):
    monkeypatch.setattr(
        delegate_mod, "run_recon",
        lambda *a, **k: ReconReport(error="upstream is down"),
    )
    tool = build_delegate_tool(_app())

    out = tool.handler("investigate")

    assert "upstream is down" in out
    assert "could not be completed" in out


def test_a_raising_investigation_is_swallowed_into_a_string(monkeypatch):
    def _boom(*a, **k):
        raise RuntimeError("kaboom")

    monkeypatch.setattr(delegate_mod, "run_recon", _boom)
    tool = build_delegate_tool(_app())

    out = tool.handler("investigate")

    assert "kaboom" in out
    assert "could not be completed" in out


def test_no_findings_reports_that_plainly(monkeypatch):
    monkeypatch.setattr(
        delegate_mod, "run_recon", lambda *a, **k: ReconReport(findings=""),
    )
    tool = build_delegate_tool(_app())

    assert "no findings" in tool.handler("investigate").lower()


def test_an_explicit_provider_wins_over_the_recon_default():
    providers = {
        "openrouter": _FakeProvider(_FakeConfig(model="recon-model")),
        "claude": _FakeProvider(_FakeConfig(model="claude-model")),
    }
    tool = build_delegate_tool(
        _app(providers=providers), provider_name="claude",
    )

    tool.handler("investigate")

    assert _CALLS[0]["model"] == "claude-model"


def test_the_recon_provider_is_used_when_no_explicit_one_is_given():
    tool = build_delegate_tool(_app())

    tool.handler("investigate")

    assert _CALLS[0]["model"] == "recon-model"


def test_the_default_provider_is_the_last_resort():
    # Recon provider is not configured, so selection falls through to the app
    # default ("kimi").
    providers = {"kimi": _FakeProvider(_FakeConfig(model="kimi-model"))}
    tool = build_delegate_tool(
        _app(
            providers=providers,
            orchestration={"recon_provider": "openrouter"},
            default="kimi",
        ),
    )

    tool.handler("investigate")

    assert _CALLS[0]["model"] == "kimi-model"


def test_no_available_provider_is_a_clear_message():
    tool = build_delegate_tool(
        _app(
            providers={},
            orchestration={"recon_provider": "openrouter"},
            default="kimi",
        ),
    )

    out = tool.handler("investigate")

    assert "carry out the investigation yourself" in out


def test_a_cli_proxy_recon_provider_is_refused_and_falls_through():
    # The recon default is a CLI proxy (native agent, cannot be held to read-only
    # tools), so selection must skip it and use the direct-API default instead.
    providers = {
        "openrouter": _CliProxyProvider(_FakeConfig(model="proxy-model")),
        "kimi": _FakeProvider(_FakeConfig(model="kimi-model")),
    }
    tool = build_delegate_tool(
        _app(providers=providers, default="kimi"),
    )

    tool.handler("investigate")

    assert _CALLS[0]["model"] == "kimi-model"


def test_an_explicit_cli_proxy_provider_is_refused():
    # Even an explicitly requested provider is refused when it is a CLI proxy,
    # falling through to the recon default rather than running an ungated agent.
    providers = {
        "openrouter": _FakeProvider(_FakeConfig(model="recon-model")),
        "claude": _CliProxyProvider(_FakeConfig(model="claude-model")),
    }
    tool = build_delegate_tool(
        _app(providers=providers), provider_name="claude",
    )

    tool.handler("investigate")

    assert _CALLS[0]["model"] == "recon-model"


def test_an_acp_agent_is_refused_like_a_cli_proxy():
    # Its native tools sit outside the read-only tool set, so even an explicit
    # request falls through to the recon default.
    providers = {
        "openrouter": _FakeProvider(_FakeConfig(model="recon-model")),
        "gemini": _AcpProvider(_FakeConfig(model="flash-model")),
    }
    tool = build_delegate_tool(
        _app(providers=providers), provider_name="gemini",
    )

    tool.handler("investigate")

    assert _CALLS[0]["model"] == "recon-model"


def test_all_cli_proxy_providers_leaves_nothing_to_delegate_to():
    providers = {
        "openrouter": _CliProxyProvider(_FakeConfig(model="proxy-a")),
        "kimi": _CliProxyProvider(_FakeConfig(model="proxy-b")),
    }
    tool = build_delegate_tool(
        _app(providers=providers, default="kimi"),
    )

    out = tool.handler("investigate")

    assert "carry out the investigation yourself" in out
    assert _CALLS == []
