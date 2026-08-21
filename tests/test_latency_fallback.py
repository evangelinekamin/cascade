"""Transport-level fallback: local-first deepseek, openrouter as the net.

The rules under test:
  - fallback fires only when the primary produced NOTHING
  - partial output or an executed tool means errors surface, never a rerun
  - a user cancel is never rerouted
  - usage is mirrored from the fallback so accounting stays correct
"""

import pytest

from cascade.models import DEFAULT_MODELS
from cascade.providers.base import ProviderConfig
from cascade.providers.openai_compatible import OpenAICompatibleProvider
from cascade.swarm.lifecycle import RunCancelled
from cascade.providers.usage import Usage


class _FakeFallback:
    def __init__(self) -> None:
        self.stream_calls = 0
        self.tool_calls = 0
        self.last_usage = Usage(output=7)
        self.last_round_usage = Usage(output=7)
        self.last_rounds = 1

    def stream(self, messages, system=None):
        self.stream_calls += 1
        yield "from-"
        yield "fallback"

    def ask_with_tools(self, messages, tools, **kwargs):
        self.tool_calls += 1
        return "fallback answer", [{"tool": "noop"}]


def _provider(with_fallback: bool = True) -> OpenAICompatibleProvider:
    prov = OpenAICompatibleProvider(ProviderConfig(
        api_key="",
        model="mlx-community/DeepSeek-V4-Flash",
        base_url="http://unreachable.invalid/v1",
        first_token_deadline=5,
        fallback_provider="openrouter" if with_fallback else None,
    ))
    if with_fallback:
        prov.latency_fallback = _FakeFallback()
        prov.latency_fallback_name = "openrouter"
    return prov


def test_stream_falls_back_when_primary_yields_nothing(monkeypatch):
    prov = _provider()

    def _dead(messages, system=None):
        raise RuntimeError("connection refused")
        yield  # pragma: no cover

    monkeypatch.setattr(prov, "_stream_primary", _dead)
    assert "".join(prov.stream([], None)) == "from-fallback"
    assert prov.latency_fallback.stream_calls == 1
    assert prov.last_usage == Usage(output=7)
    assert "falling back to openrouter" in prov.last_activity


def test_stream_reraises_after_partial_output(monkeypatch):
    prov = _provider()

    def _partial(messages, system=None):
        yield "half an ans"
        raise RuntimeError("mid-stream stall")

    monkeypatch.setattr(prov, "_stream_primary", _partial)
    with pytest.raises(RuntimeError, match="mid-stream stall"):
        list(prov.stream([], None))
    assert prov.latency_fallback.stream_calls == 0


def test_stream_never_reroutes_a_user_cancel(monkeypatch):
    prov = _provider()

    def _cancelled(messages, system=None):
        raise RunCancelled("stopped by user")
        yield  # pragma: no cover

    monkeypatch.setattr(prov, "_stream_primary", _cancelled)
    with pytest.raises(RunCancelled):
        list(prov.stream([], None))
    assert prov.latency_fallback.stream_calls == 0


def test_tools_fall_back_before_any_progress(monkeypatch):
    prov = _provider()

    def _dead(**kwargs):
        raise RuntimeError("read timeout")

    monkeypatch.setattr(
        "cascade.providers.openai_compatible.openai_ask_with_tools", _dead,
    )
    text, log = prov.ask_with_tools([], {})
    assert text == "fallback answer"
    assert prov.latency_fallback.tool_calls == 1
    assert prov.last_usage == Usage(output=7)


def test_tools_reraise_once_a_tool_has_run(monkeypatch):
    prov = _provider()

    def _progress_then_die(**kwargs):
        kwargs["on_tool_event"]("tool ran")
        raise RuntimeError("round 2 died")

    monkeypatch.setattr(
        "cascade.providers.openai_compatible.openai_ask_with_tools",
        _progress_then_die,
    )
    with pytest.raises(RuntimeError, match="round 2 died"):
        prov.ask_with_tools([], {})
    assert prov.latency_fallback.tool_calls == 0


def test_no_fallback_configured_behaves_as_before(monkeypatch):
    prov = _provider(with_fallback=False)

    def _dead(messages, system=None):
        raise RuntimeError("connection refused")
        yield  # pragma: no cover

    monkeypatch.setattr(prov, "_stream_primary", _dead)
    with pytest.raises(RuntimeError, match="connection refused"):
        list(prov.stream([], None))


def test_deadline_bounds_reads_and_connect_fails_fast():
    # Reads get the full first-token deadline; connect is bounded much tighter
    # so an unroutable endpoint reaches the fallback in seconds, not minutes.
    prov = OpenAICompatibleProvider(ProviderConfig(
        api_key="", model="x", base_url="http://unreachable.invalid/v1",
        first_token_deadline=20, fallback_provider="openrouter",
    ))
    assert prov.client.timeout.read == 20.0
    assert prov.client.timeout.connect == 3.0


def test_mode_provider_override_invalidates_builtin_model(tmp_path):
    # A mode pointed at a different provider must use THAT provider's model,
    # not the builtin pairing's model id (which belongs to the old provider).
    from cascade.config import ConfigManager

    manager = ConfigManager(str(tmp_path / "config.yaml"))
    manager.data.setdefault("modes", {})["build"] = {
        "provider": "deepseek", "model": "",
    }
    manager.data["providers"]["deepseek"]["enabled"] = True
    assert manager.get_mode_provider("build") == "deepseek"
    assert (
        manager.get_model_for("deepseek", "build")
        == DEFAULT_MODELS["deepseek"]
    )


def test_fallback_reports_who_actually_served(monkeypatch):
    """A paid fallback must not be credited to the free self-hosted lane.

    Eve saw the transcript keep naming her friend's model while the cost
    stayed $0.00 -- because `deepseek` is in FREE_PROVIDERS and the turn was
    still attributed to it after failing over to openrouter.
    """
    prov = _provider()
    prov.latency_fallback.model = "deepseek/deepseek-v4-flash-0731"

    def _dead(messages, system=None):
        raise RuntimeError("connection refused")
        yield  # pragma: no cover

    monkeypatch.setattr(prov, "_stream_primary", _dead)
    assert prov.last_served_by is None
    list(prov.stream([], None))
    assert prov.last_served_by == (
        "openrouter", "deepseek/deepseek-v4-flash-0731",
    )


def test_served_by_resets_when_the_primary_answers(monkeypatch):
    prov = _provider()
    monkeypatch.setattr(
        prov, "_stream_primary", lambda messages, system=None: iter(["local"]),
    )
    prov._last_served_by = ("openrouter", "stale")
    assert "".join(prov.stream([], None)) == "local"
    assert prov.last_served_by is None


def test_a_fallback_turn_is_priced_on_the_paid_provider():
    from cascade.context.pricing import estimate_cost

    usage = Usage(input=200_000, output=5_000)
    # Wrongly credited to the free lane -> $0.00 (the reported bug).
    assert estimate_cost("deepseek", "anything", usage) == 0.0
    # Credited to who really served it -> real money.
    billed = estimate_cost(
        "openrouter", "deepseek/deepseek-v4-flash-0731", usage,
    )
    assert billed is not None and billed > 0


def test_a_down_primary_is_skipped_for_subsequent_rounds(monkeypatch):
    """One failure opens the circuit; later calls go straight to the fallback.

    A 50-round tool loop against an offline box otherwise re-dials it every
    round, burning the connect timeout each time before any real work starts.
    """
    prov = _provider()
    dials = {"n": 0}

    def _dead(messages, system=None):
        dials["n"] += 1
        raise RuntimeError("connection refused")
        yield  # pragma: no cover

    monkeypatch.setattr(prov, "_stream_primary", _dead)
    for _ in range(5):
        assert "".join(prov.stream([], None)) == "from-fallback"

    assert dials["n"] == 1, "the primary should be dialed once, not every round"
    assert prov.latency_fallback.stream_calls == 5
    assert prov.last_served_by[0] == "openrouter"


def test_the_circuit_closes_again_after_its_window(monkeypatch):
    import cascade.providers.openai_compatible as mod

    prov = _provider()
    monkeypatch.setattr(mod, "_CIRCUIT_OPEN_SECONDS", 0.0)
    dials = {"n": 0}

    def _dead(messages, system=None):
        dials["n"] += 1
        raise RuntimeError("connection refused")
        yield  # pragma: no cover

    monkeypatch.setattr(prov, "_stream_primary", _dead)
    list(prov.stream([], None))
    list(prov.stream([], None))
    assert dials["n"] == 2, "a lapsed circuit must retry the primary"


def test_tool_loop_skips_a_known_down_primary(monkeypatch):
    prov = _provider()
    calls = {"n": 0}

    def _dead(**kwargs):
        calls["n"] += 1
        raise RuntimeError("read timeout")

    monkeypatch.setattr(
        "cascade.providers.openai_compatible.openai_ask_with_tools", _dead,
    )
    for _ in range(3):
        text, _log = prov.ask_with_tools([], {})
        assert text == "fallback answer"
    assert calls["n"] == 1
    assert prov.latency_fallback.tool_calls == 3
