"""A fatal provider error ends the task at once, in the provider's own words.

The retry-and-escalate loop is for failures a second attempt could survive. A
session limit, a dead key or an unknown model cannot be survived, so spending
the budget on them only delays the answer and hides it behind "abandoned after
2 consecutive provider failures".
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from cascade.providers._acp_transport import AcpTurnCeilingError
from cascade.swarm import solve as solve_mod
from cascade.swarm.solve import run_verified_task


def _prov(model="bulk-x"):
    prov = MagicMock()
    prov.config = SimpleNamespace(model=model)
    prov.last_usage = None
    prov.last_cost = None
    prov.last_rounds = None
    return prov


def _patch(monkeypatch, agent, test_results=None):
    monkeypatch.setattr(solve_mod, "run_agent_in_worktree", agent)
    monkeypatch.setattr(solve_mod, "_preflight_gate", lambda *a, **k: None)
    monkeypatch.setattr(solve_mod, "_snapshot_test_files", lambda path: {})
    monkeypatch.setattr(solve_mod, "_establish_guardrail_baseline", lambda path: None)
    results = iter(test_results or [("ok", 0)] * 8)
    monkeypatch.setattr(solve_mod, "_run_tests_in", lambda *a, **k: next(results))


def _run_with(monkeypatch, message, **kwargs):
    calls: list[str] = []

    def agent(provider, prompt, path, **kw):
        calls.append(provider.config.model)
        raise RuntimeError(message)

    _patch(monkeypatch, agent, [])
    result, models, providers, _tok, _cost = run_verified_task(
        _prov(), "/tmp/wt", "task", "pytest",
        bulk_model="claude-fable-5", frontier_model="frontier-x",
        max_iterations=5, escalate_after=1,
        provider_label="claude", **kwargs,
    )
    return result, calls, models, providers


def test_session_limit_aborts_after_one_attempt_with_the_message_intact(monkeypatch):
    message = "You've hit your session limit - resets 12:50am"
    result, calls, models, _providers = _run_with(monkeypatch, message)

    assert result.passed is False
    assert calls == ["claude-fable-5"]  # no retry, no escalation
    assert models == ["claude-fable-5"]
    assert result.iterations == 1
    assert message in result.error
    assert "abandoned after" not in result.error
    # the row must name the lane and model that raised it
    assert "claude" in result.error
    assert "claude-fable-5" in result.error


def test_a_dead_key_aborts_immediately(monkeypatch):
    result, calls, _m, _p = _run_with(monkeypatch, "401 Unauthorized: invalid api key")
    assert calls == ["claude-fable-5"]
    assert "401 Unauthorized: invalid api key" in result.error


def test_a_dead_key_can_recover_on_a_distinct_configured_provider(monkeypatch):
    primary, recovery = _prov("cheap"), _prov("healthy")
    calls = []
    def agent(provider, prompt, path, **kwargs):
        calls.append(provider)
        if provider is primary:
            raise RuntimeError("401 Unauthorized: invalid api key")
        return "Implemented on the healthy lane"
    _patch(monkeypatch, agent)
    result, models, providers, _, _ = run_verified_task(
        primary, "/tmp/wt", "task", "pytest", bulk_model="cheap",
        frontier_model="unused", max_iterations=3, escalate_after=2,
        escalation_provider=recovery, escalation_model="healthy",
        provider_label="primary", escalation_label="recovery",
    )
    assert result.passed, result.error
    assert calls == [primary, recovery]
    assert models == ["cheap", "healthy"]
    assert providers == ["primary", "recovery"]


def test_insufficient_credits_aborts_immediately(monkeypatch):
    result, calls, _m, _p = _run_with(monkeypatch, "402 Payment Required: insufficient credits")
    assert calls == ["claude-fable-5"]
    assert "insufficient credits" in result.error


def test_a_transient_error_still_retries_and_escalates(monkeypatch):
    result, calls, models, _p = _run_with(monkeypatch, "upstream 502 Bad Gateway")
    assert calls == ["claude-fable-5", "frontier-x"]
    assert models == ["claude-fable-5", "frontier-x"]
    assert "abandoned after 2 consecutive provider failures" in result.error
    assert "502" in result.error


def test_a_fatal_abort_reports_progress_and_records_the_attempt(monkeypatch):
    events: list[tuple] = []

    def agent(provider, prompt, path, **kw):
        raise RuntimeError("context_length_exceeded")

    _patch(monkeypatch, agent, [])
    result, _models, _p, _t, _c = run_verified_task(
        _prov(), "/tmp/wt", "task", "pytest",
        bulk_model="bulk-x", frontier_model="frontier-x",
        on_progress=lambda phase, detail="": events.append((phase, detail)),
    )

    assert result.passed is False
    assert any(phase == "aborted" for phase, _ in events)
    assert not any(phase == "provider-error" for phase, _ in events)


def test_a_fatal_death_retains_candidate_without_passing_verification(tmp_path, monkeypatch):
    """Keep evidence for recovery, but never mark an interrupted candidate green."""
    import subprocess

    root = tmp_path / "wt"
    root.mkdir()

    def git(*args):
        subprocess.run(["git", *args], cwd=root, check=True, capture_output=True)

    git("init", "-q")
    git("config", "user.email", "t@t")
    git("config", "user.name", "t")
    (root / "keep.py").write_text("original\n")
    git("add", "-A")
    git("commit", "-q", "-m", "base")

    def agent(provider, prompt, path, **kw):
        (root / "half.py").write_text("half written\n")
        (root / "keep.py").write_text("clobbered\n")
        raise RuntimeError("You've hit your session limit")

    _patch(monkeypatch, agent, [])
    result, _models, _p, _t, _c = run_verified_task(
        _prov(), str(root), "task", "pytest",
        bulk_model="bulk-x", frontier_model="frontier-x",
    )

    assert result.passed is False
    assert (root / "keep.py").read_text() == "clobbered\n"
    assert (root / "half.py").exists()


CEILING_MESSAGE = (
    "ACP session/prompt ran past its 0.5-second ceiling; the agent was stopped"
)


def test_turn_ceiling_exhaustion_ends_after_one_attempt_with_the_diagnostic_intact(
        monkeypatch):
    calls: list[str] = []

    def agent(provider, prompt, path, **kw):
        calls.append(provider.config.model)
        raise AcpTurnCeilingError(CEILING_MESSAGE)

    _patch(monkeypatch, agent, [])
    result, models, _providers, _tok, _cost = run_verified_task(
        _prov(), "/tmp/wt", "task", "pytest",
        bulk_model="claude-fable-5", frontier_model="frontier-x",
        max_iterations=5, escalate_after=1, provider_label="claude",
    )
    assert result.passed is False
    assert calls == ["claude-fable-5"]  # exactly one attempt: no retry, no escalation
    assert models == ["claude-fable-5"]
    assert result.iterations == 1
    assert CEILING_MESSAGE in result.error
    assert "claude" in result.error
    assert "claude-fable-5" in result.error
    assert "abandoned after" not in result.error


@pytest.mark.parametrize("escalate", [True, False])
def test_turn_ceiling_exhaustion_never_falls_back_to_a_configured_escalation_provider(
        monkeypatch, escalate):
    """A distinct configured provider is an independent recovery lane for every
    other fatal error -- but not for an exhausted ceiling: it would replay the
    exact overrun that stopped the turn."""
    primary, recovery = _prov("cheap"), _prov("healthy")
    calls = []
    events = []

    def agent(provider, prompt, path, **kwargs):
        calls.append(provider)
        raise AcpTurnCeilingError(CEILING_MESSAGE)

    _patch(monkeypatch, agent, [])
    result, models, providers, _tok, _cost = run_verified_task(
        primary, "/tmp/wt", "task", "pytest", bulk_model="cheap",
        frontier_model="unused", max_iterations=3, escalate_after=1,
        escalation_provider=recovery, escalation_model="healthy",
        provider_label="primary", escalation_label="recovery",
        escalate=escalate,
        on_progress=lambda phase, detail="": events.append((phase, detail)),
    )
    assert result.passed is False
    assert calls == [primary]  # the healthy lane is never asked
    assert models == ["cheap"]
    assert providers == ["primary"]
    assert result.iterations == 1
    assert CEILING_MESSAGE in result.error
    assert "abandoned after" not in result.error
    assert any(phase == "aborted" for phase, _ in events)
    assert not any(phase == "provider-unavailable" for phase, _ in events)
    assert not any(phase == "provider-error" for phase, _ in events)
