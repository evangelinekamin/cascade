"""The verified worker prices a provider that reports no cost.

Only OpenRouter returns a real per-request ``last_cost``; Claude, Gemini and the
OpenAI-compatible lanes do not. Before this fix a Claude worker (or an Opus
escalation) recorded its tokens but contributed $0 to the run, because the tally
credited cost only when the provider handed one back. run_verified_task now
falls back to the rate table, keyed on the model that produced the tokens -- and
a real reported cost still wins over the estimate.
"""

from types import SimpleNamespace

import pytest

import cascade.swarm.solve as solve_mod
from cascade.providers.usage import Usage
from cascade.swarm.fanout import plan_subtasks
from cascade.swarm.solve import run_verified_task


class _FakeProvider:
    """A provider double exposing the usage/cost surface the tally reads."""

    def __init__(self, model: str, usage: Usage, cost):
        self.config = SimpleNamespace(model=model)
        self._usage = usage
        self._cost = cost

    @property
    def last_usage(self) -> Usage:
        return self._usage

    @property
    def last_cost(self):
        return self._cost


def _patch_worker_env(monkeypatch):
    """Stub out the worktree/git/test machinery so one clean iteration runs."""
    monkeypatch.setattr(solve_mod, "run_agent_in_worktree", lambda *a, **k: "resp")
    monkeypatch.setattr(solve_mod, "_preflight_gate", lambda *a, **k: None)
    monkeypatch.setattr(solve_mod, "_snapshot_test_files", lambda *a, **k: {})
    monkeypatch.setattr(solve_mod, "_establish_guardrail_baseline", lambda *a, **k: None)
    monkeypatch.setattr(solve_mod, "_run_tests_in", lambda *a, **k: ("ok", 0))


def _run(provider, **kw):
    return run_verified_task(
        provider,
        "/wt",
        "do the task",
        "pytest",
        bulk_model=provider.config.model,
        frontier_model=provider.config.model,
        max_iterations=1,
        escalate=False,
        provider_label="claude",
        **kw,
    )


def test_missing_cost_falls_back_to_the_rate_table(monkeypatch):
    _patch_worker_env(monkeypatch)
    # 1000 fresh input + 500 output on opus (5 / 25 per M) = 0.0175.
    usage = Usage(input=1000, output=500)
    provider = _FakeProvider("claude-opus-4-8", usage, cost=None)

    costs: list[float] = []
    result, _models, _providers, _tokens, cost_breakdown = _run(
        provider, on_cost=costs.append,
    )

    assert result.passed is True
    expected = (1000 * 5.0 + 500 * 25.0) / 1_000_000
    assert dict(cost_breakdown) == pytest.approx({"claude": expected})
    assert costs == pytest.approx([expected])
    # The estimate is attributed to the model that produced the tokens.
    assert expected > 0


def test_real_reported_cost_wins_over_the_estimate(monkeypatch):
    _patch_worker_env(monkeypatch)
    usage = Usage(input=1000, output=500, cost=0.99)
    provider = _FakeProvider("claude-opus-4-8", usage, cost=0.99)

    costs: list[float] = []
    _result, _models, _providers, _tokens, cost_breakdown = _run(
        provider, on_cost=costs.append,
    )

    # The provider's real number is used verbatim, not re-priced from the table.
    assert dict(cost_breakdown) == pytest.approx({"claude": 0.99})
    assert costs == pytest.approx([0.99])


def test_unknown_model_contributes_no_cost(monkeypatch):
    _patch_worker_env(monkeypatch)
    usage = Usage(input=1000, output=500)
    provider = _FakeProvider("some-model-nobody-prices", usage, cost=None)

    costs: list[float] = []
    _result, _models, _providers, _tokens, cost_breakdown = _run(
        provider, on_cost=costs.append,
    )

    # Unknown price -> None -> no cost credited (never a guessed $0 that reads
    # as "measured zero"). Tokens are still counted elsewhere.
    assert cost_breakdown == ()
    assert costs == []


class _FakeDirector:
    """A planning director that answers with one subtask and reports no cost."""

    def __init__(self, model: str, usage: Usage, cost):
        self.config = SimpleNamespace(model=model)
        self._usage = usage
        self._cost = cost

    @property
    def last_usage(self) -> Usage:
        return self._usage

    @property
    def last_cost(self):
        return self._cost

    def ask_single(self, prompt, system=None):
        return '{"subtasks": [{"id": "sub_1", "description": "d", '\
               '"prompt": "p", "files": ["a.py"]}]}'


def test_director_planning_cost_is_estimated_when_unreported():
    usage = Usage(input=2000, output=400)
    director = _FakeDirector("claude-opus-4-8", usage, cost=None)

    costs: list[float] = []
    tasks = plan_subtasks(
        None, "build A", director, "claude-opus-4-8",
        on_cost=costs.append, director_name="claude",
    )

    assert [t.id for t in tasks] == ["sub_1"]
    expected = (2000 * 5.0 + 400 * 25.0) / 1_000_000
    assert costs == pytest.approx([expected])
