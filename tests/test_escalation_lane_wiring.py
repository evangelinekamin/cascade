"""The same-lane escalation guard must be reachable from the real lanes.

`_resolve_escalation` grew a `current` parameter so a stalled run never hands
work back to the exact model that just failed. A guard only fanout passes is a
guard the /solve and pipeline lanes do not have, and those are the two lanes a
user reaches most often, so these tests pin the wiring rather than the helper.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

import cascade.swarm.pipeline as pipeline_mod
import cascade.swarm.solve as solve_mod
from cascade.swarm.pipeline import run_pipeline
from cascade.swarm.solve import run_solve


def _app():
    """An app whose escalation lane is the very lane its workers run."""
    app = MagicMock()
    app.providers = {"openrouter": SimpleNamespace(config=SimpleNamespace(model="luna"))}
    app.config.get_default_provider.return_value = "openrouter"
    app.config.data = {}
    app.config.get_model_for.return_value = "frontier"
    app.config.get_bulk_model.return_value = "luna"
    app.config.get_escalation_lane.return_value = ("openrouter", "luna")
    app.config.get_escalation_target.return_value = ("openrouter", "luna")
    return app


@pytest.fixture
def _no_worktree(monkeypatch):
    """Stop each lane right after escalation is resolved."""
    def _boom(*args, **kwargs):
        raise RuntimeError("no worktree in this test")

    monkeypatch.setattr(solve_mod, "WorktreeManager", _boom)
    monkeypatch.setattr(pipeline_mod, "WorktreeManager", _boom)


def _spy(monkeypatch, module):
    seen = {}

    def _fake(app, escalate_to, current=None):
        seen["escalate_to"] = escalate_to
        seen["current"] = current
        return None, "", None

    monkeypatch.setattr(module, "_resolve_escalation", _fake)
    return seen


def test_run_solve_refuses_to_escalate_into_its_own_lane(monkeypatch, _no_worktree):
    seen = _spy(monkeypatch, solve_mod)
    run_solve(
        _app(), "add a parser", provider_name="openrouter",
        escalate_to=("openrouter", "luna"),
    )
    assert seen["current"] == ("openrouter", "luna")


def test_run_pipeline_refuses_to_escalate_into_its_own_lane(monkeypatch, _no_worktree):
    seen = _spy(monkeypatch, pipeline_mod)
    monkeypatch.setattr(
        pipeline_mod, "plan_steps",
        lambda *a, **k: [SimpleNamespace(id="s1", description="d", prompt="p")],
    )
    run_pipeline(_app(), "add a parser", provider_name="openrouter")
    assert seen["current"] == ("openrouter", "luna")


def test_the_error_classifier_survives_provider_discovery():
    """`errors` defines types, so discovery must not reload it.

    `discover_providers` reloads every non-support module under
    cascade.providers to re-run the registration decorators. Reloading a module
    that defines an Enum builds a second, unequal class, so a FATAL returned
    after discovery would stop matching the FATAL a caller imported at startup
    -- the classifier would silently stop recognising its own verdicts.
    """
    from cascade.providers.errors import ProviderErrorKind, classify_provider_error
    from cascade.providers.registry import discover_providers

    discover_providers()

    assert classify_provider_error(
        RuntimeError("You've hit your session limit")
    ) is ProviderErrorKind.FATAL
