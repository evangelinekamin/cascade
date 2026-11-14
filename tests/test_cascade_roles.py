"""Cascade roles borrow the models the user has already tuned.

A `/cascade` run needs an orchestrator, workers and a verifier. Asking the user
to configure those separately would mean a second model surface to keep in sync
with the first, and the two would drift. The mode bindings already express the
same three judgements -- what plans well, what writes code, what checks work --
so the roles read from them rather than from a parallel table.

Recon is the exception: it is Cascade's pick, not a taste call, so it comes from
the orchestration config where the router already lives.
"""

import tempfile
from pathlib import Path

import pytest

from cascade.config import ConfigManager
from cascade.swarm.roles import (
    ORCHESTRATOR,
    RECON,
    ROLE_MODES,
    VERIFIER,
    WORKER,
    describe_roles,
    resolve_roles,
)


@pytest.fixture
def config():
    with tempfile.TemporaryDirectory() as tmpdir:
        yield ConfigManager(str(Path(tmpdir) / "config.yaml"))


def test_every_role_resolves_to_a_provider_and_model(config):
    roles = resolve_roles(config)

    assert set(roles) == {ORCHESTRATOR, WORKER, VERIFIER, RECON}
    for role in roles.values():
        assert role.provider, f"{role.name} has no provider"
        assert role.model, f"{role.name} has no model"


def test_roles_borrow_from_the_mode_the_user_already_tuned(config):
    roles = resolve_roles(config)

    for role_name, mode in ROLE_MODES.items():
        assert roles[role_name].provider == config.get_mode_provider(mode)
        assert roles[role_name].source == f"mode:{mode}"


def test_retuning_a_mode_retunes_its_role(config):
    """The whole point: one model surface, not two that drift apart."""
    config.data.setdefault("modes", {})["build"] = {
        "provider": "openrouter",
        "model": "some/other-worker",
    }

    roles = resolve_roles(config)

    assert roles[WORKER].model == "some/other-worker"
    assert roles[WORKER].provider == "openrouter"


def test_recon_is_cascades_pick_not_a_mode(config):
    """Recon is objective, so Cascade chooses it; the rest are the user's taste."""
    orchestration = config.get_orchestration_config()
    recon = resolve_roles(config)[RECON]

    assert recon.provider == orchestration["recon_provider"]
    assert recon.model == orchestration["recon_model"]
    assert recon.source == "cascade"
    assert RECON not in ROLE_MODES


def test_the_orchestrator_plans_and_the_verifier_differs_from_the_worker(config):
    """Verification by the model that wrote the code is not verification."""
    roles = resolve_roles(config)

    assert ROLE_MODES[ORCHESTRATOR] == "plan"
    assert (roles[VERIFIER].provider, roles[VERIFIER].model) != (
        roles[WORKER].provider,
        roles[WORKER].model,
    )


def test_describe_roles_names_where_each_model_came_from(config):
    """The user must be able to see why a role is what it is, and retune it."""
    lines = describe_roles(config)

    # Five, not four: the router classifies every prompt and spends real
    # tokens doing it, so a listing that omits it describes a machine the
    # user cannot account for.
    assert len(lines) == 5
    joined = "\n".join(lines)
    assert "router" in joined
    for mode in ROLE_MODES.values():
        assert mode in joined
    assert "cascade" in joined


def test_resolution_survives_a_mode_missing_from_config(config):
    """A user who deletes a mode block still gets a runnable cascade."""
    config.data["modes"] = {}

    roles = resolve_roles(config)

    assert set(roles) == {ORCHESTRATOR, WORKER, VERIFIER, RECON}
    for role in roles.values():
        assert role.provider and role.model


def test_escalation_is_not_tied_to_the_test_mode(config):
    """Two different questions: what takes over on failure vs what test mode runs."""
    config.data.setdefault("orchestration", {})["escalation_provider"] = "openrouter"
    config.data["orchestration"]["escalation_model"] = "z-ai/glm-5.2"
    config.data.setdefault("modes", {})["test"] = {
        "provider": "openrouter", "model": "openai/gpt-5.6-terra-pro",
    }

    roles = resolve_roles(config)

    assert roles[VERIFIER].model == "z-ai/glm-5.2"
    assert roles[VERIFIER].source == "cascade"
    # ...and the test mode is untouched by that choice.
    assert config.get_model_for("openrouter", "test") == "openai/gpt-5.6-terra-pro"


def test_escalation_falls_back_to_the_test_binding_when_unset(config):
    """An existing config keeps working; the knob is opt-in."""
    config.data.setdefault("orchestration", {})["escalation_model"] = ""
    config.data.setdefault("modes", {})["test"] = {
        "provider": "openrouter", "model": "some/verifier",
    }

    roles = resolve_roles(config)

    assert roles[VERIFIER].model == "some/verifier"
    assert roles[VERIFIER].source == "mode:test"


def test_escalation_is_no_longer_a_mode_role(config):
    assert VERIFIER not in ROLE_MODES
    assert set(ROLE_MODES) == {ORCHESTRATOR, WORKER}


def test_provider_only_escalation_is_honored(config):
    config.data.setdefault("orchestration", {}).update(
        escalation_provider="gemini", escalation_model="",
    )
    role = resolve_roles(config)[VERIFIER]
    assert role.provider == "gemini"
    assert role.model == config.get_model_for("gemini", "test")
