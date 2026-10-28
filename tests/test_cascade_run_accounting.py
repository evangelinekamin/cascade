"""A /cascade run's ledger row credits recon + planning, not just workers.

Two accounting holes used to hide real spend in the run row:

  * The orchestrator's planning turn runs on opus, which reports no
    ``usage.cost``, so ``cost=usage.cost or 0.0`` recorded $0 for a real
    planning turn. It is now priced from the rate table on the orchestrator's
    OWN model.
  * Recon reads the repository on the cheap lane and was never credited at all.
    It is now folded into the run row on both the not-launched (conversation)
    and launched paths.

The per-model LABEL on the run row is still a single field and is intentionally
left alone here -- this pins completeness and cost, not the label.
"""

from types import SimpleNamespace

import pytest

import cascade.swarm.auto as auto_mod
import cascade.swarm.cascade_run as runmod
import cascade.swarm.roles as roles_mod
from cascade.context.pricing import rate_for
from cascade.providers.usage import Usage
from cascade.swarm.lifecycle import RunContext, RunLedger
from cascade.swarm.outcome import RunOutcome
from cascade.swarm.roles import ORCHESTRATOR, RECON, VERIFIER, WORKER, Role

from tests.test_cascade_mode import _worker_screen

# Recon runs on the cheap lane; the orchestrator on opus (no reported cost).
# Recon's prompt is mostly cache reads -- the split the ledger must keep.
_RECON_USAGE = Usage(input=1000, output=200, cache_read=400, cache_write=100)
_PLAN_USAGE = Usage(input=5000, output=800)  # cost is None -> priced from table

# Priced FROM the rate table rather than restated as literals. These once
# hardcoded the arithmetic for Rate(1.25, 10.0) -- the generic gpt-5 substring
# luna-pro used to fall through to -- so correcting luna-pro to its real
# 0.2/1.2 broke them. What these tests exist to prove is that recon and the
# planning turn are CREDITED and split into the right columns; the rate values
# themselves are asserted in test_price_cliff.py::TestChainRatesAreReal.
_RECON_COST = rate_for("gpt-5.6-luna-pro").cost(_RECON_USAGE)
_PLAN_COST = rate_for("claude-opus-4-8").cost(_PLAN_USAGE)


class _FakeLane:
    """A lane provider whose usage the run reads back. Recon calls its tool
    loop, so it answers ask_with_tools; the usage is fixed on the instance."""

    def __init__(self, model: str, usage, rounds=None):
        self.config = SimpleNamespace(model=model)
        self.last_usage = usage
        # How many round trips the lane took. None where the provider does not
        # track it -- the run then credits no turns rather than a false zero.
        self.last_rounds = rounds

    def ask_with_tools(self, messages, tools, system=None, max_rounds=5,
                        on_tool_event=None, **kwargs):
        return "recon notes", []


def _roles():
    return {
        RECON: Role(RECON, "openrouter", "gpt-5.6-luna-pro", "cascade"),
        ORCHESTRATOR: Role(ORCHESTRATOR, "claude", "claude-opus-4-8", "mode:plan"),
        WORKER: Role(WORKER, "glm", "glm-5.2", "mode:build"),
        VERIFIER: Role(VERIFIER, "claude", "claude-opus-4-8", "cascade"),
    }


def _patch_lanes(monkeypatch, rounds_by_model=None):
    """resolve_roles + _lane_provider return known roles and usage-bearing lanes."""
    usage_by_model = {
        "gpt-5.6-luna-pro": _RECON_USAGE,
        "claude-opus-4-8": _PLAN_USAGE,
    }
    rounds_by_model = rounds_by_model or {}

    monkeypatch.setattr(roles_mod, "resolve_roles", lambda config: _roles())
    monkeypatch.setattr(
        auto_mod, "_lane_provider",
        lambda app, provider, model, prefs, caps=None: _FakeLane(
            model, usage_by_model.get(model), rounds_by_model.get(model),
        ),
    )


def _ledgered_run(tmp_path):
    ledger = RunLedger(str(tmp_path / "ledger.db"))
    run = RunContext(
        objective="add rate limiting", workflow="cascade",
        provider="claude", model="claude-opus-4-8", ledger=ledger,
    )
    return run, ledger


def test_not_launched_planning_turn_records_estimated_cost(monkeypatch, tmp_path):
    """A conversation that never launches still priced opus at $0 before; now it
    is priced from the rate table (plus recon), not forced to zero."""
    from cascade.swarm.plan_session import PlanSession

    _patch_lanes(monkeypatch)
    screen, app = _worker_screen(monkeypatch, PlanSession())  # not launched
    app.cli_app.config.get_orchestration_config.return_value = {
        "recon_max_rounds": 4, "planning_max_rounds": 8,
    }
    run, ledger = _ledgered_run(tmp_path)

    screen._cascade_worker(app.cli_app, "add rate limiting", "claude", run)

    row = ledger.get_run(run.id)
    # Opus planning is no longer $0, and recon is folded in.
    assert row["cost"] == pytest.approx(_RECON_COST + _PLAN_COST)
    assert row["cost"] > _PLAN_COST / 2  # the planning turn dominates -- not zero
    assert row["input_tokens"] == 1500 + 5000  # prompt_total: fresh + cached
    assert row["output_tokens"] == 200 + 800
    # Cache reads are recorded as their own column, not folded into input.
    assert row["cache_read"] == 400
    assert row["cache_write"] == 100
    # Both figures came from the rate table: the row must say so.
    assert row["cost_estimated"] == pytest.approx(row["cost"])


def test_launched_run_credits_recon_and_planning_on_top_of_workers(monkeypatch, tmp_path):
    """A launched run's spend is the workers'; recon + planning are added on top
    so the row is not missing everything that ran before the swarm."""
    from cascade.swarm.plan_session import PlanSession

    _patch_lanes(monkeypatch)

    session = PlanSession()
    session.build_tool().handler(
        tasks=[{"id": "1", "description": "do it", "prompt": "do it"}],
        budget="quick",
    )
    assert session.launched

    # The workers' spend, as run_cascade would report it.
    result = SimpleNamespace(
        events=[], changed_files=[], diff_stat="", worktree_path="",
        plan=session.request.plan, outcome=RunOutcome.SUCCEEDED,
        spend=SimpleNamespace(
            input_tokens=20_000, output_tokens=4_000, cost=0.10,
            estimated_cost=0.0, cache_read=12_000, cache_write=500,
        ),
    )
    monkeypatch.setattr(runmod, "run_cascade", lambda *a, **k: result)

    screen, app = _worker_screen(monkeypatch, session)  # launched
    app.cli_app.config.get_orchestration_config.return_value = {
        "recon_max_rounds": 4, "planning_max_rounds": 8,
    }
    run, ledger = _ledgered_run(tmp_path)

    screen._cascade_worker(app.cli_app, "add rate limiting", "claude", run)

    row = ledger.get_run(run.id)
    # workers + recon + planning, on every axis.
    assert row["input_tokens"] == 20_000 + 1500 + 5000
    assert row["output_tokens"] == 4_000 + 200 + 800
    assert row["cache_read"] == 12_000 + 400
    assert row["cache_write"] == 500 + 100
    assert row["cost"] == pytest.approx(0.10 + _RECON_COST + _PLAN_COST)
    # The workers' $0.10 was reported; recon and planning were priced from the
    # table -- only that part counts as estimated.
    assert row["cost_estimated"] == pytest.approx(_RECON_COST + _PLAN_COST)


# Turn count is a cost term in its own right (12 rounds beats 30 at any price),
# so the run row totals recon + planning + workers on that axis too.
_ROUNDS = {"gpt-5.6-luna-pro": 4, "claude-opus-4-8": 2}


def test_a_conversation_turn_records_recon_and_planning_turns(monkeypatch, tmp_path):
    from cascade.swarm.plan_session import PlanSession

    _patch_lanes(monkeypatch, _ROUNDS)
    screen, app = _worker_screen(monkeypatch, PlanSession())  # not launched
    app.cli_app.config.get_orchestration_config.return_value = {
        "recon_max_rounds": 4, "planning_max_rounds": 8,
    }
    run, ledger = _ledgered_run(tmp_path)

    screen._cascade_worker(app.cli_app, "add rate limiting", "claude", run)

    assert ledger.get_run(run.id)["turns"] == 4 + 2


def test_a_launched_run_totals_worker_turns_on_top_of_recon_and_planning(
    monkeypatch, tmp_path,
):
    from cascade.swarm.plan_session import PlanSession

    _patch_lanes(monkeypatch, _ROUNDS)

    session = PlanSession()
    session.build_tool().handler(
        tasks=[{"id": "1", "description": "do it", "prompt": "do it"}],
        budget="quick",
    )
    result = SimpleNamespace(
        events=[], changed_files=[], diff_stat="", worktree_path="",
        plan=session.request.plan, outcome=RunOutcome.SUCCEEDED,
        spend=SimpleNamespace(
            input_tokens=20_000, output_tokens=4_000, cost=0.10,
            estimated_cost=0.0, cache_read=12_000, cache_write=500, turns=25,
        ),
    )
    monkeypatch.setattr(runmod, "run_cascade", lambda *a, **k: result)

    screen, app = _worker_screen(monkeypatch, session)  # launched
    app.cli_app.config.get_orchestration_config.return_value = {
        "recon_max_rounds": 4, "planning_max_rounds": 8,
    }
    run, ledger = _ledgered_run(tmp_path)

    screen._cascade_worker(app.cli_app, "add rate limiting", "claude", run)

    assert ledger.get_run(run.id)["turns"] == 25 + 4 + 2


def test_a_run_whose_lanes_never_counted_rounds_records_no_turns(
    monkeypatch, tmp_path,
):
    """An unknown count is recorded as nothing, never as a measured zero."""
    from cascade.swarm.plan_session import PlanSession

    _patch_lanes(monkeypatch)  # no rounds tracked by either lane
    screen, app = _worker_screen(monkeypatch, PlanSession())
    app.cli_app.config.get_orchestration_config.return_value = {
        "recon_max_rounds": 4, "planning_max_rounds": 8,
    }
    run, ledger = _ledgered_run(tmp_path)

    screen._cascade_worker(app.cli_app, "add rate limiting", "claude", run)

    assert ledger.get_run(run.id)["turns"] == 0
