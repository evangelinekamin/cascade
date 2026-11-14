"""A run is made of participants, and each figure carries its own label.

Norman, *The Design of Everyday Things* pp.20-23: a system image must not
present one coherent identity for a thing that is actually made of parts
running in different places. A `/cascade` run is exactly that thing -- a
router, a scout, an orchestrator, a fleet of workers, an escalation -- and the
ledger used to stamp the single active lane onto every one of them, producing
92 task rows reading "claude / xiaomi/mimo-v2.5", a pairing that never existed.

These tests pin the five places the parts must keep their own names.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from cascade.context.cost_source import ESTIMATED, REPORTED, SUBSCRIPTION
from cascade.swarm.lifecycle import (
    RunContext,
    RunLedger,
    TaskStatus,
    describe_participants,
)


@pytest.fixture()
def ledger(tmp_path):
    made = RunLedger(str(tmp_path / "runs.db"))
    yield made
    made.close()


def _run(ledger) -> RunContext:
    """A cascade run whose own lane is the ORCHESTRATOR's, as it should be."""
    return RunContext(
        objective="add rate limiting",
        workflow="cascade",
        provider="claude",
        model="claude-opus-5",
        ledger=ledger,
    )


# -- 1. a task row takes the worker's lane ----------------------------------

def test_a_task_row_carries_the_lane_that_actually_ran_it(ledger):
    run = _run(ledger)
    run.record_participant("worker", "openrouter", "xiaomi/mimo-v2.5")

    run.task_status("t1", "write the limiter", TaskStatus.RUNNING,
                    model="xiaomi/mimo-v2.5")

    row = ledger.list_tasks(run.id)[0]
    assert row["model"] == "xiaomi/mimo-v2.5"
    assert row["provider"] == "openrouter"  # not the run's "claude"


def test_an_unregistered_model_falls_back_to_the_runs_lane(ledger):
    """Better the run's lane than a blank one -- but never a wrong pairing."""
    run = _run(ledger)

    run.task_status("t1", "unknown worker", TaskStatus.RUNNING)

    assert ledger.list_tasks(run.id)[0]["provider"] == "claude"


# -- 2. a run row gets participants -----------------------------------------

def test_the_run_metadata_names_every_participant_that_spent_tokens(ledger):
    run = _run(ledger)
    run.record_participant(
        "recon", "openrouter", "openai/gpt-5.6-luna-pro",
        input_tokens=1000, output_tokens=200, cache_read=400,
        turns=3, cost=0.002, cost_source=ESTIMATED,
    )
    run.record_participant(
        "orchestrator", "claude", "claude-opus-5",
        input_tokens=5000, output_tokens=800, cost=0.1, cost_source=ESTIMATED,
    )
    run.record_participant(
        "worker", "openrouter", "xiaomi/mimo-v2.5",
        input_tokens=90_000, output_tokens=12_000, cost=0.4,
        cost_source=REPORTED, count=5,
    )

    stored = ledger.get_run(run.id)["metadata"]["participants"]

    assert [p["role"] for p in stored] == ["recon", "orchestrator", "worker"]
    by_role = {p["role"]: p for p in stored}
    assert by_role["worker"]["lane"] == "openrouter"
    assert by_role["worker"]["model"] == "xiaomi/mimo-v2.5"
    assert by_role["worker"]["count"] == 5
    assert by_role["recon"]["cache_read"] == 400
    assert by_role["orchestrator"]["cost_source"] == ESTIMATED
    # The run row's own labels stay the ORCHESTRATOR's -- one row, one author.
    assert ledger.get_run(run.id)["provider"] == "claude"
    assert ledger.get_run(run.id)["model"] == "claude-opus-5"


def test_participants_render_as_short_names_with_their_counts(ledger):
    run = _run(ledger)
    run.record_participant("worker", "openrouter", "xiaomi/mimo-v2.5", count=5)
    run.record_participant(
        "recon", "openrouter", "openai/gpt-5.6-luna-pro", count=2,
    )

    text = describe_participants(ledger.get_run(run.id)["metadata"]["participants"])

    assert text == "mimo-2.5 x5 · luna-pro x2"


def test_participants_survive_a_run_that_never_finishes(ledger):
    """Written as they are recorded, not batched into finish()."""
    run = _run(ledger)
    run.record_participant("recon", "openrouter", "openai/gpt-5.6-luna-pro")

    assert ledger.get_run(run.id)["metadata"]["participants"]


# -- 3. per-message model is persisted --------------------------------------

def test_a_recorded_turn_stores_the_model_that_produced_it(tmp_path):
    from cascade.app import CascadeTUI
    from cascade.history.branching import BranchingSession
    from cascade.history.database import HistoryDB
    from cascade.state import CascadeState

    db = HistoryDB(str(tmp_path / "history.db"))
    session = db.create_session(provider="openrouter", model="", title="t")
    app = CascadeTUI.__new__(CascadeTUI)
    app.db = db
    app.state = CascadeState()
    app.cli_app = None
    app._db_session = session
    app._branching_session = BranchingSession(db, session["id"])

    app.record_message(
        "openrouter", "done", token_count=10,
        metadata={"model": "z-ai/glm-5.2", "cost_source": REPORTED},
    )

    stored = db.get_session_messages(session["id"])[-1]
    assert stored["metadata"]["model"] == "z-ai/glm-5.2"
    assert stored["metadata"]["cost_source"] == REPORTED
    db.close()


def test_a_resumed_message_reports_the_model_that_produced_it(tmp_path):
    """Tufte pp.179-181: the label belongs on the datum, not reconstructed."""
    from cascade.state import CascadeState

    state = CascadeState()
    state.add_message(
        "openrouter", "done", tokens=10,
        metadata={"model": "z-ai/glm-5.2", "cost_source": REPORTED},
    )

    assert state.messages[-1].metadata["model"] == "z-ai/glm-5.2"


# -- 4. session accounting by (lane, model) ---------------------------------

def test_state_keys_its_accounting_by_lane_and_model():
    """One openrouter row named after whoever spoke last was the bug."""
    from cascade.state import CascadeState

    state = CascadeState()
    state.update_tokens("openrouter", 100, 10, model="z-ai/glm-5.2")
    state.update_cost("openrouter", 0.5, "z-ai/glm-5.2", source=REPORTED)
    state.update_tokens("openrouter", 200, 20, model="xiaomi/mimo-v2.5")
    state.update_cost("openrouter", 0.25, "xiaomi/mimo-v2.5", source=ESTIMATED)

    rows = {(r["lane"], r["model"]): r for r in state.usage_rows()}

    assert set(rows) == {
        ("openrouter", "z-ai/glm-5.2"), ("openrouter", "xiaomi/mimo-v2.5"),
    }
    assert rows[("openrouter", "z-ai/glm-5.2")]["cost"] == pytest.approx(0.5)
    assert rows[("openrouter", "xiaomi/mimo-v2.5")]["input"] == 200
    # The lane aggregate is untouched: it is what the status bar totals.
    assert state.provider_usage["openrouter"]["input"] == 300


def test_a_cascade_credits_each_participant_rather_than_the_active_lane():
    from cascade.state import CascadeState

    state = CascadeState()
    state.record_participants([
        {"role": "recon", "lane": "openrouter",
         "model": "openai/gpt-5.6-luna-pro", "input_tokens": 1000,
         "output_tokens": 200, "cost": 0.002, "cost_source": ESTIMATED},
        {"role": "worker", "lane": "openrouter", "model": "xiaomi/mimo-v2.5",
         "input_tokens": 90_000, "output_tokens": 12_000, "cost": 0.4,
         "cost_source": REPORTED},
    ])

    rows = {(r["lane"], r["model"]): r for r in state.usage_rows()}

    assert len(rows) == 2
    assert rows[("openrouter", "xiaomi/mimo-v2.5")]["cost"] == pytest.approx(0.4)
    assert state.total_cost == pytest.approx(0.402)


def test_the_receipt_shows_one_row_per_model_with_its_lane_beside_it():
    from cascade.screens.exit import SessionReceipt

    receipt = SessionReceipt(
        session_id="s", uptime="01:00", messages_sent=1, messages_received=1,
        tokens={"openrouter": 100},
        rows=[
            {"lane": "openrouter", "model": "z-ai/glm-5.2", "input": 100,
             "output": 10, "cost": 1.25, "cost_source": REPORTED},
            {"lane": "openrouter", "model": "xiaomi/mimo-v2.5", "input": 200,
             "output": 20, "cost": 0.5, "cost_source": ESTIMATED},
        ],
    )
    rendered = "\n".join(
        receipt._model_row(140, row).plain for row in receipt._rows
    )

    assert "glm-5.2" in rendered and "mimo-2.5" in rendered
    assert rendered.count("openrouter") == 2
    assert "$1.25" in rendered and "~$0.50" in rendered


def test_a_subscription_row_reads_incl_rather_than_a_dollar_figure():
    from cascade.screens.exit import SessionReceipt

    receipt = SessionReceipt(
        session_id="s", uptime="01:00", messages_sent=1, messages_received=1,
        tokens={"claude": 100},
        rows=[
            {"lane": "claude", "model": "claude-opus-5", "input": 100,
             "output": 10, "cost": 0.0, "cost_source": SUBSCRIPTION},
        ],
    )

    plain = receipt._model_row(140, receipt._rows[0]).plain
    assert "incl." in plain
    assert "$0.00" not in plain
    # And the total discloses it rather than folding a non-bill into dollars.
    receipt.skip_animation()
    assert receipt._total_row(140, 100, 10).plain.strip().endswith("incl.")


# -- 5. the router is a participant -----------------------------------------

def test_the_router_is_a_role_with_a_purpose_and_a_model():
    from cascade.swarm.roles import ROLE_PURPOSE, ROUTER, describe_roles, resolve_router

    config = _RouterConfig()
    router = resolve_router(config)

    assert ROLE_PURPOSE[ROUTER]
    assert router.model == "openai/gpt-5.6-luna-pro"
    assert router.provider == "openrouter"
    assert any("router" in line for line in describe_roles(config))


def test_a_zero_cost_router_call_is_priced_rather_than_reported_as_zero():
    """A gateway that reports nothing has not reported a zero."""
    from cascade.screens.main import router_participant

    decision = SimpleNamespace(
        router_provider="openrouter", router_model="openai/gpt-5.6-luna-pro",
        input_tokens=600, output_tokens=40, cost=0.0,
    )

    participant = router_participant(decision)

    assert participant["role"] == "router"
    assert participant["lane"] == "openrouter"
    assert participant["cost"] > 0
    assert participant["cost_source"] == ESTIMATED


def test_a_router_that_reports_its_own_cost_keeps_the_receipt():
    from cascade.screens.main import router_participant

    decision = SimpleNamespace(
        router_provider="openrouter", router_model="openai/gpt-5.6-luna-pro",
        input_tokens=600, output_tokens=40, cost=0.0004,
    )

    participant = router_participant(decision)

    assert participant["cost"] == pytest.approx(0.0004)
    assert participant["cost_source"] == REPORTED


# -- 6. one lane formatter ---------------------------------------------------

def test_every_surface_writes_the_same_triple_in_the_same_order():
    from cascade.swarm.roles import format_participant_line

    line = format_participant_line(
        "worker", "xiaomi/mimo-v2.5", "openrouter", source="mode:build",
    )

    assert line.index("worker") < line.index("mimo-2.5") < line.index("openrouter")
    assert line.index("openrouter") < line.index("mode:build")


class _RouterConfig:
    """The slice of ConfigManager the role table reads."""

    def get_mode_provider(self, mode: str) -> str:
        return {"plan": "claude", "build": "openrouter", "test": "openrouter"}[mode]

    def get_model_for(self, provider: str, mode: str, fast: bool = False) -> str:
        return {"plan": "claude-opus-5", "build": "z-ai/glm-5.2",
                "test": "openai/gpt-5.6-terra-pro"}[mode]

    def get_orchestration_config(self) -> dict:
        return {
            "recon_provider": "openrouter",
            "recon_model": "openai/gpt-5.6-luna-pro",
            "router_provider": "openrouter",
            "router_model": "openai/gpt-5.6-luna-pro",
        }


# -- the run writes the participants it computed -----------------------------

def test_a_cascade_run_writes_the_roles_it_priced(monkeypatch, tmp_path):
    """The figures were always computed per role; only the labels were lost."""
    from cascade.swarm.plan_session import PlanSession
    from cascade.swarm.roles import ORCHESTRATOR, RECON

    from tests.test_cascade_run_accounting import _ledgered_run, _patch_lanes
    from tests.test_cascade_mode import _worker_screen

    _patch_lanes(monkeypatch)
    screen, app = _worker_screen(monkeypatch, PlanSession())  # a conversation
    app.cli_app.config.get_orchestration_config.return_value = {
        "recon_max_rounds": 4, "planning_max_rounds": 8,
    }
    run, ledger = _ledgered_run(tmp_path)

    screen._cascade_worker(app.cli_app, "add rate limiting", "claude", run)

    stored = ledger.get_run(run.id)["metadata"]["participants"]
    by_role = {p["role"]: p for p in stored}
    assert by_role[RECON]["lane"] == "openrouter"
    assert by_role[RECON]["model"] == "gpt-5.6-luna-pro"
    assert by_role[RECON]["cache_read"] == 400
    assert by_role[ORCHESTRATOR]["lane"] == "claude"
    assert by_role[ORCHESTRATOR]["model"] == "claude-opus-4-8"
    assert by_role[ORCHESTRATOR]["cost"] > 0
    # And the run row itself is the orchestrator's, not a blend of the two.
    assert ledger.get_run(run.id)["model"] == "claude-opus-4-8"


# -- 7. lanes are known BEFORE the work runs ---------------------------------

def test_a_task_row_written_during_the_run_still_names_the_workers_lane(
    monkeypatch, tmp_path,
):
    """The lane map must be seeded up front, not filled in afterwards.

    Every task row is written from inside ``run_cascade``, and the run's
    participants are only recorded once it returns. A lane map populated purely
    as a side effect of ``record_participant`` is therefore empty for the whole
    duration of the swarm, and every row falls back to the run's own lane --
    reproducing "claude / xiaomi/mimo-v2.5" exactly, the pairing this module
    exists to rule out.
    """
    from unittest.mock import MagicMock

    import cascade.swarm.cascade_run as runmod
    import cascade.swarm.roles as roles_mod
    from cascade.swarm.outcome import RunOutcome
    from cascade.swarm.plan_session import PlanSession
    from cascade.swarm.roles import ORCHESTRATOR, RECON, VERIFIER, WORKER, Role

    from tests.test_cascade_mode import _worker_screen
    from tests.test_cascade_run_accounting import _ledgered_run, _patch_lanes

    _patch_lanes(monkeypatch)
    # Every role on its own lane, which is the case the fallback hides.
    roles = {
        RECON: Role(RECON, "openrouter", "gpt-5.6-luna-pro", "cascade"),
        ORCHESTRATOR: Role(ORCHESTRATOR, "claude", "claude-opus-4-8", "mode:plan"),
        WORKER: Role(WORKER, "glm", "glm-5.2", "mode:build"),
        VERIFIER: Role(VERIFIER, "openai", "gpt-5.6-terra", "cascade"),
    }
    monkeypatch.setattr(roles_mod, "resolve_roles", lambda config: roles)

    session = PlanSession()
    session.build_tool().handler(
        tasks=[{"id": "1", "description": "do it", "prompt": "do it"}],
        budget="quick",
    )

    def fake_run_cascade(*args, run_context=None, **kwargs):
        # Written mid-run, exactly where cascade_run writes it.
        run_context.task_status(
            "1", "do it", TaskStatus.RUNNING, model="glm-5.2",
        )
        run_context.task_status(
            "1", "do it", TaskStatus.SUCCEEDED, model="gpt-5.6-terra",
        )
        return SimpleNamespace(
            events=[], changed_files=[], diff_stat="", worktree_path="",
            plan=session.request.plan, outcome=RunOutcome.SUCCEEDED,
            spend=SimpleNamespace(
                input_tokens=0, output_tokens=0, cost=0.0, estimated_cost=0.0,
                cache_read=0, cache_write=0,
            ),
        )

    monkeypatch.setattr(runmod, "run_cascade", fake_run_cascade)

    screen, app = _worker_screen(monkeypatch, session)
    screen._command_handler = MagicMock(return_value=None)
    app.cli_app.config.get_orchestration_config.return_value = {
        "recon_max_rounds": 4, "planning_max_rounds": 8,
    }
    run, ledger = _ledgered_run(tmp_path)

    screen._cascade_worker(app.cli_app, "add rate limiting", "claude", run)

    row = ledger.list_tasks(run.id)[0]
    # The escalation took the task over, so the row's final model is the
    # verifier's -- and its lane must be the verifier's too.
    assert row["model"] == "gpt-5.6-terra"
    assert row["provider"] == "openai"  # not the orchestrator's "claude"


# -- 8. the receipt sheds its least important column first -------------------

@pytest.mark.parametrize("width", [120, 100, 80, 72, 64, 60, 56])
def test_the_receipt_keeps_the_money_column_at_every_usable_width(width):
    """Money is the receipt's reason to exist; it must survive a narrow one.

    The columns were laid out at fixed offsets from the LEFT, so a terminal
    under ~84 columns ran out of room at the right-hand end and dropped the
    cost -- the one figure a receipt is read for -- while keeping the dim lane
    name. Below 70 columns the token figures ran together into "120.0k4.0k".
    Allocation now starts from the right (Tufte pp.56-57: the table's job is
    the numbers), and the secondary lane label is what gives way.
    """
    from cascade.screens.exit import SessionReceipt

    receipt = SessionReceipt(
        session_id="s", uptime="01:00", messages_sent=1, messages_received=1,
        tokens={"openrouter": 124_000},
        rows=[{"lane": "openrouter", "model": "z-ai/glm-5.2", "input": 120_000,
               "output": 4_000, "cost": 1.25, "cost_source": REPORTED}],
    )

    plain = receipt._model_row(width, receipt._rows[0]).plain

    assert "$1.25" in plain, plain
    # Two figures, still two words: no column ever runs into its neighbour.
    assert "120.0k" in plain and " 4.0k" in plain, plain
    assert "120.0k4.0k" not in plain
    # And the header names the columns it actually drew.
    labels = receipt._column_labels(width).plain
    assert labels.rstrip().endswith("cost"), labels
    assert labels.index("in") < labels.index("out") < labels.index("cost")
