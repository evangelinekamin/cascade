"""Cost provenance: a figure always says where it came from.

Two gateways now serve the same model chain -- OpenRouter reports a real
``usage.cost``, the Vercel gateway usually does not -- so a run's total is a
blend of receipts and rate-table estimates. Recording only the number lets an
estimate pass for a receipt, which is exactly the fabricated precision these
tests exist to prevent. They also pin cache reads as a first-class ledger
column: they are ~96% of the token volume and the only figure that predicts
the bill.
"""

import sqlite3

import pytest

from cascade.context.pricing import (
    ESTIMATED,
    FREE,
    REPORTED,
    UNKNOWN,
    estimate_cost,
    format_ledger_cost,
    is_measured,
    merge_cost_source,
    priced_cost,
    total_cost_source,
)
from cascade.providers.usage import Usage


# -- priced_cost: figure plus provenance -----------------------------------

def test_a_provider_reported_cost_is_a_receipt():
    usage = Usage(input=1_000_000, output=1_000_000, cost=0.42)
    assert priced_cost("openrouter", "deepseek/deepseek-v4-flash-0731", usage) == (
        0.42, REPORTED,
    )


def test_a_rate_table_figure_is_labelled_estimated():
    cost, source = priced_cost("vercel", "claude-opus-5", Usage(input=1_000_000))
    assert source == ESTIMATED
    assert cost == pytest.approx(5.0)


def test_a_free_lane_is_free_not_estimated():
    cost, source = priced_cost("deepseek", "whatever-local-model", Usage(input=5_000_000))
    assert (cost, source) == (0.0, FREE)


def test_the_free_lane_check_still_beats_a_stray_reported_cost():
    # A self-hosted OpenAI-compatible server that echoes a computed price must
    # not make a genuinely free lane look billed.
    usage = Usage(input=1_200, output=3, cost=0.00032765)
    assert priced_cost("deepseek", "deepseek-v4-flash", usage) == (0.0, FREE)


def test_an_unknown_model_is_unknown_never_zero():
    cost, source = priced_cost("glm", "some-unlisted-model", Usage(input=10))
    assert cost is None
    assert source == UNKNOWN


def test_estimate_cost_is_unchanged_for_existing_callers():
    cases = [
        ("openrouter", "deepseek/deepseek-v4-flash-0731", Usage(input=10, cost=0.42)),
        ("claude", "claude-opus-5", Usage(input=1_000_000)),
        ("local", "qwen36", Usage(input=99)),
        ("openai", "nobody-has-heard-of-this", Usage(input=10)),
    ]
    for provider, model, usage in cases:
        assert estimate_cost(provider, model, usage) == priced_cost(
            provider, model, usage,
        )[0]


# -- combining provenance across a run -------------------------------------

def test_merging_sources_keeps_the_weakest_claim():
    assert merge_cost_source("", REPORTED) == REPORTED
    assert merge_cost_source(FREE, REPORTED) == REPORTED
    assert merge_cost_source(REPORTED, ESTIMATED) == ESTIMATED
    assert merge_cost_source(ESTIMATED, UNKNOWN) == UNKNOWN
    assert merge_cost_source(REPORTED, REPORTED) == REPORTED


def test_only_reported_and_free_count_as_measured():
    assert is_measured(REPORTED) and is_measured(FREE)
    assert not is_measured(ESTIMATED)
    assert not is_measured(UNKNOWN)


def test_a_total_with_any_estimated_part_is_an_estimate():
    assert total_cost_source(1.25, 0.0) == REPORTED
    assert total_cost_source(1.25, 0.25) == ESTIMATED
    assert total_cost_source(None, 0.0) == UNKNOWN


def test_a_ledger_cost_string_marks_an_estimate():
    assert format_ledger_cost(1.5, 0.0) == "1.500000"
    assert format_ledger_cost(1.5, 0.5) == "~1.500000 est."


# -- the run ledger: cache reads and the estimated share -------------------

def test_a_run_records_cache_reads_as_first_class(tmp_path):
    from cascade.swarm.lifecycle import RunContext, RunLedger

    ledger = RunLedger(str(tmp_path / "history.db"))
    run = RunContext(objective="o", ledger=ledger)
    run.add_tokens(1_000_000, 5_000, cache_read=950_000, cache_write=20_000)

    persisted = ledger.get_run(run.id)
    assert persisted["input_tokens"] == 1_000_000
    assert persisted["cache_read"] == 950_000
    assert persisted["cache_write"] == 20_000


def test_a_run_splits_the_estimated_share_of_its_cost(tmp_path):
    from cascade.swarm.lifecycle import RunContext, RunLedger

    ledger = RunLedger(str(tmp_path / "history.db"))
    run = RunContext(objective="o", ledger=ledger)
    run.add_cost(0.25, REPORTED)
    run.add_cost(0.75, ESTIMATED)

    persisted = ledger.get_run(run.id)
    assert persisted["cost"] == pytest.approx(1.0)
    assert persisted["cost_estimated"] == pytest.approx(0.75)
    assert total_cost_source(persisted["cost"], persisted["cost_estimated"]) == ESTIMATED


def test_a_fully_reported_run_reads_as_a_receipt(tmp_path):
    from cascade.swarm.lifecycle import RunContext, RunLedger

    ledger = RunLedger(str(tmp_path / "history.db"))
    run = RunContext(objective="o", ledger=ledger)
    run.add_cost(0.25, REPORTED)

    persisted = ledger.get_run(run.id)
    assert persisted["cost_estimated"] == pytest.approx(0.0)
    assert total_cost_source(persisted["cost"], persisted["cost_estimated"]) == REPORTED


def test_finish_can_set_the_estimated_share_directly(tmp_path):
    from cascade.swarm.lifecycle import RunContext, RunLedger
    from cascade.swarm.outcome import RunOutcome

    ledger = RunLedger(str(tmp_path / "history.db"))
    run = RunContext(objective="o", ledger=ledger)
    run.finish(
        RunOutcome.SUCCEEDED,
        input_tokens=10,
        output_tokens=2,
        cache_read=8,
        cost=0.5,
        cost_estimated=0.5,
    )

    persisted = ledger.get_run(run.id)
    assert persisted["cost"] == pytest.approx(0.5)
    assert persisted["cost_estimated"] == pytest.approx(0.5)
    assert persisted["cache_read"] == 8


def test_the_new_columns_migrate_onto_a_pre_existing_database(tmp_path):
    """A ledger written before these columns existed must open and keep its rows."""
    from cascade.swarm.lifecycle import RunLedger

    path = str(tmp_path / "old.db")
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE orchestration_runs (
            id              TEXT PRIMARY KEY,
            session_id      TEXT NOT NULL DEFAULT '',
            objective       TEXT NOT NULL,
            workflow        TEXT NOT NULL,
            provider        TEXT NOT NULL DEFAULT '',
            model           TEXT NOT NULL DEFAULT '',
            owner_pid       INTEGER NOT NULL DEFAULT 0,
            status          TEXT NOT NULL,
            created_at      TEXT NOT NULL,
            updated_at      TEXT NOT NULL,
            finished_at     TEXT,
            worktree_path   TEXT NOT NULL DEFAULT '',
            input_tokens    INTEGER NOT NULL DEFAULT 0,
            output_tokens   INTEGER NOT NULL DEFAULT 0,
            cost            REAL NOT NULL DEFAULT 0,
            error           TEXT NOT NULL DEFAULT '',
            metadata        TEXT NOT NULL DEFAULT '{}'
        );
        INSERT INTO orchestration_runs (
            id, objective, workflow, status, created_at, updated_at, cost
        ) VALUES ('old-run', 'legacy', 'solve', 'succeeded', 'then', 'then', 2.0);
        """
    )
    conn.commit()
    conn.close()

    ledger = RunLedger(path)
    old = ledger.get_run("old-run")
    assert old["cost"] == pytest.approx(2.0)
    assert old["cache_read"] == 0
    assert old["cost_estimated"] == pytest.approx(0.0)

    ledger.add_tokens("old-run", 5, 1, cache_read=4)
    ledger.add_cost("old-run", 1.0, ESTIMATED)
    refreshed = ledger.get_run("old-run")
    assert refreshed["cache_read"] == 4
    assert refreshed["cost_estimated"] == pytest.approx(1.0)


# -- honest display ---------------------------------------------------------

def test_the_receipt_marks_an_estimated_figure_and_leaves_a_receipt_alone():
    from cascade.screens.exit import SessionReceipt

    estimated = SessionReceipt(
        session_id="s", uptime="01:00", messages_sent=1, messages_received=1,
        tokens={"claude": 100},
        usage={"claude": {
            "input": 100, "output": 10, "cost": 1.25,
            "model": "claude-opus-5", "cost_source": ESTIMATED,
        }},
    )
    assert "~$1.25" in estimated._provider_row(140, "claude", "m", 100, 10, 1.25, ESTIMATED).plain
    estimated.skip_animation()
    assert "~$1.25" in estimated._total_row(140, 100, 10).plain

    reported = SessionReceipt(
        session_id="s", uptime="01:00", messages_sent=1, messages_received=1,
        tokens={"openrouter": 100},
        usage={"openrouter": {
            "input": 100, "output": 10, "cost": 1.25,
            "model": "glm-5.2", "cost_source": REPORTED,
        }},
    )
    reported.skip_animation()
    total = reported._total_row(140, 100, 10).plain
    assert "$1.25" in total and "~" not in total


def test_state_records_where_a_cost_figure_came_from():
    from cascade.state import CascadeState

    state = CascadeState()
    state.update_cost("openrouter", 0.5, "glm-5.2", source=REPORTED)
    assert state.provider_usage["openrouter"]["cost_source"] == REPORTED
    state.update_cost("openrouter", 0.25, "glm-5.2", source=ESTIMATED)
    assert state.provider_usage["openrouter"]["cost_source"] == ESTIMATED


def test_state_defaults_to_estimated_rather_than_claiming_a_receipt():
    from cascade.state import CascadeState

    state = CascadeState()
    state.update_cost("claude", 0.5, "claude-opus-5")
    assert state.provider_usage["claude"]["cost_source"] == ESTIMATED
