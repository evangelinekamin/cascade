"""Turn count as a first-class cost metric.

Round trips are plausibly the dominant cost term -- on the /compete board,
luna's 12 turns against gemini's 29.7 predicted the bill better than any
per-token rate. So a turn count is persisted on the run ledger, carried
through the competition manifest onto the board, and shown on the session
receipt.

The honesty rule runs through all of it: a turn count is recorded only where
it was actually measured. A provider that does not track rounds leaves the
figure unknown, and unknown renders as "n/a" or not at all -- never as 0,
which would read as a model that answered in no round trips.
"""

import sqlite3
from types import SimpleNamespace

import pytest

from cascade.swarm.lifecycle import RunContext, RunLedger
from cascade.swarm.outcome import RunOutcome


# -- ledger persistence -------------------------------------------------------


def _legacy_ledger_db(path: str) -> None:
    """A runs table from before turn accounting existed."""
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
            id, objective, workflow, status, created_at, updated_at
        ) VALUES ('old-run', 'legacy', 'solve', 'succeeded', 'then', 'then');
        """
    )
    conn.commit()
    conn.close()


def test_the_turns_column_migrates_onto_a_ledger_that_predates_it(tmp_path):
    path = str(tmp_path / "old.db")
    _legacy_ledger_db(path)

    ledger = RunLedger(path)
    old = ledger.get_run("old-run")
    assert old["turns"] == 0  # migrated in, defaulted, nothing lost

    ledger.add_turns("old-run", 4)
    assert ledger.get_run("old-run")["turns"] == 4
    ledger.close()


def test_add_turns_accumulates_and_ignores_an_unknown_count(tmp_path):
    ledger = RunLedger(str(tmp_path / "runs.db"))
    ledger.create_run("r1", "objective", "cascade")

    ledger.add_turns("r1", 3)
    ledger.add_turns("r1", 9)
    ledger.add_turns("r1", 0)  # unknown: credits nothing
    ledger.add_turns("r1", -2)  # never subtracts

    assert ledger.get_run("r1")["turns"] == 12
    ledger.close()


def test_a_run_records_its_turns_end_to_end(tmp_path):
    ledger = RunLedger(str(tmp_path / "runs.db"))
    run = RunContext(objective="do it", workflow="solve", ledger=ledger)

    run.add_turns(5)
    run.add_turns(0)
    run.finish(RunOutcome.SUCCEEDED)
    assert ledger.get_run(run.id)["turns"] == 5

    # finish() can also state the total outright, the way it does for tokens.
    other = RunContext(objective="do it", workflow="cascade", ledger=ledger)
    other.finish(RunOutcome.SUCCEEDED, turns=17)
    assert ledger.get_run(other.id)["turns"] == 17
    ledger.close()


def test_spend_credits_turns_across_workers():
    from cascade.swarm.budget import Spend, budget_for

    spend = Spend(budget=budget_for("quick"))
    spend.credit(input_tokens=10, output_tokens=2, turns=3)
    spend.credit(cost=0.5, turns=9)
    spend.credit(cost=0.5)  # a cost-only credit says nothing about turns

    assert spend.turns == 12


def _stub_worker_loop(monkeypatch, rounds):
    """run_verified_task with everything but the accounting seam stubbed out."""
    import cascade.swarm.solve as solve_mod
    from cascade.providers.usage import Usage

    agent = SimpleNamespace(
        config=SimpleNamespace(model="glm-5.2"),
        last_usage=Usage(input=100, output=10),
        last_rounds=rounds,
        last_cost=0.0,
    )
    monkeypatch.setattr(solve_mod, "_preflight_gate", lambda *a, **k: None)
    monkeypatch.setattr(solve_mod, "_snapshot_test_files", lambda path: {})
    monkeypatch.setattr(solve_mod, "_restore_files", lambda snapshot: None)
    monkeypatch.setattr(
        solve_mod, "_establish_guardrail_baseline", lambda path: None,
    )
    monkeypatch.setattr(solve_mod, "_run_tests_in", lambda *a, **k: ("", 0))
    monkeypatch.setattr(
        solve_mod, "run_agent_in_worktree", lambda *a, **k: "done",
    )
    return solve_mod, agent


def test_the_worker_seam_reports_the_rounds_a_call_took(monkeypatch, tmp_path):
    """on_turns fires from the one place that sees every worker iteration."""
    solve_mod, agent = _stub_worker_loop(monkeypatch, rounds=7)
    seen: list[int] = []

    solve_mod.run_verified_task(
        agent, str(tmp_path), "task", "true",
        bulk_model="glm-5.2", frontier_model="glm-5.2",
        on_turns=seen.append,
    )

    assert seen == [7]


def test_a_provider_that_does_not_track_rounds_credits_nothing(monkeypatch, tmp_path):
    solve_mod, agent = _stub_worker_loop(monkeypatch, rounds=None)
    seen: list[int] = []

    solve_mod.run_verified_task(
        agent, str(tmp_path), "task", "true",
        bulk_model="glm-5.2", frontier_model="glm-5.2",
        on_turns=seen.append,
    )

    assert seen == []


# -- the board ----------------------------------------------------------------


def _manifest(tmp_path, competitors) -> str:
    import json

    path = tmp_path / "competition.json"
    path.write_text(
        json.dumps({"objective": "add a flag", "competitors": competitors}),
        encoding="utf-8",
    )
    return str(path)


def test_turns_travel_from_a_competition_entry_into_the_manifest(tmp_path):
    from cascade.swarm.competition import CompetitionOrchestrator
    from cascade.swarm.schema import CompetitionEntry
    from cascade.swarm.worktree import WorktreeManager

    entry = CompetitionEntry(
        provider="glm", response="done", tokens=100, model="glm-5.2", turns=12,
    )
    manager = WorktreeManager()
    manager.temp_root = str(tmp_path)

    path = CompetitionOrchestrator._write_manifest(manager, "add a flag", [entry])

    import json

    payload = json.loads(open(path, encoding="utf-8").read())
    assert payload["competitors"][0]["turns"] == 12


def test_the_scored_row_carries_the_manifest_turn_count(tmp_path):
    from cascade.swarm.scoring import load_competitors

    path = _manifest(tmp_path, [{
        "label": "glm", "model": "glm-5.2", "success": True, "tokens": 100,
        "cost": 0.01, "duration_seconds": 10.0, "cache_read": 90,
        "prompt_total": 100, "turns": 12, "changed_files": ["a.py"],
    }])

    _paths, competitors = load_competitors([path])

    assert competitors[0].turns == 12


def test_an_old_manifest_without_turns_parses_as_unknown(tmp_path):
    """Manifests written before turn accounting must still score, not crash."""
    from cascade.swarm.scoring import load_competitors

    path = _manifest(tmp_path, [{
        "label": "gemini", "model": "gemini-3", "success": True, "tokens": 100,
        "cost": 0.01, "duration_seconds": 10.0, "changed_files": ["a.py"],
    }])

    _paths, competitors = load_competitors([path])

    assert len(competitors) == 1
    assert competitors[0].turns is None  # unknown, not a measured zero


def test_a_manifest_with_a_junk_turn_count_is_unknown_not_a_crash(tmp_path):
    from cascade.swarm.scoring import load_competitors

    path = _manifest(tmp_path, [
        {"label": "a", "turns": "many"},
        {"label": "b", "turns": None},
        {"label": "c", "turns": 0},
    ])

    _paths, competitors = load_competitors([path])

    assert [c.turns for c in competitors] == [None, None, None]


def test_the_board_ranks_fewer_turns_first_when_cost_ties():
    from cascade.swarm.scoring_rank import rank_leaderboard

    from tests.test_scoring import _row

    rows = rank_leaderboard([
        _row(label="grinder", cost=1.0, turns=30),
        _row(label="crisp", cost=1.0, turns=12),
        _row(label="unmeasured", cost=1.0, turns=None),
    ])

    # Fewer round trips wins a cost tie; a row nobody measured sorts last
    # rather than winning on a number that was never taken.
    assert [row.label for row in rows] == ["crisp", "grinder", "unmeasured"]


def test_a_cheaper_run_still_beats_a_shorter_one():
    """Turns are a tiebreak below cost, not a replacement for it."""
    from cascade.swarm.scoring_rank import rank_leaderboard

    from tests.test_scoring import _row

    rows = rank_leaderboard([
        _row(label="short-expensive", cost=5.0, turns=3),
        _row(label="long-cheap", cost=1.0, turns=40),
    ])

    assert [row.label for row in rows] == ["long-cheap", "short-expensive"]


def test_the_leaderboard_table_shows_turns_and_says_n_a_when_unknown():
    from cascade.commands import CommandHandler
    from cascade.swarm.scoring_rank import Leaderboard

    from tests.test_scoring import _row

    table = CommandHandler._render_leaderboard(Leaderboard(rows=(
        _row(label="glm", model="glm-5.2", turns=12),
        _row(label="gemini", model="gemini-3", turns=None),
    )))

    assert "| Turns |" in table
    assert "| 12 |" in table
    assert "| n/a |" in table


# -- the session receipt ------------------------------------------------------


def _receipt(usage):
    from cascade.screens.exit import SessionReceipt

    return SessionReceipt(
        session_id="s", uptime="00:10", messages_sent=1, messages_received=1,
        tokens={name: 10 for name in usage},
        usage=usage,
    )


def test_the_receipt_reports_the_round_trips_it_tracked():
    receipt = _receipt({
        "claude": {"input": 100, "output": 10, "cost": 0.1, "rounds": 8},
        "openai": {"input": 50, "output": 5, "cost": 0.05, "rounds": 4},
    })

    row = receipt._turns_row(140)

    assert row is not None
    assert "12 round trips" in row.plain
    assert "claude 8" in row.plain and "openai 4" in row.plain


def test_the_receipt_omits_turns_it_never_tracked():
    """Zero rounds means nobody counted -- showing 0 would be a made-up figure."""
    receipt = _receipt({
        "claude": {"input": 100, "output": 10, "cost": 0.1},
        "openai": {"input": 50, "output": 5, "cost": 0.05, "rounds": 0},
    })

    assert receipt._turns_row(140) is None


def test_state_records_rounds_per_provider_and_ignores_an_unknown_count():
    from cascade.state import CascadeState

    state = CascadeState()
    state.update_rounds("claude", 3)
    state.update_rounds("claude", 5)
    state.update_rounds("openai", 0)

    assert state.provider_usage["claude"]["rounds"] == 8
    assert "openai" not in state.provider_usage


@pytest.mark.parametrize("rounds", [6, 0])
def test_a_finished_turn_credits_its_rounds_to_the_session(rounds):
    """The screen's done-callback is what puts a turn count on the receipt."""
    from unittest.mock import MagicMock

    from cascade.screens.main import MainScreen

    credited: list[tuple[str, int]] = []
    state = SimpleNamespace(
        set_thinking=lambda *a, **k: None,
        add_message=lambda *a, **k: None,
        update_tokens=lambda *a, **k: None,
        update_rounds=lambda provider, n, model="": credited.append((provider, n)),
        provider_tokens={},
    )
    screen = SimpleNamespace(
        _stop_activity_poll=lambda: None,
        _thinking=None,
        _set_input_locked=lambda locked: None,
        _refresh_context_display=lambda: None,
        query_one=MagicMock(side_effect=Exception("no widget in unit test")),
        _effective_provider=lambda provider: (provider, f"{provider}-model"),
        _current_model=lambda provider="": f"{provider}-model",
        app=SimpleNamespace(state=state, record_message=lambda *a, **k: None),
    )

    MainScreen._on_stream_done(
        screen, "openai", "text", 100, 40, (), (), None, "estimated", rounds,
    )

    assert credited == [("openai", rounds)]
