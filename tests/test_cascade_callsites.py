"""The TUI wire that makes multi-round cascade runs reachable in production.

A one-argument call site is exactly the kind of thing that survives a refactor
by being silently dropped: the run still works, it just quietly goes back to
stopping after one round. (The sibling wire, the tier's transport patience,
is guarded in tests/test_cascade_run.py where its fixtures live.)
"""

from unittest.mock import MagicMock

import cascade.swarm.cascade_run as run_mod


def test_the_tui_hands_run_cascade_an_orchestrator(tmp_path, monkeypatch):
    """Without it run_cascade cannot re-plan, and the whole loop is dormant."""
    from cascade.screens.main import MainScreen
    from cascade.swarm.plan_session import PlanSession

    session = PlanSession()
    session.build_tool().handler(
        tasks=[{"id": "1", "description": "do it", "prompt": "do it"}],
        budget="quick",
    )

    result = MagicMock()
    result.events, result.changed_files, result.plan = [], [], session.request.plan
    result.diff_stat, result.worktree_path, result.spend = "", "", None
    result.rounds, result.stop_reason = 1, ""
    launched = MagicMock(return_value=result)
    monkeypatch.setattr(run_mod, "run_cascade", launched)

    monkeypatch.setattr("cascade.swarm.service.role_lane", lambda *args: MagicMock())
    screen = MainScreen.__new__(MainScreen)
    screen._memory_policy = "off"
    screen._cascade_planning_turn = MagicMock(return_value=(session, "", ()))
    screen._emit_for_run = MagicMock(side_effect=lambda run, fn, *a, **k: fn(*a))
    for name in (
        "_on_stream_chunk", "_on_stream_done", "_on_stream_error",
        "_on_cascade_start", "_on_cascade_event", "_refresh_context_display",
    ):
        setattr(screen, name, MagicMock())

    app = MagicMock()
    app.state.cwd = str(tmp_path)
    monkeypatch.setattr(type(screen), "app", property(lambda self: app))

    screen._cascade_worker(app.cli_app, "do it", "openrouter")

    # The lane is stubbed out here, so what matters is that the argument is
    # passed at all: dropping it is what silently disables re-planning.
    assert "orchestrator" in launched.call_args.kwargs
