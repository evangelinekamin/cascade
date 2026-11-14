"""Honesty contracts for the per-turn RunPanel indicator.

The panel used to invent progress and cost: a "1 of 2 / verify queued" meter
guessed from the activity label's prefix, a hardcoded fan-out fill, and a
hardcoded ``$0.00``. A meter that tracks nothing is worse than no meter, so the
fabrication is gone. These tests pin what the panel is now allowed to draw:
only real run identity, the live label, elapsed time, and a figure for how long
ago the run last did something observable.
"""

import time

from rich.cells import cell_len
from textual.geometry import Size

from cascade.theme import PALETTE
from cascade.widgets.run_panel import SPINNER, RunPanel, since_last_event


class _FixedWidth(RunPanel):
    """A panel rendered at a chosen width, without mounting an app."""

    _render_width = 100

    @property
    def size(self):
        return Size(self._render_width, 3)


def test_silence_reads_differently_from_work():
    """The old marker advanced once a second whatever happened, so a hung
    provider call looked exactly like a working one. The figure is fed by real
    events instead, and says so once the run has gone quiet."""
    fresh = since_last_event(2)
    assert fresh.plain == "last event 2s"
    assert PALETTE.muted in str(fresh.style)

    quiet = since_last_event(95)
    assert quiet.plain == "last event 1m"
    assert PALETTE.warn in str(quiet.style)


def test_the_panel_figure_only_moves_when_an_event_arrives():
    panel = RunPanel(provider="claude", label="calling read_file...")
    panel._started_at = time.monotonic() - 90
    panel._last_event_at = time.monotonic() - 90
    assert "last event 1m" in panel.render().plain

    panel.note_event()
    assert "last event 0s" in panel.render().plain


def test_run_panel_indicator_ignores_the_label_and_shows_no_fraction():
    """The old panel turned a "verify"/"editing" label prefix into a 1/2 or 1/3
    "done" meter (5 or 3 filled cells). The row must not encode any such
    fraction, for any label."""
    for label in ("verify the changes", "editing app.py", "reading foo.py"):
        panel = RunPanel(provider="claude", label=label)
        panel._started_at = time.monotonic()  # phase 0
        plain = panel.render().plain
        # No fill of any kind: the row carries a label and a last-event
        # figure, never a fraction derived from what the label says.
        assert "▓" not in plain, repr(label)
        assert "%" not in plain


def test_run_panel_never_renders_a_fabricated_cost():
    """The fan-out header hardcoded ``$0.00``; no run cost is available here,
    so no currency is ever drawn for any workflow -- including fan-out."""
    for workflow in ("routing", "chat", "solve", "fanout"):
        panel = RunPanel(provider="openai", label="editing")
        panel._workflow = workflow
        assert "$" not in panel.render().plain


def test_run_panel_shows_real_run_identity():
    """The values the panel IS allowed to show -- all real, all fed in."""
    panel = RunPanel(provider="openai", label="calling read_file...")
    panel._started_at = time.monotonic() - 3
    panel._workflow = "solve"
    panel._run_id = "ab12"
    panel._model = "z-ai/glm-5.2"
    plain = panel.render().plain
    assert "solve" in plain
    assert "ab12" in plain
    assert "z-ai/glm-5.2" in plain
    assert "calling read_file..." in plain
    assert "0:03" in plain
    assert f"{SPINNER[0]} running" in plain


def test_the_activity_row_does_not_double_the_verb():
    """An 8-cell phase column cut from the label's own prefix sat flush
    against the label: "planningplanning: list_files". The label leads with
    the verb already, so it is the whole row."""
    for label in ("planning: list_files", "verifying: pytest"):
        panel = RunPanel(provider="openai", label=label)
        panel._started_at = time.monotonic()
        rows = panel.render().plain.splitlines()
        activity = rows[2]
        assert label in activity, activity
        assert activity.count(label.split(":", 1)[0]) == 1, activity
        # Still exactly one full-width row, the last-event figure included.
        assert cell_len(activity) == 100
        assert "last event" in activity


def test_a_long_label_never_crowds_out_the_last_event_figure():
    panel = RunPanel(provider="openai", label="reading " + "x" * 200)
    panel._started_at = time.monotonic()
    activity = panel.render().plain.splitlines()[2]
    assert cell_len(activity) == 100
    assert activity.endswith("last event 0s")


def test_a_cascade_lane_reads_as_planning_not_a_worktree():
    """Recon and planning read the user's checkout in place; the worktrees
    only exist once the checklist has taken over the dock."""
    panel = RunPanel(provider="openrouter", label="recon: reading the repository")
    panel._workflow = "cascade"
    plain = panel.render().plain
    assert "read-only planning" in plain
    assert "isolated worktree" not in plain
    assert "direct session" not in plain


def test_the_dock_names_the_key_that_stops_the_run():
    """An elapsed clock with no way out tells the user she is spending money
    and nothing else (Universal Principles, Visibility pp.156-158)."""
    panel = RunPanel(provider="openai", label="editing")
    header = panel.render().plain.splitlines()[0]
    assert "esc stops" in header
    assert header.rstrip().endswith("0:00")
    assert cell_len(header) == 100


def test_a_run_id_is_shown_at_one_width():
    """The id the dock shows is the id /apply takes: eight hex characters."""
    panel = RunPanel(provider="openai", label="editing")
    panel._run_id = "3f2a91cd"
    assert "3f2a91cd" in panel.render().plain


def test_the_escalation_banner_survives_the_lane_row_at_any_width():
    """The lane row's fields must sum to the row width exactly. Widening the
    run-id field without taking the cells from somewhere pushed the row two
    cells over, and ``fields(fill=width)`` clips the tail -- so the one field
    that reports an escalation lost its last characters."""
    for width in (90, 120, 200):
        panel = _FixedWidth(provider="openrouter", label="editing")
        panel._workflow = "cascade"
        panel._run_id = "3f2a91cd"
        panel._model = "claude-opus-4"
        panel._escalation = "↑ escalated to opus"

        panel._render_width = width
        lane = panel.render().plain.splitlines()[1]
        assert cell_len(lane) == width, (width, cell_len(lane))
        assert "↑ escalated to opus" in lane, (width, lane)
