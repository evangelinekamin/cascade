"""Honesty contracts for the per-turn RunPanel indicator.

The panel used to invent progress and cost: a "1 of 2 / verify queued" meter
guessed from the activity label's prefix, a hardcoded fan-out fill, and a
hardcoded ``$0.00``. A meter that tracks nothing is worse than no meter, so the
fabrication is gone. These tests pin what the panel is now allowed to draw:
only real run identity, the live label, elapsed time, and an indeterminate
liveness marker that encodes no completion fraction.
"""

import time

from rich.cells import cell_len

from cascade.widgets.run_panel import RunPanel, activity_track


def test_activity_track_is_a_single_time_driven_cell():
    a = activity_track(10, 0)
    b = activity_track(10, 3)
    assert cell_len(a.plain) == 10 and cell_len(b.plain) == 10
    # Exactly one lit cell -- a marker, never a fill fraction.
    assert a.plain.count("▓") == 1 and b.plain.count("▓") == 1
    # Its position advances with elapsed time, so the row visibly lives.
    assert a.plain != b.plain
    assert a.plain.index("▓") == 0 and b.plain.index("▓") == 3


def test_run_panel_indicator_ignores_the_label_and_shows_no_fraction():
    """The old panel turned a "verify"/"editing" label prefix into a 1/2 or 1/3
    "done" meter (5 or 3 filled cells). The indicator must not encode any such
    fraction: one lit cell, wherever elapsed time puts it, for any label."""
    for label in ("verify the changes", "editing app.py", "reading foo.py"):
        panel = RunPanel(provider="claude", label=label)
        panel._started_at = time.monotonic()  # phase 0
        plain = panel.render().plain
        # Header and lane rows carry no ▓, so a total of one proves the meter
        # is a single indeterminate marker and not a label-derived fill.
        assert plain.count("▓") == 1, repr(label)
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
    assert "⏵ running" in plain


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
        # Still exactly one full-width row, the liveness marker included.
        assert cell_len(activity) == 100
        assert activity.count("▓") == 1


def test_a_long_label_keeps_a_gap_before_the_marker():
    panel = RunPanel(provider="openai", label="reading " + "x" * 200)
    panel._started_at = time.monotonic()
    activity = panel.render().plain.splitlines()[2]
    assert cell_len(activity) == 100
    assert " ░" in activity or " ▓" in activity


def test_a_cascade_lane_reads_as_planning_not_a_worktree():
    """Recon and planning read the user's checkout in place; the worktrees
    only exist once the checklist has taken over the dock."""
    panel = RunPanel(provider="openrouter", label="recon: reading the repository")
    panel._workflow = "cascade"
    plain = panel.render().plain
    assert "read-only planning" in plain
    assert "isolated worktree" not in plain
    assert "direct session" not in plain
