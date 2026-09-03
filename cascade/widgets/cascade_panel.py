"""The live checklist for a cascade run, docked above the composer.

A flat numbered checklist rather than a tree. A DAG is not a tree: the moment
task 7 depends on 3 and 5, ASCII edges either duplicate nodes or cross, and the
layout restructures as the orchestrator adds tasks -- which is exactly the
scrollback instability the event split exists to prevent. Dependencies go in a
suffix instead, where they cost one column and read fine.

Nor a progress table: columns imply metrics comparable across rows, and an
agent's "percent complete" is invented. Last action and elapsed time are both
true, so those are what is shown.

Everything here is current state. The permanent record is appended to the
transcript by the run itself; this panel exists only while the run does, and
takes its whole contents from folding the event list.
"""

from __future__ import annotations

import time

from rich.cells import cell_len
from rich.text import Text
from textual.widgets import Static

from ..swarm.events import RunView, TaskView, fold
from ..swarm.lifecycle import TaskStatus
from ..theme import PALETTE
from ..ui.ledger import fields, section_rule, stack
from .run_panel import since_last_event

_STATUS_STYLE = {
    TaskStatus.SUCCEEDED: PALETTE.text_dim,
    TaskStatus.RUNNING: PALETTE.bright,
    TaskStatus.FAILED: PALETTE.warn,
    TaskStatus.SKIPPED: PALETTE.ghost,
}

# How many worker tail lines to show. Beyond a handful the tail stops being a
# glance and becomes something to read, which is the firehose again.
_MAX_TAILS = 5

# The dock sits in plain document flow above the composer, so its height is
# taken from the transcript, not from the chrome below it. Two fifths is the
# most a glance may borrow: past that the composer, the status bar or the
# transcript itself start leaving a short terminal.
_DOCK_SHARE = 0.4
_MIN_ROWS = 3

# Rows whose detail is already spent. These are the first to fold away when a
# run outgrows the dock; a row that is running right now is the last.
_SPENT = (TaskStatus.SUCCEEDED, TaskStatus.SKIPPED)


def _fold_order(tasks: "tuple[TaskView, ...]") -> list[int]:
    """Row indices in the order they may be given up: finished work first,
    then the far end of the queue, then -- only if the box is truly tiny --
    whatever is left."""
    spent = [i for i, t in enumerate(tasks) if t.status in _SPENT]
    queued = [i for i, t in enumerate(tasks) if t.status is TaskStatus.PENDING]
    rest = [
        i for i, t in enumerate(tasks)
        if t.status not in _SPENT and t.status is not TaskStatus.PENDING
    ]
    return spent + queued[::-1] + rest


def _fit_tasks(
    tasks: "tuple[TaskView, ...]", room: int,
) -> "tuple[list[TaskView], list[TaskView]]":
    """Split the checklist into the rows that fit and the rows folded away."""
    if len(tasks) <= room:
        return list(tasks), []
    # The summary line that names the fold costs a row of its own.
    folded = set(_fold_order(tasks)[: len(tasks) - max(0, room - 1)])
    return (
        [t for i, t in enumerate(tasks) if i not in folded],
        [t for i, t in enumerate(tasks) if i in folded],
    )


def _folded_label(folded: "list[TaskView]") -> str:
    done = sum(1 for t in folded if t.status in _SPENT)
    queued = len(folded) - done
    parts = [f"{n} {name}" for n, name in ((done, "done"), (queued, "queued")) if n]
    return " · ".join(parts) + " not shown"


def _clock(seconds: float) -> str:
    total = max(0, int(seconds))
    return f"{total // 60}:{total % 60:02d}"


class CascadeRunPanel(Static):
    """Docked, state-driven checklist. Collapses entirely when no run is live."""

    DEFAULT_CSS = f"""
    CascadeRunPanel {{
        display: none;
        height: auto;
        max-height: 40%;
        width: 100%;
        background: {PALETTE.bg};
    }}
    CascadeRunPanel.active {{
        display: block;
    }}
    """

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self._view = RunView()
        self._objective = ""
        self._started_at = time.monotonic()
        # A wall clock cannot tell a run that is working from one that has
        # hung: both count up at the same rate. This moves only when the run's
        # own events change -- see ``since_last_event``.
        self._last_event_at = self._started_at
        self._timer = None

    @property
    def active(self) -> bool:
        return self.has_class("active")

    def start(self, objective: str) -> None:
        self._objective = objective.strip()
        self._view = RunView()
        self._started_at = time.monotonic()
        self._last_event_at = self._started_at
        self.add_class("active")
        if self._timer is None:
            try:
                self._timer = self.set_interval(1.0, self.refresh)
            except Exception:
                self._timer = None
        # A new run replaces the whole content, so the box is re-measured.
        self.refresh(layout=True)

    def update_from(self, events) -> None:
        """Re-fold the run's events. The panel holds no state of its own."""
        previous, self._view = self._view, fold(events)
        # Only a view that actually changed is an event. A re-fold of the same
        # list is the caller talking, not the run, and must not make a stalled
        # run look alive.
        if self._view != previous:
            self._last_event_at = time.monotonic()
        # The panel is height:auto, and Textual measures that height only on
        # layout. A repaint discards the old measurement but never retakes it,
        # so without layout=True the box stays the size start() gave it and
        # every row added since is cut off below it.
        self.refresh(layout=True)

    def stop(self) -> None:
        """Vanish. Nothing in scrollback may look like it is still running."""
        if self._timer is not None:
            self._timer.stop()
            self._timer = None
        self.remove_class("active")

    # -- rendering ----------------------------------------------------------

    def _numbers(self) -> dict[str, int]:
        return {task.task_id: i for i, task in enumerate(self._view.tasks, 1)}

    def _trailer(self, task: TaskView, numbers: dict[str, int]) -> "tuple[str, str]":
        """The right-hand column: what this row is doing, or waiting on."""
        if task.status is TaskStatus.RUNNING:
            model = f" · {task.model}" if task.model else ""
            retry = f"retry {task.retries} · " if task.retries else ""
            return f"{retry}running{model}", PALETTE.text_dim
        if task.status is TaskStatus.SUCCEEDED:
            return f"({task.seconds:.0f}s)", PALETTE.muted
        if task.status is TaskStatus.FAILED:
            return task.reason[:40] or "failed", PALETTE.warn
        if task.status is TaskStatus.SKIPPED:
            return "skipped", PALETTE.muted
        if task.depends_on:
            needs = ", ".join(str(numbers.get(d, d)) for d in task.depends_on)
            return f"needs {needs}", PALETTE.muted
        return "queued", PALETTE.muted

    def _row_budget(self) -> int:
        """How many rendered rows the dock may occupy on this terminal."""
        try:
            available = self.screen.size.height
        except Exception:
            available = 24
        return max(_MIN_ROWS, int(available * _DOCK_SHARE))

    def render(self) -> Text:
        width = max(20, self.size.width or 100)
        elapsed = _clock(time.monotonic() - self._started_at)
        numbers = self._numbers()

        head = Text("⏵ cascade ", style=f"bold {PALETTE.accent}")
        if self._objective:
            head.append(f'"{self._objective[:52]}" ', style=PALETTE.text_dim)
        if self._view.tasks:
            head.append(
                f"{self._view.done}/{len(self._view.tasks)}", style=PALETTE.text_dim,
            )
        elif self._view.phase:
            head.append(self._view.phase, style=PALETTE.text_dim)
        if self._view.retries:
            head.append(
                f" · {self._view.retries} retr"
                + ("y" if self._view.retries == 1 else "ies"),
                style=PALETTE.warn,
            )
        # Elapsed says how long this has cost; liveness says whether it is
        # still happening. A long run needs both, and the second is the one a
        # clock alone can never give.
        liveness = since_last_event(time.monotonic() - self._last_event_at)
        tail = liveness + Text(f"  {elapsed}", style=PALETTE.text_dim)
        # A header wider than the box wraps, and a wrapped header makes the
        # measured height disagree with the rows the panel thinks it drew.
        head.truncate(max(1, width - cell_len(tail.plain) - 2))
        rule_width = max(1, width - len(head.plain) - cell_len(tail.plain))
        header = head + section_rule("", rule_width) + tail

        rows = [header]

        # Before any task exists, the phase IS the content. Scouting and
        # decomposition take tens of seconds, and a motionless line for that long
        # reads as a hang rather than as work.
        if self._view.phase and not self._view.tasks:
            rows.append(fields([
                ("▸", 3, PALETTE.bright, "right"),
                ("", 1, None, "left"),
                (self._view.phase, 14, PALETTE.text, "left"),
                (self._view.phase_detail, max(0, width - 18), PALETTE.text_dim, "left"),
            ], fill=width))

        # Split what is left of the budget between the checklist and the tails.
        # Neither may starve the other: the checklist says what the run is, the
        # tails say it is still alive.
        remaining = max(1, self._row_budget() - len(rows))
        wanted = [t for t in self._view.running if t.action][:_MAX_TAILS]
        tail_block = 1 + len(wanted) if wanted else 0
        tail_room = min(tail_block, remaining // 2)
        tasks, folded = _fit_tasks(self._view.tasks, remaining - tail_room)

        for task in tasks:
            trailer, trailer_style = self._trailer(task, numbers)
            label_width = max(12, width - 34)
            rows.append(fields([
                (task.glyph, 3, _STATUS_STYLE.get(task.status, PALETTE.ghost), "right"),
                ("", 1, None, "left"),
                (f"{numbers[task.task_id]}.", 3, PALETTE.muted, "left"),
                (
                    task.description,
                    label_width,
                    _STATUS_STYLE.get(task.status, PALETTE.text),
                    "left",
                ),
                (trailer, max(0, width - 7 - label_width), trailer_style, "right"),
            ], fill=width))

        if folded:
            rows.append(fields([
                ("…", 3, PALETTE.faint, "right"),
                ("", 1, None, "left"),
                (_folded_label(folded), max(0, width - 4), PALETTE.ghost, "left"),
            ], fill=width))

        tails = wanted[: max(0, tail_room - 1)]
        if tails:
            rows.append(section_rule("", width))
            for task in tails:
                rows.append(fields([
                    (str(numbers[task.task_id]), 3, PALETTE.muted, "right"),
                    ("", 1, None, "left"),
                    (task.action, max(0, width - 4), PALETTE.text_dim, "left"),
                ], fill=width))

        return stack(rows)
