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

from rich.text import Text
from textual.widgets import Static

from ..swarm.events import RunView, TaskView, fold
from ..swarm.lifecycle import TaskStatus
from ..theme import PALETTE
from ..ui.ledger import fields, section_rule, stack

_STATUS_STYLE = {
    TaskStatus.SUCCEEDED: PALETTE.text_dim,
    TaskStatus.RUNNING: PALETTE.bright,
    TaskStatus.FAILED: PALETTE.warn,
    TaskStatus.SKIPPED: PALETTE.ghost,
}

# How many worker tail lines to show. Beyond a handful the tail stops being a
# glance and becomes something to read, which is the firehose again.
_MAX_TAILS = 5


def _clock(seconds: float) -> str:
    total = max(0, int(seconds))
    return f"{total // 60}:{total % 60:02d}"


class CascadeRunPanel(Static):
    """Docked, state-driven checklist. Collapses entirely when no run is live."""

    DEFAULT_CSS = f"""
    CascadeRunPanel {{
        display: none;
        height: auto;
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
        self._timer = None

    @property
    def active(self) -> bool:
        return self.has_class("active")

    def start(self, objective: str) -> None:
        self._objective = objective.strip()
        self._view = RunView()
        self._started_at = time.monotonic()
        self.add_class("active")
        if self._timer is None:
            try:
                self._timer = self.set_interval(1.0, self.refresh)
            except Exception:
                self._timer = None
        self.refresh()

    def update_from(self, events) -> None:
        """Re-fold the run's events. The panel holds no state of its own."""
        self._view = fold(events)
        self.refresh()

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
            return f"({task.seconds:.0f}s)", PALETTE.faint
        if task.status is TaskStatus.FAILED:
            return task.reason[:40] or "failed", PALETTE.warn
        if task.status is TaskStatus.SKIPPED:
            return "skipped", PALETTE.ghost
        if task.depends_on:
            needs = ", ".join(str(numbers.get(d, d)) for d in task.depends_on)
            return f"needs {needs}", PALETTE.ghost
        return "queued", PALETTE.ghost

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
        tail = f" {elapsed}"
        rule_width = max(1, width - len(head.plain) - len(tail))
        header = head + section_rule("", rule_width)
        header.append(tail, style=PALETTE.text_dim)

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

        for task in self._view.tasks:
            trailer, trailer_style = self._trailer(task, numbers)
            label_width = max(12, width - 34)
            rows.append(fields([
                (task.glyph, 3, _STATUS_STYLE.get(task.status, PALETTE.ghost), "right"),
                ("", 1, None, "left"),
                (f"{numbers[task.task_id]}.", 3, PALETTE.faint, "left"),
                (
                    task.description,
                    label_width,
                    _STATUS_STYLE.get(task.status, PALETTE.text),
                    "left",
                ),
                (trailer, max(0, width - 7 - label_width), trailer_style, "right"),
            ], fill=width))

        tails = [t for t in self._view.running if t.action][:_MAX_TAILS]
        if tails:
            rows.append(section_rule("", width))
            for task in tails:
                rows.append(fields([
                    (str(numbers[task.task_id]), 3, PALETTE.faint, "right"),
                    ("", 1, None, "left"),
                    (task.action, max(0, width - 4), PALETTE.text_dim, "left"),
                ], fill=width))

        return stack(rows)
