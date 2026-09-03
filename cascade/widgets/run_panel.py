"""Pinned, state-driven run visibility directly above the composer."""

from __future__ import annotations

import time

from rich.text import Text
from textual.widgets import Static

from ..theme import PALETTE
from ..ui.ledger import fields, fitted, section_rule, stack


def _elapsed(started_at: float) -> str:
    seconds = max(0, int(time.monotonic() - started_at))
    return f"{seconds // 60}:{seconds % 60:02d}"


def progress_bar(done: int, total: int, width: int = 10, *, queued: bool = False) -> Text:
    """A stable state bar: completed, current head, then remaining cells.

    Drawn only from a real ``done``/``total``. The run panel no longer feeds it
    a fraction guessed from the activity label -- see ``activity_track`` for the
    indeterminate marker a model turn actually warrants.
    """
    if queued or total <= 0:
        return Text("░" * width, style=PALETTE.ghost)
    filled = min(width, max(0, round(done * width / total)))
    out = Text("▓" * filled, style=PALETTE.accent)
    if filled < width:
        out.append("O", style=PALETTE.accent)
        out.append("░" * max(0, width - filled - 1), style=PALETTE.ghost)
    return out


def activity_track(width: int = 14, phase: int = 0) -> Text:
    """An indeterminate liveness marker: one lit cell tracking across a ghost
    rail, advancing once per second.

    Deliberately not a progress bar. A model turn has no measurable percent-done,
    so the marker asserts only that work is ongoing -- its position is driven by
    elapsed time, never by a guessed completion fraction.
    """
    if width <= 0:
        return Text()
    pos = max(0, phase) % width
    out = Text("░" * pos, style=PALETTE.ghost)
    out.append("▓", style=PALETTE.accent)
    out.append("░" * max(0, width - pos - 1), style=PALETTE.ghost)
    return out


def _lane_description(workflow: str) -> str:
    """Where the work is happening, honestly.

    A cascade's turn indicator is only on screen through recon and planning,
    which read the user's checkout in place; the worktrees exist once the
    checklist has taken over the dock.
    """
    if workflow in {"chat", "routing"}:
        return "direct session"
    if workflow == "cascade":
        return "read-only planning"
    return "isolated worktree"


class RunPanel(Static):
    """Three-row live run panel that collapses completely while idle."""

    DEFAULT_CSS = f"""
    RunPanel {{
        display: none;
        height: 3;
        width: 100%;
        background: {PALETTE.bg};
    }}
    RunPanel.active {{
        display: block;
    }}
    """

    def __init__(self, provider: str = "", label: str = "routing", **kwargs) -> None:
        super().__init__(**kwargs)
        self._provider = provider
        self._label = label
        self._workflow = "routing"
        self._run_id = ""
        self._model = ""
        self._escalation = ""
        self._started_at = time.monotonic()
        self._timer = None

    @property
    def active(self) -> bool:
        return self.has_class("active")

    def start(
        self,
        provider: str,
        label: str = "routing",
        *,
        workflow: str = "routing",
        run_id: str = "",
        model: str = "",
        escalation: str = "",
    ) -> None:
        self._provider = provider
        self._label = label
        self._workflow = workflow
        self._run_id = run_id[:4]
        self._model = model
        self._escalation = escalation
        self._started_at = time.monotonic()
        self.add_class("active")
        if self._timer is None:
            self._timer = self.set_interval(1.0, self.refresh)
        self.refresh()

    def set_run(
        self,
        *,
        workflow: str | None = None,
        run_id: str | None = None,
        model: str | None = None,
        escalation: str | None = None,
    ) -> None:
        if workflow is not None:
            self._workflow = workflow
        if run_id is not None:
            self._run_id = run_id[:4]
        if model is not None:
            self._model = model
        if escalation is not None:
            self._escalation = escalation
        self.refresh()

    def set_label(self, label: str) -> None:
        # The label is the one true fact about what the turn is doing right now.
        # An earlier version also guessed a "1 of 2 / verify queued" meter from
        # its prefix; that meter tracked nothing real, so it is gone.
        self._label = label.strip()
        self.refresh()

    def stop(self) -> None:
        if self._timer is not None:
            self._timer.stop()
            self._timer = None
        self.remove_class("active")

    def render(self) -> Text:
        width = max(1, self.size.width or 100)
        elapsed = _elapsed(self._started_at)
        header_label = Text("⏵ running ", style=f"bold {PALETTE.accent}")
        header = header_label + section_rule("", max(1, width - len(header_label.plain)))
        header = fitted(header, max(0, width - len(elapsed) - 1), ellipsis=False)
        header.append(f" {elapsed}", style=PALETTE.text_dim)

        lane = fields([
            ("", 4, None, "left"),
            (self._workflow, 8, PALETTE.bright, "left"),
            # The run id is how a row is named in the ledger later, so it is
            # data and stays at the readable floor rather than in hint ink.
            (self._run_id, 6, PALETTE.muted, "left"),
            (_lane_description(self._workflow), 46, PALETTE.text_dim, "left"),
            (self._model or self._provider, 24, PALETTE.text_dim, "left"),
            (self._escalation, max(0, width - 88), PALETTE.warn, "right"),
        ], fill=width)

        # The current action plus an indeterminate, time-driven liveness marker.
        # A model turn has no real completion fraction, so none is drawn -- the
        # marker only says "still working", and there is no fabricated gate label.
        # The label already leads with its verb ("planning: list_files"), so it
        # is the whole row; a phase column cut from its prefix once doubled it.
        label_w = max(12, width - 4 - 1 - 14)
        phase = int(time.monotonic() - self._started_at)
        activity = fields([
            ("", 4, None, "left"),
            (self._label, label_w, PALETTE.text, "left"),
            ("", 1, None, "left"),
            (activity_track(14, phase), 14, None, "left"),
        ], fill=width)
        return stack([header, lane, activity])
