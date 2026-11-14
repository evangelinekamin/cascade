"""Pinned, state-driven run visibility directly above the composer."""

from __future__ import annotations

import time

from rich.cells import cell_len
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
    a fraction guessed from the activity label -- see ``since_last_event`` for
    the liveness figure a model turn actually warrants.
    """
    if queued or total <= 0:
        return Text("░" * width, style=PALETTE.ghost)
    filled = min(width, max(0, round(done * width / total)))
    out = Text("▓" * filled, style=PALETTE.accent)
    if filled < width:
        out.append("O", style=PALETTE.accent)
        out.append("░" * max(0, width - filled - 1), style=PALETTE.ghost)
    return out


# A run that has said nothing for this long is not obviously working any more,
# so the figure changes ink rather than waiting to be asked.
SILENT_SECONDS = 60

# The dock's spinner. It shows that the app is responsive, and nothing more:
# whether the run is still working is the last-event figure's job, which moves
# only when a real callback fires.
SPINNER = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
_SPINNER_SECONDS = 0.125

# One width for a run id wherever one is shown: the eight characters /apply
# takes. A shorter prefix in the dock and a longer one in the notices read as
# two different ids for the same run.
RUN_ID_WIDTH = 8


def since_last_event(seconds: float) -> Text:
    """How long ago the run last did something observable.

    Replaces a marker that advanced once per second whatever happened: it
    tracked the clock, so a hung provider call looked exactly like a working
    one. This figure moves only when a real callback fires, and turns warn once
    the run has gone quiet -- stuck and working must look different.
    """
    elapsed = max(0, int(seconds))
    figure = f"{elapsed}s" if elapsed < SILENT_SECONDS else f"{elapsed // 60}m"
    style = PALETTE.warn if elapsed >= SILENT_SECONDS else PALETTE.muted
    return Text(f"last event {figure}", style=style)


def lane_description(workflow: str) -> str:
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
        # Liveness is measured from the last real callback, never from the
        # clock alone -- see ``since_last_event``.
        self._last_event_at = self._started_at
        self._timer = None
        self._frame = 0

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
        self._run_id = run_id[:RUN_ID_WIDTH]
        self._model = model
        self._escalation = escalation
        self._started_at = time.monotonic()
        self._last_event_at = self._started_at
        self.add_class("active")
        if self._timer is None:
            self._timer = self.set_interval(_SPINNER_SECONDS, self._advance_spinner)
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
            self._run_id = run_id[:RUN_ID_WIDTH]
        if model is not None:
            self._model = model
        if escalation is not None:
            self._escalation = escalation
        self.refresh()

    def _advance_spinner(self) -> None:
        self._frame = (self._frame + 1) % len(SPINNER)
        self.refresh()

    def note_event(self) -> None:
        """Record that the run just did something observable.

        Fed from the callbacks that already fire -- provider activity, tool
        events, cascade phases -- so the liveness figure reports work, not the
        passage of time.
        """
        # The spinner timer already redraws several times a second, so a repaint per
        # streamed chunk buys nothing; only a figure that has visibly moved
        # warrants one.
        previous, self._last_event_at = self._last_event_at, time.monotonic()
        if self._last_event_at - previous >= 1.0:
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
        header_label = Text(f"{SPINNER[self._frame]} running ", style=f"bold {PALETTE.accent}")
        # The way out belongs beside the clock: an elapsed figure with no
        # named stop key tells the user she is spending money and nothing else.
        rule_width = max(
            1, width - len(header_label.plain) - len(elapsed) - 1,
        )
        header = header_label + section_rule("", rule_width, hint="esc stops")
        header.append(f" {elapsed}", style=PALETTE.text_dim)
        header = fitted(header, width, ellipsis=False)

        # Two flexible fields share what the fixed columns leave: the lane
        # description and, right-aligned, any escalation. Written-down widths
        # drifted the moment one column changed -- and an over-wide row is
        # answered by ``fields(fill=width)`` clipping its tail, which is
        # exactly the warn-ink escalation nobody can afford to lose.
        fixed = 4 + 8 + (RUN_ID_WIDTH + 2) + 24
        flexible = max(0, width - fixed)
        escalation_w = min(cell_len(self._escalation), max(0, flexible - 12))
        lane = fields([
            ("", 4, None, "left"),
            (self._workflow, 8, PALETTE.bright, "left"),
            # The run id is how a row is named in the ledger later, so it is
            # data and stays at the readable floor rather than in hint ink.
            (self._run_id, RUN_ID_WIDTH + 2, PALETTE.muted, "left"),
            (
                lane_description(self._workflow),
                flexible - escalation_w, PALETTE.text_dim, "left",
            ),
            (self._model or self._provider, 24, PALETTE.text_dim, "left"),
            (self._escalation, escalation_w, PALETTE.warn, "right"),
        ], fill=width)

        # The current action, and how long ago the run last did something. No
        # completion fraction: a model turn has none, and there is no
        # fabricated gate label. The label already leads with its verb
        # ("planning: list_files"), so it is the whole row; a phase column cut
        # from its prefix once doubled it.
        label_w = max(12, width - 4 - 1 - 15)
        activity = fields([
            ("", 4, None, "left"),
            (self._label, label_w, PALETTE.text, "left"),
            ("", 1, None, "left"),
            (
                since_last_event(time.monotonic() - self._last_event_at),
                15, None, "right",
            ),
        ], fill=width)
        return stack([header, lane, activity])
