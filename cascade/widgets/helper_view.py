"""A helper at work while assign runs, and its outcome once it returns.

assign forwards a helper's call events onto the turn's stream, tagged with
the helper's model (ToolEvent.agent). They land here rather than in the
turn's own activity table: the calls are the helper's, and a reader should
be able to tell its work from the planner's at a glance. While it runs, the
view shows the latest calls and the one in flight; once it returns, it
settles to the outcome, since the record behind it lists every call.
"""

from __future__ import annotations

import json
import time
from collections import deque

from rich.text import Text
from textual.widgets import Static

from ..providers.base import ToolEvent
from ..theme import PALETTE
from ..ui.grid import fit
from ..ui.ledger import fields, ledger_row
from .tool_call import _clip, _display_verb, _is_failure, _key_arg, _result_summary

# Enough to see what the helper is doing and what led to it. A step runs to
# sixty calls; the record lists all of them.
_SHOWN_CALLS = 3

# The lines of assign's result that say how the step went: the helper's own
# status, or why there was no helper or no report, then Cascade's record of
# the files. Matched by prefix, in this order.
_OUTCOME_PREFIXES = (
    "Status:", "The helper stopped with an error:", "No helper is available",
    "(The helper ended without a report.)",
)
_FILES_PREFIX = "- Files changed:"


def _outcome_lines(output: str) -> list[str]:
    try:
        decoded = json.loads(output)
    except ValueError:
        decoded = output
    if isinstance(decoded, dict):
        decoded = decoded.get("result", decoded.get("error", ""))
    lines = [line.strip() for line in str(decoded).splitlines()]
    status = next((line for line in lines if line.startswith(_OUTCOME_PREFIXES)), "")
    files = next((line[2:] for line in lines if line.startswith(_FILES_PREFIX)), "")
    # A report writes its status in markdown ("Status: **done**"); the view is not.
    return [line.replace("**", "") for line in (status, files) if line]


def activity_label(event: ToolEvent) -> str:
    """What a helper event says the helper is doing, for the dock's label."""
    if event.kind in {"tool_pending", "tool_start"}:
        verb = _display_verb(event.tool_name)
        doing = f"{verb} {_key_arg(event.tool_input, verb)}".strip()
    elif event.kind == "tool_done":
        doing = f"{_display_verb(event.tool_name)} done"
    else:
        doing = event.text
    return f"helper {event.agent}: {doing}" if doing else ""


def _elapsed(seconds: float) -> str:
    whole = max(0, int(seconds))
    return f"{whole // 60}:{whole % 60:02d}"


class HelperActivity(Static):
    """One helper's calls while it runs; its outcome once assign returns."""

    DEFAULT_CSS = """
    HelperActivity {
        height: auto;
        width: 100%;
    }
    """

    def __init__(self, agent: str, **kwargs) -> None:
        super().__init__(**kwargs)
        self._agent = agent
        self._calls = 0
        self._round = 0
        self._max_rounds = 0
        self._recent: deque[ToolEvent] = deque(maxlen=_SHOWN_CALLS)
        self._in_flight: ToolEvent | None = None
        self._started_at = time.monotonic()
        self._elapsed = 0.0
        self._outcome: list[str] | None = None

    @property
    def finished(self) -> bool:
        return self._outcome is not None

    def started(self, event: ToolEvent) -> None:
        """A call is being prepared or has begun."""
        self._in_flight = event
        self._note_round(event)
        self.refresh(layout=True)

    def done(self, event: ToolEvent) -> None:
        """A call finished."""
        self._calls += 1
        self._recent.append(event)
        self._in_flight = None
        self._note_round(event)
        self.refresh(layout=True)

    def finish(self, output: str) -> None:
        """assign returned *output*: settle to how the step went."""
        self._in_flight = None
        self._elapsed = time.monotonic() - self._started_at
        self._outcome = _outcome_lines(output)
        self.refresh(layout=True)

    def _note_round(self, event: ToolEvent) -> None:
        self._round = max(self._round, event.round_num)
        self._max_rounds = event.max_rounds or self._max_rounds

    def render(self) -> Text:
        width = max(1, self.size.width or 140)
        rows = [self._header(width)]
        if self.finished:
            rows += [
                ledger_row(width, prose=line, prose_style=PALETTE.text)
                for line in self._outcome or ()
            ]
        else:
            earlier = self._calls - len(self._recent)
            if earlier > 0:
                leader = Text("┄ ", style=PALETTE.ghost)
                leader.append(f"{earlier} earlier", style=PALETTE.muted)
                rows.append(ledger_row(width, prose=leader))
            rows += [self._call_row(width, event, live=False) for event in self._recent]
            if self._in_flight is not None:
                rows.append(self._call_row(width, self._in_flight, live=True))
        out = Text()
        for index, row in enumerate(rows):
            if index:
                out.append("\n")
            out.append_text(row)
        return out

    def _header(self, width: int) -> Text:
        calls = f"{self._calls} call{'s' if self._calls != 1 else ''}"
        if self.finished:
            facts = [self._agent, calls, _elapsed(self._elapsed)]
        else:
            facts = [self._agent, calls]
            if self._round:
                facts.append(f"round {self._round} of {self._max_rounds}")
        return ledger_row(
            width, who="helper", prose=" · ".join(facts),
            who_style=PALETTE.muted, prose_style=PALETTE.text_dim,
        )

    def _call_row(self, width: int, event: ToolEvent, *, live: bool) -> Text:
        grid = fit(width)
        verb = _display_verb(event.tool_name)
        target = _key_arg(event.tool_input, verb)
        failed = not live and _is_failure(event.tool_output)
        result = "" if live else _result_summary(verb, event.tool_input, event.tool_output, failed)
        lead_w = 2
        verb_w = min(8, grid.prose)
        result_w = 22 if grid.prose >= 66 else 0
        target_w = max(0, grid.prose - lead_w - verb_w - result_w)
        prose = fields([
            ("… " if live else "", lead_w, PALETTE.accent, "left"),
            (_clip(verb, verb_w - 1), verb_w, PALETTE.text_dim, "left"),
            (_clip(target, target_w - 1), target_w, PALETTE.text, "left"),
            (_clip(result, result_w - 1), result_w,
             PALETTE.err if failed else PALETTE.muted, "left"),
        ], fill=grid.prose)
        return ledger_row(width, prose=prose)
