"""Pinned, state-driven run visibility directly above the composer."""

from __future__ import annotations

import time

from rich.text import Text
from textual.widgets import Static

from ..theme import PALETTE, get_provider_tint
from ..ui.ledger import fields, fitted, section_rule, stack


def _elapsed(started_at: float) -> str:
    seconds = max(0, int(time.monotonic() - started_at))
    return f"{seconds // 60}:{seconds % 60:02d}"


def progress_bar(done: int, total: int, width: int = 10, *, queued: bool = False) -> Text:
    """A stable state bar: completed, current head, then remaining cells."""
    if queued or total <= 0:
        return Text("░" * width, style=PALETTE.ghost)
    filled = min(width, max(0, round(done * width / total)))
    out = Text("▓" * filled, style=PALETTE.accent)
    if filled < width:
        out.append("O", style=PALETTE.accent)
        out.append("░" * max(0, width - filled - 1), style=PALETTE.ghost)
    return out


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
        self._done = 0
        self._total = 1
        self._gate = "verify"
        self._lanes: dict[str, dict[str, str]] = {}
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
        self._done = 0
        self._total = 1
        self._lanes = {}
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
            self.styles.height = "auto" if workflow == "fanout" else 3
        if run_id is not None:
            self._run_id = run_id[:4]
        if model is not None:
            self._model = model
        if escalation is not None:
            self._escalation = escalation
        self.refresh()

    def set_label(self, label: str) -> None:
        self._label = label.strip()
        if self._workflow == "fanout":
            self._record_lane_activity(self._label)
        lowered = self._label.lower()
        if lowered.startswith(("verify", "test", "lint")):
            self._done, self._total, self._gate = 1, 2, "verify"
        elif lowered.startswith(("edit", "write", "calling")):
            self._done, self._total, self._gate = 1, 3, "verify queued"
        else:
            self._done, self._total, self._gate = 0, 2, "verify queued"
        self.refresh()

    def _record_lane_activity(self, label: str) -> None:
        """Keep fan-out lane order stable as concurrent callbacks arrive."""
        stage, separator, detail = label.partition(":")
        if not separator or stage not in {"subtask", "integrate"}:
            return
        detail = detail.strip()
        lane_id, _, description = detail.partition(":")
        lane_id = lane_id.strip() or str(len(self._lanes) + 1)
        lane = self._lanes.setdefault(
            lane_id,
            {"description": description.strip(), "state": "editing"},
        )
        if stage == "subtask":
            lane["description"] = description.strip() or lane["description"]
            lane["state"] = "editing"
        else:
            lane["state"] = "merged" if "merged" in description.lower() else "failed"

    def stop(self) -> None:
        if self._timer is not None:
            self._timer.stop()
            self._timer = None
        self.remove_class("active")

    def render(self) -> Text:
        width = max(1, self.size.width or 100)
        if self._workflow == "fanout":
            return self._render_fanout(width)
        elapsed = _elapsed(self._started_at)
        header_label = Text("⏵ running ", style=f"bold {PALETTE.accent}")
        header = header_label + section_rule("", max(1, width - len(header_label.plain)))
        header = fitted(header, max(0, width - len(elapsed) - 1), ellipsis=False)
        header.append(f" {elapsed}", style=PALETTE.text_dim)

        lane = fields([
            ("", 4, None, "left"),
            (self._workflow, 8, PALETTE.bright, "left"),
            (self._run_id, 6, PALETTE.faint, "left"),
            ("isolated worktree" if self._workflow not in {"chat", "routing"} else "direct session", 46, PALETTE.text_dim, "left"),
            (self._model or self._provider, 24, PALETTE.text_dim, "left"),
            (self._escalation, max(0, width - 88), PALETTE.warn, "right"),
        ], fill=width)

        activity = fields([
            ("", 4, None, "left"),
            (self._label.split(":", 1)[0][:8], 8, PALETTE.text_dim, "left"),
            (self._label, max(12, min(52, width - 66)), PALETTE.text, "left"),
            (progress_bar(self._done, self._total), 14, None, "left"),
            (self._gate, max(0, width - 4 - 8 - max(12, min(52, width - 66)) - 14), PALETTE.faint, "right"),
        ], fill=width)
        return stack([header, lane, activity])

    def _render_fanout(self, width: int) -> Text:
        elapsed = _elapsed(self._started_at)
        lanes = list(self._lanes.items())
        summary = f"{len(lanes) or 1} lanes · disjoint file sets"
        left = Text("⏵ fan-out  ", style=f"bold {PALETTE.accent}")
        left.append(summary, style=PALETTE.text_dim)
        tail = f"{elapsed}   $0.00"
        header = fitted(left, max(0, width - len(tail) - 1))
        header.append(f" {tail}", style=PALETTE.text_dim)

        rows = [header]
        if not lanes:
            lanes = [("1", {"description": "director decomposing task", "state": "planning"})]
        for index, (lane_id, lane) in enumerate(lanes, 1):
            state = lane["state"]
            row = fields([
                (f"  {index}", 4, PALETTE.text_dim, "left"),
                ("▌", 2, get_provider_tint(self._provider), "left"),
                (progress_bar(4 if state == "editing" else 1, 10), 14, None, "left"),
                (state, 12, f"bold {PALETTE.bright}", "left"),
                (lane["description"], 40 if width >= 80 else 0, PALETTE.text, "left"),
                ("—", 16, PALETTE.text_dim, "left"),
                ("verify queued", 20, PALETTE.faint, "left"),
                (f"{self._model or self._provider} · {elapsed}", max(0, width - 108), PALETTE.faint, "right"),
            ], fill=width)
            rows.append(row)
        rows.append(fields([
            ("", 6, None, "left"),
            ("integration", 14, PALETTE.text_dim, "left"),
            ("isolated worktree", max(0, width - 44), PALETTE.text_dim, "left"),
            ("waiting for lanes", 24, PALETTE.faint, "right"),
        ], fill=width))
        return stack(rows)
