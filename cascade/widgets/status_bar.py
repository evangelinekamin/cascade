"""The single status ledger below Cascade's composer."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

from rich.cells import cell_len
from rich.text import Text
from textual.widgets import Static

from ..context.cost_source import ESTIMATED, UNKNOWN, format_money
from ..models import display_name
from ..theme import MODES, PALETTE
from ..ui.grid import fit
from ..ui.ledger import fields, fitted

# The one spelling of "nothing yet". A value that has never been measured is a
# dash; a value that is momentarily unknowable is a question mark. Two idioms,
# used the same way in every field, so a reader learns them once (WCAG 2.2
# SC 3.2.4; Universal Principles, Consistency pp.1995-1997).
NEVER_MEASURED = "—"
UNKNOWN_NOW = "?"


def _git_info() -> tuple[str, bool]:
    """Return ``(branch, dirty)`` or an empty branch outside a repository."""
    try:
        branch = subprocess.run(
            ["git", "branch", "--show-current"],
            capture_output=True,
            text=True,
            timeout=2,
        ).stdout.strip()
        if not branch:
            return "", False
        # No index lock: the timeout kills a slow git, and a git killed
        # while holding the lock leaves the user's next commit failing.
        dirty = bool(
            subprocess.run(
                ["git", "--no-optional-locks", "status", "--porcelain"],
                capture_output=True,
                text=True,
                timeout=2,
            ).stdout.strip()
        )
        return branch, dirty
    except Exception:
        return "", False


def _shorten_path(path: str) -> str:
    home = str(Path.home())
    return "~" + path[len(home):] if path.startswith(home) else path


def _compact_tokens(total: int) -> str:
    """A compact, tabular-friendly token count.

    Below ten thousand it is exact; above, it is an explicitly abbreviated form
    (``12.3k``, ``1.24M``) -- an approximation of a real number, never an
    invented one.
    """
    if total < 10_000:
        return f"{total:,}"
    if total < 1_000_000:
        return f"{total / 1000:.1f}k"
    return f"{total / 1_000_000:.2f}M"


class StatusBar(Static):
    """Mode, model, context, spend, and worktree location in one row."""

    DEFAULT_CSS = f"""
    StatusBar {{
        height: 1;
        width: 100%;
        background: {PALETTE.bg};
        padding: 0;
    }}
    """

    def __init__(
        self,
        cwd: str = "",
        branch: str = "",
        provider_tokens: dict[str, int] | None = None,
        mode: str = "build",
        provider: str = "kimi",
        model: str = "",
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self._cwd = cwd or _shorten_path(os.getcwd())
        self._branch = branch
        self._dirty = False
        # Per-provider cumulative token counts. Summed, they are the session's
        # running token total, which the status row draws beside spend and the
        # context occupancy bar.
        self._provider_tokens = dict(provider_tokens or {})
        self._mode = mode
        self._provider = provider
        self._model = model or MODES.get(mode, {}).get("model", "")
        # None, not 0.0: a session that has spent nothing yet has not measured
        # a spend of zero, and the two must not render alike.
        self._cost: float | None = None
        self._cost_source = UNKNOWN
        # Subscription usage rides beside the metered figure rather than in
        # it, so the flag is its own field: see format_money's trailing "+".
        self._subscription = False
        self._ctx: tuple[int | None, int, int, int] | None = None
        self._override_text = ""
        self._flash = ""
        self._flash_timer = None
        self._git_timer = None

        if not branch:
            self._branch, self._dirty = _git_info()

    def on_mount(self) -> None:
        self._git_timer = self.set_interval(5.0, self._schedule_git_refresh)

    def _schedule_git_refresh(self) -> None:
        self.run_worker(
            self._refresh_git_worker,
            thread=True,
            exclusive=True,
            group="git",
        )

    def _refresh_git_worker(self) -> None:
        branch, dirty = _git_info()
        if (branch, dirty) != (self._branch, self._dirty):
            self.app.call_from_thread(self._apply_git, branch, dirty)

    def _apply_git(self, branch: str, dirty: bool) -> None:
        self._branch = branch
        self._dirty = dirty
        self.refresh()

    def render(self) -> Text:
        width = max(1, self.size.width or 80)
        if self._override_text:
            return fitted(f"  {self._override_text}", width, style=PALETTE.text_dim)
        if self._flash:
            return fitted(
                self._flash,
                width,
                style=PALETTE.text_dim,
                align="right",
            )

        remaining = width

        def take(preferred: int) -> int:
            nonlocal remaining
            amount = min(preferred, max(0, remaining))
            remaining -= amount
            return amount

        # The whole bottom chrome shares the transcript's left edge: the row
        # opens on the prose column, so the eye finds the same edge whether it
        # is reading a turn, the prompt, or the status (Samara pp.25-29).
        #
        # The indent is all or nothing. A partial one would be a third column
        # position -- the exact defect this alignment exists to remove -- so on
        # a terminal too narrow to carry both the indent and the figures, the
        # figures win and the row starts flush (Tufte pp.50-51).
        grid = fit(width)
        lead = grid.gutter + grid.spine
        lead_w = take(lead if width - lead >= self._data_floor() else 0)
        mode_w = take(max(6, len(self._mode) + 1))
        # Identity is funded in two passes. The first buys the MODEL only: the
        # allocator is greedy in slot order, and funding the whole identity up
        # front bought the lane -- a constant across modes bound to one gateway
        # -- with the cells that the spend figure needed, so a 60-cell terminal
        # kept the word "openrouter" and lost the dollars entirely. The row's
        # squeeze order has to match the slot's own (Tufte pp.50-51: the ink
        # goes to what varies).
        identity_w = take(self._identity_width(with_lane=False))
        context_w = take(18)
        tokens_w = take(12)
        cost_w = take(10)
        # Second pass: buy the lane back out of what is left over, then hand
        # the remainder to the location field.
        identity_w += take(self._identity_width() - identity_w)
        location_w = max(0, remaining)
        return fields([
            ("", lead_w, None, "left"),
            (self._mode, mode_w, f"bold {PALETTE.bright}", "left"),
            (self._render_identity(identity_w), identity_w, None, "left"),
            (self._render_context(), context_w, None, "left"),
            (self._render_tokens(), tokens_w, None, "left"),
            (self._render_cost(cost_w), cost_w, PALETTE.text_dim, "left"),
            (self._render_location(location_w), location_w, None, "right"),
        ], fill=width)

    def _data_floor(self) -> int:
        """Cells the row's measurements need before any of them is clipped."""
        return max(6, len(self._mode) + 1) + self._identity_width(with_lane=False) + 18 + 12 + 10

    def _identity_width(self, with_lane: bool = True) -> int:
        """Cells the identity slot wants, capped at the old fixed 26.

        ``with_lane=False`` asks for the slot's floor -- the model alone --
        which is what the row funds before the fields that carry measurements.
        """
        name = display_name(self._model)
        lane = (self._provider or "") if with_lane else ""
        natural = cell_len(name)
        if lane:
            natural += cell_len(lane) + (3 if name else 0)
        # Two cells of air so the slot never abuts the occupancy bar.
        return max(1, min(26, natural + 2))

    def _render_identity(self, width: int) -> Text:
        """The model first, the lane after it and quieter.

        Every mode can be bound to a single gateway, and when they are, the
        lane is the constant and the model is the variable -- so leading with
        the lane rendered three different bindings as the same row with the
        only distinguishing token clipped away (Refactoring UI pp.31-41). The
        model therefore leads, in body ink, and the lane is the first thing
        dropped when the slot is squeezed.
        """
        name = display_name(self._model)
        lane = self._provider or ""
        if not name:
            return fitted(lane, width, style=PALETTE.text_dim)
        out = Text(name, style=PALETTE.text)
        # The air is measured inside the slot, not requested alongside it.
        # _identity_width asks for two spare cells, but the allocator is
        # greedy and a squeezed row grants fewer, so a slot that fits the lane
        # exactly used to spend the word space and set "kimi" flush against
        # the occupancy bar (Bringhurst pp.35-36). The lane is the field's
        # cheapest value, so the lane goes first and the air stays.
        if lane and cell_len(name) + 3 + cell_len(lane) <= width - 2:
            out.append(" · ", style=PALETTE.faint)
            out.append(lane, style=PALETTE.muted)
        return fitted(out, width)

    def _render_location(self, width: int) -> Text:
        """Working directory and branch, degraded cheapest-first.

        The cwd does not change during a session and the branch does, so the
        path collapses to its basename before the branch is ellipsised: the
        scarce cells belong to the value that carries information.
        """
        if not self._branch:
            return fitted(self._cwd, width, style=PALETTE.text_dim, align="right")
        branch = f"{self._branch}{'*' if self._dirty else ''}"
        branch_style = PALETTE.warn if self._dirty else PALETTE.text_dim
        for path in (self._cwd, Path(self._cwd).name):
            if cell_len(path) + 2 + cell_len(branch) <= width:
                out = Text(path, style=PALETTE.text_dim)
                out.append("  ")
                out.append(branch, style=branch_style)
                return fitted(out, width, align="right")
        return fitted(Text(branch, style=branch_style), width, align="right")

    def _render_cost(self, width: int) -> Text:
        """Session spend, written by the one money formatter.

        ``f"${cost:.2f}"`` rendered a real $0.004 turn and a flat-rate
        subscription lane identically as "$0.00" -- an error in the one
        direction that hides real usage.

        The cell width goes to the formatter rather than to the field fitter:
        the fitter truncates, and a number cut off from the right ("~$0…") is
        a different number. The formatter sheds precision instead.
        """
        return Text(format_money(
            self._cost,
            self._cost_source,
            subscription=self._subscription,
            width=width,
        ).strip())

    def _render_tokens(self) -> Text:
        """The session's running token total, summed across providers.

        Honest by construction: it renders ``sum(provider_tokens)`` -- the same
        number state accumulates -- and shows a neutral placeholder rather than
        a fabricated ``0`` before any turn has been accounted.
        """
        total = sum(int(v) for v in self._provider_tokens.values())
        if total <= 0:
            return Text(NEVER_MEASURED, style=PALETTE.muted)
        return Text(f"{_compact_tokens(total)} tok", style=PALETTE.text_dim)

    def _render_context(self) -> Text:
        """Render a stable ten-cell occupancy bar plus percentage."""
        out = Text()
        if self._ctx is None:
            # An empty bar beside "0%" claimed a measured occupancy of zero.
            # Nothing has been measured yet, so it reads as the dash instead.
            out.append("░" * 10, style=PALETTE.ghost)
            out.append(f" {NEVER_MEASURED}", style=PALETTE.muted)
            return out
        tokens, threshold, warn, compactions = self._ctx
        if tokens is None or threshold <= 0:
            out.append("░" * 10, style=PALETTE.ghost)
            out.append(f" {UNKNOWN_NOW}", style=PALETTE.text_dim)
        else:
            pct = min(tokens * 100 // threshold, 999)
            done = min(10, max(0, round(pct / 10)))
            color = PALETTE.err if tokens >= threshold else (
                PALETTE.warn if tokens >= warn else PALETTE.accent
            )
            out.append("▓" * done, style=color)
            out.append("░" * (10 - done), style=PALETTE.ghost)
            out.append(f" {pct}%", style=color if pct >= 80 else PALETTE.text_dim)
        if compactions:
            # The glyph is a hint and may stay faint; the count is data, and
            # data never falls below `muted` (theme.Palette's contract).
            out.append(" ⟳", style=PALETTE.faint)
            out.append(str(compactions), style=PALETTE.muted)
        return out

    def set_mode(self, mode: str, provider: str, model: str = "") -> None:
        self._mode = mode
        self._provider = provider
        self._model = model or MODES.get(mode, {}).get("model", "")
        self.refresh()

    def update_cost(
        self,
        cost: float | None,
        source: str = ESTIMATED,
        subscription: bool = False,
    ) -> None:
        """Record spend together with where the figure came from.

        A caller that names no source gets ESTIMATED rather than REPORTED:
        only one gateway returns a receipt, so defaulting to "the provider
        billed us exactly this" would assert a measurement nobody made.

        A ``None`` cost stays None. Coercing it to 0.0 here was how a
        subscription session -- real usage, no per-token bill -- ended up
        rendered as a measured "$0.00"; *subscription* is what turns that same
        session into the "incl." the vocabulary has for it.
        """
        self._cost = None if cost is None else max(0.0, float(cost))
        self._cost_source = source or ESTIMATED
        self._subscription = bool(subscription)
        self.refresh()

    def update_tokens(self, provider_tokens: dict[str, int]) -> None:
        self._provider_tokens = dict(provider_tokens)
        self.refresh()

    def update_context(
        self,
        tokens: int | None,
        threshold: int,
        warn: int,
        compactions: int,
    ) -> None:
        self._ctx = (tokens, threshold, warn, compactions)
        self.refresh()

    def set_override(self, text: str) -> None:
        self._override_text = text
        self.refresh()

    def flash(self, message: str, timeout: float = 1.5) -> None:
        self._flash = message
        if self._flash_timer is not None:
            self._flash_timer.stop()
        self._flash_timer = self.set_timer(timeout, self._clear_flash)
        self.refresh()

    def _clear_flash(self) -> None:
        self._flash = ""
        self._flash_timer = None
        self.refresh()
