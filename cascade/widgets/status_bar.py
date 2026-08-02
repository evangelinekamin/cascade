"""The single status ledger below Cascade's composer."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

from rich.text import Text
from textual.widgets import Static

from ..theme import MODES, PALETTE
from ..ui.ledger import fields, fitted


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
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain"],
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
        mode: str = "design",
        provider: str = "kimi",
        model: str = "",
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self._cwd = cwd or _shorten_path(os.getcwd())
        self._branch = branch
        self._dirty = False
        # Retained for compatibility with session accounting callers. The live
        # status intentionally shows occupancy, not cumulative provider spend.
        self._provider_tokens = dict(provider_tokens or {})
        self._mode = mode
        self._provider = provider
        self._model = model or MODES.get(mode, {}).get("model", "")
        self._cost = 0.0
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

        location = Text()
        location.append(self._cwd, style=PALETTE.text_dim)
        if self._branch:
            location.append("  ")
            location.append(
                f"{self._branch}{'*' if self._dirty else ''}",
                style=PALETTE.warn if self._dirty else PALETTE.text_dim,
            )

        fixed = 2 + 6 + 26 + 18 + 12
        remaining = width

        def take(preferred: int) -> int:
            nonlocal remaining
            amount = min(preferred, max(0, remaining))
            remaining -= amount
            return amount

        lead_w = take(2)
        mode_w = take(6)
        model_w = take(26)
        context_w = take(18)
        cost_w = take(12)
        location_w = max(0, width - min(width, fixed))
        return fields([
            ("", lead_w, None, "left"),
            (self._mode, mode_w, f"bold {PALETTE.bright}", "left"),
            (self._model, model_w, PALETTE.text_dim, "left"),
            (self._render_context(), context_w, None, "left"),
            (f"${self._cost:.2f}", cost_w, PALETTE.text_dim, "left"),
            (location, location_w, None, "right"),
        ], fill=width)

    def _render_context(self) -> Text:
        """Render a stable ten-cell occupancy bar plus percentage."""
        out = Text()
        if self._ctx is None:
            out.append("░" * 10, style=PALETTE.ghost)
            out.append(" 0%", style=PALETTE.text_dim)
            return out
        tokens, threshold, warn, compactions = self._ctx
        if tokens is None or threshold <= 0:
            out.append("░" * 10, style=PALETTE.ghost)
            out.append(" ?", style=PALETTE.text_dim)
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
            out.append(f" ⟳{compactions}", style=PALETTE.faint)
        return out

    def set_mode(self, mode: str, provider: str, model: str = "") -> None:
        self._mode = mode
        self._provider = provider
        self._model = model or MODES.get(mode, {}).get("model", "")
        self.refresh()

    def update_cost(self, cost: float) -> None:
        self._cost = max(0.0, float(cost))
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
