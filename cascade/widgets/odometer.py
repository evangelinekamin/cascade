"""Split-flap odometer counter for the exit summary.

10-digit zero-padded, easing to the session token total at ~24fps.
Any keypress skips to the final value. Suppressed (static final value)
under NO_COLOR, CASCADE_NO_MOTION, or a non-TTY.
"""

import os
import sys
import time

from rich.text import Text
from textual.widgets import Static

from ..theme import PALETTE


class OdometerCounter(Static):
    """Animated 10-digit token counter."""

    DEFAULT_CSS = """
    OdometerCounter {
        height: 1;
        width: 100%;
        text-align: center;
    }
    """

    def __init__(self, target_value: int = 0, **kwargs) -> None:
        super().__init__(**kwargs)
        self._target = target_value
        self._display_value = 0
        self._animating = True
        self._timer = None
        self._started_at = 0.0
        self._duration = 1.3 if target_value < 100_000 else 1.7

    @property
    def animating(self) -> bool:
        return self._animating and self._timer is not None

    def on_mount(self) -> None:
        no_motion = bool(
            os.environ.get("NO_COLOR")
            or os.environ.get("CASCADE_NO_MOTION")
            or not getattr(sys.stderr, "isatty", lambda: False)()
        )
        if self._target <= 0 or no_motion:
            self.skip_animation()
            return
        self._started_at = time.monotonic()
        self._timer = self.set_interval(1 / 24, self._step)

    def _step(self) -> None:
        if not self._animating:
            if self._timer:
                self._timer.stop()
            return

        elapsed = max(0.0, time.monotonic() - self._started_at)
        progress = min(1.0, elapsed / self._duration)
        eased = 1 - ((1 - progress) ** 3)
        self._display_value = int(round(self._target * eased))

        if progress >= 1.0:
            self._display_value = self._target
            self._animating = False

        self.refresh()

    def skip_animation(self) -> None:
        """Jump to final value immediately."""
        self._display_value = self._target
        self._animating = False
        if self._timer:
            self._timer.stop()
            self._timer = None
        self.refresh()

    def render(self) -> Text:
        t = Text()
        t.append("total ", style=PALETTE.faint)
        for d in f"{self._display_value:010d}":
            t.append(d, style=f"bold {PALETTE.bright}")
        t.append(" tokens", style=PALETTE.faint)
        return t
