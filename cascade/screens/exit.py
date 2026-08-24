"""A scannable, fixed-column session receipt."""

from __future__ import annotations

import os
import sys
import time

from rich.text import Text
from textual.app import ComposeResult
from textual.binding import Binding
from textual.screen import Screen
from textual.widgets import Static

from ..context.cost_source import ESTIMATED, is_measured, merge_cost_source
from ..theme import PALETTE, PROVIDER_ORDER, get_provider_tint
from ..ui.ledger import fields, fitted, section_rule, stack
from ..widgets.odometer import OdometerCounter


def _money(cost: float, source: str) -> str:
    """A cost cell, tilde-marked when the figure is arithmetic, not a receipt.

    An empty source means nothing was spent at all, so there is nothing to
    qualify: $0.00 is exact.
    """
    if not source or is_measured(source):
        return f"${cost:.2f}"
    return f"~${cost:.2f}"


def _fmt(n: int) -> str:
    if n >= 1_000_000:
        return f"{n / 1_000_000:.1f}M"
    if n >= 1000:
        return f"{n / 1000:.1f}k"
    return str(n)


class ExitScreen(Screen):
    """Session summary shown before the application closes."""

    BINDINGS = [Binding("any", "dismiss_exit", "Exit", show=False)]

    def __init__(
        self,
        session_id: str,
        uptime: str,
        messages_sent: int,
        messages_received: int,
        tokens: dict[str, int],
        *,
        usage: dict[str, dict] | None = None,
        routes: str = "",
        worktree: str = "",
        apply_command: str = "",
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self._receipt_args = dict(
            session_id=session_id,
            uptime=uptime,
            messages_sent=messages_sent,
            messages_received=messages_received,
            tokens=tokens,
            usage=usage,
            routes=routes,
            worktree=worktree,
            apply_command=apply_command,
        )

    def compose(self) -> ComposeResult:
        yield SessionReceipt(**self._receipt_args)
        # The split-flap send-off: the session's whole token count rolling up
        # under the receipt.
        yield OdometerCounter(
            target_value=sum(self._receipt_args["tokens"].values()),
        )

    def on_key(self, event) -> None:
        receipt = self.query_one(SessionReceipt)
        odometer = self.query_one(OdometerCounter)
        if receipt.animating or odometer.animating:
            receipt.skip_animation()
            odometer.skip_animation()
            event.stop()
            return
        self.app.exit()

    def action_dismiss_exit(self) -> None:
        self.app.exit()


class SessionReceipt(Static):
    """Fixed-column receipt with the total cost's only motion signature."""

    DEFAULT_CSS = f"""
    SessionReceipt {{
        width: 100%;
        height: auto;
        padding: 2 0;
        background: {PALETTE.bg};
    }}
    """

    def __init__(
        self,
        session_id: str,
        uptime: str,
        messages_sent: int,
        messages_received: int,
        tokens: dict[str, int],
        usage: dict[str, dict] | None = None,
        routes: str = "",
        worktree: str = "",
        apply_command: str = "",
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self._session_id = session_id
        self._uptime = uptime
        self._sent = messages_sent
        self._received = messages_received
        self._routes = routes or "session complete"
        self._worktree = worktree
        self._apply_command = apply_command
        self._usage = usage or {
            name: {"input": 0, "output": count, "cost": 0.0, "model": ""}
            for name, count in tokens.items()
            if count
        }
        self._target_cost = sum(float(row.get("cost") or 0.0) for row in self._usage.values())
        # A total is only a receipt when every figure in it was measured. One
        # rate-table estimate anywhere marks the whole column, because showing
        # arithmetic as a receipt is the precise failure this row must avoid.
        self._total_source = ""
        for row in self._usage.values():
            if float(row.get("cost") or 0.0):
                self._total_source = merge_cost_source(
                    self._total_source, str(row.get("cost_source") or ESTIMATED),
                )
        self._display_cost = 0.0
        self._animation_started = 0.0
        self._timer = None

    @property
    def animating(self) -> bool:
        return self._timer is not None

    def on_mount(self) -> None:
        no_motion = bool(
            os.environ.get("NO_COLOR")
            or os.environ.get("CASCADE_NO_MOTION")
            or not getattr(sys.stderr, "isatty", lambda: False)()
        )
        if self._target_cost <= 0 or no_motion:
            self._display_cost = self._target_cost
            return
        self._animation_started = time.monotonic()
        self._timer = self.set_interval(1 / 30, self._tick)

    def _tick(self) -> None:
        progress = min(1.0, (time.monotonic() - self._animation_started) / 0.4)
        eased = 1 - (1 - progress) ** 3
        self._display_cost = self._target_cost * eased
        self.refresh()
        if progress >= 1:
            self.skip_animation()

    def skip_animation(self) -> None:
        self._display_cost = self._target_cost
        if self._timer is not None:
            self._timer.stop()
            self._timer = None
        self.refresh()

    def render(self) -> Text:
        width = max(1, self.size.width or 100)
        rows: list[Text] = [
            section_rule("session ended", width),
            Text(),
            self._meta_row(width, "session", self._session_id, "saved to history"),
            self._meta_row(
                width,
                "uptime",
                self._uptime,
                f"{self._sent} sent · {self._received} received",
            ),
            self._meta_row(width, "routes", self._routes, ""),
            Text(),
        ]
        total_in = total_out = 0
        for name in PROVIDER_ORDER:
            usage = self._usage.get(name)
            if not usage:
                continue
            input_tokens = int(usage.get("input") or 0)
            output_tokens = int(usage.get("output") or 0)
            total_in += input_tokens
            total_out += output_tokens
            rows.append(self._provider_row(
                width,
                name,
                str(usage.get("model") or "—"),
                input_tokens,
                output_tokens,
                float(usage.get("cost") or 0.0),
                str(usage.get("cost_source") or ESTIMATED),
            ))
        rows.append(self._column_labels(width))
        rows.append(self._total_rule(width))
        rows.append(self._total_row(width, total_in, total_out))
        cache_row = self._cache_row(width)
        if cache_row is not None:
            rows.append(cache_row)
        turns_row = self._turns_row(width)
        if turns_row is not None:
            rows.append(turns_row)
        if self._worktree:
            rows.extend([
                Text(),
                self._meta_row(
                    width,
                    "worktree",
                    self._worktree,
                    self._apply_command or "green · reviewable",
                    action=bool(self._apply_command),
                ),
            ])
        rows.extend([Text(), fitted("    saved to history · any key to close", width, style=PALETTE.faint)])
        return stack(rows)

    def _meta_row(
        self,
        width: int,
        label: str,
        value: str,
        tail: str,
        *,
        action: bool = False,
    ) -> Text:
        return fields([
            ("", min(4, width), None, "left"),
            (label, min(16, max(0, width - 4)), PALETTE.text_dim, "left"),
            (value, min(28, max(0, width - 20)), PALETTE.faint if label == "session" else PALETTE.text, "left"),
            (tail, max(0, width - 48), PALETTE.accent if action else PALETTE.text_dim, "left"),
        ], fill=width)

    def _provider_row(
        self,
        width: int,
        name: str,
        model: str,
        input_tokens: int,
        output_tokens: int,
        cost: float,
        cost_source: str = ESTIMATED,
    ) -> Text:
        return fields([
            ("", min(4, width), None, "left"),
            ("▌", min(2, max(0, width - 4)), get_provider_tint(name), "left"),
            (name, min(14, max(0, width - 6)), PALETTE.text, "left"),
            (model, min(22, max(0, width - 20)), PALETTE.text, "left"),
            (_fmt(input_tokens), min(14, max(0, width - 42)), PALETTE.text, "right"),
            (_fmt(output_tokens), min(14, max(0, width - 56)), PALETTE.text, "right"),
            (_money(cost, cost_source), min(14, max(0, width - 70)), PALETTE.text, "right"),
            ("", max(0, width - 84), None, "left"),
        ], fill=width)

    def _column_labels(self, width: int) -> Text:
        return fields([
            ("", min(42, width), None, "left"),
            ("in", min(14, max(0, width - 42)), PALETTE.faint, "right"),
            ("out", min(14, max(0, width - 56)), PALETTE.faint, "right"),
            ("cost", min(14, max(0, width - 70)), PALETTE.faint, "right"),
            ("", max(0, width - 84), None, "left"),
        ], fill=width)

    def _cache_row(self, width: int) -> Text | None:
        """What caching actually saved -- the line that explains a big number.

        A session can read millions of prompt tokens and cost very little,
        because a cache read bills at a fraction of a fresh one. Without this
        row the token total reads as alarming and means nothing.
        """
        from ..context.pricing import format_cost, full_price_cost
        from ..providers.usage import Usage

        cached = sum(int(u.get("cache_read") or 0) for u in self._usage.values())
        if cached <= 0:
            return None
        prompt_total = sum(int(u.get("input") or 0) for u in self._usage.values())
        if prompt_total <= 0:
            return None

        uncached_total = 0.0
        priced = False
        for name, values in self._usage.items():
            usage = Usage(
                input=max(int(values.get("input") or 0) - int(values.get("cache_read") or 0)
                          - int(values.get("cache_write") or 0), 0),
                output=int(values.get("output") or 0),
                cache_read=int(values.get("cache_read") or 0),
                cache_write=int(values.get("cache_write") or 0),
            )
            full = full_price_cost(name, str(values.get("model") or ""), usage)
            if full is not None:
                uncached_total += full
                priced = True

        pct = round(cached * 100 / prompt_total)
        detail = f"{pct}% of prompt served from cache"
        if priced and uncached_total > self._target_cost:
            saved = uncached_total - self._target_cost
            detail = f"{detail} · saved {format_cost(saved)}"
        return fields([
            ("", min(4, width), None, "left"),
            ("cache", min(38, max(0, width - 4)), PALETTE.text_dim, "left"),
            (detail, max(0, width - 42), PALETTE.ok, "left"),
        ], fill=width)

    def _turns_row(self, width: int) -> Text | None:
        """How many round trips the session took, or nothing when untracked.

        Turn count is a cost term of its own -- a model that finishes in twelve
        rounds beats one grinding through thirty at any per-token price. Only
        providers whose rounds were actually recorded appear: a provider that
        answered took at least one round, so a zero here means "not tracked",
        and printing it as a real 0 would be a fabricated measurement.
        """
        known = [
            (name, int(values.get("rounds") or 0))
            for name, values in self._usage.items()
            if int(values.get("rounds") or 0) > 0
        ]
        if not known:
            return None
        total = sum(rounds for _, rounds in known)
        detail = f"{total} round trip{'' if total == 1 else 's'}"
        if len(known) > 1:
            detail = f"{detail} · " + " · ".join(
                f"{name} {rounds}" for name, rounds in known
            )
        return fields([
            ("", min(4, width), None, "left"),
            ("turns", min(38, max(0, width - 4)), PALETTE.text_dim, "left"),
            (detail, max(0, width - 42), PALETTE.text, "left"),
        ], fill=width)

    def _total_rule(self, width: int) -> Text:
        return fitted(" " * min(20, width) + "─" * max(0, min(64, width - 20)), width, style=PALETTE.rule)

    def _total_row(self, width: int, input_tokens: int, output_tokens: int) -> Text:
        return fields([
            ("", min(4, width), None, "left"),
            ("total", min(38, max(0, width - 4)), f"bold {PALETTE.bright}", "left"),
            (_fmt(input_tokens), min(14, max(0, width - 42)), f"bold {PALETTE.bright}", "right"),
            (_fmt(output_tokens), min(14, max(0, width - 56)), f"bold {PALETTE.bright}", "right"),
            (
                _money(self._display_cost, self._total_source),
                min(14, max(0, width - 70)),
                f"bold {PALETTE.accent}",
                "right",
            ),
            ("", max(0, width - 84), None, "left"),
        ], fill=width)
