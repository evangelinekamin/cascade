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

from ..context.cost_source import (
    ESTIMATED,
    SUBSCRIPTION,
    format_money,
    merge_cost_source,
)
from ..models import display_name
from ..theme import PALETTE, PROVIDER_ORDER, family_tint, get_provider_tint
from ..ui.ledger import fields, fitted, section_rule, stack
from ..widgets.odometer import OdometerCounter


def _money(cost: float, source: str, subscription: bool = False) -> str:
    """A cost cell in the one money notation the whole product uses.

    The source is passed through exactly as recorded, empty included: what an
    unlabelled figure means is format_money's single rule, and deciding it
    twice here is how the same zero came to print as "$0.00" on the total and
    "~$0.00" on the row two lines above it.
    """
    return format_money(cost, source, subscription=subscription)


# The receipt's columns, in the order they give way. The three figures are why
# the table exists, so they are allocated first and only shrink to a floor; the
# lane is a dim secondary label and is the first thing shed. Laying the columns
# out from the LEFT instead is what let an 80-column terminal keep "openrouter"
# and lose "$1.25" (Tufte pp.56-57).
_NUM_IDEAL, _NUM_FLOOR = 14, 8
_MODEL_IDEAL, _MODEL_FLOOR = 14, 8
_LANE_IDEAL = 22


def _columns(width: int) -> tuple[int, int, int, int, int, int]:
    """``(indent, bar, model, lane, figure, pad)`` for a receipt of *width*.

    One plan shared by the rows, the column headings and the total, so the
    three of them cannot drift apart at any width.
    """
    indent = min(4, max(0, width))
    bar = min(2, max(0, width - indent))
    body = max(0, width - indent - bar)
    lane = max(0, min(_LANE_IDEAL, body - _MODEL_IDEAL - 3 * _NUM_IDEAL))
    room = body - lane
    figure = max(_NUM_FLOOR, min(_NUM_IDEAL, (room - _MODEL_IDEAL) // 3))
    model = max(_MODEL_FLOOR, min(_MODEL_IDEAL, room - 3 * figure))
    pad = max(0, body - lane - model - 3 * figure)
    return indent, bar, model, lane, figure, pad


def _row_tint(lane: str, model: str) -> str:
    """The row's identity hue: the model's family, or the lane when unnamed.

    A row whose model was never recorded still belongs to a gateway, and the
    unconfigured grey would say it belonged to nothing.
    """
    return family_tint(model) if model else get_provider_tint(lane)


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
        rows: list[dict] | None = None,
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
            rows=rows,
            routes=routes,
            worktree=worktree,
            apply_command=apply_command,
        )
        self._hint_timer = None

    def compose(self) -> ComposeResult:
        yield SessionReceipt(**self._receipt_args)
        # The split-flap send-off: the session's whole token count rolling up
        # under the receipt.
        yield OdometerCounter(
            target_value=sum(self._receipt_args["tokens"].values()),
        )

    def on_mount(self) -> None:
        # The hint has to track motion the receipt cannot see: the odometer
        # runs about four times as long as the cost roll, and a hint that
        # promised a skip after everything had settled would be a lie in the
        # other direction. Polling ends the moment nothing is moving, so a
        # still screen carries no timer (Carbon motion pp.57-59).
        self._sync_skip_hint()
        self._hint_timer = self.set_interval(1 / 15, self._sync_skip_hint)

    def _sync_skip_hint(self) -> None:
        receipt = self.query_one(SessionReceipt)
        moving = receipt.animating or self.query_one(OdometerCounter).animating
        receipt.set_skip_hint(moving)
        if not moving and self._hint_timer is not None:
            self._hint_timer.stop()
            self._hint_timer = None

    def on_key(self, event) -> None:
        receipt = self.query_one(SessionReceipt)
        odometer = self.query_one(OdometerCounter)
        if receipt.animating or odometer.animating:
            receipt.skip_animation()
            odometer.skip_animation()
            self._sync_skip_hint()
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
        rows: list[dict] | None = None,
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
        # One row per (lane, model) when the session offered them; otherwise
        # one per lane, the older shape. Two models on one gateway are two
        # participants and two rows -- collapsing them named the row after
        # whichever spoke last, which is a caption on the wrong picture.
        self._rows = list(rows) if rows is not None else [
            dict(values, lane=name, model=str(values.get("model") or ""))
            for name in PROVIDER_ORDER
            for values in (self._usage.get(name),)
            if values
        ]
        self._target_cost = sum(float(row.get("cost") or 0.0) for row in self._rows)
        # A total is only a receipt when every figure in it was measured. One
        # rate-table estimate anywhere marks the whole column, because showing
        # arithmetic as a receipt is the precise failure this row must avoid.
        # A total covers the metered work only. Subscription lanes are real
        # usage with no per-token bill, so they are disclosed alongside the
        # figure (a trailing "+") rather than added into it or allowed to drag
        # the whole column down to "unknown".
        self._has_subscription = any(
            str(row.get("cost_source") or "") == SUBSCRIPTION for row in self._rows
        )
        self._total_source = ""
        for row in self._rows:
            source = str(row.get("cost_source") or ESTIMATED)
            # A subscription row is counted even at zero: its zero is "not
            # metered", not "nothing happened", and a session made entirely of
            # subscription work must read "incl." rather than "$0.00".
            if float(row.get("cost") or 0.0) or source == SUBSCRIPTION:
                self._total_source = merge_cost_source(self._total_source, source)
        self._display_cost = 0.0
        self._animation_started = 0.0
        self._timer = None
        # Set by the screen, the only place that can see every moving part of
        # the receipt at once.
        self._skips_first_key = False

    @property
    def animating(self) -> bool:
        return self._timer is not None

    def _hint_text(self) -> str:
        """What the next key actually does.

        While anything is still moving the first key only lands the animation,
        so "any key to close" named the wrong outcome and the second press --
        the one that closed -- read as the screen ignoring the first
        (Carbon motion pp.57-59: motion must not gate input).
        """
        return (
            "any key skips · again to close"
            if self._skips_first_key
            else "any key to close"
        )

    def set_skip_hint(self, skipping: bool) -> None:
        """Record whether a key would skip motion rather than close."""
        if skipping == self._skips_first_key:
            return
        self._skips_first_key = skipping
        self.refresh()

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
        for row in self._rows:
            total_in += int(row.get("input") or 0)
            total_out += int(row.get("output") or 0)
            rows.append(self._model_row(width, row))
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
        rows.extend([
            Text(),
            fitted(
                f"    saved to history · {self._hint_text()}",
                width,
                style=PALETTE.faint,
            ),
        ])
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
            (
                value,
                min(28, max(0, width - 20)),
                # A session id is what a later /resume is typed from: quieter
                # than the figures around it, never below the readable floor.
                PALETTE.muted if label == "session" else PALETTE.text,
                "left",
            ),
            (tail, max(0, width - 48), PALETTE.accent if action else PALETTE.text_dim, "left"),
        ], fill=width)

    def _model_row(self, width: int, row: dict) -> Text:
        """One participant's line: its model named, its lane beside it."""
        return self._provider_row(
            width,
            str(row.get("lane") or ""),
            str(row.get("model") or ""),
            int(row.get("input") or 0),
            int(row.get("output") or 0),
            float(row.get("cost") or 0.0),
            str(row.get("cost_source") or ""),
        )

    def _provider_row(
        self,
        width: int,
        name: str,
        model: str,
        input_tokens: int,
        output_tokens: int,
        cost: float,
        cost_source: str = "",
    ) -> Text:
        # The tint follows the MODEL's family, not the billing lane: two
        # models on one gateway are two participants, and one hue for both
        # would say they were the same thing.
        indent, bar, model_w, lane_w, figure, pad = _columns(width)
        return fields([
            ("", indent, None, "left"),
            ("▌", bar, _row_tint(name, model), "left"),
            (display_name(model, model_w) or "—", model_w, PALETTE.text, "left"),
            (name, lane_w, PALETTE.text_dim, "left"),
            (_fmt(input_tokens), figure, PALETTE.text, "right"),
            (_fmt(output_tokens), figure, PALETTE.text, "right"),
            (_money(cost, cost_source), figure, PALETTE.text, "right"),
            ("", pad, None, "left"),
        ], fill=width)

    def _column_labels(self, width: int) -> Text:
        indent, bar, model_w, lane_w, figure, pad = _columns(width)
        return fields([
            ("", indent + bar + model_w + lane_w, None, "left"),
            ("in", figure, PALETTE.faint, "right"),
            ("out", figure, PALETTE.faint, "right"),
            ("cost", figure, PALETTE.faint, "right"),
            ("", pad, None, "left"),
        ], fill=width)

    def _cache_row(self, width: int) -> Text | None:
        """What caching actually saved -- the line that explains a big number.

        A session can read millions of prompt tokens and cost very little,
        because a cache read bills at a fraction of a fresh one. Without this
        row the token total reads as alarming and means nothing.
        """
        from ..context.pricing import format_cost, full_price_cost
        from ..providers.usage import Usage

        cached = sum(int(u.get("cache_read") or 0) for u in self._rows)
        if cached <= 0:
            return None
        prompt_total = sum(int(u.get("input") or 0) for u in self._rows)
        if prompt_total <= 0:
            return None

        uncached_total = 0.0
        priced = False
        for values in self._rows:
            name = str(values.get("lane") or "")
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
            (
                display_name(str(values.get("model") or ""))
                or str(values.get("lane") or ""),
                int(values.get("rounds") or 0),
            )
            for values in self._rows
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
        indent, bar, model_w, lane_w, figure, pad = _columns(width)
        return fields([
            ("", indent, None, "left"),
            ("total", bar + model_w + lane_w, f"bold {PALETTE.bright}", "left"),
            (_fmt(input_tokens), figure, f"bold {PALETTE.bright}", "right"),
            (_fmt(output_tokens), figure, f"bold {PALETTE.bright}", "right"),
            (
                _money(
                    self._display_cost, self._total_source, self._has_subscription,
                ),
                figure,
                f"bold {PALETTE.accent}",
                "right",
            ),
            ("", pad, None, "left"),
        ], fill=width)
