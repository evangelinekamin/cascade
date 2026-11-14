"""Where a cost figure came from, and how to write it down.

Kept as a dependency-free leaf so the ledger and the budget can label a figure
without importing the pricing table (which pulls in the provider package).

Two gateways now serve the same model chain: OpenRouter reports an authoritative
``usage.cost``, the Vercel gateway usually does not. A run's total is therefore a
blend of receipts and rate-table arithmetic, and recording only the number lets
an estimate pass for a measurement. Every cost that Cascade records carries one
of these five labels instead.

The fifth label is the one that was missing and costing money. The Claude lane
proxies through an OAuth CLI on a subscription: no rate, no receipt. That is not
"unknown cost", it is "not metered per token" -- but it resolved to UNKNOWN and
rendered as "$0.00", a lie in the direction that hides real usage.

``format_money`` is the single formatter every surface calls, so the qualifier
travels in the number's own ink rather than in a separate legend (Tufte,
*Visual Display* pp.148-152), and so two figures on two screens are always in
the same unit and the same notation (Universal Principles, Comparison,
pp.1992-1993).
"""

from __future__ import annotations

import math
from typing import Literal

REPORTED = "reported"          # the provider billed us this amount
ESTIMATED = "estimated"        # we priced the tokens from the rate table
FREE = "free"                  # a keyless, self-hosted lane: no marginal price
SUBSCRIPTION = "subscription"  # a flat-rate proxy lane: real usage, no per-token bill
UNKNOWN = "unknown"            # no rate for that model -- the cost is None, not zero

CostSource = Literal["reported", "estimated", "free", "subscription", "unknown"]

# Increasing uncertainty. Merging keeps the weaker claim, so a total is only as
# trustworthy as its least trustworthy part. SUBSCRIPTION is deliberately not
# on this scale -- see merge_cost_source.
_SOURCE_ORDER: tuple[str, ...] = (FREE, REPORTED, ESTIMATED, UNKNOWN)

# What a figure looks like when there is no figure. An em dash, never "$0.00":
# the whole point of the vocabulary is that absence must not read as zero.
NO_FIGURE = "—"
# A subscription lane's own ink. Short enough for a ten-cell status field.
SUBSCRIPTION_LABEL = "incl."
# Below this, three significant figures would render as a row of zeroes.
_SMALLEST_SHOWN = 0.000001


def merge_cost_source(current: str, incoming: str) -> str:
    """Combine two provenances, keeping the weaker claim of the two.

    SUBSCRIPTION is the exception, and the rule is: **a dollar total covers the
    metered part only.** A run that mixes subscription work with metered work
    has a real dollar figure for the metered half, and folding the subscription
    half in would either invent dollars nobody was billed or drag the whole
    total down to "unknown". So SUBSCRIPTION steps aside for whatever priced the
    metered part, and its presence is disclosed alongside the figure instead --
    ``format_money(..., subscription=True)`` marks it in the number's own ink.
    A total with nothing but subscription work stays SUBSCRIPTION.
    """
    if not current:
        return incoming
    if not incoming:
        return current
    if current == SUBSCRIPTION:
        return incoming
    if incoming == SUBSCRIPTION:
        return current
    return max(
        (current, incoming),
        key=lambda source: (
            _SOURCE_ORDER.index(source) if source in _SOURCE_ORDER
            else len(_SOURCE_ORDER)
        ),
    )


def is_measured(source: str) -> bool:
    """True only when the figure was measured rather than computed by us.

    A subscription is not a measurement of dollars: it is a statement that no
    dollars were metered, which is a different claim from FREE's measured zero.
    """
    return source in (REPORTED, FREE)


def is_subscription(source: str) -> bool:
    """True when this spend rode on a flat-rate lane rather than a meter."""
    return source == SUBSCRIPTION


def estimated_part(cost: float | None, source: str) -> float:
    """How much of *cost* is arithmetic rather than a measured figure."""
    if cost is None or is_measured(source) or is_subscription(source):
        return 0.0
    return float(cost)


def total_cost_source(
    cost: float | None, estimated: float, subscription: bool = False
) -> str:
    """Provenance of an accumulated total, given its estimated portion.

    *subscription* says that subscription work contributed to the total. It only
    decides the label when nothing was metered; a real metered figure keeps its
    own provenance, per the merge rule.
    """
    if cost is None:
        return SUBSCRIPTION if subscription else UNKNOWN
    return ESTIMATED if estimated > 0 else REPORTED


def _decimals(cost: float) -> int:
    """Places that keep three significant figures, floored at cents.

    Under a dollar a cheap turn must stay visible rather than rounding to
    $0.00, so the places follow the magnitude: $0.004, $0.041, $0.41, $3.41.
    Above ten dollars the third figure is noise and two decimals read faster.
    """
    exponent = math.floor(math.log10(cost))
    return min(6, max(2, 2 - exponent))


def _fixed(cost: float, decimals: int, grouped: bool = True) -> str:
    """*cost* at *decimals* places, trailing zeroes trimmed back to cents."""
    text = f"{cost:,.{decimals}f}" if grouped else f"{cost:.{decimals}f}"
    if decimals <= 2:
        return text
    whole, _, fraction = text.partition(".")
    fraction = fraction.rstrip("0").ljust(2, "0")
    return f"{whole}.{fraction}"


def _amount(cost: float, grouped: bool = True) -> str:
    """The bare dollar text for a positive *cost*."""
    return _fixed(cost, _decimals(cost), grouped=grouped)


def _decorate(amount: str, source: str, subscription: bool, marker: str = "") -> str:
    """Wrap a bare amount in the qualifiers that make it honest.

    *marker* sits between the estimate tilde and the currency symbol, for the
    "less than" floors: the symbol stays glued to the digits it qualifies.
    """
    prefix = "~" if source == ESTIMATED else ""
    # A trailing plus reads "this much metered, and subscription usage on top
    # that was never billed per token" -- disclosed, not added in.
    suffix = "+" if subscription else ""
    return f"{prefix}{marker}${amount}{suffix}"


def _finite(cost: float | None) -> float | None:
    """*cost* as a usable number, or None when it is absent or degenerate.

    A NaN or an infinity is not a smaller figure than another: it is the
    absence of one, and the arithmetic below (log10) would raise on it. The
    vocabulary already has a spelling for "no figure", so use it.
    """
    if cost is None:
        return None
    amount = float(cost)
    return amount if math.isfinite(amount) else None


def _render(cost: float | None, source: str, subscription: bool) -> str:
    """The natural-width rendering, before any fixed-cell fitting."""
    cost = _finite(cost)
    if source == FREE:
        # A free lane beside subscription work still discloses the second
        # lane: "$0+" says no marginal price AND usage that was never metered.
        return _decorate("0", source, subscription)
    if source == SUBSCRIPTION or (cost is None and subscription):
        return SUBSCRIPTION_LABEL
    if source == UNKNOWN or cost is None:
        return NO_FIGURE
    amount = float(cost)
    if amount <= 0:
        return _decorate("0.00", source, subscription)
    if amount < _SMALLEST_SHOWN:
        floor = _fixed(_SMALLEST_SHOWN, 6, grouped=False)
        return _decorate(floor, source, subscription, marker="<")
    return _decorate(_amount(amount), source, subscription)


def _narrower(cost: float | None, source: str, subscription: bool):
    """Progressively shorter renderings of the same figure, widest first.

    Precision goes before magnitude: a fixed cell drops digits from the right,
    never the leading ones that say how much money this is.
    """
    amount = _finite(cost)
    if amount is None or source in (FREE, SUBSCRIPTION, UNKNOWN):
        return
    if amount <= 0:
        return
    yield _decorate(_amount(amount, grouped=False), source, subscription)
    if amount >= 1:
        yield _decorate(f"{amount:.0f}", source, subscription)
    elif amount >= 0.005:
        # Cents before the floor: skipping this step rounded a real ten cents
        # down to "<$0.01", an error of ten times in the direction that hides
        # spend -- the precise failure this module exists to prevent.
        yield _decorate(f"{amount:.2f}", source, subscription)
    else:
        yield _decorate("0.01", source, subscription, marker="<")


def format_money(
    cost: float | None,
    source: str,
    *,
    subscription: bool = False,
    width: int | None = None,
) -> str:
    """The one money rendering, with its provenance in its own ink.

    REPORTED ``$0.28``, ESTIMATED ``~$0.28``, SUBSCRIPTION ``incl.``,
    FREE ``$0``, UNKNOWN ``—``. A missing figure is a dash whatever the label
    claims: nothing here ever renders an absent cost as a dollar amount.

    *width* right-aligns the result in a fixed cell, shedding precision (then
    falling back to ``<$0.01``) rather than overflowing. If even the shortest
    form does not fit, the figure is returned intact rather than truncated --
    a clipped number is worse than a wide one.
    """
    # An unlabelled figure is arithmetic until something says otherwise: a
    # real amount must not be discarded for want of a label, and an absent or
    # zero one has nothing to qualify, so it stays the dash.
    source = source or (ESTIMATED if cost else UNKNOWN)
    text = _render(cost, source, subscription)
    if width is None:
        return text
    for candidate in (text, *_narrower(cost, source, subscription)):
        if len(candidate) <= width:
            return candidate.rjust(width)
    return text


def format_ledger_cost(cost: float, estimated: float) -> str:
    """A run's cost as text, marked when any of it was priced from the table.

    Six fixed decimals and no currency symbol: this one feeds the /status and
    ledger rows, where costs are compared column-wise and a ragged decimal
    point would defeat the comparison. Everything a human reads in prose goes
    through ``format_money`` instead.
    """
    amount = float(cost or 0.0)
    if is_measured(total_cost_source(amount, float(estimated or 0.0))):
        return f"{amount:.6f}"
    return f"~{amount:.6f} est."
