"""Where a cost figure came from.

Kept as a dependency-free leaf so the ledger and the budget can label a figure
without importing the pricing table (which pulls in the provider package).

Two gateways now serve the same model chain: OpenRouter reports an authoritative
``usage.cost``, the Vercel gateway usually does not. A run's total is therefore a
blend of receipts and rate-table arithmetic, and recording only the number lets
an estimate pass for a measurement. Every cost that Cascade records carries one
of these four labels instead.
"""

from __future__ import annotations

from typing import Literal

REPORTED = "reported"    # the provider billed us this amount
ESTIMATED = "estimated"  # we priced the tokens from the rate table
FREE = "free"            # a keyless, self-hosted lane: no marginal price
UNKNOWN = "unknown"      # no rate for that model -- the cost is None, not zero

CostSource = Literal["reported", "estimated", "free", "unknown"]

# Increasing uncertainty. Merging keeps the weaker claim, so a total is only as
# trustworthy as its least trustworthy part.
_SOURCE_ORDER: tuple[str, ...] = (FREE, REPORTED, ESTIMATED, UNKNOWN)


def merge_cost_source(current: str, incoming: str) -> str:
    """Combine two provenances, keeping the weaker claim of the two."""
    if not current:
        return incoming
    if not incoming:
        return current
    return max(
        (current, incoming),
        key=lambda source: (
            _SOURCE_ORDER.index(source) if source in _SOURCE_ORDER
            else len(_SOURCE_ORDER)
        ),
    )


def is_measured(source: str) -> bool:
    """True only when the figure was measured rather than computed by us."""
    return source in (REPORTED, FREE)


def estimated_part(cost: float | None, source: str) -> float:
    """How much of *cost* is arithmetic rather than a measured figure."""
    if cost is None or is_measured(source):
        return 0.0
    return float(cost)


def total_cost_source(cost: float | None, estimated: float) -> str:
    """Provenance of an accumulated total, given its estimated portion."""
    if cost is None:
        return UNKNOWN
    return ESTIMATED if estimated > 0 else REPORTED


def format_ledger_cost(cost: float, estimated: float) -> str:
    """A run's cost as text, marked when any of it was priced from the table."""
    amount = float(cost or 0.0)
    if is_measured(total_cost_source(amount, float(estimated or 0.0))):
        return f"{amount:.6f}"
    return f"~{amount:.6f} est."
