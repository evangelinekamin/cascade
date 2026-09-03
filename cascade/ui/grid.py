"""The shared 140-cell ledger grid used by every Cascade screen."""

from __future__ import annotations

from dataclasses import dataclass


GUTTER = 9
SPINE = 3
PROSE = 96
MARGIN = 32
TOTAL = GUTTER + SPINE + PROSE + MARGIN


@dataclass(frozen=True)
class Grid:
    gutter: int
    spine: int
    prose: int
    margin: int

    @property
    def total(self) -> int:
        return self.gutter + self.spine + self.prose + self.margin


def fit(width: int) -> Grid:
    """Fit the ledger without wrapping load-bearing rows.

    At full width, surplus cells grow prose up to 110. Between 100 and 139 the
    right margin shrinks to 24 before prose yields. Below 100 the margin drops,
    the gutter becomes seven cells, and prose receives everything remaining.
    """
    width = max(1, int(width))
    if width >= TOTAL:
        prose = min(110, PROSE + width - TOTAL)
        return Grid(GUTTER, SPINE, prose, MARGIN)
    if width >= 100:
        margin = max(24, MARGIN - (TOTAL - width))
        prose = max(1, width - GUTTER - SPINE - margin)
        return Grid(GUTTER, SPINE, prose, margin)
    gutter = min(7, max(0, width - SPINE - 1))
    prose = max(1, width - gutter - SPINE)
    return Grid(gutter, SPINE, prose, 0)


def lead(width: int) -> int:
    """Cells before the prose column: the ledger's gutter plus its spine.

    Anything that stacks on the transcript -- a composer, a menu, a mode
    strip -- starts its text here, because the column belongs to the page and
    not to the widget occupying it.
    """
    grid = fit(width)
    return min(width, grid.gutter + grid.spine)
