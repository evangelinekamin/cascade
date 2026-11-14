"""Cell-aware rendering helpers for Cascade's shared terminal ledger.

Every dense screen is built from the same gutter, spine, prose, and optional
margin columns.  Keeping the padding and clipping here avoids the subtle drift
that appears when individual widgets use ``len`` (which is wrong for wide
terminal glyphs) or invent their own responsive breakpoints.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

from rich.cells import cell_len
from rich.text import Text

from ..theme import PALETTE
from .grid import fit


def fitted(
    value: str | Text,
    width: int,
    *,
    style: str | None = None,
    align: str = "left",
    ellipsis: bool = True,
) -> Text:
    """Return *value* clipped and padded to exactly *width* terminal cells."""
    if width <= 0:
        return Text()
    out = value.copy() if isinstance(value, Text) else Text(str(value), style=style)
    if isinstance(value, Text) and style:
        out.stylize(style)
    if cell_len(out.plain) > width:
        out.truncate(width, overflow="ellipsis" if ellipsis else "crop")
    padding = max(0, width - cell_len(out.plain))
    if align == "right":
        out = Text(" " * padding) + out
    elif align == "center":
        left = padding // 2
        out = Text(" " * left) + out + Text(" " * (padding - left))
    else:
        out.append(" " * padding)
    return out


def fields(
    values: Sequence[tuple[str | Text, int, str | None, str]],
    *,
    fill: int = 0,
) -> Text:
    """Render fixed fields described by ``(value, width, style, align)``."""
    out = Text()
    for value, width, style, align in values:
        out.append_text(fitted(value, width, style=style, align=align))
    if fill:
        return fitted(out, fill, ellipsis=False)
    return out


def ledger_row(
    width: int,
    *,
    who: str | Text = "",
    prose: str | Text = "",
    margin: str | Text = "",
    who_style: str | None = None,
    prose_style: str | None = None,
    margin_style: str | None = None,
    spine: bool = True,
) -> Text:
    """Render one responsive ledger row at exactly *width* cells."""
    grid = fit(width)
    out = Text()
    out.append_text(fitted(who, grid.gutter, style=who_style, align="right"))
    out.append_text(
        fitted(" │ " if spine else "", grid.spine, style=PALETTE.rule)
    )
    out.append_text(fitted(prose, grid.prose, style=prose_style))
    out.append_text(
        fitted(margin, grid.margin, style=margin_style, align="right")
    )
    return fitted(out, width, ellipsis=False)


def section_rule(
    label: str,
    width: int,
    *,
    hint: str = "",
    indent: int = 0,
) -> Text:
    """Render a label followed by a hairline and an optional right hint."""
    label_text = f"{' ' * indent}{label} "
    hint_text = f" {hint}" if hint else ""
    rule_width = max(1, width - cell_len(label_text) - cell_len(hint_text))
    out = Text(label_text, style=PALETTE.text_dim)
    out.append("─" * rule_width, style=PALETTE.rule)
    if hint_text:
        out.append(hint_text, style=PALETTE.faint)
    return fitted(out, width, ellipsis=False)


def stack(lines: Iterable[Text]) -> Text:
    """Join styled rows without adding a trailing newline."""
    out = Text()
    for index, line in enumerate(lines):
        if index:
            out.append("\n")
        out.append_text(line)
    return out
