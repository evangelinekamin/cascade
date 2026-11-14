"""Fenced code as ledger rows, and the syntax helpers the blocks share.

A fence used to be a rounded Panel: two rows and four columns of furniture
whose border sat at 1.21:1 against the background, so it cost ink without
carrying signal (Tufte pp.93-97; Bringhurst pp.70-72 asks a table for the
minimum of rules and boxes). It now renders the way DiffBlock renders a hunk
-- a header row, then one spined row per source line -- so code lands in the
same column wherever it appears.
"""

from __future__ import annotations

from pygments.styles.native import NativeStyle
from pygments.token import Comment, Error
from rich.style import Style
from rich.syntax import PygmentsSyntaxTheme, Syntax
from rich.text import Text
from textual.widgets import Static

from ..theme import PALETTE
from ..ui.grid import PROSE, fit
from ..ui.ledger import fields, ledger_row, stack


class LedgerSyntaxStyle(NativeStyle):
    """Native, with the two tokens it paints too dark to read raised.

    The theme ships assuming its own near-black backdrop AND a lighter
    background behind its error token. The ledger takes neither: rows sit on
    PALETTE.surface and _ink_only drops every token background, which left
    native's error red at 2.3:1 -- below the 4.5:1 the rest of the palette is
    held to (WCAG 2.2 SC 1.4.3). The ledger already owns a red that means
    error, so the token borrows it; the special comment keeps native's hue at
    the lightness native itself uses for its other reds.
    """

    styles = {
        **NativeStyle.styles,
        Error: PALETTE.err,
        Comment.Special: "bold #ff3a3a",
    }


# One theme for every highlighted body in the transcript. Two palettes in one
# page is two highlighting techniques where one will do (Universal Principles
# pp.77-78), and the write block used to reach for a second.
SYNTAX_THEME = PygmentsSyntaxTheme(LedgerSyntaxStyle)

# The line-number field, shared with DiffBlock so the code cell of a write, a
# fence and a diff all begin at the same column.
NUMBER_FIELD = 7


def _ink_only(style: Style) -> Style:
    """Drop a token's background so the ledger owns every row's fill.

    Pygments themes ship a background with each token. Left in place it paints
    the theme's own dark rectangle behind the code cell, a hair off the ledger
    surface, which reads as a second panel drawn in the one place a panel was
    just removed.
    """
    return Style(
        color=style.color,
        bold=style.bold,
        italic=style.italic,
        underline=style.underline,
    )


def syntax_lines(code: str, language: str) -> list[Text]:
    """Highlight *code* and return one Text per source line.

    A trailing newline ends the last line rather than beginning another, which
    is what made a seven-line file number itself one through eight.
    """
    source = (code or "").rstrip("\n")
    if not source:
        return []
    highlighted = Syntax(source, language or "text", theme=SYNTAX_THEME).highlight(source)
    lines: list[Text] = []
    for line in highlighted.split("\n"):
        plain = Text(line.plain)
        for span in line.spans:
            plain.stylize(_ink_only(span.style), span.start, span.end)
        lines.append(plain)
    return lines


def code_prose(prose_width: int, lines: list[Text]) -> list[Text]:
    """Render highlighted *lines* as prose-column payloads, one per line.

    Numbers are right-aligned in the same fixed field DiffBlock uses, and an
    over-long line is clipped with a visible ellipsis rather than cut away in
    silence. This is the half of a code body that carries data; whether it
    also gets a gutter and a spine is the caller's business, because a block
    mounted inside a message already sits inside somebody else's.
    """
    code_width = max(0, prose_width - NUMBER_FIELD)
    return [
        fields([
            (f"{number:>4}  ", NUMBER_FIELD, PALETTE.muted, "right"),
            (line, code_width, None, "left"),
        ], fill=prose_width)
        for number, line in enumerate(lines, start=1)
    ]


def code_rows(width: int, lines: list[Text]) -> Text:
    """Render *lines* as full ledger rows for a block that owns the width.

    The rows are joined without a leading or trailing break, so the caller
    decides where the body starts. Owning that break here was what put a bare,
    unspined row between a write block's header and its first line.
    """
    grid = fit(width)
    return stack([
        ledger_row(width, prose=prose)
        for prose in code_prose(grid.prose, lines)
    ])


class CodeBlock(Static):
    """A fenced code body rendered as borderless rows in the prose column.

    A fence is mounted inside a message's prose column, never on the
    transcript, so it renders prose and nothing else. Rendering a full ledger
    row here painted a second gutter and a second spine inside the message's
    own, and pushed the code cell ten cells right of the write and diff blocks
    it is supposed to line up with.
    """

    DEFAULT_CSS = """
    CodeBlock {
        height: auto;
        width: 100%;
        /* No vertical margin: the model already emits a blank line either
           side of a fence, so a margin here bought a second empty row above
           and below every block. The block's first and last rows are ledger
           rows and space themselves. */
        margin: 0;
    }
    """

    def __init__(
        self,
        code: str,
        language: str = "text",
        provider: str = "kimi",
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self._code = code
        self._language = language
        # Kept for the caller's sake: the lane tint is no longer spent on a
        # fence title, because the theme reserves it for lane identity.
        self._provider = provider

    def render(self) -> Text:
        # The widget's own width IS the prose column: it is mounted into one.
        # The fallback is the wide ledger's prose, not the whole ledger.
        width = max(1, self.size.width or PROSE)
        lines = syntax_lines(self._code, self._language)
        count = f"{len(lines)} lines" if lines else ""
        header = fields([
            ((self._language or "text").lower(),
             max(0, width - len(count)), PALETTE.text_dim, "left"),
            (count, len(count), PALETTE.muted, "right"),
        ], fill=width)
        rows = [header]
        for prose in code_prose(width, lines):
            prose.stylize(f"on {PALETTE.surface}")
            rows.append(prose)
        return stack(rows)
