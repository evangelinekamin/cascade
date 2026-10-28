"""Borderless ledger-native file edit and write renderers."""

from __future__ import annotations

from rich.text import Text
from textual import events
from textual.widgets import Static

from ..theme import PALETTE
from ..ui.grid import fit
from ..ui.ledger import fields, ledger_row
from .code_block import NUMBER_FIELD, code_rows, syntax_lines


def _fold_context(
    lines: list[tuple[int, str, str]],
    context: int = 3,
) -> list[tuple[int, str, str]]:
    """Fold long unchanged runs while preserving every changed line."""
    folded: list[tuple[int, str, str]] = []
    index = 0
    while index < len(lines):
        if lines[index][1] != " ":
            folded.append(lines[index])
            index += 1
            continue
        end = index
        while end < len(lines) and lines[end][1] == " ":
            end += 1
        run = lines[index:end]
        if len(run) > context * 2 + 1:
            folded.extend(run[:context])
            folded.append((0, "fold", f"{len(run) - context * 2} unchanged"))
            folded.extend(run[-context:])
        else:
            folded.extend(run)
        index = end
    return folded


class DiffBlock(Static):
    """An inline diff with stable code alignment and no enclosing panel."""

    DEFAULT_CSS = """
    DiffBlock {
        height: auto;
        width: 100%;
        /* See CodeBlock: the surrounding blank rows already exist in the
           prose, so the block spaces itself with its own header row. */
        margin: 0;
    }
    """

    def __init__(
        self,
        file_path: str,
        diff_lines: list[tuple[int, str, str]],
        lines_changed: int = 0,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self._file_path = file_path
        self._diff_lines = diff_lines
        self._lines_changed = lines_changed

    def render(self) -> Text:
        width = max(1, self.size.width or 140)
        grid = fit(width)
        additions = sum(1 for _, op, _ in self._diff_lines if op == "+")
        deletions = sum(1 for _, op, _ in self._diff_lines if op == "-")
        header = Text()
        header.append("edit  ", style=PALETTE.warn)
        header.append(self._file_path, style=PALETTE.bright)
        header.append(
            f"   +{additions} −{deletions} · {max(1, self._hunk_count())} hunk",
            style=PALETTE.text_dim,
        )
        out = ledger_row(
            width,
            prose=header,
            margin="↵ open in $EDITOR",
            margin_style=PALETTE.faint,
        )
        code_width = max(0, grid.prose - NUMBER_FIELD)
        for line_no, op, source in _fold_context(self._diff_lines):
            out.append("\n")
            if op == "fold":
                # The leader is non-text ink and stays in ghost; the count is
                # data, so it sits at the quietest readable tier rather than
                # at 1.8:1 where it cannot be read at all (WCAG 2.2 SC 1.4.3).
                fold = Text()
                fold.append("┄ ", style=PALETTE.ghost)
                fold.append(source, style=PALETTE.muted)
                prose = fields([
                    ("", NUMBER_FIELD, None, "left"),
                    (fold, code_width, None, "left"),
                ], fill=grid.prose)
                out.append_text(ledger_row(width, prose=prose))
                continue
            sign = op if op in {"+", "-"} else " "
            number_style = PALETTE.ok if op == "+" else (
                PALETTE.err if op == "-" else PALETTE.muted
            )
            code_style = PALETTE.ok if op == "+" else (
                PALETTE.err if op == "-" else PALETTE.text_dim
            )
            prose = fields([
                (f"{line_no:>4} {sign}", NUMBER_FIELD, number_style, "right"),
                (source, code_width, code_style, "left"),
            ], fill=grid.prose)
            row = ledger_row(width, prose=prose)
            if op == "+":
                row.stylize(f"on {PALETTE.diff_add_bg}")
            elif op == "-":
                row.stylize(f"on {PALETTE.diff_del_bg}")
            out.append_text(row)
        return out

    def _hunk_count(self) -> int:
        count = 0
        inside = False
        for _, op, _ in self._diff_lines:
            changed = op in {"+", "-"}
            if changed and not inside:
                count += 1
            inside = changed
        return count


# A write longer than _WRITE_COLLAPSE_OVER lines shows its first _WRITE_HEAD
# and a row saying how much more there is; a click shows the rest. Writes of a
# few hundred lines printed whole buried the turn's prose under them, and
# hiding a handful of lines behind a click saves nothing, so short ones stay.
_WRITE_HEAD = 12
_WRITE_COLLAPSE_OVER = 16


class WriteBlock(Static):
    """A written file rendered as numbered ledger rows, like a diff hunk.

    The body used to be a full-width Rich Syntax sitting outside the grid in a
    second syntax theme, so one transcript carried two code palettes and a
    code column that started nowhere near the diff's.
    """

    DEFAULT_CSS = """
    WriteBlock {
        height: auto;
        width: 100%;
        margin: 0;
    }
    """

    def __init__(self, file_path: str, code: str, language: str = "text", **kwargs) -> None:
        super().__init__(**kwargs)
        self._file_path = file_path
        self._code = code
        self._language = language
        self._expanded = False

    def on_click(self, event: events.Click) -> None:
        event.stop()
        self._expanded = not self._expanded
        self.refresh(layout=True)

    def render(self) -> Text:
        width = max(1, self.size.width or 140)
        lines = syntax_lines(self._code, self._language)
        header = Text()
        header.append("write  ", style=PALETTE.warn)
        header.append(self._file_path, style=PALETTE.bright)
        out = ledger_row(
            width,
            prose=header,
            margin=f"{len(lines)} lines",
            margin_style=PALETTE.muted,
        )
        # One Text, appended into, exactly as DiffBlock builds a hunk. Handing
        # a header and a body to a Group printed the body's leading break as a
        # row of its own, so an unspined blank sat under every write header.
        collapsed = not self._expanded and len(lines) > _WRITE_COLLAPSE_OVER
        shown = lines[:_WRITE_HEAD] if collapsed else lines
        if shown:
            out.append("\n")
            out.append_text(code_rows(width, shown))
        if collapsed:
            more = Text("┄ ", style=PALETTE.ghost)
            more.append(f"{len(lines) - len(shown)} more lines", style=PALETTE.muted)
            more.append(" · click to show", style=PALETTE.faint)
            out.append("\n")
            out.append_text(ledger_row(width, prose=more))
        return out
