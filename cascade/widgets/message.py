"""Chat message widgets with gutter attribution.

ChatHistory -- scrollable container
MessageWidget -- horizontal row: GutterLabel + MessageBody
ThinkingIndicator -- braille spinner during provider processing
"""

import re
import time
from collections import OrderedDict
from hashlib import md5

from rich.cells import cell_len
from rich.console import Console
from rich.text import Text
from textual import events
from textual.message import Message
from textual.containers import Vertical, VerticalScroll
from textual.widget import Widget
from textual.app import ComposeResult
from textual.widgets import Static

from ..models import display_name
from ..theme import PALETTE, family_tint, get_provider_tint
from ..ui.grid import GUTTER, fit, lead


# ---------------------------------------------------------------------------
# The measure
# ---------------------------------------------------------------------------

# Bringhurst, Elements of Typographic Style pp.26-27: 45-75 characters is a
# satisfactory measure, 66 is ideal, and past 80 continuous reading breaks
# down. A cell is a character in a monospace grid, so the rule applies to the
# ledger directly: prose stops here however many surplus cells the terminal
# offers. Code panels, diffs and tables keep the whole column, because there
# width is data rather than fatigue.
MEASURE = 84


def holds_table(lines: list[str]) -> bool:
    """Whether *lines* contain a `|` row immediately followed by a separator."""
    return any(
        i and _TABLE_SEP.match(line) and "|" in lines[i - 1]
        for i, line in enumerate(lines)
    )


def table_end(lines: list[str], start: int) -> int:
    """Index just past the table beginning at *start*, or *start* if none.

    One reading of where a table begins and ends, shared by the renderer and
    by the splitter that gives a table its own full-width widget -- two scans
    that disagreed would render a block at one width and measure it at
    another.
    """
    if (
        "|" not in lines[start]
        or start + 1 >= len(lines)
        or not _TABLE_SEP.match(lines[start + 1])
    ):
        return start
    end = start + 2
    while end < len(lines) and "|" in lines[end] and lines[end].strip():
        end += 1
    return end


def split_tables(lines: list[str]) -> list[tuple[bool, list[str]]]:
    """Split *lines* into runs, flagging each as table or prose.

    A table is a block whose width is data, so it belongs in a widget of its
    own -- exactly as a fenced code block already does. Splitting is what lets
    one answer hold prose at the measure AND a table at the full column; a
    single widget can only be one width.
    """
    runs: list[tuple[bool, list[str]]] = []
    prose: list[str] = []
    i = 0
    while i < len(lines):
        end = table_end(lines, i)
        if end == i:
            prose.append(lines[i])
            i += 1
            continue
        if prose:
            runs.append((False, prose))
            prose = []
        runs.append((True, lines[i:end]))
        i = end
    if prose:
        runs.append((False, prose))
    return runs


def apply_measure(widget, wide: bool) -> None:
    """Cap a prose widget at the measure; leave a wide block the full column."""
    widget.styles.max_width = None if wide else MEASURE


# ---------------------------------------------------------------------------
# Markdown parse cache (LRU, keyed by content hash)
# ---------------------------------------------------------------------------

_MD_CACHE_MAX = 500
_md_cache: OrderedDict[str, Text] = OrderedDict()

# Fast-path: skip markdown parsing for content with no syntax markers. Every
# list marker the renderer accepts has to be listed here explicitly -- `-`,
# `+`, and an ordered marker closed by either `.` or `)`. None of those
# characters is rare enough to live in the character class, so each is matched
# at the start of a line instead; a list that took the fast path came out as
# flat prose with no marker column at all.
_MD_SYNTAX_RE = re.compile(r"[#*`|>\[~_]|\n\n|(?m:^\s*(?:\d+[.)]|[-+]) )")


def _cache_key(content: str) -> str:
    return md5(content.encode(), usedforsecurity=False).hexdigest()


# ---------------------------------------------------------------------------
# Inline markdown helpers (ported from cascade/ui/markdown.py)
# ---------------------------------------------------------------------------

_INLINE_CODE = re.compile(r"`([^`]+)`")
_BOLD = re.compile(r"\*\*(.+?)\*\*")
_ITALIC = re.compile(r"(?<!\*)\*([^*]+)\*(?!\*)")
_LINK = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")
_HEADER = re.compile(r"^(#{1,6})\s+(.*)")
_BULLET = re.compile(r"^(\s*)([-*+])\s+(.*)$")
_NUMBERED = re.compile(r"^(\s*)(\d+[.)])\s+(.*)$")
_QUOTE = re.compile(r"^(\s*)>\s?(.*)$")

# Beier, Typeface Legibility pp.62-63: two rules that mean different things
# need a distinguishing feature. The quote bar used to be the transcript
# spine's own glyph two cells away, told apart by colour alone, which WCAG 2.2
# SC 1.4.1 does not accept as a distinction. A thinner vertical is a different
# form, so the two rules cannot be read as one.
QUOTE_BAR = "\u258f"
# A markdown table separator row: | --- | :--: | ---: |
_TABLE_SEP = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)+\|?\s*$")


# Wrapping is done here rather than left to Rich because a hanging indent has
# to survive the fold, and a plain Text has no notion of one. The console is a
# measuring instrument only -- nothing is ever printed through it.
_WRAP_CONSOLE = Console(width=1024, no_color=True)


def _hang(body: Text, indent: int, width: int) -> Text:
    """Fold *body* into *width* cells, indenting every line after the first.

    Bringhurst pp.70-72: a list is clarified by spatial position, the marker
    hanging in the margin while the item aligns on its text edge. Universal
    Principles of Design p.55 says the same of alignment -- items align on the
    text, not on the bullet. With *width* unknown the text is returned flat and
    Rich folds it back to the marker column, which is the old behaviour.
    """
    if width <= 0:
        return body
    available = max(1, width - indent)
    out = Text()
    for index, line in enumerate(body.wrap(_WRAP_CONSOLE, available)):
        line.rstrip()
        if index:
            out.append("\n" + " " * indent)
        out.append_text(line)
    return out


def _render_list_item(indent: int, marker: str, body: str, width: int) -> Text:
    """A list item as two columns: the marker, then the text it introduces."""
    # Depth rather than the model's own spacing: two, three and four space
    # nestings all mean "one level in", and the ledger keeps a regular step.
    lead = "  " * (indent // 2)
    text_column = len(lead) + cell_len(marker) + 1
    out = Text(lead)
    out.append(marker, style=PALETTE.text_dim)
    out.append(" ")
    out.append_text(_hang(_inline_format(body), text_column, width))
    return out


def render_md_line(line: str, width: int = 0) -> Text:
    """Public: render a single markdown line (used by the stream renderer)."""
    return _render_md_line(line, width)


def _render_md_line(line: str, width: int = 0) -> Text:
    """Convert a single markdown line to styled Rich Text."""
    # Headers
    m = _HEADER.match(line)
    if m:
        level = len(m.group(1))
        style = f"bold {PALETTE.bright}" if level <= 2 else f"bold {PALETTE.text}"
        return Text(m.group(2), style=style)

    for pattern in (_BULLET, _NUMBERED):
        item = pattern.match(line)
        if item:
            return _render_list_item(
                len(item.group(1)), item.group(2), item.group(3), width,
            )

    return _inline_format(line)


def _inline_format(text: str) -> Text:
    """Apply inline code, bold, italic, link formatting."""
    result = Text()
    spans: list[tuple[int, int, str, str, str]] = []
    for m in _INLINE_CODE.finditer(text):
        spans.append((m.start(), m.end(), "code", m.group(1), ""))
    for m in _BOLD.finditer(text):
        spans.append((m.start(), m.end(), "bold", m.group(1), ""))
    for m in _ITALIC.finditer(text):
        spans.append((m.start(), m.end(), "italic", m.group(1), ""))
    for m in _LINK.finditer(text):
        spans.append((m.start(), m.end(), "link", m.group(1), m.group(2)))

    spans.sort(key=lambda s: s[0])
    filtered = []
    last_end = 0
    for start, end, kind, content, extra in spans:
        if start >= last_end:
            filtered.append((start, end, kind, content, extra))
            last_end = end

    pos = 0
    for start, end, kind, content, extra in filtered:
        if start > pos:
            result.append(text[pos:start], style=PALETTE.text)
        if kind == "code":
            # The old ` code ` padding read as erratic double word spacing and
            # stranded following commas a cell from their word (Bringhurst
            # pp.26-27 on even spacing; Hochuli pp.15-17). The surface tint it
            # sat on measures 1.08:1 against the background -- invisible -- so
            # the brightest ink is left to carry the distinction alone
            # (Tufte pp.174-176, the smallest effective difference).
            result.append(content, style=PALETTE.bright)
        elif kind == "bold":
            result.append(content, style=f"bold {PALETTE.bright}")
        elif kind == "italic":
            result.append(content, style=f"italic {PALETTE.text}")
        elif kind == "link":
            # Keep the URL visible -- a link with no target is decorative.
            result.append(content, style=f"underline {PALETTE.bright}")
            if extra and extra != content:
                result.append(f" ({extra})", style=PALETTE.text_dim)
        pos = end

    if pos < len(text):
        result.append(text[pos:], style=PALETTE.text)

    return result


def render_content(content: str, width: int = 0) -> Text:
    """Render multi-line markdown content (prose only, no fenced blocks).

    *width* is the prose column in cells. Lists and blockquotes are folded to
    it here so their structure survives the wrap; passing zero leaves the fold
    to Rich, which returns every line to column one.

    Uses an LRU cache keyed by content hash and a fast-path that skips
    parsing for plain text with no markdown syntax markers.
    """
    if not content:
        return Text("")

    # Fast-path: no markdown syntax detected
    if not _MD_SYNTAX_RE.search(content):
        return Text(content, style=PALETTE.text)

    # The width is part of the rendering, so it is part of the cache key: two
    # column widths fold the same markdown into different rows.
    key = f"{width}:{_cache_key(content)}"
    if key in _md_cache:
        _md_cache.move_to_end(key)
        return _md_cache[key].copy()

    # Block-aware parse: tables and blockquotes span multiple lines and are
    # rendered as blocks; everything else is line-by-line.
    lines = content.split("\n")
    result = Text()
    first = True
    i = 0
    while i < len(lines):
        line = lines[i]
        # Table: a `|` row immediately followed by a separator row.
        j = table_end(lines, i)
        if j > i:
            if not first:
                result.append("\n")
            result.append_text(_render_table(lines[i:j]))
            first = False
            i = j
            continue
        if not first:
            result.append("\n")
        if line.lstrip().startswith("> "):
            result.append_text(_render_blockquote(line, width))
        else:
            result.append_text(_render_md_line(line, width))
        first = False
        i += 1
        # Bringhurst pp.39-40: a head binds to the text it introduces. Models
        # write a blank line on both sides of a heading; the one below is
        # dropped so the head sits with its paragraph instead of floating
        # between two equal gaps.
        if _HEADER.match(line) and i < len(lines) and not lines[i].strip():
            i += 1

    # Store in cache with LRU eviction
    _md_cache[key] = result.copy()
    if len(_md_cache) > _MD_CACHE_MAX:
        _md_cache.popitem(last=False)

    return result


def _split_table_row(row: str) -> list[str]:
    """Split a `| a | b |` row into stripped cell strings."""
    stripped = row.strip()
    if stripped.startswith("|"):
        stripped = stripped[1:]
    if stripped.endswith("|"):
        stripped = stripped[:-1]
    return [c.strip() for c in stripped.split("|")]


def _render_table(rows: list[str]) -> Text:
    """Render a markdown table as aligned columns (header bold + a rule).

    Models emit tables constantly; without this they render as raw pipe
    soup. Column widths are computed from the visible cell text so the
    columns line up in a monospace terminal.
    """
    header = _split_table_row(rows[0])
    body = [_split_table_row(r) for r in rows[2:]]  # rows[1] is the separator
    ncol = max([len(header)] + [len(r) for r in body]) if body else len(header)

    def _cell(cells: list[str], idx: int) -> str:
        return cells[idx] if idx < len(cells) else ""

    # Column widths use terminal DISPLAY width of the rendered cell (after
    # inline formatting strips markdown syntax), so CJK/wide glyphs and
    # markdown-styled cells still line up. Capped so one long cell can't
    # blow out the table.
    widths = []
    for c in range(ncol):
        w = cell_len(_inline_format(_cell(header, c)).plain)
        for r in body:
            w = max(w, cell_len(_inline_format(_cell(r, c)).plain))
        widths.append(min(w, 40))

    # Hochuli, Detail in Typography pp.19-22: quantities are read by comparing
    # their digits, which only line up when the column is set flush right. A
    # column counts as numeric when every value in it is a quantity.
    numeric = [
        bool(body)
        and any(_cell(r, c).strip() for r in body)
        and all(
            _is_quantity(_cell(r, c))
            for r in body
            if _cell(r, c).strip()
        )
        for c in range(ncol)
    ]

    out = Text()
    # Header
    for c in range(ncol):
        if c:
            out.append("  ")
        out.append_text(
            _pad_inline(_cell(header, c), widths[c], bold=True, right=numeric[c]),
        )
    out.append("\n")
    # Rule
    out.append("  ".join("─" * widths[c] for c in range(ncol)), style=PALETTE.text_dim)
    # Body rows
    for r in body:
        out.append("\n")
        for c in range(ncol):
            if c:
                out.append("  ")
            out.append_text(_pad_inline(_cell(r, c), widths[c], right=numeric[c]))
    return out


def _is_quantity(cell: str) -> bool:
    """Whether a table cell reads as a number rather than a word."""
    text = cell.strip().strip("*`").replace(",", "").replace("_", "")
    text = text.lstrip("$€£").rstrip("%kKMGB")
    if not text:
        return False
    try:
        float(text)
    except ValueError:
        return False
    return True


def _pad_inline(
    cell: str, width: int, bold: bool = False, right: bool = False,
) -> Text:
    """Inline-format a cell and pad it to *width* display columns.

    Text is set flush left; a numeric column is set flush right so its digits
    align (Hochuli pp.19-22).
    """
    t = _inline_format(cell)
    if bold:
        t.stylize(f"bold {PALETTE.bright}")
    pad = width - cell_len(t.plain)
    if pad <= 0:
        return t
    if not right:
        t.append(" " * pad)
        return t
    padded = Text(" " * pad)
    padded.append_text(t)
    return padded


def _render_blockquote(line: str, width: int = 0) -> Text:
    """Render a `> quoted` line, the bar repeated on every line it folds to.

    Drawing the bar once left a wrapped quote's later lines indistinguishable
    from body text, which is the one thing the bar exists to prevent.
    """
    match = _QUOTE.match(line)
    indent, content = (match.group(1), match.group(2)) if match else ("", line)
    # A quote written inside a list is part of the item that introduces it,
    # so it keeps that item's step. The step is counted in levels, the way
    # _render_list_item counts one, rather than in the model's own spacing:
    # rendered flush the bar reads as a sibling of the list instead.
    bar = f"{'  ' * (len(indent) // 2)}{QUOTE_BAR} "
    body = _inline_format(content)
    out = Text()
    if width <= 0:
        out.append(bar, style=PALETTE.text_dim)
        out.append_text(body)
        return out
    for index, folded in enumerate(body.wrap(_WRAP_CONSOLE, max(1, width - cell_len(bar)))):
        folded.rstrip()
        if index:
            out.append("\n")
        out.append(bar, style=PALETTE.text_dim)
        out.append_text(folded)
    return out


# ---------------------------------------------------------------------------
# Widgets
# ---------------------------------------------------------------------------

class OverflowIndicator(Static):
    """Clickable banner announcing trimmed messages held in overflow.

    Clicking (or activating) it asks the enclosing ``ChatHistory`` to
    re-mount a page of the most recently-trimmed messages, so a long
    session's scroll-back history stays reachable in the live UI.
    """

    DEFAULT_CSS = f"""
    OverflowIndicator {{
        width: 100%;
        height: 1;
        text-align: center;
    }}
    OverflowIndicator:hover {{
        background: {PALETTE.surface};
    }}
    """

    class RestoreRequested(Message):
        """The user asked to reveal earlier (trimmed) messages."""

    def on_click(self, event: events.Click) -> None:
        event.stop()
        self.post_message(self.RestoreRequested())


class ChatHistory(VerticalScroll):
    """Scrollable container with virtual widget pooling.

    Caps mounted widgets at ``max_widgets``. When the limit is exceeded,
    the oldest widgets are unmounted and their data stored in
    ``_overflow``. A clickable banner then lets the user re-mount that
    history a page at a time (``restore_page``) -- and it remains available
    to ``/export``.
    """

    # How many trimmed messages a single banner click brings back.
    _RESTORE_PAGE = 50

    DEFAULT_CSS = f"""
    ChatHistory {{
        height: 1fr;
        width: 100%;
        padding: 1 0;
        background: {PALETTE.bg};
    }}
    """

    def __init__(self, max_widgets: int = 200, **kwargs) -> None:
        super().__init__(**kwargs)
        self._max_widgets = max_widgets
        self._overflow: list[tuple[str, str]] = []  # (role, content) pairs
        self._overflow_indicator: OverflowIndicator | None = None

    def on_mouse_scroll_up(self, event: events.MouseScrollUp) -> None:
        self.scroll_relative(y=-6, animate=False, force=True)
        event.stop()
        event.prevent_default()

    def on_mouse_scroll_down(self, event: events.MouseScrollDown) -> None:
        self.scroll_relative(y=6, animate=False, force=True)
        event.stop()
        event.prevent_default()

    @staticmethod
    def _overflow_label(count: int) -> Text:
        return Text(
            f"  ▲ {count} earlier messages · click to show  ",
            style=PALETTE.faint,
        )

    async def trim_overflow(self) -> None:
        """Remove oldest content widgets when exceeding the pool cap.

        Counts ALL content rows -- messages, tool calls, diff/write blocks,
        compaction/bookmark notes -- not just MessageWidget, so an agentic
        session full of tool widgets cannot grow the mounted-widget count
        without bound. The overflow indicator and any live widget (thinking
        indicator, actively-streaming message) are always the newest child,
        so trimming oldest-first never removes them.
        """
        skip = {"ThinkingIndicator", "_ProseBody", "AutocompleteDropdown", "WelcomeHeader"}
        content = [
            c for c in self.children
            if c is not self._overflow_indicator
            and type(c).__name__ not in skip
        ]
        excess = len(content) - self._max_widgets
        if excess <= 0:
            return

        for widget in content[:excess]:
            # Only MessageWidget carries recoverable role/content; other rows
            # (tool output, diffs) are transient and dropped.
            if isinstance(widget, MessageWidget):
                # Role and content alone re-mounted an anonymous, undated row:
                # the same message came back naming its lane instead of its
                # model, and with no clock. What is recovered is what was
                # shown.
                self._overflow.append((
                    getattr(widget, "_role", ""),
                    getattr(widget, "_content", ""),
                    getattr(widget, "_model", ""),
                    getattr(widget, "_timestamp", ""),
                ))
            await widget.remove()

        # Show/update the overflow indicator only when messages were trimmed
        # (tool-row trimming alone leaves nothing recoverable to announce).
        count = len(self._overflow)
        if count == 0:
            return
        # A banner whose parent is gone (a screen wipe removed every child)
        # is absent, not present: keeping the detached object meant the next
        # trim announced nothing and the rows became unreachable.
        if self._overflow_indicator is None or self._overflow_indicator.parent is None:
            self._overflow_indicator = OverflowIndicator(
                self._overflow_label(count), classes="overflow-indicator",
            )
            await self.mount(self._overflow_indicator, before=0)
        else:
            self._overflow_indicator.update(self._overflow_label(count))

    def reset(self):
        """Drop the whole transcript, buffered rows included.

        A fresh conversation inherits nothing: leaving ``_overflow`` behind
        kept the previous conversation's trimmed messages restorable into a
        transcript they do not belong to.
        """
        self._overflow.clear()
        self._overflow_indicator = None
        return self.remove_children()

    async def on_overflow_indicator_restore_requested(
        self, event: OverflowIndicator.RestoreRequested,
    ) -> None:
        event.stop()
        await self.restore_page()

    async def restore_page(self) -> None:
        """Re-mount the newest page of trimmed messages below the banner.

        Pages from the tail of ``_overflow`` (the messages just older than
        what is currently shown) so the reconstructed window stays contiguous,
        and mounts them in chronological order directly under the banner. The
        oldest-first trim invariant is preserved: a later ``trim_overflow``
        re-appends these top-most rows to ``_overflow`` in the same order.
        """
        if not self._overflow:
            return
        page = self._overflow[-self._RESTORE_PAGE:]
        del self._overflow[-len(page):]

        widgets = [
            MessageWidget(role, content, model=model, timestamp=timestamp)
            for role, content, model, timestamp in page
        ]
        anchor = self._overflow_indicator
        if anchor is not None and anchor.parent is self:
            await self.mount_all(widgets, after=anchor)
        else:
            await self.mount_all(widgets, before=0)

        if self._overflow and self._overflow_indicator is not None:
            self._overflow_indicator.update(self._overflow_label(len(self._overflow)))
        elif self._overflow_indicator is not None:
            if self._overflow_indicator.parent is not None:
                await self._overflow_indicator.remove()
            self._overflow_indicator = None

        # Keep the freshly revealed history in view rather than jumping.
        if widgets:
            self.call_after_refresh(
                self.scroll_to_widget, widgets[0], top=True, animate=False,
            )

    @property
    def overflow_messages(self) -> list[tuple[str, str]]:
        """Access unmounted messages for export/history."""
        return list(self._overflow)


class GutterSeparator(Static):
    """The shared, continuous transcript spine."""

    DEFAULT_CSS = """
    GutterSeparator {
        width: 3;
        min-width: 3;
        max-width: 3;
        height: 100%;
        padding: 0;
    }
    """

    def __init__(self, role: str = "", **kwargs) -> None:
        super().__init__(**kwargs)
        self._role = role

    def render(self) -> Text:
        rows = max(1, self.size.height)
        return Text("\n".join(" \u2502 " for _ in range(rows)), style=PALETTE.rule)


class MessageWidget(Widget):
    """A single message row: gutter label + separator + body content."""

    DEFAULT_CSS = f"""
    MessageWidget {{
        height: auto;
        width: 100%;
        padding: 0;
        layout: horizontal;
    }}
    MessageWidget.user-message {{
        background: {PALETTE.bg};
    }}
    """

    def __init__(
        self,
        role: str,
        content: str,
        tokens: int = 0,
        *,
        model: str = "",
        wall_time: str = "",
        route: str = "",
        timestamp: str = "",
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self._role = role
        self._content = content
        self._tokens = tokens
        self._model = model
        self._wall_time = wall_time
        self._route = route
        # Both halves of an exchange get the same treatment: a clock on the
        # prompt and none on the answer made one row look annotated and the
        # other bare. But the clock is a RECORDED fact -- a row restored from
        # a session last week was being stamped with the resume moment's wall
        # time, which is a fabricated datum in the margin (Tufte pp.53-54: the
        # graphic must not lie about what it depicts). A caller that knows the
        # time passes it; where none is known the margin stays silent.
        self._timestamp = timestamp
        if role == "you":
            self.add_class("user-message")

    def compose(self) -> ComposeResult:
        yield GutterLabel(self._role, model=self._model)
        yield GutterSeparator(self._role)
        yield MessageBody(self._content, role=self._role)
        yield MessageMargin(
            model=self._model,
            tokens=self._tokens,
            wall_time=self._wall_time,
            route=self._route,
            timestamp=self._timestamp,
        )

    def on_mount(self) -> None:
        self._apply_grid()

    def on_resize(self, event: events.Resize) -> None:
        self._apply_grid(event.size.width)

    def _apply_grid(self, width: int | None = None) -> None:
        grid = fit(width or self.size.width or 80)
        try:
            self.query_one(GutterLabel).styles.width = grid.gutter
            self.query_one(MessageBody).styles.width = grid.prose
            margin = self.query_one(MessageMargin)
            margin.styles.width = grid.margin
            margin.display = grid.margin > 0
        except Exception:
            pass


class GutterLabel(Static):
    """Fixed-width right-aligned label naming who is speaking.

    The speaker is the MODEL, not the billing lane it arrived through
    (Kholmatova, Design Systems pp.38-40: an object with no proper name is not
    recognized, and "openrout…" is a clipped lane rather than a name). Where a
    model is known the label is its display name, tinted by family; where one
    is not -- a message restored from history, a system notice -- it falls back
    to the provider, which is the only fact that row carries.
    """

    DEFAULT_CSS = """
    GutterLabel {
        width: 9;
        min-width: 7;
        max-width: 9;
        height: auto;
        text-align: right;
        padding-right: 0;
    }
    """

    def __init__(self, role: str, model: str = "", **kwargs) -> None:
        super().__init__(**kwargs)
        self._role = role
        self._model = model

    def set_model(self, model: str) -> None:
        """Name the row once the model that answered it is known."""
        if model == self._model:
            return
        self._model = model
        self.refresh()

    def render(self) -> Text:
        # Pad to the width the grid actually gave this label, not the nine-cell
        # default: below 100 columns the gutter is seven cells, and a nine-cell
        # "you" wrapped there as "y" over "ou".
        width = self.size.width or GUTTER
        if self._role == "you":
            return Text(f"{'you':>{width}}", style=PALETTE.accent)
        if self._role == "system":
            return Text(f"{'sys':>{width}}", style=PALETTE.text_dim)
        # Ask the naming grammar for a name that fits the width this label
        # actually has. A format spec pads but never truncates, so a nine-cell
        # name in a seven-cell gutter wrapped onto a second line and put the
        # whole row off the ledger's rhythm.
        name = display_name(self._model, width)
        if name:
            return Text(f"{name:>{width}}", style=family_tint(self._model))
        # Clip from the END, not the start: `[-9:]` on "openrouter" rendered
        # the gutter as "penrouter", which reads as a typo rather than a name.
        label = self._role if len(self._role) <= width else self._role[:width - 1] + "…"
        return Text(f"{label:>{width}}", style=get_provider_tint(self._role))


class MessageBody(Static):
    """The message content with inline markdown rendering."""

    DEFAULT_CSS = """
    MessageBody {
        width: 1fr;
        height: auto;
        padding-left: 0;
    }
    """

    def __init__(self, content: str, role: str = "", **kwargs) -> None:
        super().__init__(**kwargs)
        self._content = content
        self._role = role
        self._wrap_width = 0
        apply_measure(self, holds_table(content.split("\n")))

    def get_content_height(self, container, viewport, width: int) -> int:
        # Lists and quotes are folded during render, so the row count only
        # matches the painted rows if the render folds to the width the layout
        # is measuring against. Recording it here keeps the two in step.
        self._wrap_width = width
        return super().get_content_height(container, viewport, width)

    def render(self) -> Text:
        # A render can arrive without the measuring pass that records the
        # width having run first, and a fold at width zero returns every line
        # to the marker column -- the shape this widget exists to prevent. A
        # live size stands in so the paint never depends on which pass won.
        if not self._wrap_width and self.size.width:
            self._wrap_width = self.size.width
        if self._role == "you":
            # The prompt already carries an accent gutter label and a clock;
            # setting it in the brightest ink as well spends three signals on
            # one distinction and makes the question outshine the answer
            # (Universal Principles of Design, Highlighting pp.77-78).
            rendered = Text(self._content, style=PALETTE.text)
        else:
            rendered = render_content(self._content, self._wrap_width)
        # The final blank ledger row belongs to the message block, allowing the
        # sibling spine widget to remain continuous between turns.
        rendered.append("\n")
        return rendered


class MessageMargin(Static):
    """Right-aligned model, token, timing, and route metadata."""

    DEFAULT_CSS = f"""
    MessageMargin {{
        width: 32;
        min-width: 0;
        height: auto;
        text-align: right;
        color: {PALETTE.muted};
    }}
    """

    def __init__(
        self,
        *,
        model: str = "",
        tokens: int = 0,
        wall_time: str = "",
        route: str = "",
        timestamp: str = "",
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.set_values(
            model=model,
            tokens=tokens,
            wall_time=wall_time,
            route=route,
            timestamp=timestamp,
            refresh=False,
        )

    def set_values(
        self,
        *,
        model: str = "",
        tokens: int = 0,
        wall_time: str = "",
        route: str = "",
        timestamp: str = "",
        refresh: bool = True,
    ) -> None:
        token_label = (
            f"{tokens / 1000:.1f}k out" if tokens >= 1000
            else f"{tokens} out" if tokens else ""
        )
        self._values = [
            value
            for value in (timestamp or model, token_label, wall_time, route)
            if value
        ]
        if refresh:
            self.refresh(layout=True)

    def render(self) -> Text:
        return Text("\n".join(self._values), style=PALETTE.muted, justify="right")


class ThinkingIndicator(Static):
    """Braille spinner shown while provider is processing."""

    SPINNER_FRAMES = "\u280b\u2819\u2839\u2838\u283c\u2834\u2826\u2827\u2807\u280f"

    DEFAULT_CSS = """
    ThinkingIndicator {
        height: 1;
        width: 100%;
        /* The lead comes from fit() in render(): the gutter is seven cells
           below 100 columns, so a literal twelve sat two cells right of the
           composer on a narrow terminal. */
        padding: 0;
    }
    """

    def __init__(self, provider: str = "kimi", label: str = "thinking...", **kwargs) -> None:
        super().__init__(**kwargs)
        self._provider = provider
        self._label = label
        self._idx = 0
        self._timer = None
        self._started_at = time.monotonic()

    def on_mount(self) -> None:
        self._started_at = time.monotonic()
        self._timer = self.set_interval(0.1, self._tick)

    def _tick(self) -> None:
        self._idx = (self._idx + 1) % len(self.SPINNER_FRAMES)
        self.refresh()

    def on_unmount(self) -> None:
        if self._timer:
            self._timer.stop()

    def on_resize(self, event: events.Resize) -> None:
        # See QueuedPromptRow: the responsive lead needs a redraw once the
        # row actually has a width.
        self.refresh()

    def set_label(self, label: str) -> None:
        """Update activity label while the spinner is active."""
        self._label = label
        self.refresh()

    def render(self) -> Text:
        # Oscillate between accent and shimmer for smooth animation
        color = PALETTE.accent
        ch = self.SPINNER_FRAMES[self._idx]
        elapsed = max(0, int(time.monotonic() - self._started_at))
        t = Text(" " * lead(max(1, self.size.width or 140)))
        t.append(ch, style=f"bold {color}")
        label = self._label.strip()
        if elapsed > 0:
            t.append(f" {label}  {elapsed}s", style=PALETTE.text_dim)
        else:
            t.append(f" {label}", style=PALETTE.text_dim)
        return t


def summarize_queued_prompt(prompt: str, width: int = 56) -> str:
    """One-line, length-capped preview of a queued prompt."""
    body = prompt.strip()
    line = body.splitlines()[0] if body else ""
    extra = body.count("\n")
    if len(line) > width:
        line = line[: width - 1].rstrip() + "…"
    if extra:
        line = f"{line} (+{extra} lines)"
    return line


class QueuePreview(Vertical):
    """Pending type-ahead prompts, shown just above the input frame.

    Collapses to nothing when the queue is empty. Holds no queue state of its
    own: the screen owns the FIFO deque and calls refresh_queue() from every
    site that mutates it (enqueue, drain, interrupt-clear, retract). Each row
    is clickable to retract that prompt before it runs.
    """

    class RetractRequested(Message):
        """A queued prompt should be dropped before it is dispatched."""

        def __init__(self, index: int) -> None:
            super().__init__()
            self.index = index

    DEFAULT_CSS = """
    QueuePreview {
        display: none;
        height: auto;
        width: 100%;
        padding: 0;
    }
    QueuePreview.has-items {
        display: block;
    }
    """

    def refresh_queue(self, prompts: list[str]) -> None:
        """Rebuild the rows from the current queue contents."""
        self.remove_children()
        if prompts:
            self.add_class("has-items")
            self.mount_all([QueuedPromptRow(i, p) for i, p in enumerate(prompts)])
        else:
            self.remove_class("has-items")


class QueuedPromptRow(Static):
    """A single queued prompt; click it to retract it before it runs."""

    DEFAULT_CSS = f"""
    QueuedPromptRow {{
        height: 1;
        width: 100%;
        /* See ThinkingIndicator: the lead is responsive and lives in
           render(), because the gutter narrows below 100 columns. */
        padding: 0;
    }}
    QueuedPromptRow:hover {{
        background: {PALETTE.surface};
    }}
    """

    def __init__(self, index: int, prompt: str, **kwargs) -> None:
        super().__init__(**kwargs)
        self._index = index
        self._prompt = prompt

    def on_resize(self, event: events.Resize) -> None:
        # The lead is read from the live width, so the row has to be redrawn
        # once layout gives it one: its first render happens at width zero.
        self.refresh()

    def render(self) -> Text:
        t = Text(" " * lead(max(1, self.size.width or 140)))
        t.append("× ", style=PALETTE.text_dim)  # retract affordance
        t.append(summarize_queued_prompt(self._prompt), style=PALETTE.text_dim)
        t.append("  queued", style=PALETTE.faint)
        return t

    def on_click(self, event: events.Click) -> None:
        event.stop()
        # Index is fresh: the screen rebuilds the whole preview on every queue
        # mutation, so the row's index always matches the live deque.
        self.post_message(QueuePreview.RetractRequested(self._index))
