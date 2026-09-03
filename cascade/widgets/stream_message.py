"""Streaming message widget -- accumulates chunks and renders progressively.

Ports the state machine from cascade/ui/stream.py into Textual widgets.
Detects ```fences to switch between prose and code block rendering.
"""

from enum import Enum, auto
import time

from rich.text import Text
from textual.containers import Vertical
from textual.widget import Widget
from textual.app import ComposeResult
from textual.widgets import Static

from .message import (
    GutterLabel,
    GutterSeparator,
    MessageMargin,
    render_content,
    render_md_line,
)
from .code_block import CodeBlock
from ..ui.grid import fit


class _StreamState(Enum):
    PROSE = auto()
    CODE_BLOCK = auto()


class StreamMessage(Widget):
    """A live-updating message that receives streaming chunks.

    Usage:
        msg = StreamMessage(provider)
        parent.mount(msg)
        for chunk in stream:
            msg.feed(chunk)
        msg.finish()
    """

    DEFAULT_CSS = """
    StreamMessage {
        height: auto;
        width: 100%;
        padding: 0 0 1 0;
        layout: horizontal;
    }

    .stream-body {
        width: 1fr;
        height: auto;
        layout: vertical;
        padding-left: 0;
        padding-bottom: 1;
    }
    """

    def __init__(
        self, provider: str, *, started_at: float | None = None, **kwargs
    ) -> None:
        super().__init__(**kwargs)
        self._provider = provider
        self._state = _StreamState.PROSE
        self._line_buf = ""
        self._code_buf = ""
        self._code_lang = ""
        self._prose_lines: list[str] = []
        # How many completed prose lines have been handed to the widget and
        # frozen; only lines past this and the partial re-render per batch.
        self._flushed_lines = 0
        self._prose_widget: _ProseBody | None = None
        self._body_column: Vertical | None = None
        # Segments produced before the DOM exists; flushed by on_mount.
        self._pending_mounts: list = []
        # Prose completed ahead of the first fence while the DOM did not yet
        # exist. Its pre-mount refresh was a no-op and the code block then
        # cleared it, so on_mount restores it into compose's prose body.
        self._pre_mount_prose: list[str] = []
        # Whether finish() has already run. When a caller mounts, feeds and
        # finishes in one tick, that happens before compose creates the prose
        # widget, so on_mount must replay the block-aware finalize.
        self._finished = False
        # Metadata set before compose created the margin. A caller that
        # mounts, feeds and sets metadata in one tick -- how a tool-loop
        # turn's answer is rendered -- has no MessageMargin to write to yet,
        # so the receipt waits here for on_mount, like _pending_mounts.
        self._pending_metadata: dict[str, str | int] | None = None
        # When the turn this answer belongs to began. A caller that replaces
        # the widget mid-turn -- ``_on_tool_done`` re-renders the answer BELOW
        # the tool rows -- hands the original's start time on, so the receipt
        # times the turn rather than the widget that happens to display it.
        self._started_at = time.monotonic() if started_at is None else started_at

    @property
    def started_at(self) -> float:
        """The monotonic instant this answer's turn began."""
        return self._started_at

    def compose(self) -> ComposeResult:
        yield GutterLabel(self._provider)
        yield GutterSeparator(self._provider)
        with Vertical(classes="stream-body"):
            self._prose_widget = _ProseBody("")
            yield self._prose_widget
        yield MessageMargin()

    def on_mount(self) -> None:
        self._body_column = self._resolve_body()
        # Pre-fence prose belongs at the top, in compose's prose body -- which
        # sits above the pending code block. Restore it before that block
        # mounts so the order stays prose, code, then post-fence prose.
        if self._pre_mount_prose and self._prose_widget is not None:
            self._prose_widget.append_lines(self._pre_mount_prose)
            self._pre_mount_prose = []
        # Anything produced before the DOM existed waited for this moment.
        pending, self._pending_mounts = self._pending_mounts, []
        if self._body_column is not None:
            for widget in pending:
                try:
                    self._body_column.mount(widget)
                except Exception:
                    pass
        # A caller that mounts, feeds and finishes in one tick produced its
        # prose before compose created _prose_widget, so feed()'s refresh was a
        # no-op and the lines never reached a widget. Flush them now that it
        # exists. Streaming that began after compose already flushed as it fed,
        # leaving nothing here to do.
        if self._prose_widget is not None and (
            self._flushed_lines < len(self._prose_lines) or self._line_buf
        ):
            self._refresh_prose(include_partial=not self._finished)
        # finish() ran before any prose body was mounted, so its block-aware
        # finalize found nothing to format. Replay it now that they exist.
        if self._finished:
            try:
                for body in self.query(_ProseBody):
                    body.finalize()
            except Exception:
                pass
            self._refresh_layout()
        # set_metadata ran before the margin existed; hand it the receipt now.
        if self._pending_metadata is not None:
            margin = self._resolve_margin()
            if margin is not None:
                margin.set_values(**self._pending_metadata)
            self._pending_metadata = None
        self._apply_grid()

    def _resolve_body(self) -> "Vertical | None":
        try:
            return self.query_one(".stream-body", Vertical)
        except Exception:
            return None

    def _resolve_margin(self) -> "MessageMargin | None":
        try:
            return self.query_one(MessageMargin)
        except Exception:
            return None

    def _mount_in_body(self, widget) -> None:
        """Mount a segment into the prose column, never onto the message.

        The message itself is a horizontal grid (gutter | rule | body |
        margin). Mounting a segment onto it adds a stray cell: the code block
        takes the full message width and its `1fr` prose sibling is squeezed
        to a single column, so a 376-character line wrapped to 371 rows of
        near-empty space. That happened whenever a fence closed before
        on_mount had run -- i.e. any time a caller mounts and feeds in the
        same tick, which is exactly what rendering a finished answer does.
        """
        if self._body_column is None:
            self._body_column = self._resolve_body()
        if self._body_column is None:
            self._pending_mounts.append(widget)
            return
        try:
            self._body_column.mount(widget)
        except Exception:
            pass

    def on_resize(self, event) -> None:
        self._apply_grid(event.size.width)

    def _apply_grid(self, width: int | None = None) -> None:
        grid = fit(width or self.size.width or 80)
        try:
            # The gutter narrows to seven cells below 100 columns. Leaving the
            # label at its nine-cell default pushed the prose body past the
            # screen edge and set the spine two columns off the user rows'.
            self.query_one(GutterLabel).styles.width = grid.gutter
            body = self.query_one(".stream-body", Vertical)
            body.styles.width = grid.prose
            margin = self.query_one(MessageMargin)
            margin.styles.width = grid.margin
            margin.display = grid.margin > 0
        except Exception:
            pass

    def set_metadata(self, *, model: str = "", tokens: int = 0, route: str = "") -> None:
        elapsed = max(0.0, time.monotonic() - self._started_at)
        values = {
            "model": model,
            "tokens": tokens,
            "wall_time": f"{elapsed:.1f}s",
            "route": route,
        }
        margin = self._resolve_margin()
        if margin is None:
            self._pending_metadata = values
            return
        try:
            margin.set_values(**values)
        except Exception:
            # A receipt is a courtesy; never let one cost the caller the
            # finish() that finalizes the answer body.
            pass

    def feed(self, chunk: str) -> None:
        """Feed a streaming chunk. Handles arbitrary chunk boundaries.

        Rendering refreshes once per fed batch, not once per completed line: the
        caller coalesces chunks on a ~30ms cadence, so a single refresh here keeps
        the stream smooth instead of forcing a full re-layout on every newline.
        """
        for ch in chunk:
            self._process_char(ch)
        if self._state == _StreamState.PROSE:
            self._refresh_prose(include_partial=True)

    def finish(self) -> None:
        """Flush any remaining buffered content."""
        if self._state == _StreamState.CODE_BLOCK:
            # A last line with no trailing newline is still code content
            # (an unterminated block) -- unless it is the closing fence, which
            # must be dropped rather than leaking into the code or prose.
            tail = self._line_buf
            self._line_buf = ""
            if tail.strip() != "```" and tail:
                self._code_buf += tail
            if self._code_buf:
                self._emit_code_block(self._code_buf.rstrip("\n"), self._code_lang)
            self._code_buf = ""
            self._state = _StreamState.PROSE

        if self._line_buf:
            self._prose_lines.append(self._line_buf)
            self._line_buf = ""
            self._refresh_prose()

        # Re-render every prose segment block-aware so streamed markdown
        # tables/blockquotes format properly now that the message is done.
        try:
            for body in self.query(_ProseBody):
                body.finalize()
        except Exception:
            pass
        self._refresh_layout()
        self._finished = True

    def _process_char(self, ch: str) -> None:
        if self._state == _StreamState.PROSE:
            self._line_buf += ch
            if ch == "\n":
                line = self._line_buf.rstrip("\n")
                stripped = line.strip()
                if stripped.startswith("```"):
                    # Opening fence -- flush any prose completed in this same
                    # batch BEFORE switching state (feed() only refreshes prose
                    # while in PROSE, and _emit_code_block clears _prose_lines,
                    # so unflushed prose would otherwise be lost), then switch.
                    self._refresh_prose()
                    self._code_lang = stripped[3:].strip()
                    self._state = _StreamState.CODE_BLOCK
                    self._code_buf = ""
                else:
                    # Accumulate the completed line; the refresh is coalesced to
                    # once per fed batch in feed() to avoid per-line layout churn.
                    self._prose_lines.append(line)
                self._line_buf = ""
        else:
            # CODE_BLOCK state
            self._line_buf += ch
            if ch == "\n":
                line = self._line_buf.rstrip("\n")
                if line.strip() == "```":
                    # Closing fence
                    self._emit_code_block(self._code_buf.rstrip("\n"), self._code_lang)
                    self._code_buf = ""
                    self._code_lang = ""
                    self._state = _StreamState.PROSE
                else:
                    self._code_buf += self._line_buf
                self._line_buf = ""

    def _refresh_prose(self, include_partial: bool = False) -> None:
        """Push freshly-completed lines to the widget, plus the live partial.

        Completed lines are rendered ONCE and frozen by the widget; only the
        trailing partial re-renders per batch. This keeps long streams O(n)
        overall instead of the O(n^2) of re-rendering the whole segment on
        every 30ms batch.
        """
        if not self._prose_widget:
            return
        # Hand over any prose lines completed since the last refresh.
        if len(self._prose_lines) > self._flushed_lines:
            new_lines = self._prose_lines[self._flushed_lines:]
            self._prose_widget.append_lines(new_lines)
            self._flushed_lines = len(self._prose_lines)
        partial = self._line_buf if include_partial else ""
        self._prose_widget.set_partial(partial)
        self._refresh_layout()

    def _emit_code_block(self, code: str, language: str) -> None:
        """Mount a CodeBlock widget for completed fenced code."""
        if not code.strip():
            return
        block = CodeBlock(code, language=language or "text", provider=self._provider)
        self._mount_in_body(block)
        # Prose completed but never handed to a live widget -- only possible
        # for the segment before the first fence, pre-mount -- would be lost to
        # the reset below. Hand it to on_mount instead of dropping it.
        if self._flushed_lines < len(self._prose_lines):
            self._pre_mount_prose = self._pre_mount_prose + self._prose_lines[self._flushed_lines:]
        # Start a new prose widget after the code block
        self._prose_lines = []
        self._flushed_lines = 0
        self._prose_widget = _ProseBody("")
        self._mount_in_body(self._prose_widget)
        self._refresh_layout()

    def _refresh_layout(self) -> None:
        self.refresh(layout=True)
        if self.parent is not None:
            self.parent.refresh(layout=True)


class _ProseBody(Static):
    """Prose widget that freezes completed lines and re-renders only the tail.

    ``append_lines`` renders each completed line exactly once into a frozen
    Text buffer; ``set_partial`` swaps the trailing in-progress line. render()
    is then frozen + partial, so a growing stream costs one line-render per
    completed line rather than re-parsing the whole segment every batch.
    """

    DEFAULT_CSS = """
    _ProseBody {
        width: 1fr;
        height: auto;
    }
    """

    def __init__(self, content: str = "", **kwargs) -> None:
        super().__init__(**kwargs)
        self._frozen = Text()
        self._partial = ""
        self._frozen_line_count = 0
        self._raw_lines: list[str] = []
        self._finalized = False
        if content:
            self.append_lines(content.split("\n"))

    def append_lines(self, lines: list[str]) -> None:
        """Render and freeze newly-completed lines (each rendered once)."""
        for line in lines:
            self._raw_lines.append(line)
            if self._frozen_line_count > 0:
                self._frozen.append("\n")
            self._frozen.append_text(render_md_line(line))
            self._frozen_line_count += 1
        self.refresh(layout=True)

    def finalize(self) -> None:
        """Re-render the whole segment block-aware (tables/blockquotes).

        Streaming renders line-by-line for O(n) responsiveness; once the
        message is complete we re-parse the accumulated prose so multi-line
        constructs (markdown tables, blockquotes) format properly. Cost is
        one pass, once, at finish -- not per batch.
        """
        if self._finalized or not self._raw_lines:
            return
        self._finalized = True
        text = "\n".join(self._raw_lines)
        if self._partial:
            text = text + ("\n" if self._raw_lines else "") + self._partial
            self._partial = ""
        self._frozen = render_content(text)
        self._frozen_line_count = len(self._raw_lines)
        self.refresh(layout=True)

    def set_partial(self, partial: str) -> None:
        """Set the trailing in-progress line (the only part that re-renders).

        Must reflow (``layout=True``): a growing partial soft-wraps to more
        rows, and an auto-height widget only re-measures its content when its
        OWN layout is invalidated -- an ancestor ``refresh(layout=True)`` reuses
        the child's cached height, so a repaint here would leave a long
        unbroken streamed line clipped until its newline arrives.
        """
        if partial == self._partial:
            return
        self._partial = partial
        self.refresh(layout=True)

    def render(self) -> Text:
        if self._frozen_line_count == 0 and not self._partial:
            return Text("")
        if not self._partial:
            return self._frozen.copy()
        out = self._frozen.copy()
        if self._frozen_line_count > 0:
            out.append("\n")
        out.append_text(render_md_line(self._partial))
        return out
