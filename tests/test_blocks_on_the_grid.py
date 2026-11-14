"""Every code body sits on the same ledger the diff block sits on.

The audit named DiffBlock the reference: borderless rows on the shared grid,
line numbers right-aligned in a fixed field, the code cell starting at one
column for the whole transcript. The two blocks that escaped it are checked
here against that reference rather than against themselves.

* Tufte, Visual Display pp.93-97 -- erase non-data-ink; a border that carries
  no signal is ink spent on nothing.
* Bringhurst pp.70-72 -- a table wants the minimum of furniture.
* Universal Principles, Highlighting pp.77-78 -- few techniques, applied
  consistently; two syntax palettes in one transcript is two techniques.
* Samara pp.27-29 -- columns align across the page.
"""

import dataclasses
import io

import pytest
from rich.console import Console
from rich.style import Style
from textual.app import App, ComposeResult

from cascade.theme import PALETTE, get_provider_tint, theme_variables
from cascade.ui.grid import fit, lead
from cascade.widgets.code_block import CodeBlock
from cascade.widgets.diff_block import DiffBlock, WriteBlock
from cascade.widgets.message import ChatHistory
from cascade.widgets.stream_message import StreamMessage


WIDTH = 140
SNIPPET = "def f():\n    return 1\n"

# Monokai's signature ink. The captured render showed these beside native's,
# which is how the second syntax theme was found in the first place.
MONOKAI_INK = {"#f8f8f2", "#a6e22e", "#ff4689"}

PALETTE_INK = {
    value.lower()
    for value in dataclasses.asdict(PALETTE).values()
    if isinstance(value, str) and value.startswith("#")
}


def _print(renderable) -> str:
    target = io.StringIO()
    Console(file=target, width=WIDTH, no_color=True).print(renderable)
    return target.getvalue()


def _color_of(span) -> str | None:
    """The foreground of a span, whether it carries a Style or a style string."""
    style = Style.parse(span.style) if isinstance(span.style, str) else span.style
    if style is None or style.color is None or style.color.triplet is None:
        return None
    return style.color.triplet.hex.lower()


def _colors(spans) -> set[str]:
    return {color for color in (_color_of(span) for span in spans) if color}


def _syntax_ink(renderable) -> set[str]:
    """Foreground colors a block spends that are not the Cascade palette."""
    return _colors(renderable.spans) - PALETTE_INK


def _column_of(renderable, needle: str) -> int:
    """The column the row containing *needle* puts that text at."""
    for line in _print(renderable).splitlines():
        if needle in line:
            return line.index(needle)
    raise AssertionError(f"{needle!r} never rendered")


def _blocks():
    diff = DiffBlock(
        "src/main.py",
        [(1, " ", "def f():"), (2, " ", "    return 1")],
        lines_changed=0,
    ).render()
    write = WriteBlock("src/main.py", SNIPPET, language="python").render()
    code = CodeBlock(SNIPPET, language="python", provider="openai").render()
    return diff, write, code


def test_all_three_blocks_start_their_code_at_one_column():
    """Samara pp.27-29 -- the code cell is a column, not a per-widget choice.

    A write and a diff own the whole ledger; a fence owns only the prose
    column of the message it is mounted in, so its own column is measured
    from where that column begins. The driven test below checks the same
    contract against the compositor, which is the only place the two leads
    can actually be compared.
    """
    diff, write, code = _blocks()
    columns = {
        "diff": _column_of(diff, "return 1"),
        "write": _column_of(write, "return 1"),
        "code": lead(WIDTH) + _column_of(code, "return 1"),
    }
    assert len(set(columns.values())) == 1, columns


def test_no_block_draws_a_border_glyph():
    """Tufte pp.93-97 -- the panel was 10% of the ink and none of the data."""
    for rendered in _blocks():
        output = _print(rendered)
        for glyph in "╭╮╰╯┌┐└┘│─":
            if glyph == "│":
                # The ledger spine is the one vertical rule, and it is data:
                # it is what tells a row which column it belongs to.
                continue
            assert glyph not in output, f"{glyph!r} in {output}"


def test_one_syntax_theme_across_the_write_and_code_bodies():
    """Highlighting pp.77-78 -- one palette, or the reader learns two."""
    _, write, code = _blocks()
    assert _syntax_ink(write), "the write body lost its highlighting"
    assert _syntax_ink(write) == _syntax_ink(code)
    for rendered in (write, code):
        assert MONOKAI_INK.isdisjoint(_syntax_ink(rendered))


def test_a_line_wider_than_the_column_is_marked_not_silently_cut():
    long_line = "x = " + "'" + "a" * (fit(WIDTH).prose + 40) + "'"
    for rendered in (
        WriteBlock("src/wide.py", long_line + "\n", language="python").render(),
        CodeBlock(long_line + "\n", language="python").render(),
    ):
        assert "…" in _print(rendered)


def test_the_language_label_is_lowercase_data_not_a_provider_tint():
    rendered = CodeBlock(SNIPPET, language="python", provider="openai").render()
    output = _print(rendered)
    assert "python" in output and "PYTHON" not in output
    tint = get_provider_tint("openai").lower()
    label = [
        span
        for span in rendered.spans
        if "python" in rendered.plain[span.start:span.end]
    ]
    assert label, "the language label carries no style of its own"
    colors = _colors(label)
    assert tint not in colors
    assert PALETTE.text_dim.lower() in colors


def test_a_write_block_numbers_exactly_the_lines_the_file_has():
    """A trailing newline ends the last line; it does not begin another."""
    rendered = WriteBlock("src/main.py", "one\ntwo\nthree\n").render()
    output = _print(rendered)
    assert "3 lines" in output
    assert _column_of(rendered, "three") == _column_of(rendered, "one")
    assert " 4 " not in output


# --- The same contract, driven in the running app -----------------------
#
# Everything above renders an UNMOUNTED widget, whose size is (0, 0), so each
# block falls back to the same 140 and the columns agree by construction. That
# measures the fallback, not the page. A fence is mounted inside a message's
# prose column while a write and a diff are mounted on the transcript, so only
# the compositor can say whether they land on one column.


DRIVEN = [(140, 60), (80, 60)]

FENCE_TURN = "here\n\n```python\ndef f():\n    return 1\n```\n\ndone\n"
WRITE_BODY = "def g():\n    return 2\n"
DIFF_LINES = [(1, " ", "def h():"), (2, "+", "    return 3")]


class _Transcript(App):
    """The transcript alone, under the real stylesheet and palette."""

    CSS_PATH = "../cascade/cascade.tcss"

    def get_css_variables(self) -> dict[str, str]:
        return {**super().get_css_variables(), **theme_variables()}

    def compose(self) -> ComposeResult:
        yield ChatHistory()


async def _laid_out(pilot, widget, tries: int = 30):
    """Pause until *widget* has a real size.

    Reading a size on the tick after mount races with machine load; waiting
    for the size the assertion is about keeps the assertion exact.
    """
    for _ in range(tries):
        await pilot.pause()
        if widget.size.width:
            return widget.size
    return widget.size


async def _painted(size) -> list[str]:
    """The compositor's rows for a turn holding all three blocks."""
    app = _Transcript()
    async with app.run_test(size=size) as pilot:
        chat = app.query_one(ChatHistory)
        await _laid_out(pilot, chat)
        stream = StreamMessage("openrouter")
        chat.mount(stream)
        await _laid_out(pilot, stream)
        stream.feed(FENCE_TURN)
        stream.finish()
        await pilot.pause()
        chat.mount(WriteBlock("src/w.py", WRITE_BODY, language="python"))
        chat.mount(DiffBlock("src/d.py", DIFF_LINES, lines_changed=1))
        for _ in range(15):
            await pilot.pause()
        return [strip.text for strip in app.screen._compositor.render_strips()]


def _row_with(rows: list[str], needle: str) -> tuple[int, str]:
    for index, row in enumerate(rows):
        if needle in row:
            return index, row
    raise AssertionError(f"{needle!r} never painted:\n" + "\n".join(rows))


@pytest.mark.parametrize("size", DRIVEN)
@pytest.mark.asyncio
async def test_the_painted_blocks_share_one_code_column(size):
    """Samara pp.27-29 -- the column belongs to the page, not to the widget."""
    rows = await _painted(size)
    columns = {
        needle: row.index(needle)
        for needle, row in (
            (needle, _row_with(rows, needle)[1])
            for needle in ("return 1", "return 2", "return 3")
        )
    }
    assert len(set(columns.values())) == 1, columns


@pytest.mark.parametrize("size", DRIVEN)
@pytest.mark.asyncio
async def test_no_painted_block_row_draws_a_second_spine(size):
    """One spine per row: a fence inside a message rides the message's."""
    rows = await _painted(size)
    for needle in ("return 1", "return 2", "return 3", "def f():"):
        _, row = _row_with(rows, needle)
        assert row.count("│") == 1, repr(row)


@pytest.mark.parametrize("size", DRIVEN)
@pytest.mark.asyncio
async def test_a_block_never_breaks_its_own_spine(size):
    """Bringhurst pp.37-38 -- no bare break inside a block."""
    rows = await _painted(size)
    for header, first in (
        ("write  src/w.py", "def g():"),
        ("edit  src/d.py", "def h():"),
        ("python", "def f():"),
    ):
        index, _ = _row_with(rows, header)
        assert first in rows[index + 1], (header, rows[index:index + 3])


def test_the_write_body_paints_exactly_the_rows_the_code_block_paints():
    """The two bodies are the same body; only their chrome differs."""
    write = _print(WriteBlock("src/main.py", SNIPPET, language="python").render())
    code = _print(CodeBlock(SNIPPET, language="python").render())
    assert len(write.splitlines()) == len(code.splitlines())
    for rendered in (write, code):
        assert "" not in [line.strip() for line in rendered.splitlines()], rendered
