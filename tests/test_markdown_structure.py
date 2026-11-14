"""Markdown must keep its shape after it wraps.

* Bringhurst pp.70-72 -- a list is clarified by spatial position: the marker
  hangs in the margin and every line of the item aligns on the text edge.
* Universal Principles of Design, Alignment p.55 -- items align on the text
  edge, not on the bullet.
* Beier, Typeface Legibility pp.62-63 -- two rules that mean different things
  need a distinguishing feature, not just a different colour.
* WCAG 2.2 SC 1.4.1 -- colour may not be the only carrier of a distinction.
"""

import pytest
from textual.app import App, ComposeResult

from cascade.theme import theme_variables
from cascade.widgets.message import ChatHistory, MessageWidget
from cascade.widgets.stream_message import StreamMessage, _ProseBody


WIDE = (160, 50)

# The wide grid: nine gutter cells, then a three-cell spine whose rule sits in
# the middle of it, then prose.
SPINE_COL = 10
PROSE_COL = 12

LONG = (
    "a list item long enough that it has to wrap somewhere well past the "
    "measure, which is exactly where its shape used to collapse back onto "
    "the marker column"
)


class _Harness(App):
    CSS_PATH = "../cascade/cascade.tcss"

    def get_css_variables(self) -> dict[str, str]:
        return {**super().get_css_variables(), **theme_variables()}

    def compose(self) -> ComposeResult:
        yield ChatHistory()


async def _laid_out(pilot, widget, tries: int = 20):
    """Pause until *widget* has a real size (see tests/test_transcript_page)."""
    for _ in range(tries):
        await pilot.pause()
        if widget.size.width:
            return widget.size
    return widget.size


def _rows(app: App) -> list[str]:
    return [strip.text for strip in app.screen._compositor.render_strips()]


def _block(rows: list[str], needle: str) -> list[str]:
    """The row holding *needle* and every following non-empty prose row."""
    for i, row in enumerate(rows):
        if needle in row:
            start = i
            break
    else:
        raise AssertionError(f"{needle!r} never rendered:\n" + "\n".join(rows))
    end = start + 1
    while end < len(rows) and rows[end][PROSE_COL:].strip():
        end += 1
    return rows[start:end]


async def _painted(content: str):
    app = _Harness()
    async with app.run_test(size=WIDE) as pilot:
        chat = app.query_one(ChatHistory)
        row = MessageWidget("openrouter", content)
        chat.mount(row)
        await _laid_out(pilot, row)
        await pilot.pause()
        return _rows(app)


@pytest.mark.asyncio
async def test_a_wrapped_bullet_hangs_under_its_text():
    rows = await _painted(f"- {LONG}")
    block = _block(rows, "a list item long enough")
    assert len(block) > 1, block
    assert block[0][PROSE_COL] == "-"
    for line in block[1:]:
        # The marker column stays empty; the text edge is where the item lives.
        assert line[PROSE_COL:PROSE_COL + 2] == "  ", repr(line)
        assert line[PROSE_COL + 2] != " ", repr(line)


@pytest.mark.asyncio
async def test_a_wrapped_numbered_item_hangs_under_its_text():
    rows = await _painted(f"1. {LONG}")
    block = _block(rows, "a list item long enough")
    assert len(block) > 1, block
    assert block[0][PROSE_COL:PROSE_COL + 2] == "1."
    for line in block[1:]:
        assert line[PROSE_COL:PROSE_COL + 3] == "   ", repr(line)
        assert line[PROSE_COL + 3] != " ", repr(line)


@pytest.mark.asyncio
async def test_a_nested_list_indents_under_its_parent():
    rows = await _painted("- parent item\n  - nested item\n")
    parent = _block(rows, "parent item")[0]
    nested = next(r for r in rows if "nested item" in r)
    assert parent[PROSE_COL] == "-"
    assert nested[PROSE_COL:PROSE_COL + 2] == "  "
    assert nested[PROSE_COL + 2] == "-"


@pytest.mark.asyncio
async def test_a_wrapped_blockquote_repeats_its_bar():
    rows = await _painted(f"> {LONG}")
    block = _block(rows, "a list item long enough")
    assert len(block) > 1, block
    for line in block:
        assert line[PROSE_COL] == "▏", repr(line)


@pytest.mark.asyncio
async def test_the_quote_bar_is_not_the_spine_glyph():
    rows = await _painted("> a quoted note")
    line = next(r for r in rows if "a quoted note" in r)
    assert line[SPINE_COL] == "│"
    assert line[PROSE_COL] != line[SPINE_COL]


# ---------------------------------------------------------------------------
# The same contract on the streaming path
#
# MessageWidget carries prompts, system rows and resumed history; every LIVE
# model answer is mounted into StreamMessage and stays there after finish().
# A shape guaranteed on one widget and not the other is not guaranteed at all,
# so each assertion above is made again against the widget that paints the
# answers.
# ---------------------------------------------------------------------------

async def _streamed(content: str, size=WIDE):
    app = _Harness()
    async with app.run_test(size=size) as pilot:
        chat = app.query_one(ChatHistory)
        row = StreamMessage("openrouter")
        chat.mount(row)
        row.feed(content)
        row.finish()
        await _laid_out(pilot, row)
        for body in row.query(_ProseBody):
            await _laid_out(pilot, body)
        await pilot.pause()
        return _rows(app)


@pytest.mark.asyncio
async def test_a_streamed_bullet_hangs_under_its_text():
    rows = await _streamed(f"- {LONG}\n")
    block = _block(rows, "a list item long enough")
    assert len(block) > 1, block
    assert block[0][PROSE_COL] == "-"
    for line in block[1:]:
        assert line[PROSE_COL:PROSE_COL + 2] == "  ", repr(line)
        assert line[PROSE_COL + 2] != " ", repr(line)


@pytest.mark.asyncio
async def test_a_streamed_numbered_item_hangs_under_its_text():
    rows = await _streamed(f"1. {LONG}\n")
    block = _block(rows, "a list item long enough")
    assert len(block) > 1, block
    assert block[0][PROSE_COL:PROSE_COL + 2] == "1."
    for line in block[1:]:
        assert line[PROSE_COL:PROSE_COL + 3] == "   ", repr(line)
        assert line[PROSE_COL + 3] != " ", repr(line)


@pytest.mark.asyncio
async def test_a_streamed_blockquote_repeats_its_bar():
    rows = await _streamed(f"> {LONG}\n")
    block = _block(rows, "a list item long enough")
    assert len(block) > 1, block
    for line in block:
        assert line[PROSE_COL] == "▏", repr(line)


@pytest.mark.asyncio
async def test_a_streamed_list_keeps_its_shape_on_the_narrow_grid():
    """Below 100 columns the gutter is seven cells, so prose starts at ten."""
    narrow_prose = 10
    rows = await _streamed(f"- {LONG}\n", size=(80, 24))
    block = _block(rows, "a list item long enough")
    assert len(block) > 1, block
    assert block[0][narrow_prose] == "-"
    for line in block[1:]:
        assert line[narrow_prose:narrow_prose + 2] == "  ", repr(line)
        assert line[narrow_prose + 2] != " ", repr(line)


@pytest.mark.asyncio
async def test_a_paren_marked_list_is_a_list():
    """`1)` is an ordered marker too, and the parser accepts it.

    The fast path that skips markdown parsing has to know every marker the
    renderer knows, or a message whose only structure is a `)` list reaches
    the screen as flat prose -- correct only when some unrelated marker
    happens to appear elsewhere in the same message.
    """
    rows = await _painted(f"1) {LONG}")
    block = _block(rows, "a list item long enough")
    assert len(block) > 1, block
    assert block[0][PROSE_COL:PROSE_COL + 2] == "1)"
    for line in block[1:]:
        assert line[PROSE_COL:PROSE_COL + 3] == "   ", repr(line)
        assert line[PROSE_COL + 3] != " ", repr(line)


@pytest.mark.asyncio
async def test_a_quote_inside_a_list_stays_under_its_item():
    """A quoted aside belongs to the item that introduces it.

    Bringhurst pp.70-72 -- position is what states the relation. Rendered at
    the prose column the bar reads as a sibling of the list rather than as
    part of the item above it, which is the one thing the indent carries.
    """
    rows = await _painted("- parent item\n  > a quoted aside\n- second item")
    quote = next(r for r in rows if "a quoted aside" in r)
    assert quote[PROSE_COL:PROSE_COL + 2] == "  ", repr(quote)
    assert quote[PROSE_COL + 2] == "▏", repr(quote)


@pytest.mark.asyncio
async def test_a_streamed_quote_inside_a_list_stays_under_its_item():
    rows = await _streamed("- parent item\n  > a quoted aside\n- second item\n")
    quote = next(r for r in rows if "a quoted aside" in r)
    assert quote[PROSE_COL:PROSE_COL + 2] == "  ", repr(quote)
    assert quote[PROSE_COL + 2] == "▏", repr(quote)
