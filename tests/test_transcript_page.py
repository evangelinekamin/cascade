"""The transcript must read as one page, not as a column of loose rows.

Every assertion here is a typographic contract taken from the audit:

* Bringhurst pp.26-27 -- 45-75 characters is a satisfactory measure, 66 ideal,
  and past 80 continuous reading breaks down. Cells are characters in a
  monospace grid, so prose is capped while code and tables (where width is
  data) keep the whole ledger column.
* Bringhurst pp.37-38 -- vertical space in measured intervals: exactly ONE
  spined blank row between two turns, never a bare break in the spine.
* Bringhurst pp.39-40 -- a head binds to the text it introduces.
* Kholmatova pp.38-40 -- the speaker is the model, and it gets a name.
* Hochuli pp.15-17, pp.19-22 -- even word spacing; quantities align right.
* Universal Principles pp.77-78 -- highlight sparingly and with one technique.
"""

import re
import time

import pytest
from rich.cells import cell_len
from textual.app import App, ComposeResult

from cascade.models import display_name
from cascade.theme import PALETTE, family_tint, theme_variables
from cascade.ui.grid import fit
from cascade.widgets.code_block import CodeBlock
from cascade.widgets.message import (
    MEASURE,
    GutterLabel,
    ChatHistory,
    MessageBody,
    MessageWidget,
    _inline_format,
    _render_table,
    render_content,
)
from cascade.widgets.stream_message import StreamMessage, _ProseBody


WIDE = (160, 50)
# Below 100 columns the grid hands the gutter seven cells instead of nine.
# Every assertion about the gutter has to be made here too: a label written
# against the wide ledger overflows this one.
NARROW = (80, 24)


async def _laid_out(pilot, widget, tries: int = 20):
    """Pause until *widget* has a real size, then return it.

    A single pause is enough on an idle machine and not enough on a busy one:
    mounting queues the layout, so a size read on the next tick is sometimes
    still zero. Asserting against that raced with the whole suite's load and
    failed about one run in three. Waiting for the size the assertion is about
    keeps the assertion exact instead of loosening it to tolerate a zero.
    """
    for _ in range(tries):
        await pilot.pause()
        if widget.size.width:
            return widget.size
    return widget.size


LONG_PROSE = (
    "The measure is the width of the text column, and a monospace terminal "
    "gives away its cells for free, which is exactly why a transcript widens "
    "into an unreadable ribbon unless something stops it at the measure."
)

TABLE = (
    "| model | tokens |\n"
    "| --- | --- |\n"
    "| kimi-k3 | 1200 |\n"
    "| opus-5 | 340 |\n"
)


class _Harness(App):
    """The transcript alone, under the real stylesheet and palette."""

    CSS_PATH = "../cascade/cascade.tcss"

    def get_css_variables(self) -> dict[str, str]:
        return {**super().get_css_variables(), **theme_variables()}

    def compose(self) -> ComposeResult:
        yield ChatHistory()


def _rows(app: App) -> list[str]:
    """The screen exactly as the compositor paints it, one string per row."""
    return [strip.text for strip in app.screen._compositor.render_strips()]


def _row_index(rows: list[str], needle: str) -> int:
    for i, row in enumerate(rows):
        if needle in row:
            return i
    raise AssertionError(f"{needle!r} never rendered:\n" + "\n".join(rows))


# ---------------------------------------------------------------------------
# 1. Measure
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_prose_stops_at_the_measure_while_code_keeps_the_column():
    app = _Harness()
    async with app.run_test(size=WIDE) as pilot:
        chat = app.query_one(ChatHistory)
        message = StreamMessage("openrouter")
        chat.mount(message)
        message.feed(f"{LONG_PROSE}\n\n```python\nx = 1\n```\n\n{LONG_PROSE}\n")
        message.finish()
        await pilot.pause()

        prose = [w.size.width for w in message.query(_ProseBody) if w.size.width]
        assert prose and all(w <= MEASURE for w in prose), prose
        code = [w.size.width for w in message.query(CodeBlock)]
        assert code and all(w > MEASURE for w in code), code


@pytest.mark.asyncio
async def test_a_table_keeps_the_full_column_but_prose_does_not():
    """Width is data in a table; in a paragraph it is only fatigue."""
    app = _Harness()
    async with app.run_test(size=WIDE) as pilot:
        chat = app.query_one(ChatHistory)
        prose_row = MessageWidget("openrouter", LONG_PROSE)
        table_row = MessageWidget("openrouter", TABLE)
        chat.mount(prose_row)
        chat.mount(table_row)
        await pilot.pause()

        assert prose_row.query_one(MessageBody).size.width <= MEASURE
        assert table_row.query_one(MessageBody).size.width > MEASURE


# ---------------------------------------------------------------------------
# 2. Vertical rhythm
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_exactly_one_spined_blank_row_between_turns():
    """Both directions, because only one of them used to be on beat.

    user -> assistant was a single spined row; assistant -> user was two, the
    second of them a bare break in the spine, because the answer's bottom
    padding sat OUTSIDE the separator that draws the rule.
    """
    app = _Harness()
    async with app.run_test(size=WIDE) as pilot:
        chat = app.query_one(ChatHistory)
        chat.mount(MessageWidget("you", "ASKED"))
        answer = StreamMessage("openrouter")
        chat.mount(answer)
        answer.feed("ANSWERED\n")
        answer.finish()
        chat.mount(MessageWidget("you", "AGAIN"))
        await pilot.pause()

        rows = _rows(app)
        for above, below in (("ASKED", "ANSWERED"), ("ANSWERED", "AGAIN")):
            gap = rows[_row_index(rows, above) + 1: _row_index(rows, below)]
            assert len(gap) == 1, (above, below, gap)
            assert "\u2502" in gap[0], (above, below, repr(gap[0]))


# ---------------------------------------------------------------------------
# 3. The gutter names the speaker
# ---------------------------------------------------------------------------

def test_the_gutter_names_the_model_and_tints_it_by_family():
    label = GutterLabel("openrouter", model="z-ai/glm-5.2")
    rendered = label.render()
    assert rendered.plain.strip() == display_name("z-ai/glm-5.2")
    assert rendered.style == family_tint("z-ai/glm-5.2")


def test_an_unknown_model_still_gets_a_fitting_name():
    label = GutterLabel("openrouter", model="someco/an-extremely-long-model-name")
    assert label.render().plain.strip() == display_name(
        "someco/an-extremely-long-model-name",
    )


def test_a_message_with_no_model_falls_back_to_the_provider():
    assert GutterLabel("openrouter").render().plain.strip() == "openrout…"
    assert GutterLabel("you").render().plain.strip() == "you"
    assert GutterLabel("system").render().plain.strip() == "sys"


@pytest.mark.asyncio
async def test_the_answer_row_carries_the_model_it_reports():
    app = _Harness()
    async with app.run_test(size=WIDE) as pilot:
        chat = app.query_one(ChatHistory)
        answer = StreamMessage("openrouter")
        chat.mount(answer)
        answer.feed("done\n")
        answer.finish()
        answer.set_metadata(model="kimi-k3", tokens=10)
        await pilot.pause()

        gutter = answer.query_one(GutterLabel).render().plain.strip()
        assert gutter == display_name("kimi-k3")


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [WIDE, NARROW])
@pytest.mark.parametrize(
    "model",
    [
        "openai/gpt-5.6-terra-pro",
        "gemini-3.1-pro-preview",
        "pipenetwork/GLM-5.2-MLX-8bit",
        "xiaomi/mimo-v2.5",
        "claude-sonnet-5",
        "moonshotai/kimi-k3",
        "someco/an-extremely-long-model",
    ],
)
async def test_the_gutter_holds_its_name_on_one_row_at_every_width(model, size):
    """A name that overflows the gutter wraps, and the row loses the beat.

    `f"{name:>{width}}"` pads but never truncates, so at 80 columns every
    eight- and nine-cell name rendered as two rows -- "terra-p" over "ro" --
    which is both an unreadable label and an extra line in a rhythm that is
    supposed to be one blank spined row between turns (Bringhurst pp.37-38).
    """
    app = _Harness()
    async with app.run_test(size=size) as pilot:
        chat = app.query_one(ChatHistory)
        row = MessageWidget("openrouter", "answered", model=model)
        chat.mount(row)
        await pilot.pause()

        label = row.query_one(GutterLabel)
        gutter = fit(size[0]).gutter
        await _laid_out(pilot, label)
        assert label.size.width == gutter
        assert label.size.height == 1, label.render().plain
        rendered = label.render().plain
        assert cell_len(rendered) == gutter, repr(rendered)
        assert rendered.strip() == display_name(model, gutter)


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [WIDE, NARROW])
async def test_a_streamed_answer_names_its_model_inside_the_gutter(size):
    """The streaming row pins its own gutter width, so it needs its own guard."""
    app = _Harness()
    async with app.run_test(size=size) as pilot:
        chat = app.query_one(ChatHistory)
        answer = StreamMessage("openrouter")
        chat.mount(answer)
        answer.feed("done\n")
        answer.finish()
        answer.set_metadata(model="openai/gpt-5.6-terra-pro", tokens=10)
        await pilot.pause()

        label = answer.query_one(GutterLabel)
        gutter = fit(size[0]).gutter
        await _laid_out(pilot, label)
        assert label.size.height == 1
        assert cell_len(label.render().plain) == gutter
        assert label.render().plain.strip() == display_name(
            "openai/gpt-5.6-terra-pro", gutter,
        )


# ---------------------------------------------------------------------------
# 4. Inline code
# ---------------------------------------------------------------------------

def test_inline_code_does_not_pad_itself_into_double_word_spacing():
    assert _inline_format("run `make`, then rest.").plain == "run make, then rest."


# ---------------------------------------------------------------------------
# 5. Small type nits
# ---------------------------------------------------------------------------

def test_the_prompt_reads_at_the_same_tier_as_the_answer():
    prompt = MessageBody("hello", role="you").render()
    assert prompt.style == PALETTE.text


def test_a_heading_binds_to_the_text_below_it():
    rendered = render_content("## Findings\n\nThe first finding.\n")
    assert rendered.plain == "Findings\nThe first finding.\n"


def test_numeric_table_cells_align_right():
    table = _render_table(["| model | tokens |", "| --- | --- |", "| kimi-k3 | 12 |"])
    body = table.plain.split("\n")[-1]
    assert body.endswith("12"), repr(body)


def test_both_halves_of_an_exchange_carry_a_clock():
    """A prompt annotated with the time beside a bare answer reads lopsided.

    The prompt's clock is stamped by the live send path, which is the only
    caller that knows the row is happening NOW; the answer's rides its
    receipt. That the live path really does stamp one -- and that a restored
    row shows the time it RECORDED rather than the current time -- is held by
    tests/test_transcript_naming_and_measure.py.
    """
    prompt = MessageWidget("you", "ask", timestamp=time.strftime("%H:%M"))
    answer = StreamMessage("openrouter")
    answer.set_metadata(model="kimi-k3", tokens=10)

    assert re.fullmatch(r"\d{2}:\d{2}", prompt._timestamp)
    assert re.fullmatch(r"\d{2}:\d{2}", answer._pending_metadata["timestamp"])
