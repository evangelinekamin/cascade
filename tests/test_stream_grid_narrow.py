"""Below 100 columns the ledger narrows its gutter; every row must follow it.

At 90 columns ``fit`` gives a seven-cell gutter. MessageWidget applied it, but
StreamMessage never set its GutterLabel's width, so a streamed assistant row
kept the nine-cell default: its spine sat two columns right of the user row's,
and its 80-cell prose body overhung the screen by two cells, clipping every
full row mid-word ("re-measur"). Separately, GutterLabel padded "you" to a
literal nine cells inside a seven-cell widget, which wrapped it to "y / ou".
"""

import re

import pytest
from textual.app import App, ComposeResult

from cascade.ui.grid import fit
from cascade.widgets.message import ChatHistory, GutterLabel, GutterSeparator, MessageWidget
from cascade.widgets.stream_message import StreamMessage

WIDTH = 90

# The first row fills the 80-cell prose column exactly: "re-measures" ends on
# column 80, so a body that overhangs the screen loses its last two letters.
ROW_ONE = "The composer re-renders on every keypress, and each of those renders re-measures"
ANSWER = (
    f"{ROW_ONE} the whole transcript before the frame is painted, "
    "which is why typing feels slow.\n"
)


class _Harness(App):
    def compose(self) -> ComposeResult:
        yield ChatHistory()


def _rows(app) -> list[str]:
    strips = app.screen._compositor.render_strips()
    return ["".join(seg.text for seg in strip) for strip in strips]


async def _render_turn(pilot, app) -> tuple[MessageWidget, StreamMessage]:
    """A user row, then the answer mounted and fed in ONE tick, as MainScreen does."""
    chat = app.query_one(ChatHistory)
    user = MessageWidget("you", "why is typing slow?")
    chat.mount(user)
    answer = StreamMessage("claude")
    chat.mount(answer)
    answer.feed(ANSWER)
    answer.finish()
    await pilot.pause()
    return user, answer


def test_the_grid_narrows_its_gutter_below_100_columns():
    """The premise: at this width the gutter is seven cells and the row fits."""
    assert fit(WIDTH).gutter == 7
    assert fit(WIDTH).total == WIDTH
    assert len(ROW_ONE) == fit(WIDTH).prose


@pytest.mark.asyncio
async def test_user_and_assistant_rows_share_one_spine_column():
    app = _Harness()
    async with app.run_test(size=(WIDTH, 40)) as pilot:
        await pilot.pause()
        user, answer = await _render_turn(pilot, app)

        columns = {separator.region.x for separator in app.query(GutterSeparator)}
        assert len(columns) == 1, columns
        user_gutter = user.query_one(GutterLabel).size.width
        answer_gutter = answer.query_one(GutterLabel).size.width
        assert user_gutter == answer_gutter == fit(WIDTH).gutter


@pytest.mark.asyncio
async def test_no_assistant_row_is_clipped():
    """The prose body must end inside its row; every source word renders whole."""
    app = _Harness()
    async with app.run_test(size=(WIDTH, 40)) as pilot:
        await pilot.pause()
        _, answer = await _render_turn(pilot, app)

        body = answer.query_one(".stream-body")
        assert body.region.right <= answer.region.right, (body.region, answer.region)

        rendered = set(" ".join(_rows(app)).split())
        missing = [word for word in ANSWER.split() if word not in rendered]
        assert not missing, missing


@pytest.mark.asyncio
async def test_the_you_label_renders_on_one_row():
    app = _Harness()
    async with app.run_test(size=(WIDTH, 40)) as pilot:
        await pilot.pause()
        await _render_turn(pilot, app)

        rows = _rows(app)
        assert any(re.match(r"^\s*you │", row) for row in rows), rows[:4]
        assert not any(re.match(r"^\s*(y|ou)\s*│", row) for row in rows), rows[:4]
