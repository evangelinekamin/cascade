"""A tool-loop turn's receipt must survive being set before compose runs.

MainScreen renders a finished agentic answer by mounting a StreamMessage,
feeding it and calling set_metadata in the same tick. compose has not run yet
at that point, so MessageMargin does not exist and set_metadata's query failed
silently: the streamed chat path (whose widget had long been mounted) showed
model, tokens and time, while every tool-loop turn showed an empty margin.
"""

import re

import pytest
from textual.app import App, ComposeResult

from cascade.models import display_name
from cascade.widgets.message import ChatHistory, GutterLabel, MessageMargin
from cascade.widgets.stream_message import StreamMessage

WALL_TIME = re.compile(r"^\d+\.\ds$")
CLOCK = re.compile(r"^\d{2}:\d{2}$")

# The model named itself in the receipt until the gutter took over naming the
# speaker; the margin now opens with the turn's clock, matching a prompt row.
MODEL = "claude-opus-4-8"


class _Harness(App):
    def compose(self) -> ComposeResult:
        yield ChatHistory()


def _rendered_text(app) -> str:
    strips = app.screen._compositor.render_strips()
    return "\n".join("".join(seg.text for seg in strip) for strip in strips)


def _margin_lines(message: StreamMessage) -> list[str]:
    return message.query_one(MessageMargin).render().plain.split("\n")


def _assert_receipt(message: StreamMessage) -> None:
    lines = _margin_lines(message)
    assert CLOCK.match(lines[0]) and lines[1] == "1.2k out", lines
    assert len(lines) == 4 and WALL_TIME.match(lines[2]) and lines[3] == "direct", lines
    gutter = message.query_one(GutterLabel).render().plain.strip()
    assert gutter == display_name(MODEL), gutter


@pytest.mark.asyncio
async def test_metadata_set_before_compose_reaches_the_margin():
    """mount(); feed(); set_metadata(); finish() in ONE tick -- the receipt shows."""
    app = _Harness()
    async with app.run_test(size=(140, 50)) as pilot:
        await pilot.pause()
        chat = app.query_one(ChatHistory)
        message = StreamMessage("claude")
        chat.mount(message)
        message.feed("The answer.\n")
        message.set_metadata(model=MODEL, tokens=1234, route="direct")
        message.finish()
        await pilot.pause()

        _assert_receipt(message)
        text = _rendered_text(app)
        assert display_name(MODEL) in text and "1.2k out" in text


@pytest.mark.asyncio
async def test_metadata_set_after_compose_still_reaches_the_margin():
    """Control mirroring the streamed path: the widget is long mounted."""
    app = _Harness()
    async with app.run_test(size=(140, 50)) as pilot:
        await pilot.pause()
        chat = app.query_one(ChatHistory)
        message = StreamMessage("claude")
        chat.mount(message)
        await pilot.pause()  # let compose create the margin first

        message.feed("The answer.\n")
        message.set_metadata(model=MODEL, tokens=1234, route="direct")
        message.finish()
        await pilot.pause()

        _assert_receipt(message)
