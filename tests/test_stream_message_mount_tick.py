"""A message mounted, fed and finished in ONE tick must still render.

MainScreen renders mid-turn narration and finished answers by mounting a
StreamMessage and immediately feeding it -- all before the next tick, so before
Textual runs compose(). compose() is where the prose widget is created, so feed
had nowhere to put its lines and on_mount never flushed them: the widget showed
a wall of empty gutter rows. These tests pin the same-tick path (deliberately no
pause() between mount and feed) so the fix cannot silently regress to blank rows.
"""

import pytest
from textual.app import App, ComposeResult

from cascade.widgets.code_block import CodeBlock
from cascade.widgets.message import ChatHistory
from cascade.widgets.stream_message import StreamMessage


class _Harness(App):
    def compose(self) -> ComposeResult:
        yield ChatHistory()


def _rendered_text(app) -> str:
    strips = app.screen._compositor.render_strips()
    return "\n".join("".join(seg.text for seg in strip) for strip in strips)


@pytest.mark.asyncio
async def test_prose_in_one_tick_renders_every_line():
    """mount(); feed(three lines); finish() in one tick -- all lines show."""
    app = _Harness()
    async with app.run_test(size=(140, 30)) as pilot:
        await pilot.pause()
        chat = app.query_one(ChatHistory)
        message = StreamMessage("claude")
        chat.mount(message)
        message.feed("Line one.\nLine two.\nLine three.")
        message.finish()
        await pilot.pause()

        text = _rendered_text(app)
        assert "Line one." in text
        assert "Line two." in text
        assert "Line three." in text


@pytest.mark.asyncio
async def test_fence_in_one_tick_renders_prose_code_prose_in_order():
    """A fence in the same tick keeps prose, code and post-fence prose ordered.

    The pre-fence prose is the piece that used to vanish: its pre-mount refresh
    was a no-op and the code block then cleared it. All three parts must render,
    in order, without exploding the height back into a wall of blank rows.
    """
    app = _Harness()
    async with app.run_test(size=(140, 30)) as pilot:
        await pilot.pause()
        chat = app.query_one(ChatHistory)
        message = StreamMessage("claude")
        chat.mount(message)
        message.feed("prose before\n```text\ncode line\n```\nprose after\n")
        message.finish()
        await pilot.pause()

        assert message.query(CodeBlock), "code block missing"

        text = _rendered_text(app)
        before = text.find("prose before")
        code = text.find("code line")
        after = text.find("prose after")
        assert before != -1, "pre-fence prose vanished"
        assert code != -1, "code content vanished"
        assert after != -1, "post-fence prose vanished"
        assert before < code < after, (before, code, after)

        # It must not regress to the pre-fix wall of near-empty rows.
        assert message.size.height < 30, message.size.height


@pytest.mark.asyncio
async def test_feeding_after_compose_still_works():
    """Control mirroring the working path: a pause lets compose run first.

    Guards against a fix that merely moves the bug -- the ordinary streaming
    path (feed after the widget exists) must stay correct.
    """
    app = _Harness()
    async with app.run_test(size=(140, 30)) as pilot:
        await pilot.pause()
        chat = app.query_one(ChatHistory)
        message = StreamMessage("claude")
        chat.mount(message)
        await pilot.pause()  # let compose create the prose widget first

        message.feed("Line one.\nLine two.")
        message.finish()
        await pilot.pause()

        text = _rendered_text(app)
        assert "Line one." in text
        assert "Line two." in text
