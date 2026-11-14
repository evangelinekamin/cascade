"""A finished answer must not render as a wall of blank space.

Reproduces the real failure: a turn's final answer (175 lines, 11 fenced code
blocks) rendered at 2,985 rows instead of ~200 -- roughly 500 screens of
near-empty space. The cause was a segment mounted onto the message itself
rather than into its prose column, which squeezed the `1fr` prose sibling to a
single column so a 376-character line wrapped to 371 rows.

It only happened when a fence closed before ``on_mount`` had run, i.e. when a
caller mounts and feeds in the same tick -- which is exactly how a finished
answer and mid-turn narration are rendered.
"""

import pytest
from textual.app import App, ComposeResult

from cascade.widgets.code_block import CodeBlock
from cascade.widgets.message import ChatHistory
from cascade.widgets.stream_message import StreamMessage, _ProseBody

LONG_LINE = (
    "This happens because the default `npm test` command runs plain Vitest, "
    "while these suites require the Cloudflare Vitest pool configuration. No "
    "Worker-pool Vitest configuration is present. Consequently, the claimed "
    "end-to-end properties -- Turnstile behavior, zero KV writes on failed "
    "Turnstile, R2 landing, and rate limiting -- are **not verified**."
)

# The shape that broke: prose, a closed fence, then a line wider than the
# prose column.
FENCE_THEN_LONG_PROSE = (
    "The tests that would validate minting fail at import time:\n"
    "\n"
    "```text\n"
    "Cannot find package 'cloudflare:test'\n"
    "test/mint.test.ts\n"
    "```\n"
    "\n"
    f"{LONG_LINE}\n"
)


class _Harness(App):
    def compose(self) -> ComposeResult:
        yield ChatHistory()


async def _render(pilot, app, source: str) -> StreamMessage:
    """Mount and feed in ONE tick, the way a finished answer is rendered."""
    chat = app.query_one(ChatHistory)
    message = StreamMessage("openrouter")
    chat.mount(message)
    message.feed(source)
    message.finish()
    await pilot.pause()
    return message


@pytest.mark.asyncio
async def test_a_fence_before_mount_does_not_explode_the_height():
    app = _Harness()
    async with app.run_test(size=(140, 50)) as pilot:
        await pilot.pause()
        message = await _render(pilot, app, FENCE_THEN_LONG_PROSE)

        source_lines = FENCE_THEN_LONG_PROSE.count("\n")
        # Generous ceiling: the bug rendered this at 371+ rows.
        assert message.size.height < source_lines * 4, (
            f"{message.size.height} rows for {source_lines} source lines"
        )


@pytest.mark.asyncio
async def test_every_segment_lands_in_the_prose_column():
    """The message is a horizontal grid; a stray cell is what broke the width."""
    app = _Harness()
    async with app.run_test(size=(140, 50)) as pilot:
        await pilot.pause()
        message = await _render(pilot, app, FENCE_THEN_LONG_PROSE)

        body = message.query_one(".stream-body")
        for widget in message.query(CodeBlock):
            assert widget in body.walk_children(), "code block escaped the column"
        for widget in message.query(_ProseBody):
            assert widget in body.walk_children(), "prose escaped the column"


@pytest.mark.asyncio
async def test_no_prose_segment_collapses_to_one_column():
    """A one-column prose body wraps every character onto its own row."""
    app = _Harness()
    async with app.run_test(size=(140, 50)) as pilot:
        await pilot.pause()
        message = await _render(pilot, app, FENCE_THEN_LONG_PROSE)

        widths = [w.size.width for w in message.query(_ProseBody)]
        assert widths and all(width > 10 for width in widths), widths


@pytest.mark.asyncio
async def test_many_fences_stay_proportional():
    """The real answer had 11 code blocks; height must track content."""
    source = "".join(
        f"Paragraph {i} explaining something at length. {LONG_LINE}\n\n"
        f"```text\nsample output {i}\n```\n\n"
        for i in range(11)
    )
    app = _Harness()
    async with app.run_test(size=(140, 50)) as pilot:
        await pilot.pause()
        message = await _render(pilot, app, source)

        assert message.size.height < source.count("\n") * 4, message.size.height


@pytest.mark.asyncio
async def test_feeding_after_mount_still_works():
    """The ordinary streaming path must be unaffected."""
    app = _Harness()
    async with app.run_test(size=(140, 50)) as pilot:
        chat = app.query_one(ChatHistory)
        message = StreamMessage("openrouter")
        chat.mount(message)
        await pilot.pause()  # let on_mount run first this time

        for chunk in FENCE_THEN_LONG_PROSE.splitlines(keepends=True):
            message.feed(chunk)
        message.finish()
        await pilot.pause()

        assert message.query(CodeBlock)
        assert message.size.height < FENCE_THEN_LONG_PROSE.count("\n") * 4
