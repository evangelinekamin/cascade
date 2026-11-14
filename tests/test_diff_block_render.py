"""Borderless diff/write render regression tests."""

import io

import pytest
from rich.console import Console
from rich.text import Text

from cascade.widgets.diff_block import DiffBlock, WriteBlock


def _print(renderable) -> str:
    target = io.StringIO()
    Console(file=target, width=140, no_color=True).print(renderable)
    return target.getvalue()


def test_write_block_renders_without_card_chrome():
    rendered = WriteBlock(
        "package.json",
        '{\n  "name": "x"\n}\n',
        language="json",
    ).render()
    # One Text, like the diff block it is meant to look like: a Group printed
    # the body's leading break as a bare row between header and first line.
    assert isinstance(rendered, Text)
    output = _print(rendered)
    assert "write" in output and "package.json" in output
    assert all(line.strip() for line in output.splitlines())


def test_diff_block_is_borderless_and_aligned():
    diff = [(1, " ", "unchanged"), (2, "-", "old line"), (2, "+", "new line")]
    rendered = DiffBlock("src/main.py", diff, lines_changed=2).render()
    assert isinstance(rendered, Text)
    output = _print(rendered)
    assert "edit" in output and "src/main.py" in output
    assert "   2 -" in output and "   2 +" in output
    assert "╭" not in output and "┌" not in output


def test_long_diff_folds_only_unchanged_context_never_changes():
    diff = [(line, " ", f"context {line}") for line in range(1, 30)]
    diff += [(30, "-", "old marker"), (30, "+", "new marker")]
    diff += [(line, " ", f"tail {line}") for line in range(31, 60)]
    output = _print(DiffBlock("big.py", diff, lines_changed=2).render())
    assert "old marker" in output and "new marker" in output
    assert "unchanged" in output


def test_a_long_write_shows_its_head_and_how_much_more_there_is():
    """Regression (2026-10-27): a planner wrote a design doc and four JSON
    files back to back, and each printed in full -- about 400 lines dropped
    into the scrollback at the end of a turn."""
    body = "".join(f"line {n}\n" for n in range(1, 201))
    output = _print(WriteBlock("docs/design.md", body, language="markdown").render())

    assert "line 12" in output and "line 13" not in output
    assert "188 more lines" in output
    assert "200 lines" in output


def test_clicking_a_collapsed_write_shows_all_of_it():
    body = "".join(f"line {n}\n" for n in range(1, 201))
    block = WriteBlock("docs/design.md", body, language="markdown")

    block.on_click(_Click())

    output = _print(block.render())
    assert "line 200" in output and "more lines" not in output


def test_a_short_write_is_shown_whole():
    body = "".join(f"line {n}\n" for n in range(1, 15))

    output = _print(WriteBlock("a.py", body).render())

    assert "line 14" in output and "more lines" not in output


class _Click:
    def stop(self) -> None:
        pass


@pytest.mark.asyncio
async def test_a_real_click_on_a_mounted_write_expands_it():
    from textual.app import App, ComposeResult

    body = "".join(f"line {n}\n" for n in range(1, 41))

    class _Host(App):
        def compose(self) -> ComposeResult:
            yield WriteBlock("docs/design.md", body)

    async with _Host().run_test(size=(120, 30)) as pilot:
        block = pilot.app.query_one(WriteBlock)
        assert block.size.height == 14  # header, 12 lines, the "more" row

        await pilot.click(WriteBlock)
        await pilot.pause()

        assert block.size.height == 41
