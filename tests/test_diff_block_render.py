"""Borderless diff/write render regression tests."""

import io

from rich.console import Console, Group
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
    assert isinstance(rendered, Group)
    output = _print(rendered)
    assert "write" in output and "package.json" in output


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
