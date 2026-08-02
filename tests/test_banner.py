"""Tests for the compact first-launch and returning-project wordmarks."""

from rich.cells import cell_len
from rich.text import Text

from cascade.ui.banner import render_banner


def test_first_launch_wordmark_is_three_rows():
    rendered = render_banner(version="0.3.0", first_launch=True)
    assert isinstance(rendered, Text)
    rows = rendered.plain.splitlines()
    assert len(rows) == 3
    assert rows[-1].endswith("cascade  0.3.0")
    assert all("▁" in row for row in rows)


def test_returning_project_wordmark_is_one_ready_row():
    rendered = render_banner(version="0.3.0", first_launch=False)
    assert rendered.plain == "  ▚ cascade 0.3.0 · ready"


def test_wordmarks_fit_a_narrow_terminal():
    for first_launch in (True, False):
        for row in render_banner(first_launch=first_launch).plain.splitlines():
            assert cell_len(row) < 50
