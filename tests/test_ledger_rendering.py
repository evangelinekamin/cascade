"""Cell-width and degradation contracts for the shared ledger renderer."""

from rich.cells import cell_len
from rich.text import Text

from cascade.ui.ledger import ledger_row, section_rule
from cascade.widgets.run_panel import progress_bar
from cascade.widgets.status_bar import StatusBar


def test_ledger_rows_are_exactly_terminal_width_at_each_breakpoint():
    for width in (80, 99, 100, 139, 140, 200):
        row = ledger_row(
            width,
            who="openrouter",
            prose="a useful response that must not wrap",
            margin="z-ai/glm-5.2 · 3.4k out",
        )
        assert "\n" not in row.plain
        assert cell_len(row.plain) == width


def test_section_rules_are_exact_width_and_keep_the_hint():
    rendered = section_rule("providers", 140, hint="/model to switch")
    assert cell_len(rendered.plain) == 140
    assert rendered.plain.startswith("providers ")
    assert rendered.plain.endswith("/model to switch")


def test_progress_is_state_driven_and_single_cell():
    rendered = progress_bar(4, 10)
    assert rendered.plain == "▓▓▓▓O░░░░░"
    assert cell_len(rendered.plain) == 10
    assert progress_bar(0, 10, queued=True).plain == "░" * 10


def test_idle_status_is_one_exact_row():
    bar = StatusBar(cwd="~/Projects/cascade", branch="main", mode="build")
    rendered: Text = bar.render()
    assert "\n" not in rendered.plain
    assert cell_len(rendered.plain) == 80
