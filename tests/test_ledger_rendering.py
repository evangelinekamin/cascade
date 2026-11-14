"""Cell-width and degradation contracts for the shared ledger renderer."""

from rich.cells import cell_len
from rich.text import Text

from cascade.ui.ledger import ledger_row, section_rule
from cascade.widgets.run_panel import progress_bar
from cascade.widgets.status_bar import StatusBar, _compact_tokens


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


def test_compact_tokens_is_exact_below_ten_thousand_and_abbreviated_above():
    assert _compact_tokens(0) == "0"
    assert _compact_tokens(8_421) == "8,421"
    assert _compact_tokens(128_500) == "128.5k"
    assert _compact_tokens(1_240_000) == "1.24M"


def test_status_bar_draws_the_provider_and_running_token_total():
    """The provider lane label and the session token total are both live,
    accumulated values -- and both were stored but never rendered."""
    bar = StatusBar(
        cwd="~/proj",
        branch="main",
        mode="build",
        provider="claude",
        model="claude-opus-4-8",
        provider_tokens={"claude": 128_000, "gemini": 500},
    )
    plain = bar.render().plain
    assert "claude" in plain  # provider lane label, previously undrawn
    assert "128.5k tok" in plain  # summed running total, previously undrawn
    # Width contract holds with the two new segments in place.
    assert cell_len(plain) == 80


def test_status_bar_shows_a_placeholder_token_total_before_any_turn():
    """Zero accounted tokens must read as a neutral placeholder, never a
    fabricated count -- a hollow number is worse than none."""
    bar = StatusBar(cwd="~/proj", branch="main", mode="build", provider="kimi")
    plain = bar.render().plain
    assert "tok" not in plain  # nothing invented before a real count exists
    assert "—" in plain  # the neutral placeholder is present
    assert "kimi" in plain  # provider is still surfaced

    # Once a real count arrives, it is drawn.
    bar.update_tokens({"kimi": 12_300})
    refreshed = bar.render().plain
    assert "12.3k tok" in refreshed
