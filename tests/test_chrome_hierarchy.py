"""Hierarchy and honesty contracts for Cascade's chrome.

The status bar, the tool ledger and the code blocks all answer the same
question -- "what is happening right now?" -- so the thing that changes has to
be the thing you read first, and it has to be set in ink you can actually read.

  * Identity is MODEL first, lane second: with every mode on one gateway the
    lane is the constant and the model is the variable (Refactoring UI pp.31-41).
  * A figure is written by ``format_money`` so its provenance rides in its own
    ink, and "nothing yet" has one spelling, not three (WCAG SC 3.2.4).
  * Data never falls below the ``muted`` tier; ``ghost`` is non-text ink only
    (WCAG 2.2 SC 1.4.3).
"""

from rich.cells import cell_len

from cascade.context.cost_source import ESTIMATED, SUBSCRIPTION
from cascade.models import MODE_BINDINGS, display_name
from cascade.theme import PALETTE
from cascade.widgets.diff_block import DiffBlock, WriteBlock
from cascade.widgets.status_bar import StatusBar
from cascade.widgets.tool_call import _ToolActivityRow, _ToolOverflow


def _bar(**kwargs) -> StatusBar:
    defaults = dict(cwd="~/Projects/cascade", branch="main", mode="build")
    return StatusBar(**{**defaults, **kwargs})


def _spans_styled(rendered, style: str) -> str:
    """Every character rendered in *style*, concatenated."""
    plain = rendered.plain
    return "".join(
        plain[span.start:span.end]
        for span in rendered.spans
        if str(span.style) == style
    )


# --- 1. identity: the model is the thing that changes -----------------------

def test_identity_names_the_model_of_every_mode_binding():
    for mode, binding in MODE_BINDINGS.items():
        bar = _bar(
            mode=mode, provider=binding["provider"], model=binding["model"],
        )
        plain = bar.render().plain
        name = display_name(binding["model"])
        assert name, f"{mode} has no display name"
        assert name in plain, f"{mode}: {name!r} missing from {plain!r}"


def test_identity_puts_the_model_first_and_the_lane_after():
    bar = _bar(provider="openrouter", model="z-ai/glm-5.2")
    identity = bar._render_identity(26).plain
    assert identity.index("glm-5.2") < identity.index("openrouter")


def test_identity_drops_the_lane_before_the_model_when_squeezed():
    bar = _bar(provider="openrouter", model="z-ai/glm-5.2")
    wide = bar._render_identity(26).plain
    narrow = bar._render_identity(9).plain
    assert "openrouter" in wide
    assert "glm-5.2" in narrow
    assert "openrouter" not in narrow


def test_location_squeezes_the_cwd_to_a_basename_before_cutting_the_branch():
    bar = _bar(branch="feat/ledger-ui-and-provider-lanes")
    tight = bar._render_location(44).plain
    assert "feat/ledger-ui-and-provider-lanes" in tight
    assert "~/Projects" not in tight
    assert "cascade" in tight


# --- 2. money ---------------------------------------------------------------

def test_a_fraction_of_a_cent_turn_is_visible():
    bar = _bar()
    bar.update_cost(0.004, source=ESTIMATED)
    assert "0.004" in bar.render().plain


def test_a_subscription_lane_says_included_rather_than_zero():
    bar = _bar()
    bar.update_cost(0.0, source=SUBSCRIPTION)
    plain = bar.render().plain
    assert "incl." in plain
    assert "$0.00" not in plain


# --- 3. one spelling for "nothing yet" --------------------------------------

def test_never_measured_values_all_read_as_one_dash():
    plain = _bar().render().plain
    assert "$0.00" not in plain
    assert "0%" not in plain
    assert plain.count("—") == 3  # tokens, cost, context


def test_unknown_right_now_reads_as_a_question_mark():
    bar = _bar()
    bar.update_context(None, 0, 0, 0)
    assert "?" in bar.render().plain


# --- 4. contrast tiers ------------------------------------------------------

def test_the_status_placeholder_is_readable_not_ghost():
    rendered = _bar().render()
    assert "—" not in _spans_styled(rendered, PALETTE.ghost)
    assert "—" in _spans_styled(rendered, PALETTE.muted)


def test_no_data_string_in_the_ghost_tier():
    """``ghost`` carries ink, never words: empty bar cells and fold dashes."""
    lines = [(n, " ", f"line {n}") for n in range(1, 41)]
    lines[20] = (21, "+", "changed")
    rendered = DiffBlock("cascade/a.py", lines, lines_changed=1).render()
    assert "unchanged" in rendered.plain  # the fold row is actually exercised
    ghost = _spans_styled(rendered, PALETTE.ghost)
    assert ghost.strip("░▌┄ ") == ""

    overflow = _ToolOverflow(3).render()
    assert "more" not in _spans_styled(overflow, PALETTE.ghost)


def test_a_write_blocks_line_count_is_readable():
    rendered = WriteBlock("a.py", "one\ntwo\n").render()
    top = rendered.renderables[0]
    assert "2 lines" in _spans_styled(top, PALETTE.muted)


# --- 5. the tool ledger names the call --------------------------------------

def test_a_grep_row_names_the_pattern_it_searched_for():
    row = _ToolActivityRow(
        "grep_files",
        {"path": "cascade", "pattern": "PALETTE"},
        '{"result": "a\\nb\\nc"}',
    )
    assert "PALETTE" in row.render().plain


def test_a_read_row_still_names_the_path():
    row = _ToolActivityRow(
        "read_file", {"path": "cascade/theme.py"}, '{"result": "x"}',
    )
    assert "cascade/theme.py" in row.render().plain


def test_the_duration_column_is_right_aligned():
    """Numerals in a column align on their last digit (Hochuli pp.19-22)."""
    def rendered(ms: int) -> str:
        return _ToolActivityRow(
            "run_command",
            {"command": "pytest -q", "_duration_ms": ms},
            '{"result": "ok"}',
        ).render().plain

    short = rendered(1500)
    long = rendered(820)
    assert short.index("1.5s") + len("1.5s") == long.index("820ms") + len("820ms")


# --- 6. blocks are ledger rows, not cards -----------------------------------

def test_blocks_carry_no_vertical_margin():
    from cascade.widgets.code_block import CodeBlock

    for widget in (CodeBlock, DiffBlock, WriteBlock):
        assert "margin: 1 0" not in widget.DEFAULT_CSS


def test_the_status_row_is_still_exactly_one_terminal_width_row():
    rendered = _bar(provider="openrouter", model="z-ai/glm-5.2").render()
    assert "\n" not in rendered.plain
    assert cell_len(rendered.plain) == 80


def test_an_unconfigured_provider_row_stays_readable():
    """A lane with no key is quieter than a live one, not illegible."""
    from cascade.widgets.header import ProviderGhostTable

    rows = ProviderGhostTable({}, "kimi").rows(140)
    joined = "".join(row.plain for row in rows)
    assert "no key" in joined
    styles = {str(span.style) for row in rows for span in row.spans}
    assert PALETTE.faint not in styles


# --- 7. the squeeze order is a property of the ROW, not of one slot ---------

def _rendered_at(bar: StatusBar, width: int):
    """``bar.render()`` as the allocator sees a terminal *width* cells wide."""
    from unittest.mock import patch

    from textual.geometry import Size

    with patch.object(type(bar), "size", Size(width, 1)):
        return bar.render()


def _loaded_bar() -> StatusBar:
    bar = _bar(provider="openrouter", model="z-ai/glm-5.2")
    bar.update_tokens({"openrouter": 48_200})
    bar.update_context(5_000, 10_000, 8_000, 3)
    bar.update_cost(0.28, source=ESTIMATED)
    return bar


def test_a_squeezed_row_keeps_the_spend_and_drops_the_lane():
    """The lane is the constant; the figure is the news (Tufte pp.50-51).

    ``_render_identity`` yields the lane first only once the identity slot is
    itself squeezed, and the allocator used to fund identity at its full width
    ahead of context, tokens and cost -- so a 60-cell terminal kept the word
    "openrouter" and lost the dollar figure entirely.
    """
    plain = _rendered_at(_loaded_bar(), 60).plain
    assert "glm-5.2" in plain
    assert "0.28" in plain
    assert "openrouter" not in plain


def test_a_wide_row_still_names_the_lane():
    plain = _rendered_at(_loaded_bar(), 140).plain
    assert "glm-5.2" in plain
    assert "openrouter" in plain
    assert "0.28" in plain


def test_the_compaction_count_is_readable_data_not_a_faint_hint():
    """``⟳3`` is a count. Data never falls below ``muted`` (theme.Palette)."""
    rendered = _rendered_at(_loaded_bar(), 140)
    assert "3" not in _spans_styled(rendered, PALETTE.faint)
    assert "3" in _spans_styled(rendered, PALETTE.muted)


def test_a_glob_row_names_the_pattern_it_matched():
    """The needle, not the haystack -- the same defect grep already fixed."""
    row = _ToolActivityRow(
        "glob_files",
        {"pattern": "test_*.py", "path": "tests"},
        '{"result": "tests/test_a.py"}',
    )
    assert "test_*.py" in row.render().plain


# --- 8. the same tier contract, everywhere a value is written ---------------

def test_a_run_panel_names_its_run_in_readable_ink():
    from cascade.widgets.run_panel import RunPanel

    panel = RunPanel("openrouter")
    panel._run_id = "a1b2c3"
    rendered = _rendered_at(panel, 140)
    assert "a1b2c3" in _spans_styled(rendered, PALETTE.muted)
    assert "a1b2c3" not in _spans_styled(rendered, PALETTE.faint)


def test_a_checklist_row_writes_its_number_state_and_duration_readably():
    """Row numbers, "queued"/"needs 2" and a duration are all values."""
    from cascade.swarm.events import RunView, TaskStatus, TaskView
    from cascade.widgets.cascade_panel import CascadeRunPanel

    panel = CascadeRunPanel()
    panel._objective = "ship it"
    panel._view = RunView(tasks=(
        TaskView("1", "first", status=TaskStatus.SUCCEEDED, seconds=3.0),
        TaskView("2", "second", depends_on=("1",)),
        TaskView("3", "third", status=TaskStatus.SKIPPED),
    ))
    rendered = _rendered_at(panel, 100)
    quiet = _spans_styled(rendered, PALETTE.ghost) + _spans_styled(
        rendered, PALETTE.faint,
    )
    for value in ("3s", "needs 1", "skipped", "2."):
        assert value in rendered.plain, value
        assert value not in quiet, value


def test_a_message_margin_is_data_not_a_hint():
    from cascade.widgets.message import MessageMargin

    margin = MessageMargin(model="glm-5.2", tokens=2400, wall_time="4.1s")
    assert str(margin.render().style) == PALETTE.muted
    assert PALETTE.faint not in MessageMargin.DEFAULT_CSS


def test_the_exit_receipt_writes_its_session_id_readably():
    from cascade.screens.exit import SessionReceipt

    row = SessionReceipt._meta_row(
        object.__new__(SessionReceipt), 100, "session", "20260902-1a2b", "resumable",
    )
    assert "20260902-1a2b" in _spans_styled(row, PALETTE.muted)
