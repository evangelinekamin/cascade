"""The money vocabulary as the running app actually renders it.

``format_money`` was honest as a pure function while every surface that calls
it threw the provenance away: the status bar defaulted to ESTIMATED whatever
the state had recorded, the subscription label was never produced by any caller
at all, and a flat-rate turn still landed in the ledger as "$0.00" -- the one
error the whole vocabulary exists to prevent.

These tests drive the widgets and the state, not the formatter, so a green
formatter can no longer hide a lying surface.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

from cascade.context.cost_source import (
    ESTIMATED,
    FREE,
    REPORTED,
    SUBSCRIPTION,
    UNKNOWN,
    format_money,
)
from cascade.context.pricing import Usage, priced_cost
from cascade.state import CascadeState
from cascade.widgets.status_bar import StatusBar


def _bar(**kwargs) -> StatusBar:
    defaults = dict(cwd="~/Projects/cascade", branch="main", mode="build")
    return StatusBar(**{**defaults, **kwargs})


# --- the status bar keeps the provenance the state recorded -----------------

def test_a_reported_session_is_not_rendered_as_an_estimate():
    """A receipt from the gateway must not acquire a tilde on its way out."""
    state = CascadeState()
    state.update_cost("openrouter", 0.28, "openai/gpt-5.6-luna", REPORTED)

    bar = _bar()
    bar.update_cost(*state.cost_reading())

    assert "$0.28" in bar.render().plain
    assert "~$0.28" not in bar.render().plain


def test_a_subscription_session_says_included_rather_than_zero():
    """The claude -p lane: real usage, no per-token bill, no dollar figure."""
    cost, source = priced_cost(
        "claude", "claude-fable-5", Usage(input=118000, output=3200),
        subscription=True,
    )
    assert (cost, source) == (None, SUBSCRIPTION)

    state = CascadeState()
    state.update_cost("claude", cost, "claude-fable-5", source)

    bar = _bar()
    bar.update_cost(*state.cost_reading())
    plain = bar.render().plain

    assert "incl." in plain
    assert "$0.00" not in plain


def test_metered_spend_beside_a_subscription_lane_discloses_both():
    state = CascadeState()
    state.update_cost("claude", None, "claude-fable-5", SUBSCRIPTION)
    state.update_cost("openrouter", 0.28, "openai/gpt-5.6-luna", REPORTED)

    bar = _bar()
    bar.update_cost(*state.cost_reading())

    assert "$0.28+" in bar.render().plain


def test_an_unmetered_session_never_reports_a_measured_zero():
    state = CascadeState()
    state.update_cost("claude", None, "claude-fable-5", UNKNOWN)

    cost, source, subscription = state.cost_reading()
    assert cost is None
    assert "$" not in format_money(cost, source, subscription=subscription)


def test_the_cost_cell_sheds_precision_rather_than_clipping_the_number():
    """The ledger fits fields by truncation; the figure must fit on its own."""
    bar = _bar()
    bar.update_cost(1234.5678, REPORTED)

    cell = bar._render_cost(6).plain

    assert len(cell) <= 6
    assert "…" not in cell
    assert cell.strip() == "$1235"


# --- an escalated turn keeps its cost and its tokens on one row -------------

def _screen(state) -> SimpleNamespace:
    return SimpleNamespace(
        _stop_activity_poll=lambda: None,
        _thinking=None,
        _set_input_locked=lambda locked: None,
        _refresh_context_display=lambda: None,
        query_one=MagicMock(side_effect=Exception("no widget in unit test")),
        _effective_provider=lambda provider: (provider, f"{provider}-model"),
        _current_model=lambda provider="": f"{provider}-model",
        app=SimpleNamespace(state=state, record_message=lambda *a, **k: None),
    )


def test_an_escalated_turn_credits_each_lane_its_own_model():
    """Cost keyed to "" while tokens key to the model split one lane in two."""
    from cascade.screens.main import MainScreen

    state = CascadeState()
    MainScreen._on_stream_done(
        _screen(state), "openai", "text", 100, 40,
        (("openai", 70, 20), ("claude", 30, 20)),
        (("openai", 0.10), ("claude", 0.20)),
        None, REPORTED, 3,
    )

    rows = {(row["lane"], row["model"]): row for row in state.usage_rows()}
    assert set(rows) == {("openai", "openai-model"), ("claude", "claude-model")}
    assert rows[("claude", "claude-model")]["cost"] == 0.20
    assert rows[("claude", "claude-model")]["input"] == 30


# --- the receipt and its total agree on one default -------------------------

def test_the_receipt_never_asserts_a_measured_zero_it_did_not_measure():
    from cascade.screens.exit import SessionReceipt

    receipt = SessionReceipt(
        "sid", "1m", 1, 1, {},
        rows=[{
            "lane": "claude", "model": "claude-fable-5",
            "input": 236000, "output": 6400, "rounds": 6,
            "cost": 0.0, "cost_source": "",
        }],
    )
    receipt.skip_animation()

    row = receipt._provider_row(120, "claude", "claude-fable-5", 236000, 6400, 0.0, "")
    total = receipt._total_row(120, 236000, 6400)

    assert "$0.00" not in row.plain
    assert "$0.00" not in total.plain


# --- the formatter's remaining rough edges ----------------------------------

def test_ten_cents_in_a_narrow_cell_is_ten_cents_not_less_than_a_penny():
    assert format_money(0.0999, REPORTED, width=6).strip() == "$0.10"


def test_a_figure_with_no_recorded_source_is_shown_as_an_estimate():
    # Discarding a real figure because nobody labelled it is the opposite
    # failure to inventing one: the number happened, the label did not.
    assert format_money(0.28, "") == "~$0.28"
    assert format_money(None, "") == "—"


def test_a_free_lane_beside_subscription_work_still_discloses_it():
    assert format_money(0.0, FREE, subscription=True) == "$0+"


def test_a_non_finite_figure_is_no_figure():
    assert format_money(float("nan"), REPORTED) == "—"
    assert format_money(float("inf"), ESTIMATED) == "—"


# --- the flat-rate lane is priced as one, not from the rate table ------------

def _priced(lane: str, model: str, proxy: bool):
    from cascade.screens.main import MainScreen

    screen = SimpleNamespace(
        _providers={lane: SimpleNamespace(_use_cli_proxy=proxy)},
    )
    screen._lane_is_subscription = (
        lambda name: MainScreen._lane_is_subscription(screen, name)
    )
    return MainScreen._price_turn(
        screen, lane, model, Usage(input=118000, output=3200),
    )


def test_a_cli_proxy_lane_is_priced_as_a_subscription_not_from_the_table():
    """claude -p sends no per-token bill; the table would invent one."""
    assert _priced("claude", "claude-opus-5", proxy=True) == (None, SUBSCRIPTION)
    # The same model on a metered lane is still priced normally.
    cost, source = _priced("claude", "claude-opus-5", proxy=False)
    assert cost and source == ESTIMATED


def test_a_subscription_turn_is_recorded_even_though_it_costs_no_dollars():
    from cascade.screens.main import MainScreen

    state = CascadeState()
    MainScreen._on_stream_done(
        _screen(state), "claude", "text", 118000, 3200,
        (), (("claude", 0.0),), None, SUBSCRIPTION, 4,
    )

    assert state.provider_usage["claude"]["cost_source"] == SUBSCRIPTION
    assert state.cost_reading() == (None, SUBSCRIPTION, True)


def test_a_swarm_worker_on_a_flat_rate_lane_is_not_billed_from_the_table():
    """One definition of "this lane has no meter", shared by every seam."""
    from cascade.models import is_subscription_lane

    assert is_subscription_lane(SimpleNamespace(_use_cli_proxy=True)) is True
    assert is_subscription_lane(SimpleNamespace(_use_oauth_cli=True)) is True
    assert is_subscription_lane(SimpleNamespace()) is False
    assert is_subscription_lane(None) is False
