"""One money formatter, five honest states.

Cost used to render five different ways across the app -- "~$0.28" on the exit
receipt, a bare "$0.28" in the status bar, "~0.286269 est." in /status,
"credits" in /solve and /index. Worse, the subscription-proxied Claude lane had
no rate, resolved to UNKNOWN, and printed "$0.00": a lie in the direction that
hides real usage. These tests pin the single formatter every surface calls.
"""

import pytest

from cascade.context.cost_source import (
    ESTIMATED,
    FREE,
    REPORTED,
    SUBSCRIPTION,
    UNKNOWN,
    format_ledger_cost,
    format_money,
)


# -- the five states -------------------------------------------------------

def test_each_source_gets_its_own_ink():
    assert format_money(0.28, REPORTED) == "$0.28"
    assert format_money(0.28, ESTIMATED) == "~$0.28"
    assert format_money(None, SUBSCRIPTION) == "incl."
    assert format_money(0.0, FREE) == "$0"
    assert format_money(None, UNKNOWN) == "—"


def test_unknown_never_renders_as_a_dollar_amount():
    # The bug this whole formatter exists for: an unpriced lane printed
    # "$0.00" and read as "this turn was free".
    for cost in (None, 0.0, 1.25):
        rendered = format_money(cost, UNKNOWN)
        assert rendered == "—"
        assert "$" not in rendered


def test_a_subscription_never_renders_as_a_dollar_amount():
    assert format_money(0.0, SUBSCRIPTION) == "incl."
    assert "$" not in format_money(None, SUBSCRIPTION)


def test_a_free_lane_costs_a_flat_zero_not_a_padded_one():
    # Self-hosted lanes genuinely cost nothing; "$0.00" implies a measurement
    # to two decimals, "$0" states the fact.
    assert format_money(0.0, FREE) == "$0"
    assert format_money(None, FREE) == "$0"


def test_a_missing_figure_falls_back_to_the_dash_whatever_the_source():
    assert format_money(None, REPORTED) == "—"
    assert format_money(None, ESTIMATED) == "—"


# -- three significant figures under a dollar ------------------------------

@pytest.mark.parametrize("cost,expected", [
    (0.004, "$0.004"),
    (0.041, "$0.041"),
    (0.41, "$0.41"),
    (3.41, "$3.41"),
    (0.4, "$0.40"),
    (0.000412, "$0.000412"),
    (0.0000004, "<$0.000001"),
])
def test_three_significant_figures_keep_a_cheap_turn_visible(cost, expected):
    assert format_money(cost, REPORTED) == expected


@pytest.mark.parametrize("cost,expected", [
    (12.3456, "$12.35"),
    (9.994, "$9.99"),
    (1234.5, "$1,234.50"),
])
def test_two_decimals_are_enough_above_ten_dollars(cost, expected):
    assert format_money(cost, REPORTED) == expected


def test_an_estimate_carries_its_tilde_at_every_magnitude():
    assert format_money(0.004, ESTIMATED) == "~$0.004"
    assert format_money(12.3456, ESTIMATED) == "~$12.35"


def test_a_reported_zero_stays_a_measurement():
    # A provider that billed exactly nothing is not the same as an unknown
    # rate, and not the same as a free lane.
    assert format_money(0.0, REPORTED) == "$0.00"


# -- subscription disclosed alongside, never added in ----------------------

def test_metered_spend_beside_subscription_spend_discloses_both():
    # Tufte's double-functioning label: the qualifier rides in the number's
    # own ink. The trailing "+" reads "this much metered, plus subscription
    # usage that is not billed per token".
    assert format_money(0.28, REPORTED, subscription=True) == "$0.28+"
    assert format_money(0.28, ESTIMATED, subscription=True) == "~$0.28+"


def test_subscription_only_spend_is_incl_not_a_plus():
    assert format_money(None, UNKNOWN, subscription=True) == "incl."
    assert format_money(None, SUBSCRIPTION, subscription=True) == "incl."


# -- the fixed-width variant -----------------------------------------------

def test_width_right_aligns_in_a_fixed_cell():
    assert format_money(0.28, REPORTED, width=10) == "     $0.28"
    assert format_money(None, UNKNOWN, width=10) == "         —"


def test_width_degrades_precision_rather_than_overflowing_the_cell():
    # The status bar has about ten cells. A long figure loses digits, never
    # the leading ones that carry the magnitude.
    assert len(format_money(1234567.891, ESTIMATED, width=10)) == 10
    assert len(format_money(0.000412, ESTIMATED, width=8)) == 8
    assert format_money(0.000412, ESTIMATED, width=8).strip() == "~<$0.01"


# -- the existing ledger formatter is unchanged ----------------------------

def test_format_ledger_cost_keeps_its_contract():
    assert format_ledger_cost(1.5, 0.0) == "1.500000"
    assert format_ledger_cost(1.5, 0.5) == "~1.500000 est."
