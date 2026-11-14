"""The provenance vocabulary, including the subscription lane.

The Claude lane runs through an OAuth CLI proxy on a subscription: it has no
rate and no receipt. Calling that UNKNOWN and printing "$0.00" hid real usage.
SUBSCRIPTION is the fifth word, and these tests pin how it merges with metered
spend -- it is disclosed alongside a dollar total, never absorbed into it.
"""

from cascade.context.cost_source import (
    ESTIMATED,
    FREE,
    REPORTED,
    SUBSCRIPTION,
    UNKNOWN,
    estimated_part,
    is_measured,
    is_subscription,
    merge_cost_source,
    total_cost_source,
)


def test_subscription_joins_the_vocabulary():
    assert SUBSCRIPTION == "subscription"
    assert is_subscription(SUBSCRIPTION)
    assert not is_subscription(UNKNOWN)
    assert not is_subscription("")


def test_a_subscription_is_not_a_measurement_of_dollars():
    # It is a statement that no dollars were metered, which is a different
    # claim from FREE (measured at zero) and from REPORTED (a receipt).
    assert not is_measured(SUBSCRIPTION)


def test_merging_subscription_with_metered_spend_keeps_the_metered_claim():
    # The documented rule: the dollar total covers the METERED part, so
    # SUBSCRIPTION steps aside for whatever priced the metered half. The
    # subscription's presence is disclosed alongside (format_money's
    # subscription flag), never folded into the figure.
    assert merge_cost_source(SUBSCRIPTION, REPORTED) == REPORTED
    assert merge_cost_source(REPORTED, SUBSCRIPTION) == REPORTED
    assert merge_cost_source(SUBSCRIPTION, ESTIMATED) == ESTIMATED
    assert merge_cost_source(SUBSCRIPTION, UNKNOWN) == UNKNOWN
    assert merge_cost_source(SUBSCRIPTION, FREE) == FREE


def test_a_subscription_only_total_stays_a_subscription():
    assert merge_cost_source(SUBSCRIPTION, SUBSCRIPTION) == SUBSCRIPTION
    assert merge_cost_source("", SUBSCRIPTION) == SUBSCRIPTION
    assert merge_cost_source(SUBSCRIPTION, "") == SUBSCRIPTION


def test_subscription_spend_adds_nothing_to_the_estimated_part():
    assert estimated_part(0.0, SUBSCRIPTION) == 0.0
    assert estimated_part(None, SUBSCRIPTION) == 0.0


def test_a_total_can_be_declared_a_subscription_when_nothing_was_metered():
    assert total_cost_source(None, 0.0, subscription=True) == SUBSCRIPTION
    # A metered figure keeps its own provenance even when subscription spend
    # rode alongside it.
    assert total_cost_source(1.25, 0.0, subscription=True) == REPORTED
    assert total_cost_source(1.25, 0.25, subscription=True) == ESTIMATED


def test_the_existing_ordering_is_untouched():
    assert merge_cost_source("", REPORTED) == REPORTED
    assert merge_cost_source(FREE, REPORTED) == REPORTED
    assert merge_cost_source(REPORTED, ESTIMATED) == ESTIMATED
    assert merge_cost_source(ESTIMATED, UNKNOWN) == UNKNOWN
    assert total_cost_source(None, 0.0) == UNKNOWN
