"""The run summary has to admit how many rounds it took, and why it stopped.

A cascade run now re-plans until the objective is met. The event transcript
renders waves, so without this note a three-round recovery and a first-try
success are indistinguishable, and a run stopped by its budget looks merely
incomplete.
"""

from dataclasses import dataclass

from cascade.screens.main import _rounds_note


@dataclass(frozen=True)
class _Result:
    rounds: int = 1
    stop_reason: str = ""


def test_single_clean_round_says_nothing() -> None:
    assert _rounds_note(_Result()) == ""


def test_multiple_rounds_are_named() -> None:
    assert "3 rounds" in _rounds_note(_Result(rounds=3))


def test_stop_reason_is_surfaced() -> None:
    note = _rounds_note(_Result(rounds=2, stop_reason="budget exhausted"))
    assert "3 rounds" not in note
    assert "2 rounds" in note
    assert "Stopped: budget exhausted" in note


def test_result_without_the_new_fields_is_tolerated() -> None:
    class _Old:
        pass

    assert _rounds_note(_Old()) == ""
