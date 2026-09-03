"""A tool-loop turn's receipt must report the turn's duration, not the widget's.

``_send_to_provider`` mounts the answer widget at turn start, so its elapsed-time
clock dates the whole turn. ``_on_tool_done`` then drops that widget and renders
the final answer fresh BELOW the tool rows (reading order is tools -> answer).
Minting the replacement restarted the clock, so a turn that ran minutes of tool
rounds printed "0.0s" -- the one number that made the wait legible, reported as
a constant zero, while the streamed chat path beside it showed the truth.
"""

import pytest

from cascade.app import CascadeTUI
from cascade.history.database import HistoryDB
from cascade.widgets.message import ChatHistory, MessageMargin
from cascade.widgets.stream_message import StreamMessage

# A turn long enough that a restarted clock cannot be mistaken for rounding.
TURN_SECONDS = 12.0


@pytest.fixture
def app(tmp_path, monkeypatch):
    db_path = tmp_path / "history.db"
    monkeypatch.setattr("cascade.app.HistoryDB", lambda: HistoryDB(db_path=str(db_path)))
    application = CascadeTUI(cli_app=None)
    yield application
    application.db.close()


def _open_turn(screen, *, started_ago: float = 0.0) -> None:
    """Mount the answer widget at turn start, as ``_send_to_provider`` does."""
    stream = StreamMessage(screen._active_provider)
    screen.query_one(ChatHistory).mount(stream)
    stream._started_at -= started_ago
    screen._stream_msg = stream


def _answer_margin(screen) -> list[str]:
    """The receipt of the last answer widget on screen."""
    answers = list(screen.query(StreamMessage))
    assert answers, "the turn rendered no answer"
    return answers[-1].query_one(MessageMargin).render().plain.split("\n")


def _seconds(receipt: list[str]) -> float:
    wall = [line for line in receipt if line.endswith("s") and line[0].isdigit()]
    assert wall, receipt
    return float(wall[0][:-1])


@pytest.mark.asyncio
async def test_the_tool_loop_receipt_reports_the_whole_turn(app):
    """The answer inherits the start time of the widget mounted at turn start."""
    async with app.run_test(size=(140, 50)) as pilot:
        await pilot.pause()
        screen = app.screen
        # The turn began TURN_SECONDS ago; the tool rounds ran in between.
        _open_turn(screen, started_ago=TURN_SECONDS)
        await pilot.pause()

        screen._on_tool_done("claude", "The final answer.", 100, 2500, [], None, (), "")
        await pilot.pause()

        assert _seconds(_answer_margin(screen)) >= TURN_SECONDS


@pytest.mark.asyncio
async def test_the_receipt_still_names_model_and_tokens(app):
    """Carrying the clock must not cost the rest of the receipt."""
    async with app.run_test(size=(140, 50)) as pilot:
        await pilot.pause()
        screen = app.screen
        _open_turn(screen)
        await pilot.pause()

        screen._on_tool_done("claude", "The final answer.", 100, 2500, [], None, (), "")
        await pilot.pause()

        receipt = _answer_margin(screen)
        assert receipt[1] == "2.5k out", receipt
        assert receipt[0], receipt
