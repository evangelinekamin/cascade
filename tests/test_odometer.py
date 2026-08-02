"""The split-flap odometer on the exit screen: rolls, skips, stays honest."""

import pytest
from rich.text import Text
from textual.app import App, ComposeResult

from cascade.widgets.odometer import OdometerCounter


class _Harness(App):
    def __init__(self, target: int) -> None:
        super().__init__()
        self._target = target

    def compose(self) -> ComposeResult:
        yield OdometerCounter(target_value=self._target)


def _plain(text: Text) -> str:
    return text.plain


def test_render_is_ten_digit_zero_padded():
    counter = OdometerCounter(target_value=12345)
    counter._display_value = 12345
    assert "0000012345" in _plain(counter.render())
    assert "tokens" in _plain(counter.render())


def test_skip_jumps_to_target():
    counter = OdometerCounter(target_value=987654)
    counter.skip_animation()
    assert counter._display_value == 987654
    assert not counter.animating


@pytest.mark.asyncio
async def test_no_motion_env_renders_final_value_immediately(monkeypatch):
    monkeypatch.setenv("CASCADE_NO_MOTION", "1")
    app = _Harness(54321)
    async with app.run_test() as pilot:
        await pilot.pause()
        counter = app.query_one(OdometerCounter)
        assert counter._display_value == 54321
        assert not counter.animating


@pytest.mark.asyncio
async def test_exit_screen_mounts_odometer_with_session_total(tmp_path, monkeypatch):
    from cascade.app import CascadeTUI
    from cascade.history import HistoryDB
    from cascade.screens.exit import ExitScreen

    monkeypatch.setenv("CASCADE_NO_MOTION", "1")
    monkeypatch.setattr(
        "cascade.app.HistoryDB", lambda: HistoryDB(db_path=str(tmp_path / "h.db"))
    )
    app = CascadeTUI(cli_app=None)
    try:
        async with app.run_test(size=(140, 34)) as pilot:
            await pilot.pause()
            app.push_screen(ExitScreen(
                session_id="s", uptime="00:01", messages_sent=1,
                messages_received=1, tokens={"claude": 1200, "openai": 300},
            ))
            await pilot.pause()
            counter = app.screen.query_one(OdometerCounter)
            assert counter._target == 1500
            assert "0000001500" in counter.render().plain
    finally:
        app.db.close()
