"""The bottom chrome is plain document flow: nothing overlaps, ever.

Codex's redesign docked InputFrame and StatusBar to the same edge, so the
status bar painted over the composer row, and the autocomplete menu -- keyed
to an undefined layer inside the docked frame -- was clipped to a sliver.
These tests pin the flow invariants that make that class of bug impossible:

  1. The composer row is on screen and below-adjacent widgets never overlap it.
  2. The autocomplete menu opens fully visible, directly above the input frame.
  3. The mode strip commits and collapses on the first non-shift+tab key.
"""

import pytest

from cascade.app import CascadeTUI
from cascade.history import HistoryDB
from cascade.screens.main import MainScreen
from cascade.swarm.events import TaskAction, TaskDeclared, TaskStarted
from cascade.widgets.cascade_panel import CascadeRunPanel
from cascade.widgets.message import ChatHistory
from cascade.widgets.autocomplete import AutocompleteDropdown
from cascade.widgets.input_frame import (
    ChatTextArea, FramedInput, InputFrame, ModeSwitcher,
)
from cascade.widgets.status_bar import StatusBar


@pytest.fixture
def app(tmp_path, monkeypatch):
    db_path = tmp_path / "history.db"
    monkeypatch.setattr("cascade.app.HistoryDB", lambda: HistoryDB(db_path=str(db_path)))
    application = CascadeTUI(cli_app=None)
    yield application
    application.db.close()


def _assert_stacked(above, below):
    """*above* must end at or before the row where *below* begins."""
    assert above.region.bottom <= below.region.y, (
        f"{type(above).__name__} {above.region} overlaps "
        f"{type(below).__name__} {below.region}"
    )


@pytest.mark.asyncio
async def test_composer_and_status_bar_never_overlap(app):
    async with app.run_test(size=(140, 34)) as pilot:
        await pilot.pause()
        frame = app.screen.query_one(FramedInput)
        bar = app.screen.query_one(StatusBar)
        assert frame.region.height >= 1
        assert frame.region.bottom <= 34
        _assert_stacked(frame, bar)


@pytest.mark.asyncio
async def test_open_mode_strip_keeps_the_composer_on_screen(app):
    async with app.run_test(size=(140, 34)) as pilot:
        await pilot.pause()
        await pilot.press("shift+tab")
        await pilot.pause()
        strip = app.screen.query_one(ModeSwitcher)
        frame = app.screen.query_one(FramedInput)
        bar = app.screen.query_one(StatusBar)
        assert strip.has_class("open")
        _assert_stacked(strip, frame)
        _assert_stacked(frame, bar)


@pytest.mark.asyncio
async def test_autocomplete_menu_opens_fully_visible_above_the_frame(app):
    async with app.run_test(size=(140, 34)) as pilot:
        await pilot.pause()
        app.screen.query_one("#main_input", ChatTextArea).focus()
        await pilot.press("/")
        await pilot.pause()
        dropdown = app.screen.query_one(AutocompleteDropdown)
        frame = app.screen.query_one(InputFrame)
        assert dropdown.visible
        # Every suggestion row (up to the 10-row cap) is actually on screen.
        assert dropdown.region.height == min(len(dropdown._suggestions), 10)
        assert dropdown.region.y >= 0
        _assert_stacked(dropdown, frame)


@pytest.mark.asyncio
async def test_any_key_commits_and_collapses_the_mode_strip(app):
    async with app.run_test(size=(140, 34)) as pilot:
        await pilot.pause()
        screen = app.screen
        assert isinstance(screen, MainScreen)
        before = screen._mode
        await pilot.press("shift+tab")  # open: stages the current mode
        await pilot.press("shift+tab")  # advance to the next available mode
        await pilot.pause()
        staged = screen._pending_mode
        assert staged is not None and staged != before

        await pilot.press("a")  # any other key commits and collapses
        await pilot.pause()
        assert screen._pending_mode is None
        assert not screen.query_one(ModeSwitcher).has_class("open")
        assert screen._mode == staged


@pytest.mark.asyncio
async def test_enter_submits_in_the_freshly_committed_mode(app):
    async with app.run_test(size=(140, 34)) as pilot:
        await pilot.pause()
        screen = app.screen
        submitted: list[tuple[str, str]] = []
        screen._dispatch_prompt = lambda prompt: submitted.append(
            (prompt, screen._mode)
        )
        composer = screen.query_one("#main_input", ChatTextArea)
        composer.focus()
        composer.load_text("hello")
        await pilot.press("shift+tab")
        await pilot.press("shift+tab")
        await pilot.pause()
        staged = screen._pending_mode
        assert staged is not None

        # Enter must commit the staged mode BEFORE dispatching the prompt.
        await pilot.press("enter")
        await pilot.pause()
        assert submitted == [("hello", staged)]


@pytest.mark.asyncio
async def test_a_long_cascade_dock_never_pushes_the_composer_off_screen(app):
    """The dock grows with its content, so it must also be bounded: a run at
    the thorough tier's 24-task ceiling used to take the composer, the status
    bar and the whole transcript off a short terminal with it."""
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        panel = app.screen.query_one(CascadeRunPanel)
        panel.start("add rate limiting to the api gateway")
        panel.update_from(
            [TaskDeclared(task_id=str(i), description=f"step {i}")
             for i in range(1, 25)]
            + [e for i in range(1, 6) for e in (
                TaskStarted(task_id=str(i)),
                TaskAction(task_id=str(i), action=f"editing file{i}.py"),
            )]
        )
        await pilot.pause()

        frame = app.screen.query_one(FramedInput)
        bar = app.screen.query_one(StatusBar)
        transcript = app.screen.query_one(ChatHistory)
        _assert_stacked(panel, frame)
        _assert_stacked(frame, bar)
        assert frame.region.bottom <= 24
        assert bar.region.bottom <= 24
        # The transcript is what the dock borrows from; it must survive too.
        assert transcript.region.height >= 3
