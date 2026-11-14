"""Typing a command and pressing Enter runs that command.

Two bugs made the command line lie about what Enter does:

  * ``/exit`` (and ``/quit``) went through the ctrl+c state machine, whose
    first press on an empty composer only ARMS a second press -- and the
    composer is always empty by the time a command runs, so the typed command
    never exited; it showed the "press ctrl+c again" hint instead.
  * The autocomplete menu stayed open whenever the text differed from its
    first suggestion and Enter accepted that suggestion, so ``/log`` became
    ``/login`` and ``/mode`` became ``/model``. Any command that prefixes an
    everyday one could not be typed and run.

The contract pinned here: a fully typed command submits on Enter; a partial one
completes on Tab and nothing else; a bare ``/`` submits nothing.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from textual.app import App, ComposeResult

from cascade.app import CascadeTUI
from cascade.commands import (
    COMMANDS,
    CommandHandler,
    get_matching_commands,
    is_known_command,
)
from cascade.history import HistoryDB
from cascade.screens.exit import ExitScreen
from cascade.widgets.autocomplete import AutocompleteDropdown
from cascade.widgets.input_frame import ChatTextArea, InputFrame


# -- the everyday completion list --------------------------------------------


def test_every_everyday_command_is_a_registered_command():
    registered = {command.name for command in COMMANDS}
    assert {command.name for command in get_matching_commands("")} <= registered


def test_completions_are_ordered_by_expected_frequency_with_exit_last():
    names = [command.name for command in get_matching_commands("")]
    assert names[:8] == [
        "status", "model", "mode", "resume", "history", "compact", "apply", "help",
    ]
    assert names[-1] == "exit"


def test_a_prefix_keeps_the_frequency_order():
    assert [c.name for c in get_matching_commands("mo")] == ["model", "mode"]


def test_an_advanced_command_is_known_even_though_it_is_never_offered():
    assert is_known_command("log")
    assert is_known_command("LOG")  # dispatch lowercases, so completion must too
    assert not any(c.name == "log" for c in get_matching_commands("log"))


def test_a_partial_is_not_a_known_command():
    assert not is_known_command("lo")
    assert not is_known_command("")


# -- the composer ------------------------------------------------------------


class _Harness(App):
    """InputFrame under the screen-owned dropdown, as MainScreen composes it."""

    def __init__(self) -> None:
        super().__init__()
        self.submitted: list[str] = []

    def compose(self) -> ComposeResult:
        yield AutocompleteDropdown(id="autocomplete")
        yield InputFrame(active_provider="claude", mode="plan")

    def on_chat_text_area_submitted(self, event: ChatTextArea.Submitted) -> None:
        self.submitted.append(event.value)


async def _type(pilot, app, text: str) -> tuple[ChatTextArea, AutocompleteDropdown]:
    composer = app.query_one("#main_input", ChatTextArea)
    composer.focus()
    await pilot.pause()
    await pilot.press(*text)
    await pilot.pause()
    return composer, app.query_one(AutocompleteDropdown)


@pytest.mark.asyncio
async def test_a_fully_typed_advanced_command_submits_on_enter():
    app = _Harness()
    async with app.run_test() as pilot:
        _composer, dropdown = await _type(pilot, app, "/log")
        assert not dropdown.visible, "a complete command has nothing to complete"

        await pilot.press("enter")
        await pilot.pause()
        assert app.submitted == ["/log"]


@pytest.mark.asyncio
async def test_a_command_that_prefixes_another_submits_as_itself():
    """/mode matched [model, mode] and Enter used to turn it into /model."""
    app = _Harness()
    async with app.run_test() as pilot:
        _composer, dropdown = await _type(pilot, app, "/mode")
        assert not dropdown.visible

        await pilot.press("enter")
        await pilot.pause()
        assert app.submitted == ["/mode"]


@pytest.mark.asyncio
async def test_a_bare_slash_plus_enter_submits_nothing():
    app = _Harness()
    async with app.run_test() as pilot:
        composer, dropdown = await _type(pilot, app, "/")
        assert dropdown.visible

        await pilot.press("enter")
        await pilot.pause()
        assert app.submitted == []
        assert composer.text == "/", "Enter must not silently pick the first item"


@pytest.mark.asyncio
async def test_enter_on_a_partial_command_neither_submits_nor_completes():
    app = _Harness()
    async with app.run_test() as pilot:
        composer, dropdown = await _type(pilot, app, "/sta")
        assert dropdown.visible

        await pilot.press("enter")
        await pilot.pause()
        assert app.submitted == []
        assert composer.text == "/sta"


@pytest.mark.asyncio
async def test_tab_accepts_the_highlighted_completion():
    app = _Harness()
    async with app.run_test() as pilot:
        composer, dropdown = await _type(pilot, app, "/sta")
        assert dropdown.visible

        await pilot.press("tab")
        await pilot.pause()
        assert composer.text == "/status "
        assert not dropdown.visible
        assert app.submitted == []


# -- /exit -------------------------------------------------------------------


def test_a_typed_exit_performs_the_exit_rather_than_arming_ctrl_c():
    performed: list[bool] = []
    app = MagicMock()
    app.screen = SimpleNamespace(_perform_exit=lambda: performed.append(True))

    CommandHandler(app)._cmd_exit([])

    assert performed == [True]
    app.action_exit_app.assert_not_called()


def test_a_typed_exit_on_a_screen_without_the_routine_exits_the_app():
    app = MagicMock()
    app.screen = SimpleNamespace()

    CommandHandler(app)._cmd_exit([])

    app.exit.assert_called_once()


@pytest.fixture
def tui(tmp_path, monkeypatch):
    db_path = tmp_path / "history.db"
    monkeypatch.setattr("cascade.app.HistoryDB", lambda: HistoryDB(db_path=str(db_path)))
    application = CascadeTUI(cli_app=None)
    yield application
    application.db.close()


@pytest.mark.asyncio
async def test_slash_exit_leaves_the_session(tui):
    async with tui.run_test(size=(140, 50)) as pilot:
        await pilot.pause()
        main = tui.screen
        tui.screen.query_one("#main_input", ChatTextArea).focus()
        await pilot.press(*"/exit", "enter")
        await pilot.pause()

        # The receipt is up and the ctrl+c guard was never involved.
        assert isinstance(tui.screen, ExitScreen)
        assert main._exit_armed is False
        assert tui.return_code is None

        await pilot.press("enter")  # any key dismisses the receipt
        await pilot.pause()
    assert tui.return_code == 0
