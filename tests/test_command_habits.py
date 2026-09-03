"""Muscle memory: the commands whose meaning must match the hands typing them.

Five collisions, each with a fixed contract:

  1. ``/clear`` sheds the context it appears to shed. A hand trained on Claude
     Code types it to STOP PAYING for a conversation; clearing only the widgets
     kept every token attached to the next turn. The cosmetic wipe survives as
     ``/clear screen``.
  2. ``/model`` answers instead of scolding: bare, it prints what is running and
     what each mode is bound to; with an argument it resolves a provider first
     and then a model id for the active provider.
  3. One channel: anything that answers a typed command is a transcript row.
     The toast is for asynchronous events, which leave no question behind.
  4. One vocabulary for landing work -- "review:" displays, "land:" writes.
  5. The keys are listed in /help, and the exit hint tells the truth about what
     the first key does.
"""

from unittest.mock import MagicMock

import pytest
from textual.app import App, ComposeResult

from cascade.app import CascadeTUI
from cascade.commands import CommandHandler, result_action_lines
from cascade.config import ConfigManager
from cascade.history import HistoryDB
from cascade.screens.exit import SessionReceipt
from cascade.state import CascadeState


@pytest.fixture
def tui(tmp_path, monkeypatch):
    db_path = tmp_path / "history.db"
    monkeypatch.setattr("cascade.app.HistoryDB", lambda: HistoryDB(db_path=str(db_path)))
    application = CascadeTUI(cli_app=None)
    yield application
    application.db.close()


def _handler_with_transcript(app) -> tuple[CommandHandler, list[str]]:
    """A handler whose transcript rows are captured instead of mounted."""
    handler = CommandHandler(app)
    posted: list[str] = []
    handler._post_system = lambda text, **kwargs: posted.append(text)
    return handler, posted


# -- 1. /clear sheds context -------------------------------------------------


def test_clear_starts_a_fresh_conversation(tui):
    tui.state.add_message("you", "expensive context")
    tui.state.total_tokens = 4321
    previous = tui.ensure_session()["id"]

    handler, posted = _handler_with_transcript(tui)
    handler.handle("/clear")

    assert tui.state.messages == []
    assert tui.state.total_tokens == 0
    assert tui.state.session_id != previous
    # The new conversation is a real row in this directory...
    assert tui.db.get_session(tui.state.session_id) is not None
    # ...and the old one is still reachable.
    assert tui.db.get_session(previous) is not None
    answer = posted[-1]
    assert previous in answer and "/resume" in answer


def test_clear_screen_keeps_the_conversation(tui):
    tui.state.add_message("you", "expensive context")
    session_id = tui.ensure_session()["id"]

    handler, posted = _handler_with_transcript(tui)
    handler.handle("/clear screen")

    assert len(tui.state.messages) == 1
    assert tui.state.session_id == session_id
    assert "screen" in posted[-1]


# -- 2. /model answers -------------------------------------------------------


def _model_app(tmp_path):
    config = ConfigManager(str(tmp_path / "config.yaml"))
    openrouter = MagicMock()
    openrouter.config.model = "z-ai/glm-5.2"
    claude = MagicMock()
    claude.config.model = "claude-opus-5"

    app = MagicMock()
    app.cli_app = MagicMock()
    app.cli_app.providers = {"openrouter": openrouter, "claude": claude}
    app.cli_app.config = config
    app.state = CascadeState()
    app.state.set_provider("openrouter", "build")
    app.screen = MagicMock()
    return app, openrouter


def test_bare_model_shows_the_active_pair_and_the_mode_bindings(tmp_path):
    app, _ = _model_app(tmp_path)
    handler, posted = _handler_with_transcript(app)

    handler.handle("/model")

    answer = posted[-1]
    assert "glm-5.2" in answer and "openrouter" in answer
    for mode in ("plan", "build", "test"):
        assert mode in answer


def test_model_resolves_a_provider_first(tmp_path):
    app, _ = _model_app(tmp_path)
    handler, _posted = _handler_with_transcript(app)

    handler.handle("/model claude")

    assert app.state.active_provider == "claude"


def test_model_then_resolves_a_model_for_the_active_provider(tmp_path):
    app, openrouter = _model_app(tmp_path)
    handler, posted = _handler_with_transcript(app)

    handler.handle("/model openai/gpt-5.6-terra-pro")

    assert app.state.active_provider == "openrouter"
    assert openrouter.config.model == "openai/gpt-5.6-terra-pro"
    assert "openrouter" in posted[-1]


def test_a_model_miss_names_both_possibilities(tmp_path):
    app, openrouter = _model_app(tmp_path)
    handler, posted = _handler_with_transcript(app)

    handler.handle("/model nonsense")

    assert openrouter.config.model == "z-ai/glm-5.2"
    answer = posted[-1]
    assert "nonsense" in answer
    assert "provider" in answer and "model" in answer


# -- 3. one channel ----------------------------------------------------------


def test_an_unknown_command_answers_in_the_transcript_with_a_suggestion(tmp_path):
    app, _ = _model_app(tmp_path)
    handler, posted = _handler_with_transcript(app)

    handler.handle("/fst")

    answer = posted[-1]
    assert "unknown command /fst" in answer
    assert "nearest: /fast" in answer
    assert "/help" in answer
    app.notify.assert_not_called()


def test_a_bad_argument_answers_in_the_transcript(tmp_path):
    app, _ = _model_app(tmp_path)
    handler, posted = _handler_with_transcript(app)

    handler.handle("/mode nowhere")

    assert "nowhere" in posted[-1]
    app.notify.assert_not_called()


def test_a_stand_in_host_with_no_transcript_still_hears_the_answer(tmp_path):
    """Falling back to a toast is right only where no transcript exists."""
    app, _ = _model_app(tmp_path)
    handler = CommandHandler(app)

    handler.handle("/fst")

    app.notify.assert_called_once()
    assert "unknown command /fst" in app.notify.call_args.args[0]


# -- 4. one vocabulary for landing work --------------------------------------


def test_a_result_offers_review_then_land():
    assert result_action_lines("/tmp/wt", "abc1234", run_id="0123456789ab") == [
        "review: git -C /tmp/wt diff abc1234",
        "land: /apply 01234567",
    ]


def test_the_land_row_is_omitted_when_nothing_is_appliable():
    assert result_action_lines("/tmp/wt") == ["review: git -C /tmp/wt diff"]


def test_a_session_patch_lands_without_an_id():
    assert result_action_lines("", appliable=True) == ["land: /apply"]


def test_no_other_wording_for_landing_survives_in_commands():
    from pathlib import Path

    import cascade.commands as commands_module

    source = Path(commands_module.__file__).read_text(encoding="utf-8")
    assert "Review + apply" not in source
    assert "Run /apply to land" not in source


# -- 5. keys are discoverable, and the exit hint is true ---------------------


def test_help_lists_the_keys_that_have_no_footer(tmp_path):
    app, _ = _model_app(tmp_path)
    handler, posted = _handler_with_transcript(app)

    handler.handle("/help")

    answer = posted[-1]
    for chord in (
        "esc stop",
        "ctrl+c clear then exit",
        "shift+tab mode",
        "shift+enter newline",
        "up history",
        "pgup/pgdn scroll",
        "ctrl+x ctrl+k cancel the run",
    ):
        assert chord in answer


def test_the_exit_hint_promises_a_skip_only_while_something_is_moving():
    receipt = SessionReceipt("abc", "1m", 1, 1, {"claude": 10})

    assert "any key to close" in receipt.render().plain
    assert "skips" not in receipt.render().plain

    receipt.set_skip_hint(True)
    hint = receipt.render().plain
    assert "any key skips · again to close" in hint


class _ExitHarness(App):
    def compose(self) -> ComposeResult:
        yield SessionReceipt("abc", "1m", 1, 1, {"claude": 10})


@pytest.mark.asyncio
async def test_a_settled_receipt_renders_the_plain_close_hint():
    app = _ExitHarness()
    async with app.run_test(size=(140, 50)) as pilot:
        await pilot.pause()
        rendered = app.query_one(SessionReceipt).render().plain
    assert "any key to close" in rendered
    assert "skips" not in rendered


# -- 6. what "nothing carried over" has to mean ------------------------------
#
# Four defects an adversarial review drove out of the production TUI: the
# released-context figure was the running bill, the agent's task list rode
# into the "fresh" conversation, the trimmed-row buffer stayed behind, and
# /model <model-id> left the always-visible status bar naming the old model.


class _CoreWithTodos:
    """The narrowest stand-in for CascadeCore's conversation-scoped state."""

    def __init__(self) -> None:
        self.todos: list[dict] = [
            {"content": "port the parser from the OLD conversation",
             "status": "in_progress"},
        ]
        self.providers: dict = {}

    def set_todos(self, todos: list[dict]) -> None:
        from cascade.tools.todo import normalize_todos

        self.todos = normalize_todos(todos)


def test_clear_reports_the_context_it_released_not_the_running_bill(tui):
    """The number a cost-conscious hand types /clear to read is the context."""
    from cascade.providers.usage import Usage

    tui.state.add_message("you", "expensive context")
    # Three turns against a 51,000-token context bill 153,000 tokens; only
    # 51,000 of them are the thing /clear drops.
    tui.state.total_tokens = 153_000
    tui.state.set_context_anchor(Usage(input=51_000))

    handler, posted = _handler_with_transcript(tui)
    handler.handle("/clear")

    answer = posted[-1]
    assert "51,000 tokens released" in answer
    assert "153,000" not in answer


def test_clear_sheds_the_task_list_that_rides_every_turn(tui):
    """The todo list is injected into every payload, so it is context too."""
    from cascade.screens.main import with_todo_reminder

    tui.cli_app = _CoreWithTodos()
    tui.state.pending_plan_path = "/tmp/plan.json"
    tui.state.add_message("you", "expensive context")

    handler, _posted = _handler_with_transcript(tui)
    handler.handle("/clear")

    assert tui.cli_app.todos == []
    assert tui.state.pending_plan_path == ""
    payload = [{"role": "user", "content": "new prompt"}]
    assert with_todo_reminder(payload, tui.cli_app.todos) == payload


def test_clear_screen_keeps_the_task_list(tui):
    """The cosmetic wipe touches nothing the next turn pays for."""
    tui.cli_app = _CoreWithTodos()

    handler, _posted = _handler_with_transcript(tui)
    handler.handle("/clear screen")

    assert tui.cli_app.todos


def test_repeated_clear_on_an_untouched_conversation_mints_no_sessions(tui):
    """/clear is muscle memory; it must not fill /resume with 0-msg rows."""
    handler, posted = _handler_with_transcript(tui)

    for _ in range(4):
        handler.handle("/clear")

    assert tui.db.list_sessions() == []
    # And it still answers, without pointing at a previous session that the
    # user never had.
    assert "new conversation" in posted[-1]
    assert "/resume" not in posted[-1]


@pytest.mark.asyncio
async def test_a_fresh_conversation_leaves_no_trimmed_rows_behind():
    """The old conversation's overflow buffer and banner go with it."""
    from cascade.widgets.message import ChatHistory, MessageWidget

    class _HistoryHarness(App):
        def compose(self) -> ComposeResult:
            yield ChatHistory(max_widgets=5)

    app = _HistoryHarness()
    async with app.run_test(size=(140, 50)) as pilot:
        history = app.query_one(ChatHistory)
        await history.mount_all(
            [MessageWidget("you", f"old-{i}") for i in range(12)]
        )
        await history.trim_overflow()
        await pilot.pause()
        assert history.overflow_messages
        assert history._overflow_indicator is not None

        await history.reset()
        await pilot.pause()

        assert history.overflow_messages == []
        assert history._overflow_indicator is None
        assert list(history.children) == []

        # The NEW conversation's own trimmed rows still announce themselves.
        await history.mount_all(
            [MessageWidget("you", f"new-{i}") for i in range(12)]
        )
        await history.trim_overflow()
        await pilot.pause()
        assert history._overflow_indicator is not None
        assert history._overflow_indicator.parent is history


@pytest.mark.asyncio
async def test_a_detached_banner_never_strands_the_trimmed_rows():
    """/clear screen removes the banner widget; the next trim re-mounts one."""
    from cascade.widgets.message import ChatHistory, MessageWidget

    class _HistoryHarness(App):
        def compose(self) -> ComposeResult:
            yield ChatHistory(max_widgets=5)

    app = _HistoryHarness()
    async with app.run_test(size=(140, 50)) as pilot:
        history = app.query_one(ChatHistory)
        await history.mount_all(
            [MessageWidget("you", f"old-{i}") for i in range(12)]
        )
        await history.trim_overflow()
        await pilot.pause()

        history.remove_children()
        await pilot.pause()
        assert history._overflow_indicator.parent is None

        await history.mount_all(
            [MessageWidget("you", f"more-{i}") for i in range(12)]
        )
        await history.trim_overflow()
        await pilot.pause()
        assert history._overflow_indicator.parent is history

        # And the banner can still bring rows back rather than raising.
        await history.restore_page()
        await pilot.pause()
        assert history.overflow_messages == []


@pytest.mark.asyncio
async def test_setting_a_model_refreshes_the_status_bar(tmp_path):
    """The persistent chrome and the wire must name one model."""
    from cascade.widgets.status_bar import StatusBar

    class _BarHarness(App):
        def compose(self) -> ComposeResult:
            yield StatusBar()

    app, openrouter = _model_app(tmp_path)
    harness = _BarHarness()
    async with harness.run_test(size=(140, 50)) as pilot:
        bar = harness.query_one(StatusBar)
        bar.set_mode("build", "openrouter", "z-ai/glm-5.2")
        app.screen = harness.screen

        handler, posted = _handler_with_transcript(app)
        handler.handle("/model openai/gpt-5.6-terra-pro")
        await pilot.pause()

        assert openrouter.config.model == "openai/gpt-5.6-terra-pro"
        assert bar._model == "openai/gpt-5.6-terra-pro"
        assert "terra-pro" in posted[-1]
