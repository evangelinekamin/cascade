"""Cascade workflow selection, planning and feedback."""

import pytest
from textual.app import App, ComposeResult

from cascade.theme import CASCADE_MODE, MODE_CYCLE, MODES
from cascade.widgets.input_frame import ComposerRule


def test_cascade_workflow_is_separate_from_model_bindings():
    from cascade.theme import WORK_MODES

    assert CASCADE_MODE in WORK_MODES
    assert CASCADE_MODE in MODES
    assert CASCADE_MODE not in MODE_CYCLE


def test_cascade_borrows_the_plan_binding():
    """The orchestrator is who the user addresses, so it wears plan's identity."""
    assert MODES[CASCADE_MODE] == MODES["plan"]


# -- the bottom-rule sweep --------------------------------------------------


class _RuleHarness(App):
    def compose(self) -> ComposeResult:
        yield ComposerRule()


@pytest.mark.asyncio
async def test_the_rule_is_a_plain_hairline_when_cascade_is_off():
    app = _RuleHarness()
    async with app.run_test(size=(80, 6)) as pilot:
        await pilot.pause()
        rule = app.query_one(ComposerRule)

        assert rule.cascade is False
        assert len(rule.render().plain) == rule.size.width


@pytest.mark.asyncio
async def test_toggling_on_sweeps_and_then_settles_tinted():
    """The sweep is transient; the tint that remains is the mode indicator."""
    app = _RuleHarness()
    async with app.run_test(size=(80, 6)) as pilot:
        await pilot.pause()
        rule = app.query_one(ComposerRule)

        rule.set_cascade(True)
        assert rule.is_sweeping

        for _ in range(ComposerRule._SWEEP_FRAMES + 2):
            rule._advance()
        assert not rule.is_sweeping
        assert rule.cascade is True
        # Settled, it still carries more than one colour: that is the indicator.
        assert len({span.style for span in rule.render().spans}) > 1


@pytest.mark.asyncio
async def test_the_rule_never_changes_width_while_sweeping():
    """A rule that grows mid-animation would reflow the whole composer."""
    app = _RuleHarness()
    async with app.run_test(size=(80, 6)) as pilot:
        await pilot.pause()
        rule = app.query_one(ComposerRule)
        width = rule.size.width

        rule.set_cascade(True)
        for _ in range(ComposerRule._SWEEP_FRAMES + 2):
            assert len(rule.render().plain) == width
            rule._advance()


@pytest.mark.asyncio
async def test_toggling_off_sweeps_back_to_the_hairline():
    app = _RuleHarness()
    async with app.run_test(size=(80, 6)) as pilot:
        await pilot.pause()
        rule = app.query_one(ComposerRule)

        rule.set_cascade(True)
        for _ in range(ComposerRule._SWEEP_FRAMES + 2):
            rule._advance()
        rule.set_cascade(False)
        assert rule.is_sweeping
        for _ in range(ComposerRule._SWEEP_FRAMES + 2):
            rule._advance()

        assert rule.cascade is False
        assert not rule.is_sweeping


@pytest.mark.asyncio
async def test_setting_the_same_state_twice_does_not_re_animate():
    """Idempotent: a redundant /cascade must not flash the composer."""
    app = _RuleHarness()
    async with app.run_test(size=(80, 6)) as pilot:
        await pilot.pause()
        rule = app.query_one(ComposerRule)

        rule.set_cascade(True)
        for _ in range(ComposerRule._SWEEP_FRAMES + 2):
            rule._advance()

        rule.set_cascade(True)
        assert not rule.is_sweeping


# -- the /cascade command ---------------------------------------------------


def _handler():
    """A CommandHandler over a stand-in app, as the other command tests do."""
    from unittest.mock import MagicMock

    from cascade.commands import CommandHandler
    from cascade.config import ConfigManager

    handler = CommandHandler.__new__(CommandHandler)
    app = MagicMock()
    app.cli_app.config = ConfigManager()
    from cascade.state import CascadeState
    app.state = CascadeState()
    app.state.mode = "build"
    app.screen._apply_mode.side_effect = lambda mode: app.state.set_provider("openai", mode)
    handler.app = app
    handler._posted = []
    handler._post_system = handler._posted.append
    return handler


def test_cascade_toggles_on_and_reports_the_roles():
    handler = _handler()

    handler._cmd_cascade([])

    assert handler.app.state.mode == "cascade"
    out = handler._posted[-1]
    assert "cascade mode ON" in out
    for role in ("orchestrator", "worker", "verifier", "recon"):
        assert role in out


def test_cascade_toggles_back_to_the_previous_mode():
    handler = _handler()
    handler.app.state.mode = "build"

    handler._cmd_cascade([])
    assert handler.app.state.mode_before_cascade == "build"

    handler._cmd_cascade([])
    assert handler.app.state.mode == "build"
    assert "back to build" in handler._posted[-1]


@pytest.mark.parametrize("name", ["general", "regular"])
def test_general_mode_uses_the_canonical_name(name):
    handler = _handler()

    handler._cmd_mode([name])

    handler.app.screen._apply_mode.assert_called_once_with("general")
    assert handler.app.state.mode == "general"
    assert handler._posted[-1] == "Switched to general mode"


def test_cascade_toggles_back_to_general_from_legacy_state():
    handler = _handler()
    handler.app.state.mode = "regular"

    handler._cmd_cascade([])
    handler._cmd_cascade([])

    assert handler.app.state.mode == "general"
    assert "back to general" in handler._posted[-1]


def test_the_toggle_takes_no_arguments_and_ignores_any():
    """A toggle with an argument is a toggle, not a parse error."""
    handler = _handler()

    handler._cmd_cascade(["on", "please"])

    assert handler.app.state.mode == "cascade"


def test_cascade_is_a_listed_command():
    from cascade.commands import COMMANDS

    assert any(c.name == "cascade" for c in COMMANDS)


# -- dispatch: a prompt in cascade mode is a run, not a chat turn ------------


def _dispatch_screen(monkeypatch, *, cascade_on: bool):
    """A MainScreen wired the way tests/test_auto_orchestration.py wires one."""
    from unittest.mock import MagicMock

    from textual.message_pump import active_app

    from cascade.screens.main import MainScreen

    cli_app = MagicMock()
    cli_app.providers = {"openai": MagicMock()}
    cli_app.prompt_pipeline.build.return_value = ""
    cli_app.context_builder = MagicMock(source_count=0)
    cli_app.hook_runner.emit.return_value = None

    app = MagicMock()
    app.cli_app = cli_app
    app.state.messages = []
    app.state.episodes = []
    app.state.compaction_summary = ""
    app.call_from_thread.side_effect = lambda fn, *args: fn(*args)

    screen = MainScreen(
        active_provider="openai", mode="cascade" if cascade_on else "general", providers=cli_app.providers,
    )
    screen._cascade_worker = MagicMock()
    screen._auto_orchestration_worker = MagicMock()
    return screen, app, active_app


def test_cascade_mode_sends_the_prompt_to_a_run(monkeypatch):
    screen, app, active_app = _dispatch_screen(monkeypatch, cascade_on=True)

    token = active_app.set(app)
    try:
        screen._provider_worker("add rate limiting", "openai")
    finally:
        active_app.reset(token)

    screen._cascade_worker.assert_called_once()
    # No router call: the user already decided with /cascade.
    screen._auto_orchestration_worker.assert_not_called()


def test_cascade_mode_off_leaves_the_ordinary_path_alone(monkeypatch):
    screen, app, active_app = _dispatch_screen(monkeypatch, cascade_on=False)

    token = active_app.set(app)
    try:
        screen._provider_worker("add rate limiting", "openai")
    finally:
        active_app.reset(token)

    screen._cascade_worker.assert_not_called()


@pytest.mark.parametrize("mode", ["general", "goal"])
def test_explicit_workflow_dispatch_skips_router(monkeypatch, mode):
    from unittest.mock import MagicMock

    screen, app, active_app = _dispatch_screen(monkeypatch, cascade_on=False)
    screen._mode = mode
    screen._tool_worker = MagicMock()
    screen._should_use_tools = lambda provider: True
    app.cli_app.tool_registry = {k: object() for k in ("read_file", "assign", "delegate")}
    router = MagicMock(side_effect=AssertionError("unexpected router invocation"))
    monkeypatch.setattr("cascade.swarm.auto.select_workflow", router)
    token = active_app.set(app)
    try:
        screen._provider_worker("work on this", "openai")
    finally:
        active_app.reset(token)

    router.assert_not_called()
    screen._cascade_worker.assert_not_called()
    if mode == "general":
        screen._auto_orchestration_worker.assert_not_called()
        assert set(screen._tool_worker.call_args.args[5]) == {"read_file"}
    else:
        screen._tool_worker.assert_not_called()
        decision = screen._auto_orchestration_worker.call_args.args[3]
        assert decision.workflow.value == "solve"
        assert decision.worker_tier == "selected"


def test_a_stand_in_state_object_never_triggers_a_run(monkeypatch):
    """A MagicMock attribute is truthy; a cascade run must not start by accident."""
    from unittest.mock import MagicMock

    screen, app, active_app = _dispatch_screen(monkeypatch, cascade_on=False)
    app.state = MagicMock()  # every attribute auto-creates, and is truthy
    app.state.messages = []
    app.state.episodes = []
    app.state.compaction_summary = ""

    token = active_app.set(app)
    try:
        screen._provider_worker("add rate limiting", "openai")
    finally:
        active_app.reset(token)

    screen._cascade_worker.assert_not_called()


def test_a_slash_command_still_works_while_cascade_is_on(monkeypatch):
    """Not least /cascade itself: the expensive mode must be exitable."""
    from unittest.mock import MagicMock

    screen, app, _active_app = _dispatch_screen(monkeypatch, cascade_on=True)
    screen._cmd_handler = MagicMock()
    screen._cmd_handler.is_command.return_value = True
    screen._provider_worker = MagicMock()

    screen._dispatch_prompt("/cascade")

    screen._cmd_handler.handle.assert_called_once_with("/cascade")
    screen._provider_worker.assert_not_called()
    screen._cascade_worker.assert_not_called()


def test_the_dock_is_torn_down_even_after_the_terminal_callback(monkeypatch):
    """_emit_for_run drops callbacks once _active_run is None, and the terminal
    stream_done clears it -- so routing teardown through the same gate left the
    checklist pinned above the composer forever, on every path including success.
    """
    from unittest.mock import MagicMock

    from cascade.screens.main import MainScreen
    from cascade.swarm.lifecycle import RunContext

    screen = MainScreen.__new__(MainScreen)
    run = RunContext(objective="x")
    screen._active_run = run
    stopped = []
    screen._on_cascade_stop = lambda: stopped.append(True)

    app = MagicMock()
    app.call_from_thread.side_effect = lambda fn, *a: fn(*a)
    monkeypatch.setattr(type(screen), "app", property(lambda self: app))

    # The terminal callback clears _active_run, exactly as a finished run does.
    screen._call_for_run(run, lambda: None, terminal=True)
    assert screen._active_run is None

    # Teardown must still happen.
    screen.app.call_from_thread(screen._on_cascade_stop)
    assert stopped == [True]


def test_emit_for_run_would_have_dropped_the_teardown(monkeypatch):
    """Documents why the fix is call_from_thread rather than _emit_for_run."""
    from unittest.mock import MagicMock

    from cascade.screens.main import MainScreen
    from cascade.swarm.lifecycle import RunContext

    screen = MainScreen.__new__(MainScreen)
    run = RunContext(objective="x")
    screen._active_run = run
    dropped = []

    app = MagicMock()
    app.call_from_thread.side_effect = lambda fn, *a: fn(*a)
    monkeypatch.setattr(type(screen), "app", property(lambda self: app))

    screen._call_for_run(run, lambda: None, terminal=True)
    screen._emit_for_run(run, lambda: dropped.append(True))

    assert dropped == []  # gated out -- which is the bug this replaced


# -- planning: the toggle starts a conversation, not a run ------------------


def _worker_screen(monkeypatch, session, reply="here is what I found", parts=()):
    """A MainScreen whose planning turn returns a prepared session."""
    from unittest.mock import MagicMock

    from cascade.screens.main import MainScreen

    from cascade.swarm.service import role_lane
    monkeypatch.setattr("cascade.swarm.service.role_lane",
                        lambda *args: role_lane(*args) or MagicMock())
    screen = MainScreen.__new__(MainScreen)
    screen._memory_policy = "off"
    screen._cascade_planning_turn = MagicMock(return_value=(session, reply, parts))
    screen._emit_for_run = MagicMock(side_effect=lambda run, fn, *a, **k: fn(*a))
    screen._on_stream_chunk = MagicMock()
    screen._on_stream_done = MagicMock()
    screen._on_stream_error = MagicMock()
    screen._on_cascade_start = MagicMock()
    screen._on_cascade_event = MagicMock()
    screen._on_cascade_stop = MagicMock()
    screen._on_stream_activity = MagicMock()
    screen._refresh_context_display = MagicMock()

    app = MagicMock()
    app.call_from_thread.side_effect = lambda fn, *a: fn(*a)
    app.state.cwd = "."
    app.state.messages = []
    monkeypatch.setattr(type(screen), "app", property(lambda self: app))
    return screen, app


def test_a_planning_turn_that_does_not_launch_runs_nothing(monkeypatch):
    """Talking must cost one conversation, not a swarm."""
    from unittest.mock import MagicMock

    import cascade.swarm.cascade_run as runmod
    from cascade.swarm.plan_session import PlanSession

    # Patched at its source: _cascade_worker imports it inside the function, so
    # patching the screen module would silently not apply.
    run_cascade = MagicMock()
    monkeypatch.setattr(runmod, "run_cascade", run_cascade)

    screen, app = _worker_screen(monkeypatch, PlanSession())
    screen._cascade_worker(app.cli_app, "add rate limiting", "openrouter")

    run_cascade.assert_not_called()
    screen._on_cascade_start.assert_not_called()  # no dock for a conversation
    screen._on_stream_done.assert_called_once()


def test_the_reply_is_persisted_when_the_turn_is_only_a_conversation(monkeypatch):
    from cascade.swarm.plan_session import PlanSession

    screen, app = _worker_screen(monkeypatch, PlanSession(), reply="I read app.py.")
    screen._cascade_worker(app.cli_app, "what is in here?", "openrouter")

    app.cli_app.record_turn.assert_called_once()
    assert "I read app.py." in app.cli_app.record_turn.call_args[0][2]


def test_calling_the_launch_tool_starts_the_run(monkeypatch):
    from unittest.mock import MagicMock

    import cascade.swarm.cascade_run as runmod
    from cascade.swarm.plan_session import PlanSession

    session = PlanSession()
    session.build_tool().handler(tasks=[
        {"id": "1", "description": "do it", "prompt": "do it"},
    ], budget="quick")
    assert session.launched

    result = MagicMock()
    result.events = []
    result.changed_files = []
    result.spend = None
    monkeypatch.setattr(runmod, "run_cascade", MagicMock(return_value=result))

    screen, app = _worker_screen(monkeypatch, session)
    screen._cascade_worker(app.cli_app, "add rate limiting", "openrouter")

    runmod.run_cascade.assert_called_once()
    assert runmod.run_cascade.call_args.kwargs["orchestrator_plan"] is session.request.plan
    screen._on_cascade_start.assert_called_once()  # the dock appears now


def _launched_session():
    from cascade.swarm.plan_session import PlanSession

    session = PlanSession()
    session.build_tool().handler(tasks=[
        {"id": "1", "description": "do it", "prompt": "do it"},
    ], budget="quick")
    assert session.launched
    return session


def _finished_run(monkeypatch, session):
    from unittest.mock import MagicMock

    import cascade.swarm.cascade_run as runmod

    result = MagicMock()
    result.events = []
    result.changed_files = []
    result.spend = None
    result.plan = session.request.plan
    # A real CascadeResult carries these; left as bare mocks the round note
    # would compare against a mock and render one into the summary.
    result.rounds = 1
    result.stop_reason = ""
    monkeypatch.setattr(runmod, "run_cascade", MagicMock(return_value=result))


def test_a_launched_turn_never_renders_the_orchestrators_reply(monkeypatch):
    """After launching, the model answers its tool result -- "Stopping now;
    the run takes over" -- a sentence addressed to nobody. It used to render
    verbatim above the plan. Pre-launch narration now arrives live through the
    tool events, so the reply has nothing left to say."""
    session = _launched_session()
    _finished_run(monkeypatch, session)
    screen, app = _worker_screen(
        monkeypatch, session, reply="Stopping now; the run takes over from here.",
    )

    screen._cascade_worker(app.cli_app, "add rate limiting", "openrouter")

    shown = "".join(call.args[0] for call in screen._on_stream_chunk.call_args_list)
    assert "takes over" not in shown
    assert "takes over" not in app.cli_app.record_turn.call_args[0][2]
    assert "takes over" not in screen._on_stream_done.call_args[0][1]


def test_a_launched_turn_shows_and_persists_the_plan_exactly_once(monkeypatch):
    """The launch tool used to echo the whole plan back to the model, which
    repeated it, and the run then described it again: twice on screen, once
    in history. What is shown must be what is persisted."""
    session = _launched_session()
    _finished_run(monkeypatch, session)
    screen, app = _worker_screen(monkeypatch, session, reply="Launching.")

    screen._cascade_worker(app.cli_app, "add rate limiting", "openrouter")

    shown = "".join(call.args[0] for call in screen._on_stream_chunk.call_args_list)
    assert shown.count("wave 1:") == 1
    assert app.cli_app.record_turn.call_args[0][2].count("wave 1:") == 1
    assert screen._on_stream_done.call_args[0][1].count("wave 1:") == 1


def test_recon_is_reported_before_the_checklist_exists(monkeypatch):
    """The recon phase reaches the screen before launch, where the checklist
    is still hidden -- the screen decides which dock shows it."""
    from unittest.mock import MagicMock

    from cascade.swarm.events import RunPhase

    session = _launched_session()
    _finished_run(monkeypatch, session)
    screen, app = _worker_screen(monkeypatch, session)
    order = MagicMock()
    order.attach_mock(screen._on_cascade_event, "event")
    order.attach_mock(screen._on_cascade_start, "start")

    screen._cascade_worker(app.cli_app, "add rate limiting", "openrouter")

    first = order.mock_calls[0]
    assert first[0] == "event"
    phase = first.args[0][-1]
    assert isinstance(phase, RunPhase) and phase.phase == "recon"


def test_the_planning_turn_calls_its_collaborators_correctly(monkeypatch, tmp_path):
    """Exercises the REAL method. Mocking it wholesale hid a missing argument
    that crashed every launch: state_messages_to_provider needs a target
    provider, and nothing in the suite called it for real."""
    from unittest.mock import MagicMock

    from cascade.screens.main import MainScreen

    screen = MainScreen.__new__(MainScreen)
    screen._memory_policy = "summary"

    app = MagicMock()
    app.state.cwd = str(tmp_path)
    app.state.messages = []
    app.state.episodes = []
    app.state.compaction_summary = ""
    monkeypatch.setattr(type(screen), "app", property(lambda self: app))

    orchestrator = MagicMock()
    orchestrator.ask_with_tools.return_value = ("thinking about it", [])
    cli_app = MagicMock()
    cli_app.config.get_orchestration_config.return_value = {
        "recon_max_rounds": 12, "planning_max_rounds": 44,
    }

    session, reply, _parts = screen._cascade_planning_turn(
        cli_app, "add a flag", orchestrator, "", MagicMock(), "openrouter",
    )

    assert reply == "thinking about it"
    assert not session.launched
    kwargs = orchestrator.ask_with_tools.call_args.kwargs
    assert "launch_cascade" in orchestrator.ask_with_tools.call_args.args[1]
    # Planning has its own budget. It once borrowed recon's, which is a
    # different job: recon answers one question, planning reads whatever the
    # user points it at and then writes a prompt per task. At recon's ceiling
    # a real conversation runs out mid-exploration and ends without launching.
    assert kwargs["max_rounds"] == 44


def test_a_queued_replay_runs_the_saved_plan_without_an_orchestrator(
    monkeypatch, tmp_path,
):
    """`/cascade replay` must not pay for planning a second time.

    A run that died on a harness bug already bought a validated plan. Replaying
    it goes straight to the workers -- the planning turn is never entered, so
    the orchestrator is never called.
    """
    from unittest.mock import MagicMock

    import cascade.swarm.cascade_run as runmod
    from cascade.swarm.plan_session import PlanSession
    from cascade.swarm.plan_store import save_plan

    monkeypatch.setenv("CASCADE_PLAN_ROOT", str(tmp_path / "plans"))
    path = save_plan(
        {
            "tasks": [{"id": "1", "description": "do it", "prompt": "do it"}],
            "budget": "quick",
        },
        "the original request",
    )

    result = MagicMock()
    result.events = []
    result.changed_files = []
    result.spend = None
    monkeypatch.setattr(runmod, "run_cascade", MagicMock(return_value=result))

    # An unlaunched session: reaching the planning turn at all would leave the
    # run unlaunched, so the assertions below only pass via the replay path.
    screen, app = _worker_screen(monkeypatch, PlanSession())
    app.state.pending_plan_path = path

    screen._cascade_worker(app.cli_app, "go", "openrouter")

    runmod.run_cascade.assert_called_once()
    assert len(runmod.run_cascade.call_args.kwargs["orchestrator_plan"]) == 1
    # Picked up once: a second prompt must not silently rerun the same plan.
    assert app.state.pending_plan_path == ""


def test_cascade_mode_follows_the_live_plan_binding(tmp_path):
    """Cascade mode is defined as "the plan binding" (theme.py), but it read
    the repo-default pair frozen at import: entering /cascade stamped
    claude-opus-5 onto the live claude provider regardless of the user's
    modes: block -- mislabeling every run and, worse, leaving the claude
    lane running opus for ordinary chat afterward.
    """
    import yaml

    from cascade.config import ConfigManager

    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump({
        "modes": {
            "plan": {"provider": "openrouter", "model": "moonshotai/kimi-k3"},
        },
    }))
    cm = ConfigManager(str(config_path))

    assert cm.get_mode_provider("cascade") == "openrouter"
    assert cm.get_mode_config("cascade")["model"] == "moonshotai/kimi-k3"


def test_an_explicit_cascade_mode_block_still_wins(tmp_path):
    import yaml

    from cascade.config import ConfigManager

    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump({
        "modes": {
            "plan": {"provider": "openrouter", "model": "moonshotai/kimi-k3"},
            "cascade": {"provider": "openrouter", "model": "openai/gpt-5.6-luna"},
        },
    }))
    cm = ConfigManager(str(config_path))

    assert cm.get_mode_config("cascade")["model"] == "openai/gpt-5.6-luna"


def test_general_mode_reads_legacy_config_until_explicitly_overridden(tmp_path):
    from cascade.config import ConfigManager

    config = ConfigManager(str(tmp_path / "config.yaml"))
    modes = config.data["modes"]
    modes["regular"] = {"provider": "openai", "model": "legacy-model"}

    assert config.get_model_for("openai", "general") == "legacy-model"

    modes["general"] = {"provider": "openai", "model": "general-model"}

    assert config.get_model_for("openai", "regular") == "general-model"


# -- planning: what the screen shows is what history keeps ------------------
#
# The tests above stub `_cascade_planning_turn` wholesale, so the narration
# lifecycle -- `_on_tool_event`, `_close_narration`, `_reopen_answer_slot` --
# is never exercised. These drive the real screen instead: a real orchestrator
# event stream through the real renderer, then a comparison of the widgets
# actually mounted against the text actually recorded.


class _PlanningConfig:
    """Enough config surface for a planning turn, and nothing more."""

    def get_orchestration_config(self):
        return {"planning_max_rounds": 6, "recon_max_rounds": 2}

    def get_default_provider(self):
        return "openrouter"

    def get_default_mode_for_provider(self, provider):
        return None

    def get_model_for(self, *args, **kwargs):
        return "test-model"

    def __getattr__(self, name):
        # Every other config read a screen makes on mount wants a mapping.
        return lambda *a, **k: {}


class _PlanningCore:
    def __init__(self):
        from unittest.mock import MagicMock

        self.config = _PlanningConfig()
        self.providers = {}
        self.hook_runner = MagicMock()
        self.recorded: list[str] = []

    def record_turn(self, provider, prompt, text):
        self.recorded.append(text)


class _ScriptedOrchestrator:
    """Replays a scripted round sequence on the real tool-event channel."""

    def __init__(self, script):
        self.script = script
        self.last_usage = None
        self.last_rounds = 1

    def ask_with_tools(self, messages, tools, system="", max_rounds=1,
                       on_tool_event=None, **kwargs):
        from cascade.providers.base import ToolEvent

        for kind, *rest in self.script:
            if kind == "text":
                on_tool_event(ToolEvent(
                    kind="assistant_text", tool_name="", round_num=1,
                    max_rounds=max_rounds, text=rest[0],
                ))
                continue
            if kind == "stream":
                # The same prose the other way round: many fragments into one
                # open widget, which is how a streaming tool loop narrates.
                for fragment in rest[0]:
                    on_tool_event(ToolEvent(
                        kind="text_delta", tool_name="", round_num=1,
                        max_rounds=max_rounds, text=fragment,
                    ))
                continue
            name, args = rest
            on_tool_event(ToolEvent(
                kind="tool_start", tool_name=name, round_num=1,
                max_rounds=max_rounds, text="", tool_input=args,
            ))
            output = tools[name].handler(**args)
            on_tool_event(ToolEvent(
                kind="tool_done", tool_name=name, round_num=1,
                max_rounds=max_rounds, text="", tool_input=args,
                tool_output=output,
            ))
        return self.script_reply, []

    script_reply = "final reply"


@pytest.fixture
def planning_app(tmp_path, monkeypatch):
    from cascade.app import CascadeTUI
    from cascade.history import HistoryDB

    db_path = tmp_path / "history.db"
    monkeypatch.setattr(
        "cascade.app.HistoryDB", lambda: HistoryDB(db_path=str(db_path)),
    )
    application = CascadeTUI(cli_app=_PlanningCore())
    yield application
    application.db.close()


def _stub_run(monkeypatch, tmp_path, orchestrator):
    """Everything around the planning turn that would spend money or time."""
    from unittest.mock import MagicMock

    import cascade.swarm.auto as auto
    import cascade.swarm.cascade_run as runmod
    import cascade.swarm.plan_session as plan_session
    import cascade.swarm.recon as recon
    import cascade.swarm.roles as roles_mod
    from cascade.swarm.roles import Role

    report = MagicMock()
    report.as_briefing.return_value = "briefing"
    report.findings, report.rounds, report.error = [], 1, ""
    monkeypatch.setattr(recon, "run_recon", MagicMock(return_value=report))
    roles = {
        name: Role(name=name, provider="openrouter", model="m", source="test")
        for name in ("orchestrator", "recon", "worker", "verifier")
    }
    monkeypatch.setattr(roles_mod, "resolve_roles", lambda config: roles)
    monkeypatch.setattr(auto, "_lane_provider", lambda *a, **k: orchestrator)
    result = MagicMock()
    result.events, result.changed_files, result.plan = [], [], []
    result.spend, result.run_log_path = None, ""
    result.diff_stat, result.worktree_path = "", ""
    # A real CascadeResult carries these; left as bare mocks the round note
    # would compare against a mock and render one into the summary.
    result.rounds, result.stop_reason = 1, ""
    monkeypatch.setattr(runmod, "run_cascade", MagicMock(return_value=result))
    monkeypatch.setattr(
        plan_session, "save_plan", lambda payload, prompt: str(tmp_path / "plan.json"),
    )


_TASKS = [{"id": "1", "description": "limiter core", "prompt": "do it"}]


async def _drive(pilot, app, prompt):
    """Run one cascade turn the way the screen does: worker thread, real slot."""
    import asyncio

    from cascade.widgets.message import ChatHistory
    from cascade.widgets.stream_message import StreamMessage

    screen = app.screen
    chat = screen.query_one(ChatHistory)
    # `_send_to_provider` mounts the answer slot before any work starts, and
    # `_reopen_answer_slot` moves it -- without one the turn's conclusion has
    # nowhere to render.
    screen._stream_msg = StreamMessage("openrouter")
    chat.mount(screen._stream_msg)
    await pilot.pause()
    await asyncio.to_thread(screen._cascade_worker, app.cli_app, prompt, "openrouter")
    await pilot.pause()
    return screen


def _mounted_prose(screen) -> list[str]:
    """The prose of every message widget left on screen, in order."""
    from cascade.widgets.message import ChatHistory
    from cascade.widgets.stream_message import StreamMessage, _ProseBody

    chat = screen.query_one(ChatHistory)
    blocks = []
    for message in chat.query(StreamMessage):
        text = "\n".join(
            "\n".join(body._raw_lines) for body in message.query(_ProseBody)
        ).strip()
        if text:
            blocks.append(text)
    return blocks


@pytest.mark.asyncio
async def test_post_launch_prose_never_reaches_the_screen(planning_app, monkeypatch, tmp_path):
    """The commitment is the launch. Anything the model says after it is
    answering its own tool result, addressed to nobody -- and a later round
    that calls a tool seals that prose into the scrollback permanently."""
    orchestrator = _ScriptedOrchestrator([
        ("text", "I'll do this in two waves: the limiter, then the wiring."),
        ("call", "launch_cascade", {"tasks": _TASKS, "budget": "quick"}),
        ("text", "Stopping now; the run takes over from here."),
        ("call", "launch_cascade", {"tasks": _TASKS, "budget": "quick"}),
    ])
    _stub_run(monkeypatch, tmp_path, orchestrator)

    async with planning_app.run_test(size=(140, 50)) as pilot:
        await pilot.pause()
        screen = await _drive(pilot, planning_app, "add rate limiting")

        shown = "\n\n".join(_mounted_prose(screen))
        assert "takes over" not in shown
        assert "takes over" not in "".join(planning_app.cli_app.recorded)


@pytest.mark.asyncio
async def test_a_launched_turn_persists_the_prose_it_displayed(planning_app, monkeypatch, tmp_path):
    """/resume must replay the turn the user watched. Planning renders its
    narration live; recording only the plan and the summary left history with
    the orchestrator's reading silently missing."""
    orchestrator = _ScriptedOrchestrator([
        ("text", "I'll do this in two waves: the limiter, then the wiring."),
        ("call", "launch_cascade", {"tasks": _TASKS, "budget": "quick"}),
    ])
    _stub_run(monkeypatch, tmp_path, orchestrator)

    async with planning_app.run_test(size=(140, 50)) as pilot:
        await pilot.pause()
        screen = await _drive(pilot, planning_app, "add rate limiting")

        recorded = "".join(planning_app.cli_app.recorded)
        for block in _mounted_prose(screen):
            assert block in recorded
        assert recorded == planning_app.state.messages[-1].content


@pytest.mark.asyncio
async def test_a_talking_turn_persists_the_prose_it_displayed(planning_app, monkeypatch, tmp_path):
    """Same invariant on the path that never launches: the reading the user
    watched is part of the turn, not scrollback that evaporates."""
    orchestrator = _ScriptedOrchestrator([
        ("text", "The rate limiter lives in cascade/net/limit.py."),
        ("call", "read_file", {"path": "README.md"}),
    ])
    _stub_run(monkeypatch, tmp_path, orchestrator)

    async with planning_app.run_test(size=(140, 50)) as pilot:
        await pilot.pause()
        screen = await _drive(pilot, planning_app, "where is the limiter?")

        recorded = "".join(planning_app.cli_app.recorded)
        for block in _mounted_prose(screen):
            assert block in recorded
        assert "final reply" in recorded


@pytest.mark.asyncio
async def test_streamed_narration_is_persisted_as_one_block(planning_app, monkeypatch, tmp_path):
    """Streamed prose arrives as fragments and renders as one widget, so it
    must be recorded as one part -- not as a fragment per delta, and not lost
    because no whole-round text event ever fired."""
    orchestrator = _ScriptedOrchestrator([
        ("stream", ["I'll do this ", "in two waves: ", "the limiter first."]),
        ("call", "launch_cascade", {"tasks": _TASKS, "budget": "quick"}),
    ])
    _stub_run(monkeypatch, tmp_path, orchestrator)

    async with planning_app.run_test(size=(140, 50)) as pilot:
        await pilot.pause()
        screen = await _drive(pilot, planning_app, "add rate limiting")

        recorded = "".join(planning_app.cli_app.recorded)
        assert "I'll do this in two waves: the limiter first." in recorded
        for block in _mounted_prose(screen):
            assert block in recorded
