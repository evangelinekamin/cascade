"""The cascade run's feedback path, driven through the real screen.

Five fixes share one symptom: during a cascade the user could not tell what
was happening. Planning rendered nothing for ten minutes, recon hid behind a
frozen "routing" row, two docks ran two clocks, the launch tool's instruction
to the model leaked into the transcript, and an idle Escape silently moved
focus out of the composer. These tests drive the real MainScreen under
run_test so each fix is checked where the user would have seen the failure.
"""

import asyncio
import json
import time
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from cascade.app import CascadeTUI
from cascade.history import HistoryDB
from cascade.providers.base import ToolEvent
from cascade.swarm.events import RunPhase
from cascade.swarm.lifecycle import RunContext
from cascade.swarm.outcome import RunOutcome
from cascade.widgets.cascade_panel import CascadeRunPanel
from cascade.widgets.input_frame import ChatTextArea, InputFrame, ModeSwitcher
from cascade.widgets.message import ChatHistory, MessageMargin, MessageWidget
from cascade.widgets.run_panel import RunPanel
from cascade.widgets.tool_call import ToolActivityLog


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "cascade.app.HistoryDB", lambda: HistoryDB(db_path=str(tmp_path / "h.db")),
    )
    application = CascadeTUI(cli_app=None)
    yield application
    application.db.close()


# Long enough that a clock started after planning cannot round up to it.
_PLANNING_SECONDS = 0.4


def _event(kind, name="", **fields):
    return ToolEvent(kind=kind, tool_name=name, round_num=1, max_rounds=60, **fields)


def _screen_text(app, tmp_path, name):
    """What is on screen, as plain text, from an SVG screenshot."""
    svg = Path(app.save_screenshot(f"{name}.svg", str(tmp_path))).read_text()
    return svg.replace("&#160;", " ")


def _core():
    core = MagicMock()
    core.providers = {}
    core.config.get_orchestration_config.return_value = {}
    return core


# -- FIX 2: the planning turn renders through the chat renderer --------------


class _ReadingOrchestrator:
    """A planning lane that narrates, reads one file, then answers."""

    def ask_with_tools(self, messages, tools, system=None, max_rounds=5,
                       on_tool_event=None, **_):
        on_tool_event(_event(
            "assistant_text", text="Grounding the plan in the code first.",
        ))
        on_tool_event(_event(
            "tool_start", "read_file", tool_input={"path": "cascade/app.py"},
        ))
        on_tool_event(_event(
            "tool_done", "read_file", tool_input={"path": "cascade/app.py"},
            tool_output=json.dumps({"result": "class CascadeTUI: ..."}),
        ))
        return "Here is what I found.", []


@pytest.mark.asyncio
async def test_planning_renders_narration_and_ledger_rows(app, tmp_path):
    """Ten minutes of orchestrator reading used to render as nothing at all:
    the planning closure forwarded one label per tool_start and dropped every
    other event. The chat renderer already knows them all."""
    async with app.run_test(size=(140, 50)) as pilot:
        await pilot.pause()
        screen = app.screen
        screen.query_one("#welcome_header").display = False
        run = RunContext(objective="add a flag")

        await asyncio.get_running_loop().run_in_executor(
            None,
            lambda: screen._cascade_planning_turn(
                _core(), "add a flag", _ReadingOrchestrator(), "", run, "openrouter",
            ),
        )
        await pilot.pause()

        logs = list(screen.query_one(ChatHistory).query(ToolActivityLog))
        assert len(logs) == 1 and logs[0].count == 1
        text = _screen_text(app, tmp_path, "planning")
        # The ledger row: its display verb and the file it read.
        assert "read" in text and "cascade/app.py" in text
        assert "Grounding the plan in the code first." in text


# -- FIX 9 / 10 / 12: one driven cascade, start to finish --------------------


class _ScoutLane:
    """Recon that reads one file, so a recon action lands mid-scout."""

    def __init__(self, seen, snapshot):
        self._seen = seen
        self._snapshot = snapshot

    def ask_with_tools(self, messages, tools, system=None, max_rounds=5,
                       on_tool_event=None, **_):
        on_tool_event(_event(
            "tool_start", "read_file", tool_input={"path": "cascade/app.py"},
        ))
        self._seen["recon"] = self._snapshot()
        return "recon notes", [{"tool": "read_file"}]


class _LaunchingLane:
    """A planner that narrates, reads, launches, then acknowledges the launch
    the way a model paraphrasing its tool result would."""

    def ask_with_tools(self, messages, tools, system=None, max_rounds=5,
                       on_tool_event=None, **_):
        on_tool_event(_event(
            "assistant_text", text="Grounding the plan in the code first.",
        ))
        on_tool_event(_event(
            "tool_start", "read_file", tool_input={"path": "cascade/app.py"},
        ))
        on_tool_event(_event(
            "tool_done", "read_file", tool_input={"path": "cascade/app.py"},
            tool_output=json.dumps({"result": "class CascadeTUI: ..."}),
        ))
        launch = {
            "tasks": [{"id": "1", "description": "add the flag", "prompt": "add it"}],
            "budget": "quick",
        }
        out = tools["launch_cascade"].handler(**launch)
        on_tool_event(_event(
            "tool_done", "launch_cascade", tool_input=launch,
            tool_output=json.dumps({"result": out}),
        ))
        return "Stopping now; the run takes over from here.", []


def _drive_cascade(app, screen, monkeypatch, planner=None):
    """Wire fake lanes and a fake run so a prompt runs the real worker."""
    import cascade.swarm.auto as auto_mod
    import cascade.swarm.cascade_run as run_mod
    import cascade.swarm.roles as roles_mod
    from cascade.swarm.roles import ORCHESTRATOR, RECON, VERIFIER, WORKER, Role

    seen: dict = {}

    def snapshot():
        return app.call_from_thread(lambda: {
            "indicator": screen.query_one(RunPanel).render().plain,
            "indicator_active": screen.query_one(RunPanel).active,
            "checklist_active": screen.query_one(CascadeRunPanel).active,
        })

    lanes = {"luna": _ScoutLane(seen, snapshot), "opus": planner or _LaunchingLane()}
    monkeypatch.setattr(roles_mod, "resolve_roles", lambda config: {
        RECON: Role(RECON, "openrouter", "luna", "cascade"),
        ORCHESTRATOR: Role(ORCHESTRATOR, "openrouter", "opus", "mode:plan"),
        WORKER: Role(WORKER, "openrouter", "glm", "mode:build"),
        VERIFIER: Role(VERIFIER, "openrouter", "opus", "cascade"),
    })
    monkeypatch.setattr(
        auto_mod, "_lane_provider",
        lambda app_, provider, model, prefs, caps=None: lanes.get(model, MagicMock()),
    )

    def run_cascade(cli_app, prompt, **kwargs):
        seen["run"] = snapshot()
        result = MagicMock()
        result.events = []
        result.changed_files = []
        result.diff_stat = ""
        result.worktree_path = ""
        result.plan = kwargs["orchestrator_plan"]
        result.spend = None
        result.outcome = RunOutcome.SUCCEEDED
        # A real CascadeResult carries these; a bare MagicMock would answer
        # comparisons with a mock and the summary would render one.
        result.rounds = 1
        result.stop_reason = ""
        return result

    monkeypatch.setattr(run_mod, "run_cascade", run_cascade)

    core = _core()
    screen._provider_worker = lambda prompt, provider_name, run: (
        screen._cascade_worker(core, prompt, provider_name, run)
    )
    return seen, core


@pytest.mark.asyncio
async def test_a_driven_cascade_reports_every_phase_once(app, tmp_path, monkeypatch):
    async with app.run_test(size=(140, 50)) as pilot:
        await pilot.pause()
        screen = app.screen
        seen, core = _drive_cascade(app, screen, monkeypatch)

        screen._dispatch_ready_prompt("add a flag")
        await screen.workers.wait_for_complete()
        await pilot.pause()

        # FIX 12: recon is visible, on the turn indicator, before launch --
        # not folded into a hidden checklist behind a "routing" row.
        recon = seen["recon"]
        assert "recon: read_file cascade/app.py" in recon["indicator"]
        assert "cascade" in recon["indicator"]
        assert "routing" not in recon["indicator"]
        assert recon["indicator_active"] and not recon["checklist_active"]

        # FIX 10: once the run is live there is one dock, the checklist.
        running = seen["run"]
        assert not running["indicator_active"] and running["checklist_active"]

        # FIX 2: the planning turn's narration and tool rows are in the transcript.
        logs = list(screen.query_one(ChatHistory).query(ToolActivityLog))
        assert len(logs) == 1 and logs[0].count == 2
        text = _screen_text(app, tmp_path, "cascade")
        assert "Grounding the plan in the code first." in text
        assert "cascade/app.py" in text

        # FIX 9: the model's acknowledgement of the launch never renders, and the
        # plan is shown once -- what is shown is what is persisted.
        assert "takes over" not in text
        assert "Stop" not in text
        assert text.count("wave 1:") == 1
        recorded = core.record_turn.call_args[0][2]
        assert "takes over" not in recorded
        assert recorded.count("wave 1:") == 1
        assert app.state.messages[-1].content.count("wave 1:") == 1

        # Torn down: nothing in the chrome may look like it is still running.
        assert not screen.query_one(RunPanel).active
        assert not screen.query_one(CascadeRunPanel).active


class _SlowTalkingLane:
    """A planner that spends real time reading and then only answers.

    Never launches, so the turn closes as an ordinary answer -- the path whose
    receipt the user reads to learn how long the wait was.
    """

    def ask_with_tools(self, messages, tools, system=None, max_rounds=5,
                       on_tool_event=None, **_):
        on_tool_event(_event(
            "assistant_text", text="Grounding the plan in the code first.",
        ))
        time.sleep(_PLANNING_SECONDS)
        return "Here is the shape of the plan.", []


@pytest.mark.asyncio
async def test_the_receipt_reports_the_whole_turn_including_planning(
    app, monkeypatch,
):
    """The turn's elapsed time is measured from when the turn started.

    Moving the answer slot below the planning narration used to mint a fresh
    widget, and a StreamMessage starts its clock at construction -- so a turn
    whose whole cost was the planning lane reported 0.0s, erasing exactly the
    number that made a ten-minute wait legible.
    """
    async with app.run_test(size=(140, 50)) as pilot:
        await pilot.pause()
        screen = app.screen
        _drive_cascade(app, screen, monkeypatch, planner=_SlowTalkingLane())

        screen._dispatch_ready_prompt("plan the flag")
        await screen.workers.wait_for_complete()
        await pilot.pause()

        margins = [
            m for m in screen.query_one(ChatHistory).query(MessageMargin)
            if any(v.endswith("s") and v[:-1].replace(".", "").isdigit()
                   for v in m._values)
        ]
        # Moving the slot must still put the conclusion after the reading.
        kinds = [
            type(w).__name__
            for w in screen.query_one(ChatHistory).children
            if type(w).__name__ in ("MessageWidget", "StreamMessage")
        ]
        assert kinds[-1] == "StreamMessage"
        assert margins, "the answer carries no elapsed-time receipt"
        seconds = [
            float(v[:-1])
            for m in margins for v in m._values
            if v.endswith("s") and v[:-1].replace(".", "").isdigit()
        ]
        assert max(seconds) >= _PLANNING_SECONDS, (
            f"receipt reports {seconds}, not the planning time it spent"
        )


@pytest.mark.asyncio
async def test_a_tool_event_after_the_transcript_is_gone_does_not_kill_the_turn(app):
    """Every other branch of the renderer tolerates a missing transcript.

    The planning worker dispatches through this renderer from a thread, so a
    raise here propagates back into the worker and ends the turn -- for an
    event that arrives while the screen is being torn down.
    """
    async with app.run_test(size=(140, 50)) as pilot:
        await pilot.pause()
        screen = app.screen
        await screen.query_one(ChatHistory).remove()
        await pilot.pause()

        screen._on_tool_event(_event(
            "tool_done", "read_file", tool_input={"path": "cascade/app.py"},
            tool_output=json.dumps({"result": "..."}),
        ))


@pytest.mark.asyncio
async def test_launch_hands_the_dock_to_the_checklist(app):
    """The turn indicator stops when the checklist starts: one dock, one clock."""
    async with app.run_test(size=(140, 50)) as pilot:
        await pilot.pause()
        screen = app.screen
        screen._thinking.start("openrouter")
        await pilot.pause()

        screen._on_cascade_start("add a flag")
        await pilot.pause()

        indicator = screen.query_one(RunPanel)
        checklist = screen.query_one(CascadeRunPanel)
        assert not indicator.active and checklist.active
        assert not indicator.display and checklist.display


@pytest.mark.asyncio
async def test_a_phase_before_launch_labels_the_turn_indicator(app):
    """The checklist is hidden until launch, so a phase folded into it alone
    is invisible. The indicator is the dock on screen then."""
    async with app.run_test(size=(140, 50)) as pilot:
        await pilot.pause()
        screen = app.screen
        screen._thinking.start("openrouter")
        screen._active_run = RunContext(
            objective="add a flag", workflow="cascade", provider="openrouter",
        )

        screen._on_cascade_event([
            RunPhase(phase="recon", detail="reading the repository"),
        ])
        await pilot.pause()

        plain = screen.query_one(RunPanel).render().plain
        assert "recon: reading the repository" in plain
        assert "cascade" in plain and "routing" not in plain
        assert not screen.query_one(CascadeRunPanel).active


# -- FIX 5: idle Escape never takes focus away from the composer -------------


@pytest.mark.asyncio
async def test_idle_escape_keeps_the_composer_focused(app):
    """It used to move focus to the transcript, so the next keystrokes went
    nowhere until Tab."""
    async with app.run_test(size=(140, 34)) as pilot:
        await pilot.pause()
        composer = app.screen.query_one("#main_input", ChatTextArea)
        assert app.focused is composer

        await pilot.press("escape")
        await pilot.pause()
        assert app.focused is composer

        await pilot.press("h", "i")
        await pilot.pause()
        assert composer.text == "hi"


@pytest.mark.asyncio
async def test_idle_escape_closes_the_mode_strip_and_stays_in_the_composer(app):
    async with app.run_test(size=(140, 34)) as pilot:
        await pilot.pause()
        screen = app.screen
        composer = screen.query_one("#main_input", ChatTextArea)
        await pilot.press("shift+tab")
        await pilot.pause()
        assert screen.query_one(ModeSwitcher).has_class("open")

        await pilot.press("escape")
        await pilot.pause()
        assert not screen.query_one(ModeSwitcher).has_class("open")
        assert screen._pending_mode is None
        assert app.focused is composer


@pytest.mark.asyncio
async def test_escape_from_the_transcript_returns_to_the_composer(app):
    """Focus can leave the composer by a click; Escape is the way back, and
    it closes a strip opened from there on the way."""
    async with app.run_test(size=(140, 34)) as pilot:
        await pilot.pause()
        screen = app.screen
        composer = screen.query_one("#main_input", ChatTextArea)
        screen.query_one(ChatHistory).focus()
        await pilot.pause()
        assert app.focused is not composer
        await pilot.press("shift+tab")
        await pilot.pause()
        assert screen.query_one(ModeSwitcher).has_class("open")

        await pilot.press("escape")
        await pilot.pause()
        assert not screen.query_one(ModeSwitcher).has_class("open")
        assert app.focused is composer


@pytest.mark.asyncio
async def test_escape_dismisses_a_staged_mode_without_applying_it(app):
    """Escape is a dismiss key, so it must not change the binding it dismisses.

    Every other key commits what the strip stages; Escape backs out. One
    Shift+Tab cannot tell the two apart -- the staged mode is the live one --
    so this stages a *different* mode before pressing it.
    """
    async with app.run_test(size=(140, 34)) as pilot:
        await pilot.pause()
        screen = app.screen
        committed = screen._mode
        await pilot.press("shift+tab")
        await pilot.press("shift+tab")
        await pilot.pause()
        assert screen._pending_mode != committed, "the strip staged nothing new"

        await pilot.press("escape")
        await pilot.pause()
        assert screen._mode == committed
        assert screen._pending_mode is None
        assert not screen.query_one(ModeSwitcher).has_class("open")
        assert screen.query_one(InputFrame).active_provider == screen._active_provider


@pytest.mark.asyncio
async def test_typing_still_commits_a_staged_mode(app):
    """The stage-then-commit contract Escape backs out of stays intact."""
    async with app.run_test(size=(140, 34)) as pilot:
        await pilot.pause()
        screen = app.screen
        committed = screen._mode
        await pilot.press("shift+tab")
        await pilot.press("shift+tab")
        await pilot.pause()
        staged = screen._pending_mode

        await pilot.press("h")
        await pilot.pause()
        assert screen._mode == staged != committed
        assert screen._pending_mode is None


@pytest.mark.asyncio
async def test_pageup_scrolls_the_transcript_from_the_composer(app):
    """Escape now always leaves focus in the composer, so the keyboard way
    back through the transcript has to work from there -- otherwise PgUp just
    walks the cursor around a two-line box."""
    async with app.run_test(size=(140, 34)) as pilot:
        await pilot.pause()
        screen = app.screen
        chat = screen.query_one(ChatHistory)
        for index in range(60):
            chat.mount(MessageWidget("you", f"line {index}"))
        await pilot.pause()
        chat.scroll_end(animate=False)
        await pilot.pause()
        composer = screen.query_one("#main_input", ChatTextArea)
        composer.focus()
        await pilot.pause()

        bottom = chat.scroll_offset.y
        await pilot.press("pageup")
        await pilot.pause()
        assert chat.scroll_offset.y < bottom
        assert app.focused is composer

        await pilot.press("pagedown")
        await pilot.pause()
        assert chat.scroll_offset.y == bottom
