"""Feedback that informs rather than merely reassures.

Six failures share one root: the screen told the user that something was
happening without telling her what, what it cost her, or what to do about it.
A cascade that failed outside its own containment vanished from history; an
error arrived as raw exception text; the route was explained only after the
money was spent; a growing dock pushed the plan she was reading off screen;
and an empty provider-labelled block sat under the prompt for the whole turn.
These tests drive the real MainScreen so each fix is checked where the user
would have seen the failure.
"""

import asyncio
import contextlib
import json
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from cascade.app import CascadeTUI
from cascade.history import HistoryDB
from cascade.providers.base import ToolEvent
from cascade.screens.main import describe_run_failure
from cascade.swarm.events import RunPhase
from cascade.swarm.lifecycle import RunContext
from cascade.widgets.message import ChatHistory, MessageWidget
from cascade.widgets.status_bar import StatusBar
from cascade.widgets.stream_message import StreamMessage


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "cascade.app.HistoryDB", lambda: HistoryDB(db_path=str(tmp_path / "h.db")),
    )
    application = CascadeTUI(cli_app=None)
    yield application
    application.db.close()


def _event(kind, name="", **fields):
    return ToolEvent(kind=kind, tool_name=name, round_num=1, max_rounds=60, **fields)


def _core():
    core = MagicMock()
    core.providers = {}
    core.config.get_orchestration_config.return_value = {}
    return core


def _screen_text(app, tmp_path, name):
    svg = Path(app.save_screenshot(f"{name}.svg", str(tmp_path))).read_text()
    return svg.replace("&#160;", " ")


class _LaunchingLane:
    """A planner that reads one file and then launches a one-task plan."""

    def ask_with_tools(self, messages, tools, system=None, max_rounds=5,
                       on_tool_event=None, **_):
        on_tool_event(_event(
            "assistant_text", text="Grounding the plan in the code first.",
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


class _ScoutLane:
    def ask_with_tools(self, messages, tools, system=None, max_rounds=5,
                       on_tool_event=None, **_):
        return "recon notes", []


def _drive_cascade(app, screen, monkeypatch, run_cascade, orchestrator=None):
    """Wire fake lanes so a dispatched prompt runs the real cascade worker."""
    import cascade.swarm.auto as auto_mod
    import cascade.swarm.cascade_run as run_mod
    import cascade.swarm.roles as roles_mod
    from cascade.swarm.roles import ORCHESTRATOR, RECON, VERIFIER, WORKER, Role

    lanes = {"luna": _ScoutLane(), "opus": orchestrator or _LaunchingLane()}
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
    monkeypatch.setattr(run_mod, "run_cascade", run_cascade)
    core = _core()
    screen._provider_worker = lambda prompt, provider_name, run: (
        screen._cascade_worker(core, prompt, provider_name, run)
    )
    return core


# -- ITEM 1 / 2: a failed run banks what it showed, and says what to do ------


@pytest.mark.asyncio
async def test_a_run_that_fails_outside_containment_still_records_the_turn(
    app, monkeypatch,
):
    """The except path mounted an error row and recorded nothing at all, so
    the whole turn -- the plan the user had just read included -- vanished
    from history (Norman pp.39-40: never make people start over)."""
    def _boom(cli_app, prompt, **kwargs):
        raise RuntimeError("git could not add a worktree")

    async with app.run_test(size=(140, 50)) as pilot:
        await pilot.pause()
        screen = app.screen
        core = _drive_cascade(app, screen, monkeypatch, _boom)

        screen._dispatch_ready_prompt("add a flag")
        await screen.workers.wait_for_complete()
        await pilot.pause()

        banked = app.state.messages[-1].content
        assert "wave 1:" in banked, "the plan the user read was not banked"
        assert "[run failed: git could not add a worktree]" in banked
        # And on disk, so /resume replays the turn rather than dropping it.
        session = app.ensure_session()
        rows = app.db.get_session_messages(session["id"])
        assert any("[run failed:" in str(row["content"]) for row in rows)
        assert core is not None


@pytest.mark.asyncio
async def test_a_failed_run_reads_as_event_consequence_next_step(
    app, tmp_path, monkeypatch,
):
    """Raw exception text is not an outcome (Norman pp.114-116)."""
    def _boom(cli_app, prompt, **kwargs):
        raise RuntimeError("git could not add a worktree")

    async with app.run_test(size=(140, 50)) as pilot:
        await pilot.pause()
        screen = app.screen
        screen.query_one("#welcome_header").display = False
        _drive_cascade(app, screen, monkeypatch, _boom)

        screen._dispatch_ready_prompt("add a flag")
        await screen.workers.wait_for_complete()
        await pilot.pause()

        text = _screen_text(app, tmp_path, "failed-run")
        assert "The run stopped" in text
        assert "git could not add a" in text and "worktree." in text
        assert "nothing in your tree changed" in text.lower()
        assert "Error: " not in text, "the raw exception framing is still there"


def test_describe_run_failure_names_the_next_step():
    before = describe_run_failure("git could not add a worktree", launched=False)
    assert before.startswith("The run stopped before any worker ran:")
    assert "nothing in your tree changed" in before.lower()
    assert "again" in before.lower()

    after = describe_run_failure("worker died", launched=True, plan_path="/p/plan.json")
    assert "after the plan was launched" in after
    assert "/cascade replay /p/plan.json" in after


# -- ITEM 4: the route is announced when it is decided ----------------------


@pytest.mark.asyncio
async def test_the_route_is_announced_before_the_work_is_done(app, monkeypatch):
    """The reason used to ride the RESULT, arriving after the money was spent
    (Norman p.37)."""
    import cascade.swarm.auto as auto_mod
    from cascade.swarm.auto import RouteDecision, WorkflowKind

    decision = RouteDecision(
        workflow=WorkflowKind.SOLVE,
        reason="a focused edit with a test to prove it",
        confidence=0.9,
        worker_tier="quick",
        router_provider="openrouter",
        router_model="luna",
    )
    monkeypatch.setattr(auto_mod, "should_auto_orchestrate", lambda a, m: True)
    monkeypatch.setattr(
        auto_mod, "select_workflow", lambda *a, **k: decision,
    )

    async with app.run_test(size=(140, 50)) as pilot:
        await pilot.pause()
        screen = app.screen
        screen._mode = "build"  # explicit legacy profile uses the router
        seen: dict = {}

        def _fake_orchestration(*args, **kwargs):
            seen["rows"] = app.call_from_thread(lambda: [
                w._content for w in screen.query_one(ChatHistory).query(MessageWidget)
            ])

        screen._auto_orchestration_worker = _fake_orchestration
        core = _core()
        prov = MagicMock()
        prov.config.model = "glm"
        prov._use_cli_proxy = False
        core.providers = {"openrouter": prov}
        core.context_builder.source_count = 0
        core.hook_runner.emit.return_value = None
        monkeypatch.setattr(app, "cli_app", core)
        screen._active_provider = "openrouter"

        run = RunContext(objective="fix it", provider="openrouter")
        screen._active_run = run
        await asyncio.get_running_loop().run_in_executor(
            None, lambda: screen._provider_worker("fix it", "openrouter", run),
        )
        await pilot.pause()

        rows = " ".join(str(row) for row in seen.get("rows", []))
        assert "route: solve" in rows
        assert "quick worker" in rows
        assert "isolated worktree" in rows
        assert "a focused edit with a test to prove it" in rows
        assert "esc stops" in rows


# -- ITEM 5: the newest lines stay in view; what lands off screen is cued ---


@pytest.mark.asyncio
async def test_a_growing_dock_keeps_the_transcript_anchored(app):
    """The dock grows as tasks arrive, shrinking the 1fr transcript, so what
    the user was reading scrolled out of view (Norman pp.19-21)."""
    async with app.run_test(size=(140, 30)) as pilot:
        await pilot.pause()
        screen = app.screen
        chat = screen.query_one(ChatHistory)
        for index in range(60):
            chat.mount(MessageWidget("you", f"line {index}"))
        await pilot.pause()
        chat.scroll_end(animate=False)
        await pilot.pause()
        assert screen._should_follow_chat(chat)

        screen._active_run = RunContext(objective="x", workflow="cascade")
        screen._on_cascade_start("add a flag")
        for count in range(1, 6):
            screen._on_cascade_event([
                RunPhase(phase="wave", detail=f"task {index}")
                for index in range(count)
            ])
            await pilot.pause()

        assert screen._should_follow_chat(chat), (
            "the dock grew and took the newest transcript lines with it"
        )


@pytest.mark.asyncio
async def test_an_error_that_lands_off_screen_flashes_the_status_bar(app):
    async with app.run_test(size=(140, 30)) as pilot:
        await pilot.pause()
        screen = app.screen
        chat = screen.query_one(ChatHistory)
        for index in range(60):
            chat.mount(MessageWidget("you", f"line {index}"))
        await pilot.pause()
        chat.scroll_home(animate=False)
        await pilot.pause()
        assert not screen._should_follow_chat(chat)

        screen._on_stream_error("boom")
        await pilot.pause()
        assert "error" in screen.query_one(StatusBar)._flash


@pytest.mark.asyncio
async def test_a_finished_run_that_lands_off_screen_flashes_too(app):
    async with app.run_test(size=(140, 30)) as pilot:
        await pilot.pause()
        screen = app.screen
        chat = screen.query_one(ChatHistory)
        for index in range(60):
            chat.mount(MessageWidget("you", f"line {index}"))
        await pilot.pause()
        chat.scroll_home(animate=False)
        await pilot.pause()

        screen._on_stream_done("openrouter", "all done", 10, 20)
        await pilot.pause()
        assert "finished" in screen.query_one(StatusBar)._flash


# -- ITEM 6: no empty labelled block; honest cancel text --------------------


@pytest.mark.asyncio
async def test_no_empty_answer_block_is_mounted_before_the_first_chunk(app):
    """A StreamMessage mounted at submit sat empty under the prompt for the
    whole turn on every tool-loop and cascade turn (Refactoring UI p.233)."""
    async with app.run_test(size=(140, 40)) as pilot:
        await pilot.pause()
        screen = app.screen

        screen._send_to_provider("hello")
        await screen.workers.wait_for_complete()
        await pilot.pause()

        chat = screen.query_one(ChatHistory)
        assert not list(chat.query(StreamMessage)), (
            "an empty provider-labelled block was mounted with nothing in it"
        )


@pytest.mark.asyncio
async def test_the_answer_slot_mounts_on_the_first_chunk(app):
    async with app.run_test(size=(140, 40)) as pilot:
        await pilot.pause()
        screen = app.screen
        screen._on_stream_chunk("the answer")
        await pilot.pause()

        blocks = list(screen.query_one(ChatHistory).query(StreamMessage))
        assert len(blocks) == 1


@pytest.mark.asyncio
async def test_cancelling_says_what_it_dropped_and_shows_no_bare_id(app):
    """Escape empties the type-ahead queue; the prompt is recoverable with Up,
    and a hex run id the user cannot act on is noise (Universal Principles,
    Forgiveness pp.64-66)."""
    async with app.run_test(size=(140, 40)) as pilot:
        await pilot.pause()
        screen = app.screen
        posted: list[str] = []
        screen._post_system_message = posted.append

        run = RunContext(objective="x", workflow="chat", provider="openrouter")
        screen._active_run = run
        screen._queued_prompts.append("and then the tests")

        screen.action_escape()
        await pilot.pause()

        assert posted, "cancelling said nothing"
        notice = posted[0]
        assert "1 queued prompt dropped" in notice
        assert "↑" in notice
        assert run.id[:8] not in notice, "a chat turn's run id is noise"


@pytest.mark.asyncio
async def test_cancelling_a_run_names_its_id_once_and_labels_it(app):
    async with app.run_test(size=(140, 40)) as pilot:
        await pilot.pause()
        screen = app.screen
        posted: list[str] = []
        screen._post_system_message = posted.append

        run = RunContext(objective="x", workflow="cascade", provider="openrouter")
        run.start(workflow="cascade")
        screen._active_run = run

        screen.action_escape()
        await pilot.pause()

        notice = posted[0]
        assert f"run {run.id[:8]}" in notice
        assert "queued" not in notice, "nothing was queued, so nothing is reported"


# -- the wiring behind the claims, driven end to end ------------------------
#
# Each test below drives the seam the unit tests reach past. A liveness figure
# fed by a callback nobody calls, a widget dropped by a branch nobody takes and
# a persistence call behind a gate that always vetoes it all pass their own
# unit tests and fail the moment a real turn runs.


class _TalkingLane:
    """A planner that streams its prose and then declines to launch."""

    def ask_with_tools(self, messages, tools, system=None, max_rounds=5,
                       on_tool_event=None, **_):
        for piece in ("I will not launch. ", "Here is the shape instead."):
            on_tool_event(_event("text_delta", text=piece))
        return "I will not launch. Here is the shape instead.", []


class _TextLane:
    """A provider that streams plain text and nothing else."""

    def __init__(self) -> None:
        self.config = SimpleNamespace(model="test-model")
        self.last_usage = None
        self.last_round_usage = None
        self.last_rounds = 1

    def stream(self, messages, system=None):
        for _ in range(40):
            yield "hello "


@pytest.mark.asyncio
async def test_streamed_text_keeps_the_dock_from_claiming_silence(app, monkeypatch):
    """A turn that is visibly writing an answer must not read as stalled.

    The liveness figure is fed by provider-activity, tool and cascade
    callbacks. A CLI-proxy turn (and any turn with an empty tool registry)
    emits none of those -- only chunks -- so the dock aged past its silence
    threshold while the answer was arriving, asserting "stuck" over working
    text. That is worse than the clock it replaced.
    """
    async with app.run_test(size=(140, 50)) as pilot:
        await pilot.pause()
        screen = app.screen
        core = _core()
        prov = _TextLane()
        core.providers = {"openrouter": prov}
        monkeypatch.setattr(app, "cli_app", core)
        screen._active_provider = "openrouter"

        dock = screen._thinking
        dock.start("openrouter")
        # The turn began a minute and a half ago and has been streaming since.
        aged = time.monotonic() - 90
        dock._started_at = dock._last_event_at = aged

        await asyncio.get_running_loop().run_in_executor(
            None,
            lambda: screen._stream_worker(
                core, prov, [{"role": "user", "content": "hi"}], "openrouter", "",
            ),
        )
        await pilot.pause()

        assert dock._last_event_at > aged, (
            "40 chunks of answer arrived and the dock recorded no event"
        )
        row = dock.render().plain.splitlines()[2]
        assert "last event 0s" in row, row


@pytest.mark.asyncio
async def test_a_planning_turn_that_only_talks_renders_its_prose_once(
    app, monkeypatch,
):
    """The answer slot is mounted lazily now, so ``_reopen_answer_slot``
    returns before it can drop the still-open streamed narration -- and the
    orchestrator's closing prose is rendered twice, once live and once as the
    reply, with the live widget leaking into the next turn."""
    async with app.run_test(size=(140, 50)) as pilot:
        await pilot.pause()
        screen = app.screen
        _drive_cascade(
            app, screen, monkeypatch,
            lambda *a, **k: pytest.fail("a talking turn must not launch"),
            orchestrator=_TalkingLane(),
        )

        screen._dispatch_ready_prompt("what would you do?")
        await screen.workers.wait_for_complete()
        await pilot.pause()

        blocks = list(screen.query_one(ChatHistory).query(StreamMessage))
        assert len(blocks) == 1, (
            "the closing prose was rendered twice: once as the live narration"
            " that was never dropped, once as the reply"
        )
        assert screen._live_narration is None, (
            "the live narration leaked past the end of the turn"
        )


@pytest.mark.asyncio
async def test_a_chat_route_posts_no_route_row(app, monkeypatch):
    """The route row names a worker, a worktree and a stop key. A chat turn
    has none of those, so announcing one is a promise the turn never keeps."""
    import cascade.swarm.auto as auto_mod
    from cascade.swarm.auto import RouteDecision, WorkflowKind

    decision = RouteDecision(
        workflow=WorkflowKind.CHAT,
        reason="a question about the code, no edit implied",
        confidence=0.9,
        worker_tier="quick",
        router_provider="openrouter",
        router_model="luna",
    )
    monkeypatch.setattr(auto_mod, "should_auto_orchestrate", lambda a, m: True)
    monkeypatch.setattr(auto_mod, "select_workflow", lambda *a, **k: decision)

    async with app.run_test(size=(140, 50)) as pilot:
        await pilot.pause()
        screen = app.screen
        core = _core()
        prov = _TextLane()
        core.providers = {"openrouter": prov}
        core.context_builder.source_count = 0
        core.hook_runner.emit.return_value = None
        monkeypatch.setattr(app, "cli_app", core)
        screen._active_provider = "openrouter"
        screen._stream_worker = lambda *a, **k: None

        run = RunContext(objective="what does this do?", provider="openrouter")
        screen._active_run = run
        await asyncio.get_running_loop().run_in_executor(
            None,
            lambda: screen._provider_worker(
                "what does this do?", "openrouter", run,
            ),
        )
        await pilot.pause()

        rows = " ".join(
            str(w._content)
            for w in screen.query_one(ChatHistory).query(MessageWidget)
        )
        assert "route:" not in rows, rows


@pytest.mark.asyncio
async def test_a_cancelled_run_banks_what_it_showed(app, monkeypatch):
    """Escape is the common way a run ends, and it clears the run identity --
    which is exactly what the dispatch gate uses to reject stale callbacks. So
    the cancel branch's persistence call never ran, and the plan the user had
    just read vanished from history."""
    from cascade.swarm.lifecycle import RunCancelled

    def _stop(cli_app, prompt, **kwargs):
        app.call_from_thread(app.screen.action_escape)
        raise RunCancelled("cancelled by user")

    async with app.run_test(size=(140, 50)) as pilot:
        await pilot.pause()
        screen = app.screen
        _drive_cascade(app, screen, monkeypatch, _stop)

        screen._dispatch_ready_prompt("add a flag")
        # Cancelling cancels the worker group, so waiting on it raises rather
        # than returning; the run's own teardown has already happened.
        with contextlib.suppress(Exception):
            await screen.workers.wait_for_complete()
        await pilot.pause()

        banked = "\n".join(m.content for m in app.state.messages)
        assert "[run cancelled: cancelled by user]" in banked
        assert "wave 1:" in banked, "the plan the user read was not banked"
