"""Main chat screen for the Cascade TUI.

Composes WelcomeHeader + ChatHistory + InputFrame + StatusBar.
Bridges to synchronous provider.stream() via run_worker(thread=True).
"""

import os
import time
from collections import deque
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Iterator

from rich.text import Text
from textual import events
from textual.binding import Binding
from textual.screen import Screen
from textual.app import ComposeResult
from textual.widgets import Static

from ..context.cost_source import (
    ESTIMATED,
    REPORTED,
    SUBSCRIPTION,
    UNKNOWN as UNKNOWN_SOURCE,
    estimated_part as _estimated_part,
)
from ..episodes import generate_episode
from ..stream_coalesce import (
    STREAM_BATCH_INTERVAL_SECONDS,
    STREAM_BATCH_MAX_CHARS,
    coalesce_stream_chunks,
)
from ..transcript import bound, narration, text_part, to_context, tool_part
from ..providers.base import CHAT_TOOL_MAX_ROUNDS, ToolEvent
from ..providers.usage import Usage
from ..widgets.header import WelcomeHeader
from ..widgets.message import (
    ChatHistory, MessageWidget, QueuePreview,
)
from ..widgets.autocomplete import AutocompleteDropdown
from ..widgets.input_frame import InputFrame, ChatTextArea
from ..widgets.cascade_panel import CascadeRunPanel
from ..widgets.run_panel import RUN_ID_WIDTH, RunPanel
from ..widgets.status_bar import StatusBar
from ..widgets.stream_message import StreamMessage
from ..widgets.tool_call import append_tool_activity
from ..theme import PALETTE, MODE_CYCLE, MODES, get_default_mode
from ..commands import CommandHandler
from ..hooks import HookContext, HookEvent
from ..keybindings import ChordManager, ChordState
from ..swarm.events import RunPhase
from ..swarm.lifecycle import RunCancelled, RunContext
from ..swarm.roles import ROUTER
from ..swarm.outcome import RunOutcome


def summarize_user_prompt(prompt: str) -> str:
    """Return a compact display string for pasted multi-line content."""
    line_count = prompt.count("\n") + 1
    if line_count >= 2:
        return f"[pasted content 1 + {line_count - 1} lines]"
    return prompt


def router_participant(decision) -> dict:
    """The routing call, written down as the participant it is.

    The router classifies every prompt on its own lane and spends real tokens
    doing it, and its spend used to be recorded as REPORTED whatever it was --
    including the 0.0 that a gateway reporting nothing produces. A gateway that
    reports nothing has not reported a zero, so an unreported figure is priced
    from the rate table on the router's own model and labelled as arithmetic.
    """
    from ..context.pricing import priced_cost

    lane = str(getattr(decision, "router_provider", "") or "")
    model = str(getattr(decision, "router_model", "") or "")
    input_tokens = int(getattr(decision, "input_tokens", 0) or 0)
    output_tokens = int(getattr(decision, "output_tokens", 0) or 0)
    reported = float(getattr(decision, "cost", 0.0) or 0.0)
    if reported:
        cost, source = reported, REPORTED
    else:
        cost, source = priced_cost(
            lane, model, Usage(input=input_tokens, output=output_tokens),
        )
        cost, source = (cost or 0.0), source
    return {
        "role": ROUTER,
        "lane": lane,
        "model": model,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cache_read": 0,
        "cache_write": 0,
        "turns": 1,
        "cost": cost,
        "cost_source": source,
        "count": 1,
    }


# Friendlier "preparing" verbs for the tools whose argument stream is the wait
# worth naming: a file write/edit or a command is what streams over seconds.
# Anything unmapped falls back to a plain "preparing <name>".
_TOOL_PENDING_VERBS = {
    "write_file": "writing file",
    "replace_in_file": "editing file",
    "run_command": "running command",
}


_PARALLEL_TOOLS_GUIDANCE = (
    "When you intend to call several tools and the calls do not depend on each "
    "other -- reading three files, running two independent checks -- issue them "
    "in one batch rather than one at a time. They run concurrently, so a batch "
    "returns in the time of its slowest call instead of the sum. Calls that "
    "depend on an earlier call's result must still wait for it."
)


def todo_reminder_message(todos: list[dict]) -> dict | None:
    """The live task list as one ephemeral payload message, or None when empty.

    Deliberately NOT a system-prompt layer: the system prompt is the first
    cacheable block, so rendering the list there invalidated the prompt-prefix
    cache for the whole conversation on every todo update -- the dominant cost
    term on a cache-heavy workload. Carried as a user-role message because
    providers accept only user/assistant turns mid-conversation; the
    system-reminder tags mark it as harness state, not something the user typed.
    """
    from ..tools.todo import render_todos

    block = render_todos(todos or [])
    if not block:
        return None
    return {"role": "user", "content": f"<system-reminder>\n{block}\n</system-reminder>"}


def with_todo_reminder(messages: list[dict], todos: list[dict]) -> list[dict]:
    """Return a new payload with the todo reminder inserted before the final
    message, so the current prompt stays last (the workers and the model both
    read the tail as the request).

    Never mutates *messages*, and the reminder lives only in the outgoing
    request -- never in conversation state or the history DB. Because it is
    rebuilt from live ``core.todos`` on every request, compaction (which masks
    only stored messages) can never lose it.
    """
    reminder = todo_reminder_message(todos)
    if reminder is None:
        return messages
    if not messages:
        return [reminder]
    return messages[:-1] + [reminder] + messages[-1:]


def _tool_pending_label(tool_name: str) -> str:
    """Thinking-line label shown while a streamed tool's arguments arrive."""
    verb = _TOOL_PENDING_VERBS.get(tool_name)
    return f"{verb}..." if verb else f"preparing {tool_name}..."


def _joined(*blocks: str) -> str:
    """Blank-line separated, skipping the empty ones.

    A planning turn's record is assembled from pieces that are each optional --
    the narration, the plan, the run summary -- and a missing one must not
    leave a hole of blank lines in what /resume replays.
    """
    return "\n\n".join(block.strip() for block in blocks if block and block.strip())


def _without_land_hint(summary: str) -> str:
    """The run summary minus its "land: /apply <id>" row.

    A run that lands itself has already run that command; printing it beside
    "Applied cascade run ..." gives the user two contradictory instructions
    about the same diff. The row is dropped rather than rewritten because the
    "Applied ..." line that follows already says what happened.
    """
    kept = [
        line for line in summary.split("\n")
        if not line.strip().startswith("land: ")
    ]
    return "\n".join(kept)


def _rounds_note(result) -> str:
    """What a multi-round run did beyond its first plan, and why it stopped.

    The event transcript renders waves, not rounds, so a run that re-planned
    twice looks the same as one that got it right first time. And a run that
    stopped on a budget or a round cap has a reason the user needs in order to
    decide whether to ask for more; a single-round success has nothing to add
    and says nothing.
    """
    rounds = getattr(result, "rounds", 1) or 1
    reason = (getattr(result, "stop_reason", "") or "").strip()
    lines = []
    if rounds > 1:
        lines.append(f"{rounds} rounds: the orchestrator re-planned after each one.")
    if reason:
        lines.append(f"Stopped: {reason}")
    return "\n".join(lines)


def describe_run_failure(
    error: str, *, launched: bool, plan_path: str = "",
) -> str:
    """Frame a failed run as event, consequence, and next step.

    A raw exception string tells the user that something went wrong and
    nothing else: not where the run got to, not whether her checkout was
    touched, not what to do now (Norman pp.39-40, 114-116). The wording of the
    error itself belongs to whatever raised it; this is the framing around it.
    """
    detail = error.strip() or "no reason was reported"
    where = "after the plan was launched" if launched else "before any worker ran"
    lines = [
        f"The run stopped {where}: {detail.rstrip('.')}.",
        "Work happens in isolated worktrees, so nothing in your tree changed.",
    ]
    if plan_path:
        lines.append(f"/cascade replay {plan_path} re-runs the same plan.")
    else:
        lines.append("Send the prompt again to plan it afresh.")
    return "\n".join(lines)


class MainScreen(Screen):
    """The core chat interface."""

    # The one coalescing policy, shared with the provider's text_delta path.
    _STREAM_BATCH_INTERVAL_SECONDS = STREAM_BATCH_INTERVAL_SECONDS
    _STREAM_BATCH_MAX_CHARS = STREAM_BATCH_MAX_CHARS
    # A stream pause longer than this, right after a sentence, becomes a paragraph
    # break -- a model that pauses between thoughts then reads as separate paragraphs.
    _PAUSE_NEWLINE_SECONDS = 0.8
    # Interactive, headless, and sub-agent turns share one ceiling (see
    # CHAT_TOOL_MAX_ROUNDS in providers.base) so they behave identically.
    _CHAT_TOOL_MAX_ROUNDS = CHAT_TOOL_MAX_ROUNDS
    # Ctrl+C on an empty input arms exit; a second press within this window
    # confirms it, so a stray Ctrl+C never quits mid-session.
    _EXIT_HINT = "press ctrl+c again to exit"
    _EXIT_WINDOW = 3.0

    BINDINGS = [
        ("shift+tab", "cycle_mode", "Cycle Mode"),
        ("ctrl+c", "exit_app", "Exit"),
        ("ctrl+d", "exit_app", "Exit"),
        ("escape", "escape", "Interrupt / Dismiss"),
        # Paging is the transcript's, not the composer's: TextArea binds
        # pageup/pagedown to cursor moves, and the composer is at most a few
        # rows tall, so those moves are worth nothing while the way back
        # through the transcript is worth everything. Escape always leaves
        # focus in the composer, so without priority there is no keyboard
        # route back. home/end stay composer-local -- there they mean
        # start-of-line, which a text box does need.
        Binding("pageup", "scroll_up", "Scroll Up", priority=True),
        Binding("pagedown", "scroll_down", "Scroll Down", priority=True),
        ("home", "scroll_home", "Scroll Top"),
        ("end", "scroll_end", "Scroll Bottom"),
    ]

    def __init__(
        self,
        active_provider: str = "kimi",
        mode: str = "build",
        providers: dict | None = None,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self._providers = providers or {}
        if self._providers and active_provider not in self._providers:
            active_provider = next(iter(self._providers))
            mode = get_default_mode(active_provider)
        self._active_provider = active_provider
        self._mode = mode
        self._memory_policy = "summary"
        self._compaction_summary_enabled = True
        self._summary_failures = 0
        self._header_visible = True
        self._cmd_handler: CommandHandler | None = None
        # The persistent, bottom-anchored turn indicator (resolved on mount).
        self._thinking: RunPanel | None = None
        self._exit_hook_fired = False
        self._activity_timer = None
        self._activity_provider = None
        self._last_seen_activity = None
        self._active_run: RunContext | None = None
        # The one live widget that streamed text_delta fragments append to, open
        # between the first delta and the next non-delta event (or turn end).
        self._live_narration: StreamMessage | None = None
        # The turn's answer block, mounted on its first chunk (never at submit),
        # and the moment the turn began -- which is what its receipt reports.
        self._stream_msg: StreamMessage | None = None
        self._turn_started_at: float | None = None
        self._last_route_decision = None
        self._input_hook_pending = False
        self._exit_armed = False
        self._exit_timer = None
        # Type-ahead: prompts submitted while work is running wait here (FIFO)
        # and are dispatched, oldest first, when the work completes.
        self._queued_prompts: "deque[str]" = deque()
        self._pending_mode: str | None = None
        self._chords = self._build_chord_manager()

    @staticmethod
    def _build_chord_manager() -> ChordManager:
        """Set up default chord bindings."""
        cm = ChordManager(timeout=1.0)
        cm.register("ctrl+x ctrl+k", "kill_workers")
        cm.register("ctrl+x ctrl+e", "export_session")
        cm.register("ctrl+x ctrl+h", "toggle_hooks")
        return cm

    def on_key(self, event: events.Key) -> None:
        """Route keypresses through the chord manager first."""
        # Any key but a further shift+tab commits the staged mode -- except
        # Escape, which dismisses the strip and must leave the binding alone.
        if self._pending_mode is not None and event.key not in ("shift+tab", "escape"):
            self._commit_pending_mode()
        result = self._chords.feed(event.key)
        if result.state == ChordState.PENDING:
            event.stop()
            event.prevent_default()
        elif result.state == ChordState.MATCHED:
            event.stop()
            event.prevent_default()
            handler = getattr(self, f"action_{result.action}", None)
            if handler is not None:
                handler()

    # ------------------------------------------------------------------
    # Chord actions (ctrl+x prefix)
    # ------------------------------------------------------------------

    def _post_system_message(self, text: str) -> None:
        """Post a system message via the command handler, with a toast fallback."""
        if self._cmd_handler is not None:
            self._cmd_handler._post_system(text)
        else:
            self.app.notify(text)

    def action_kill_workers(self) -> None:
        """Cancel the active run and reject all of its later callbacks."""
        if self._interrupt_active_run():
            return
        try:
            self.workers.cancel_all()
        except Exception:
            pass
        self._reset_cancelled_ui()
        self._post_system_message("No active run to cancel.")

    def _interrupt_active_run(self) -> bool:
        """Cancel the active run if any; return whether one was interrupted.

        Clearing the run identity is what makes callbacks already queued by the
        old worker stale. A subsequent prompt gets a new run id immediately.
        """
        run = self._active_run
        if run is None:
            return False
        reason = "cancelled by user"
        run.cancel(reason)
        run.finish(RunOutcome.CANCELLED, error=reason)
        self._active_run = None
        # Discard queued type-ahead prompts: cancelling means "stop", not
        # "run the next thing I typed". Said out loud, with the way back --
        # the prompts are still in the composer's history (Universal
        # Principles, Forgiveness pp.64-66).
        dropped = len(self._queued_prompts)
        self._queued_prompts.clear()
        self._refresh_queue_preview()
        try:
            self.workers.cancel_all()
        except Exception:
            pass
        self._reset_cancelled_ui()
        # A chat turn's run id is an id the user cannot act on, so it is noise;
        # a workflow run's is the name /apply and the ledger use for it.
        named = (
            f" run {run.id[:RUN_ID_WIDTH]}"
            if str(run.workflow or "") not in ("", "chat", "routing") else ""
        )
        recall = "it" if dropped == 1 else "them"
        queued = (
            f" · {dropped} queued prompt{'' if dropped == 1 else 's'} dropped"
            f" (↑ recalls {recall})" if dropped else ""
        )
        self._post_system_message(
            f"stopped{named}{queued}"
            " · provider work stops at its next checkpoint"
        )
        return True

    def _reset_cancelled_ui(self) -> None:
        """Return the input/UI to idle without recording an assistant response."""
        self._stop_activity_poll()
        if self._thinking:
            self._thinking.stop()
        self.app.state.set_thinking(self._active_provider, False)
        self._set_input_locked(False)
        stream = getattr(self, "_stream_msg", None)
        if stream is not None:
            try:
                stream.remove()
            except Exception:
                pass
            self._stream_msg = None
        live = self._live_narration
        if live is not None:
            self._live_narration = None
            try:
                live.remove()
            except Exception:
                pass

    def _call_for_run(
        self,
        run: RunContext,
        callback,
        *args,
        terminal: bool = False,
    ) -> None:
        """Schedule a UI callback that is accepted only for the active run id."""
        self.app.call_from_thread(
            self._dispatch_for_run,
            run.id,
            terminal,
            callback,
            args,
        )

    def _command_handler(self) -> "CommandHandler | None":
        """The mounted command handler, or None.

        Workers run off the UI thread and the handler is built in on_mount, so
        a worker cannot assume the attribute is there yet -- what it records on
        the handler is a convenience for the next command, never part of the
        run.
        """
        return getattr(self, "_cmd_handler", None)

    def _emit_for_run(
        self,
        run: RunContext | None,
        callback,
        *args,
        terminal: bool = False,
    ) -> None:
        """Use identity-gated dispatch, with a direct path for focused unit calls."""
        if run is None:
            self.app.call_from_thread(callback, *args)
        else:
            self._call_for_run(run, callback, *args, terminal=terminal)

    def _dispatch_for_run(self, run_id: str, terminal: bool, callback, args: tuple) -> None:
        """Drop callbacks from cancelled, superseded, or otherwise stale workers."""
        active = self._active_run
        if active is None or active.id != run_id or active.cancelled:
            return
        try:
            callback(*args)
        finally:
            if terminal and self._active_run is active:
                self._active_run = None

    def action_export_session(self) -> None:
        """Export the current session via the existing /export path (ctrl+x ctrl+e)."""
        if self._cmd_handler is not None:
            self._cmd_handler._cmd_export([])
        else:
            self.app.notify("Export unavailable: command handler not ready.")

    def action_toggle_hooks(self) -> None:
        """Toggle the hooks system on or off (ctrl+x ctrl+h)."""
        cli_app = getattr(self.app, "cli_app", None)
        runner = getattr(cli_app, "hook_runner", None)
        if runner is None:
            self._post_system_message("Hooks unavailable: no hook runner on this session.")
            return
        runner.enabled = not runner.enabled
        state = "enabled" if runner.enabled else "disabled"
        self._post_system_message(f"Hooks {state} ({runner.hook_count} registered).")

    def compose(self) -> ComposeResult:
        try:
            project_sessions = self.app.db.list_sessions_for_cwd(
                self.app.state.cwd,
                limit=1000,
            )
        except Exception:
            project_sessions = []
        # The boot header is transcript content: inside the scrollable 1fr
        # region it can never squeeze the composer off a short terminal -- it
        # scrolls instead.
        with ChatHistory():
            yield WelcomeHeader(
                active_provider=self._active_provider,
                providers=self._providers,
                sessions=project_sessions[:3],
                session_total=len(project_sessions),
                first_launch=getattr(self.app, "project_launch_count", 2) == 1,
                cwd=getattr(self.app, "project_root", self.app.state.cwd),
                id="welcome_header",
            )
        # Everything below the 1fr transcript stacks in plain document flow --
        # nothing docks, so nothing can ever overlap or hide the composer.
        # Idle widgets collapse to zero height; the transcript absorbs the rest.
        yield RunPanel(id="run_panel")
        yield CascadeRunPanel(id="cascade_panel")
        yield QueuePreview(id="queue_preview")
        yield AutocompleteDropdown(id="autocomplete")
        yield InputFrame(
            active_provider=self._active_provider,
            mode=self._mode,
            providers=self._providers,
        )
        yield StatusBar(
            provider_tokens=dict(self.app.state.provider_tokens),
            mode=self._mode,
            provider=self._active_provider,
            model=self._current_model(),
        )

    def on_mount(self) -> None:
        try:
            self.query_one("#main_input").focus()
        except Exception:
            pass
        try:
            self._thinking = self.query_one(RunPanel)
        except Exception:
            pass
        self._cmd_handler = CommandHandler(self.app)
        cli_app = getattr(self.app, "cli_app", None)
        if cli_app is not None:
            cfg = cli_app.config.get_memory_config()
            self._memory_policy = str(cfg.get("cross_model_memory", "summary"))
            self._compaction_summary_enabled = bool(cfg.get("compaction_summary", True))
        recovered = int(getattr(self.app, "recovered_run_count", 0) or 0)
        if recovered:
            noun = "run" if recovered == 1 else "runs"
            self._post_system_message(
                f"Recovered {recovered} interrupted {noun} from the previous process. "
                "Any recorded review worktrees were preserved."
            )
            self.app.recovered_run_count = 0

    # ------------------------------------------------------------------
    # Input handling
    # ------------------------------------------------------------------

    def on_chat_text_area_submitted(self, event) -> None:
        """The composer submitted a prompt (Enter)."""
        inp = event.text_area
        # Always clear the composer on Enter, even for an empty/whitespace
        # submit (otherwise the whitespace lingers).
        raw = event.value
        if hasattr(inp, "load_text"):
            inp.load_text("")
        prompt = raw.strip()
        if not prompt:
            if self._header_visible and self._cmd_handler is not None:
                try:
                    sessions = self.query_one(WelcomeHeader).resumable_sessions
                    if sessions:
                        self._cmd_handler._resume_session_id(str(sessions[0]["id"]))
                except Exception:
                    pass
            return

        # Record in input history for up-arrow recall.
        if hasattr(inp, "record"):
            inp.record(prompt)

        if self._is_busy():
            # Type-ahead: a prompt submitted while a turn OR a slash-command
            # lane (/solve, ...) is running is queued and dispatched when the
            # work finishes (exit/quit run immediately).
            if self._cmd_handler and self._cmd_handler.is_command(prompt):
                cmd = prompt.lstrip("/").split(None, 1)[0].lower()
                if cmd in {"exit", "quit"}:
                    self._cmd_handler.handle(prompt)
                    return
            self._queued_prompts.append(prompt)
            self._refresh_queue_preview()
            depth = len(self._queued_prompts)
            self.app.notify(
                f"Queued ({depth} pending) — runs after the current work."
                if depth > 1 else "Queued — runs after the current work."
            )
            return

        self._dispatch_prompt(prompt)

    def _is_busy(self) -> bool:
        """True when a chat turn OR a slash-command lane is in flight."""
        if (
            self._input_hook_pending
            or self.app.state.is_thinking
            or self._active_run is not None
        ):
            return True
        handler = self._cmd_handler
        return bool(handler is not None and handler.is_busy())

    def _dispatch_prompt(self, prompt: str) -> None:
        """Handle one submitted prompt: slash command, hooks, then a turn."""

        # Slash commands
        if self._cmd_handler and self._cmd_handler.is_command(prompt):
            self._cmd_handler.handle(prompt)
            return

        # INPUT_RECEIVED may invoke a subprocess. Keep it off Textual's event
        # thread so a slow policy hook cannot freeze rendering or keyboard input.
        cli_app = getattr(self.app, "cli_app", None)
        runner = getattr(cli_app, "hook_runner", None) if cli_app is not None else None
        if runner is None or not runner.hooks_for_event(HookEvent.INPUT_RECEIVED):
            self._dispatch_ready_prompt(prompt)
            return

        self._input_hook_pending = True

        def _worker() -> None:
            try:
                hook_result = runner.emit(
                    HookEvent.INPUT_RECEIVED,
                    HookContext(
                        event=HookEvent.INPUT_RECEIVED.value,
                        prompt=prompt,
                        provider=self._active_provider,
                        mode=self._mode,
                    ),
                )
                self.app.call_from_thread(
                    self._finish_input_hook,
                    prompt,
                    hook_result,
                    "",
                )
            except Exception as exc:
                self.app.call_from_thread(
                    self._finish_input_hook,
                    prompt,
                    None,
                    str(exc),
                )

        self.run_worker(_worker, thread=True, exclusive=False)

    def _finish_input_hook(self, prompt: str, hook_result, error: str) -> None:
        """Resume prompt dispatch on the UI thread after hook preflight."""
        self._input_hook_pending = False
        if error:
            self._post_system_message(f"Input hook failed: {error}")
            self._set_input_locked(False)
            return
        if hook_result is not None:
            if hook_result.block:
                self._post_system_message(
                    f"Input blocked by hook: {hook_result.reason or 'no reason provided'}"
                )
                self._set_input_locked(False)
                return
            if hook_result.transformed_value is not None:
                if not isinstance(hook_result.transformed_value, str):
                    self._post_system_message(
                        "Input hook returned an invalid prompt (expected text)."
                    )
                    self._set_input_locked(False)
                    return
                prompt = hook_result.transformed_value
        self._dispatch_ready_prompt(prompt)

    def _dispatch_ready_prompt(self, prompt: str) -> None:
        """Record and start a prompt after hook preflight has completed."""
        # Hide welcome header on first real message
        if self._header_visible:
            self._header_visible = False
            try:
                self.query_one(WelcomeHeader).display = False
            except Exception:
                pass

        # Record user message in state + history DB. Images attached via /image
        # ride this turn's metadata (one-shot), then are cleared. A final lane
        # check here is the backstop for a lane switched between attach and send:
        # a lane that cannot see images drops them with a visible notice rather
        # than sending silent text-only.
        images = self.app.state.take_pending_images()
        if images:
            from ..models import lane_supports_vision

            if not lane_supports_vision(self._providers.get(self._active_provider)):
                images = []
                self._post_system_message(
                    "This lane can't see images -- switch to an API-key vision "
                    "lane. Sent as text only."
                )
        metadata = {"images": images} if images else None
        self.app.state.add_message("you", prompt, metadata=metadata)
        self.app.record_message("user", prompt, metadata=metadata)

        # Mount user message widget and trim overflow
        chat = self.query_one(ChatHistory)
        chat.mount(MessageWidget(
            "you",
            summarize_user_prompt(prompt),
            timestamp=time.strftime("%H:%M"),
        ))
        self.call_later(chat.trim_overflow)
        self._scroll_chat_end(chat, force=True)

        # Kick off provider response in a worker thread
        self._send_to_provider(prompt)

    # ------------------------------------------------------------------
    # Provider streaming bridge
    # ------------------------------------------------------------------

    def _send_to_provider(self, prompt: str) -> None:
        """Start a background worker that calls the synchronous provider."""
        self._set_input_locked(True)

        # Reveal the bottom-anchored turn indicator (stays visible all turn).
        if self._thinking is not None:
            self._thinking.start(self._active_provider)
        self.app.state.set_thinking(self._active_provider, True)

        # The answer block is NOT mounted here. A tool-loop or cascade turn
        # never feeds it, so an empty provider-labelled row used to sit under
        # the prompt for the whole turn and then be removed (Refactoring UI
        # p.233). It mounts on the first chunk instead, the same way
        # ``_open_narration`` does. The turn's clock still starts now, so a
        # receipt reports the wait rather than the moment output began.
        self._stream_msg = None
        self._turn_started_at = time.monotonic()

        provider_name = self._active_provider
        session = self.app.ensure_session()
        provider = getattr(self.app, "cli_app", None)
        provider_obj = provider.providers.get(provider_name) if provider is not None else None
        model = getattr(getattr(provider_obj, "config", None), "model", "")
        run = RunContext(
            objective=prompt,
            workflow="routing",
            provider=provider_name,
            model=str(model or ""),
            session_id=session["id"],
            ledger=getattr(self.app, "run_ledger", None),
        )
        self._active_run = run
        if self._thinking is not None:
            self._thinking.set_run(
                workflow=run.workflow,
                run_id=run.id,
                model=run.model,
            )
        self._start_activity_poll(self._providers.get(provider_name))
        def _worker() -> None:
            self._provider_worker(prompt, provider_name, run)

        self.run_worker(
            _worker,
            thread=True,
            exclusive=True,
        )

    @staticmethod
    def _should_use_tools(prov) -> bool:
        """Return True if the provider supports direct tool calling (not CLI proxy)."""
        if getattr(prov, "_use_cli_proxy", False):
            return False
        if getattr(prov, "_use_oauth_cli", False):
            return False
        return True

    def _build_system_prompt(self, cli_app, prompt: str, provider_name: str) -> str | None:
        """Build the final system prompt from the pipeline.

        Injects mode-specific directive and upload context.
        Conversation history is passed directly via messages, not here.
        """
        pipeline = cli_app.prompt_pipeline
        from ..prompts.layers import PRIORITY_MODE, PRIORITY_REPL_CONTEXT
        from ..prompts.default import get_mode_directive

        # Ground the model in its working directory: without this it has no idea
        # what folder Cascade launched in, so it guesses paths and asks where it
        # is. Rebuilt per request, so it always reflects the live cwd.
        import os

        pipeline = pipeline.add_layer(
            "working_dir",
            f"Working directory (where Cascade is running): {os.getcwd()}",
            PRIORITY_REPL_CONTEXT,
        )

        # Environment grounding, same class as the working directory: when this
        # box has no `python` on PATH, tell the model to reach for `python3` so
        # it does not burn a tool round on `python: not found`. Conditional on
        # detection, so it never asserts a falsehood on a box that has `python`.
        from ..runtime import python_invocation_hint

        python_hint = python_invocation_hint()
        if python_hint:
            pipeline = pipeline.add_layer(
                "python_invocation", python_hint, PRIORITY_REPL_CONTEXT,
            )

        # Inject mode-specific directive
        directive = get_mode_directive(self._mode)
        if directive:
            pipeline = pipeline.add_layer("mode_directive", directive, PRIORITY_MODE)

        if cli_app.context_builder.source_count > 0:
            upload_ctx = cli_app.context_builder.build()
            pipeline = pipeline.add_layer(
                "upload_context", upload_ctx, PRIORITY_REPL_CONTEXT,
            )

        # The agent's task list is deliberately NOT a layer here: the system
        # prompt is the first cacheable block, and folding the live list into it
        # invalidated the prompt-prefix cache on every update. It rides as an
        # ephemeral reminder near the payload tail instead (with_todo_reminder).

        # Per-model steering (the same registry the solve worker uses) applies
        # wherever the model may call edit tools -- the chat tool loop included,
        # not just isolated solves. Only for tool-capable providers, since the
        # guidance is about tool behavior.
        prov = getattr(cli_app, "providers", {}).get(provider_name)
        if prov is not None and self._should_use_tools(prov):
            from ..swarm.solve import worker_guidance_for

            # Universal, not per-model: the loop already executes independent
            # calls concurrently (_parallel_call_records), but a model only emits
            # a batch if asked to. Without this line most models call one tool at
            # a time and the concurrency machinery idles.
            pipeline = pipeline.add_layer(
                "parallel_tools", _PARALLEL_TOOLS_GUIDANCE, PRIORITY_MODE,
            )

            model_id = getattr(getattr(prov, "config", None), "model", "") or ""
            # Filter to the chat tool-set so guidance never names a tool the chat
            # loop lacks (e.g. replace_in_file, which lives only in solve worktrees).
            # The registry is a plain dict of name -> ToolDef.
            registry = getattr(cli_app, "tool_registry", None)
            available = set(registry) if registry is not None else None
            guidance = worker_guidance_for(model_id, available_tools=available)
            if guidance:
                pipeline = pipeline.add_layer("model_guidance", guidance, PRIORITY_MODE)
        return pipeline.build() or None

    def _provider_worker(
        self,
        prompt: str,
        provider_name: str,
        run: RunContext | None = None,
    ):
        """Run in a worker thread -- calls synchronous provider.stream() or ask_with_tools()."""
        managed_run = run is not None
        run = run or RunContext(objective=prompt, provider=provider_name)

        def _call(callback, *args, terminal: bool = False) -> None:
            if managed_run:
                self._call_for_run(run, callback, *args, terminal=terminal)
            else:
                self.app.call_from_thread(callback, *args)

        try:
            run.checkpoint()
        except RunCancelled:
            return
        cli_app = self.app.cli_app
        if cli_app is None:
            run.finish(RunOutcome.FAILED, error="No CLI app available")
            _call(self._on_stream_error, "No CLI app available", terminal=True)
            return

        prov = cli_app.providers.get(provider_name)
        if prov is None:
            error = f"Provider '{provider_name}' not available"
            run.finish(RunOutcome.BLOCKED, error=error)
            _call(self._on_stream_error, error, terminal=True)
            return

        run.start(workflow="routing", provider=provider_name, model=prov.config.model)

        # Build system prompt (no longer includes conversation history)
        final_system = self._build_system_prompt(cli_app, prompt, provider_name)

        # Fire CONTEXT_BUILD hook (can inject/modify context)
        ctx_hook = cli_app.hook_runner.emit(
            HookEvent.CONTEXT_BUILD,
            HookContext(
                event=HookEvent.CONTEXT_BUILD.value,
                provider=provider_name,
                prompt=prompt,
                system_prompt=final_system or "",
            ),
        )
        if ctx_hook is not None:
            if ctx_hook.block:
                error = f"Context blocked by hook: {ctx_hook.reason}"
                run.finish(RunOutcome.BLOCKED, error=error)
                _call(self._on_stream_error, error, terminal=True)
                return
            if ctx_hook.transformed_value is not None:
                final_system = str(ctx_hook.transformed_value)

        # Build conversation history from state, injecting episodes
        from ..conversation import (
            state_messages_to_provider, should_compact, history_char_budget,
            compact_messages_with_episodes,
        )
        from ..episodes import prune_live_episodes

        # Episode-based compaction BEFORE building the payload: convert old
        # turns to episodes when real occupancy crosses the threshold or the
        # raw window would silently clip them. Anchored on the last round's
        # actual usage; the tail is a chars/4 estimate.
        chat_messages = list(self.app.state.messages)
        episode_list = list(self.app.state.episodes)
        summary_text = self.app.state.compaction_summary
        if not isinstance(summary_text, str):
            summary_text = ""

        state_anchor = self.app.state.context_anchor
        if not isinstance(state_anchor, Usage):
            state_anchor = None
        if chat_messages and should_compact(
            chat_messages,
            provider_name,
            model=prov.config.model or "",
            configured_window=prov.config.context_window,
            anchor=state_anchor,
            cliff=prov.config.effective_price_cliff,
        ):
            try:
                active_messages = [
                    msg for msg in chat_messages
                    if not msg.metadata.get("compacted")
                ]
                new_episodes, remaining = compact_messages_with_episodes(
                    chat_messages, keep_recent=6,
                )
                compacted_count = max(len(active_messages) - len(remaining), 0)
                if compacted_count > 0 or new_episodes:
                    kept_exchanges = sum(1 for m in remaining if m.role == "you")
                    remaining_ids = {id(m) for m in remaining}
                    compacted_msgs = [
                        m for m in active_messages if id(m) not in remaining_ids
                    ]
                    _call(
                        self.app.state.apply_episode_compaction,
                        compacted_count,
                        new_episodes,
                    )
                    _call(self.app.state.prune_live_episodes, kept_exchanges)
                    _call(self.app.state.mark_compaction)
                    # Queue the durable bookkeeping BEFORE the (slow) tier-2
                    # summary call so a mid-summary cancel still leaves the
                    # compaction fully applied, visible, and persisted.
                    _call(
                        self._post_compaction_note,
                        f"compacted {compacted_count} turns into "
                        f"{len(new_episodes)} episodes"
                        + self._compaction_reason(prov),
                    )
                    _call(self._refresh_context_display)
                    _call(self.app.persist_context)
                    # Tier 2: structured summary of the compacted range on a
                    # fast-tier clone. Episodes already carry the content, so
                    # a failed/skipped summary degrades quality, not safety.
                    new_summary = None
                    if run.token is None or not run.token.cancelled:
                        new_summary = self._generate_compaction_summary(
                            prov, provider_name, compacted_msgs,
                        )
                    if new_summary:
                        summary_text = new_summary
                        # Plain call_from_thread: idempotent state/DB
                        # snapshots must survive a cancelled run.
                        self.app.call_from_thread(
                            self.app.state.set_compaction_summary, new_summary,
                        )
                        self.app.call_from_thread(self.app.persist_context)
                    # Mirror the state change locally: this worker builds the
                    # payload from its own snapshot, not by re-reading state.
                    episode_list = prune_live_episodes(
                        episode_list, kept_exchanges,
                    ) + new_episodes
                    chat_messages = remaining
            except Exception as ep_err:
                import logging
                logging.getLogger("cascade").warning("Episode compaction failed: %s", ep_err)

        messages = state_messages_to_provider(
            messages=chat_messages,
            target_provider=provider_name,
            policy=self._memory_policy,
            episodes=episode_list if episode_list else None,
            compaction_summary=summary_text,
            with_timeline=True,
            max_chars=history_char_budget(prov, provider_name),
        )

        # Run BEFORE_ASK hooks (legacy)
        before_results = cli_app.hook_runner.run_hooks(HookEvent.BEFORE_ASK, context={
            "prompt": prompt,
            "provider": provider_name,
        })
        blocked = next((result for result in before_results if result.get("blocked")), None)
        if blocked is not None:
            error = f"Request blocked by hook: {blocked.get('output', '')}"
            run.finish(RunOutcome.BLOCKED, error=error)
            _call(self._on_stream_error, error, terminal=True)
            return

        # Fire BEFORE_PROVIDER_REQUEST (can inspect/modify messages)
        req_hook = cli_app.hook_runner.emit(
            HookEvent.BEFORE_PROVIDER_REQUEST,
            HookContext(
                event=HookEvent.BEFORE_PROVIDER_REQUEST.value,
                provider=provider_name,
                prompt=prompt,
                messages=tuple(messages),
                system_prompt=final_system or "",
            ),
        )
        if req_hook and req_hook.block:
            error = f"Request blocked by hook: {req_hook.reason}"
            run.finish(RunOutcome.BLOCKED, error=error)
            _call(self._on_stream_error, error, terminal=True)
            return
        if req_hook and req_hook.transformed_value is not None:
            transformed = req_hook.transformed_value
            if not (
                isinstance(transformed, (list, tuple))
                and all(isinstance(message, dict) for message in transformed)
            ):
                error = "Request hook returned invalid messages (expected a list of objects)"
                run.finish(RunOutcome.BLOCKED, error=error)
                _call(self._on_stream_error, error, terminal=True)
                return
            messages = [dict(message) for message in transformed]

        # Normal prompts in configured modes can be routed to a
        # capability-constrained workflow. This is intentionally after request
        # hooks/compaction, but before ordinary chat dispatch. Slash commands are
        # retained as explicit overrides and debugging controls.
        # Cascade mode short-circuits routing entirely. The user decided this
        # prompt is a run when they typed /cascade, so paying a router call to
        # re-derive that would be slower and less honest than believing them.
        # `is True` rather than truthiness: the flag is a bool by contract, and
        # a stand-in state object's auto-created attribute would otherwise route
        # every prompt in the test suite into a full cascade run.
        if getattr(self.app.state, "cascade_mode", False) is True:
            from ..conversation import build_lane_context

            self._cascade_worker(
                cli_app, prompt, provider_name,
                run if managed_run else None,
                context=build_lane_context(
                    list(self.app.state.messages)[:-1], provider_name,
                    policy=self._memory_policy,
                    episodes=list(self.app.state.episodes),
                    compaction_summary=self.app.state.compaction_summary,
                ),
            )
            return

        from ..swarm.auto import (
            WorkflowKind,
            announced_actual,
            select_workflow,
            should_auto_orchestrate,
        )

        if should_auto_orchestrate(cli_app, self._mode):
            _call(self._on_stream_activity, "selecting workflow...")
            run.checkpoint()
            if managed_run:
                decision = select_workflow(
                    cli_app, prompt, self._mode, cancel_token=run.token,
                )
            else:
                decision = select_workflow(cli_app, prompt, self._mode)
            run.checkpoint()
            run.add_tokens(decision.input_tokens, decision.output_tokens)
            # The router is a participant, not an anonymous overhead: it runs
            # on its own lane and model, so it is credited under its own name
            # and its cost is priced when the gateway reported none.
            router = router_participant(decision)
            run.add_cost(router["cost"], router["cost_source"])
            run.record_participant(
                router["role"], router["lane"], router["model"],
                input_tokens=router["input_tokens"],
                output_tokens=router["output_tokens"],
                turns=router["turns"],
                cost=router["cost"],
                cost_source=router["cost_source"],
            )
            self._last_route_decision = decision
            run.annotate(
                route=decision.workflow.value,
                route_reason=decision.reason,
                route_confidence=decision.confidence,
                router_provider=decision.router_provider,
                router_model=decision.router_model,
                worker_tier=decision.worker_tier,
                history_hint=decision.history_hint,
            )
            if decision.workflow != WorkflowKind.CHAT:
                # Announced here, not above the branch: the row names a worker
                # tier, a worktree and a key that stops the run, and a chat
                # turn has none of the three. Posting it for every route left
                # an ordinary answer preceded by a permanent promise of work
                # that never happened.
                _call(self._announce_route, decision, announced_actual(decision))
                # The focused lane runs the bare prompt in a fresh worktree, so a
                # referential request ("fix the errors codex found") needs the
                # referent carried in explicitly -- the current turn is already
                # in state, so digest everything before it.
                from ..conversation import build_lane_context

                lane_context = build_lane_context(
                    list(self.app.state.messages)[:-1], provider_name,
                    policy=self._memory_policy,
                    episodes=list(self.app.state.episodes),
                    compaction_summary=self.app.state.compaction_summary,
                )
                if managed_run:
                    self._auto_orchestration_worker(
                        cli_app, prompt, provider_name, decision, run,
                        context=lane_context,
                    )
                else:
                    self._auto_orchestration_worker(
                        cli_app, prompt, provider_name, decision,
                        context=lane_context,
                    )
                return

        run.start(workflow="chat")

        # The live task list rides as an ephemeral reminder near the payload
        # tail, rebuilt from core state each request and never persisted, so
        # every todo update leaves the cached system-prompt prefix intact and
        # compaction can never lose the list. Added after the request hooks:
        # harness state, not conversation content for hooks to inspect.
        messages = with_todo_reminder(messages, getattr(cli_app, "todos", None) or [])

        # Decide: tool-calling path or streaming path
        tool_registry = getattr(cli_app, "tool_registry", None)
        use_tools = (
            tool_registry
            and len(tool_registry) > 0
            and self._should_use_tools(prov)
        )

        if use_tools:
            self._tool_worker(
                cli_app, prov, messages, provider_name, final_system, tool_registry,
                run if managed_run else None,
            )
        else:
            self._stream_worker(
                cli_app, prov, messages, provider_name, final_system,
                run if managed_run else None,
            )

    def _cascade_planning_turn(
        self, cli_app, prompt: str, orchestrator, context: str, live_run,
        orchestrator_provider: str = "openrouter",
    ):
        """One turn of the planning conversation.

        Returns ``(session, reply, parts)``, where ``parts`` is the ordered
        narration the turn rendered live -- the same structure a chat turn
        accumulates, so what the screen showed is what history can keep.

        The orchestrator gets the repository's read-only tools plus
        ``launch_cascade``. Whether it launches is its own call, surfaced by the
        tool having been invoked -- so the decision arrives through a channel
        that validates the plan rather than as a sentence we would have to parse.
        """
        from ..conversation import state_messages_to_provider, history_char_budget
        from ..swarm.consult import build_consult_tool
        from ..swarm.plan_session import PlanSession, planning_system, planning_tools
        from ..swarm.run_log_tool import build_read_run_log_tool
        from ..swarm.workspace import WorkspaceTools

        session = PlanSession(prompt=prompt)
        workspace = WorkspaceTools(
            self.app.state.cwd or ".", cancel_token=live_run.token,
        )
        # The orchestrator can consult other model families for a second opinion
        # while planning, excluding its own provider so it never merely consults
        # itself.
        consult_tool = build_consult_tool(
            getattr(cli_app, "providers", {}) or {},
            caller_provider=orchestrator_provider,
        )
        # A read-only window onto a prior run's durable log, so "continue where I
        # left off" reasons over what a past run landed and dropped rather than
        # diffing the tree and git. Orchestrator-only -- workers never get it.
        read_run_log_tool = build_read_run_log_tool()
        tools = planning_tools(
            workspace.build_read_only(), session, consult_tool, read_run_log_tool,
        )

        history = state_messages_to_provider(
            list(self.app.state.messages)[:-1],
            orchestrator_provider,
            policy=self._memory_policy,
            episodes=list(self.app.state.episodes),
            compaction_summary=self.app.state.compaction_summary,
            max_chars=history_char_budget(orchestrator, orchestrator_provider),
        )
        messages = history + [
            {"role": "user", "content": prompt, "provider": "openrouter"}
        ]

        # The prose this turn renders, in order. Streamed narration arrives as
        # many fragments and is buffered until something else happens, exactly
        # as the live widget buffers it -- one round of prose, one part.
        parts: list[dict] = []
        streaming: list[str] = []

        def seal() -> None:
            part = text_part("".join(streaming))
            streaming.clear()
            if part:
                parts.append(part)

        def tool_event(event) -> None:
            live_run.checkpoint()
            if session.launched and event.kind in ("assistant_text", "text_delta"):
                # Past the commitment. The run starts the moment this turn
                # ends, so anything said now is the model answering its own
                # tool result, addressed to nobody. Dropped at the source
                # rather than at the widget: a later round that calls a tool
                # seals the open narration, and a sealed widget is never
                # removed -- the sentence would then be permanent.
                return
            if event.kind == "text_delta":
                streaming.append(event.text)
            elif event.kind == "assistant_text":
                seal()
                part = text_part(event.text)
                if part:
                    parts.append(part)
            elif event.kind in ("tool_start", "tool_done"):
                seal()
            # The chat renderer already knows every kind of event -- narration,
            # tool rows, notices, the pending label -- so the planning turn
            # borrows it whole. Forwarding one label per tool_start, as this
            # once did, left ten minutes of orchestrator reading rendering as
            # nothing at all.
            self.app.call_from_thread(self._on_tool_event, event)

        reply, _log = orchestrator.ask_with_tools(
            messages,
            tools,
            system=planning_system(context),
            # Planning has its own budget, well above recon's. Recon answers one
            # question and stops; planning reads whatever the user points it at,
            # checks what earlier work actually landed, and then writes a
            # self-contained prompt per task. Sharing recon's ceiling meant a
            # conversation could run out of rounds mid-exploration and simply
            # end -- no launch, no explanation, nothing to distinguish it from
            # the model deciding not to.
            max_rounds=int(
                cli_app.config.get_orchestration_config().get(
                    "planning_max_rounds", 60,
                )
            ),
            on_tool_event=tool_event,
        )
        # Whatever is still buffered is the final round's prose, which the
        # reply repeats or the launch discards -- dropped here for the same
        # reason ``_reopen_answer_slot`` drops the widget holding it.
        streaming.clear()
        return session, (reply or "").strip(), tuple(parts)

    def _cascade_worker(
        self,
        cli_app,
        prompt: str,
        provider_name: str,
        run: RunContext | None = None,
        *,
        context: str = "",
    ) -> None:
        """Plan and execute one cascade run, streaming its events to the panel."""
        from ..context.pricing import priced_cost
        from ..swarm.auto import _lane_provider
        from ..swarm.cascade_run import run_cascade
        from ..swarm.events import RunPhase, transcript_lines
        from ..swarm.plan_session import session_from_file
        from ..swarm.planner import budget_tier_of, describe_plan
        from ..swarm.recon import run_recon
        from ..swarm.roles import ORCHESTRATOR, RECON, VERIFIER, WORKER, resolve_roles
        from ..swarm.run_log import git_head

        roles = resolve_roles(cli_app.config)
        orchestration = cli_app.config.get_orchestration_config()

        def lane(role_name: str):
            # Each role routes on its own block, which inherits the global one
            # unless named: a recon round wants throughput, an orchestrator
            # round wants its host to stay put so the prompt cache survives.
            role = roles[role_name]
            prefs = orchestration.get(
                f"{role_name}_provider_preferences",
            ) or orchestration.get("provider_preferences", {}) or {}
            return _lane_provider(cli_app, role.provider, role.model, dict(prefs))

        def participant(
            role_name: str, *, input_tokens: int = 0, output_tokens: int = 0,
            cache_read: int = 0, cache_write: int = 0, turns: int = 0,
            cost: float = 0.0, cost_source: str = UNKNOWN_SOURCE, count: int = 1,
        ) -> None:
            """Write one role's own figures into the run, under its own name.

            The run already computes every figure per role and used to throw
            the labels away, leaving a five-participant run described by one
            provider and one model (Norman pp.20-23).
            """
            role = roles[role_name]
            live_run.record_participant(
                role_name, role.provider, role.model,
                input_tokens=input_tokens, output_tokens=output_tokens,
                cache_read=cache_read, cache_write=cache_write, turns=turns,
                cost=cost, cost_source=cost_source, count=count,
            )

        # The run row's own lane and model are the ORCHESTRATOR's: it is the
        # participant the user addressed, and one row can only name one author.
        # Everyone else appears in metadata.participants.
        live_run = run or RunContext(
            objective=prompt, workflow="cascade", provider=provider_name,
        )
        live_run.start(
            workflow="cascade",
            # str(): both ledger columns are TEXT, and the row is written
            # before anything has had a chance to validate the config.
            provider=str(roles[ORCHESTRATOR].provider),
            model=str(roles[ORCHESTRATOR].model),
        )
        # Declared here, before a single task runs. The run's participants are
        # only recorded once their figures are known -- which is after the
        # swarm has returned and written every task row -- so a lane map built
        # from participants alone is empty for exactly the window the rows are
        # written in, and each row falls back to the orchestrator's lane.
        for role_name in (ORCHESTRATOR, WORKER, VERIFIER, RECON):
            declared = roles.get(role_name)
            if declared is not None:
                live_run.register_lane(declared.model, declared.provider)

        events: list = []

        def on_event(event) -> None:
            live_run.checkpoint()
            events.append(event)
            self._emit_for_run(run, self._on_cascade_event, list(events))

        def phase(name: str, detail: str = "") -> None:
            on_event(RunPhase(phase=name, detail=detail))

        # What this turn has shown the user, and where it got to. A failure
        # outside run_cascade's own containment has to bank both: without
        # them the turn vanishes from history and /resume contradicts what she
        # just watched happen (Norman pp.39-40).
        shown: list[str] = []
        plan_parts: tuple = ()
        launched = False
        plan_path = ""

        try:
            # PLANNING. The toggle starts a conversation, not a run: the user
            # shapes the work with the orchestrator, which reads the repository
            # as it goes, and the swarm goes only when the orchestrator decides
            # the plan is settled and calls launch_cascade.
            # Scout with the cheap model BEFORE the expensive one talks. The
            # orchestrator can still read whatever it wants, but it starts with
            # a briefing instead of discovering the repository at $5/M -- and
            # first reads are cache WRITES (1.25x), so exploration is the most
            # expensive thing it can do. luna-pro does the same reading at a
            # fiftieth of the price.
            phase("recon", "reading the repository")
            # Kept, not re-minted: run_recon spends tokens on this exact provider
            # instance, and lane() mints a fresh one each call -- reading usage
            # off a second one would report a scout that never ran.
            recon_provider = lane(RECON)
            report = run_recon(
                recon_provider, prompt,
                root=self.app.state.cwd or ".",
                max_rounds=int(
                    cli_app.config.get_orchestration_config().get(
                        "recon_max_rounds", 16,
                    )
                ),
                context=context,
                on_action=lambda action: phase("recon", action),
                cancel_token=live_run.token,
            )
            live_run.checkpoint()
            # Credit recon's own token/cost to the run. It reads the repository on
            # the cheap lane and used to contribute nothing to the ledger. Cost is
            # priced on the recon MODEL (roles[RECON].model), deliberately NOT the
            # run row's single `model` label -- that label stays as-is; this fixes
            # completeness and cost, not the label, so it is correct that they
            # differ here.
            recon_usage = getattr(recon_provider, "last_usage", None)
            recon_in = getattr(recon_usage, "prompt_total", 0) or 0
            recon_out = getattr(recon_usage, "output", 0) or 0
            recon_cache_read = getattr(recon_usage, "cache_read", 0) or 0
            recon_cache_write = getattr(recon_usage, "cache_write", 0) or 0
            recon_cost, recon_source = (
                priced_cost(roles[RECON].provider, roles[RECON].model, recon_usage)
                if isinstance(recon_usage, Usage) else (None, UNKNOWN_SOURCE)
            )
            recon_cost = recon_cost or 0.0
            # Recon's round trips, credited like its tokens. None (a provider
            # that does not track rounds) credits nothing rather than a zero.
            recon_turns = getattr(recon_provider, "last_rounds", None) or 0
            participant(
                RECON, input_tokens=recon_in, output_tokens=recon_out,
                cache_read=recon_cache_read, cache_write=recon_cache_write,
                turns=recon_turns, cost=recon_cost, cost_source=recon_source,
            )
            briefing = report.as_briefing()
            planning_context = (
                f"{context}\n\n{briefing}" if context and briefing
                else briefing or context
            )
            # One clone, kept: lane() mints a fresh provider each call, so
            # reading usage off a second one would report a provider that never
            # ran.
            orchestrator = lane(ORCHESTRATOR)
            # Only a non-empty string is a path. A bare `if` here would treat
            # any stand-in state object's auto-created attribute as a queued
            # replay and silently skip planning -- the same truthiness trap
            # that once routed every prompt into a cascade run.
            replay_path = getattr(self.app.state, "pending_plan_path", "")
            if isinstance(replay_path, str) and replay_path:
                # Queued by `/cascade replay`: the plan was already planned and
                # validated, so no orchestrator is called and nothing is spent
                # before the first worker starts.
                self.app.state.pending_plan_path = ""
                session, reply, plan_parts = session_from_file(replay_path), "", ()
                if session.request.error:
                    self._emit_for_run(
                        run, self._on_stream_chunk,
                        f"Could not replay that plan: {session.request.error}",
                    )
                    live_run.finish(RunOutcome.BLOCKED)
                    self._emit_for_run(
                        run, self._on_stream_done, provider_name, "", 0, 0,
                        (), (), terminal=True,
                    )
                    return
                prompt = session.prompt or prompt
            else:
                session, reply, plan_parts = self._cascade_planning_turn(
                    cli_app, prompt, orchestrator, planning_context, live_run,
                    roles[ORCHESTRATOR].provider,
                )
            live_run.checkpoint()
            planning_wire = getattr(orchestrator, "last_wire_turn", {})
            if not isinstance(planning_wire, dict):
                planning_wire = {}
            # Planning rendered live -- narration and tool rows -- beneath the
            # answer slot that was mounted before any work. Whatever follows
            # must read after what the orchestrator read, not above it.
            self._emit_for_run(run, self._reopen_answer_slot)
            if not session.launched:
                # Still talking. Close the turn as an ordinary answer -- no run,
                # no dock, nothing spent beyond this one conversation. A
                # launched turn's reply is never shown: it is the model
                # answering its own tool result, addressed to nobody, and
                # everything it said before launching already arrived live.
                if reply:
                    self._emit_for_run(run, self._on_stream_chunk, reply)
                # What is persisted must match what was shown. The reading
                # rendered live above the answer is part of this turn; storing
                # the closing sentence alone left /resume replaying a turn
                # whose first half had silently gone missing.
                talked = _joined(narration(plan_parts), reply)
                if hasattr(cli_app, "record_turn"):
                    cli_app.record_turn(provider_name, prompt, talked)
                usage = getattr(orchestrator, "last_usage", None)
                plan_in = getattr(usage, "prompt_total", 0) or 0
                plan_out = getattr(usage, "output", 0) or 0
                # The orchestrator is opus, which reports no usage.cost, so the
                # old `usage.cost or 0.0` recorded $0 for a real planning turn.
                # Price it from the rate table on the orchestrator MODEL instead
                # (mirrors the chat path). Recon is folded in too: it ran even on
                # a turn that only talked.
                plan_cost, plan_source = (
                    priced_cost(
                        roles[ORCHESTRATOR].provider, roles[ORCHESTRATOR].model, usage,
                    )
                    if isinstance(usage, Usage) else (None, UNKNOWN_SOURCE)
                )
                plan_cost = plan_cost or 0.0
                participant(
                    ORCHESTRATOR, input_tokens=plan_in, output_tokens=plan_out,
                    cache_read=getattr(usage, "cache_read", 0) or 0,
                    cache_write=getattr(usage, "cache_write", 0) or 0,
                    turns=getattr(orchestrator, "last_rounds", None) or 0,
                    cost=plan_cost, cost_source=plan_source,
                )
                live_run.finish(
                    RunOutcome.SUCCEEDED,
                    input_tokens=recon_in + plan_in,
                    output_tokens=recon_out + plan_out,
                    cache_read=recon_cache_read + (getattr(usage, "cache_read", 0) or 0),
                    cache_write=recon_cache_write + (getattr(usage, "cache_write", 0) or 0),
                    cost=recon_cost + plan_cost,
                    cost_estimated=_estimated_part(recon_cost, recon_source)
                    + _estimated_part(plan_cost, plan_source),
                    turns=recon_turns + (getattr(orchestrator, "last_rounds", None) or 0),
                )
                # The session cost indicator learns what the ledger learned:
                # an empty cost_breakdown here left the status bar at $0.00
                # for the whole cascade session while the run row was correct.
                # The figures now travel as participants, so the only thing
                # still computed flat is the turn's provenance label.
                turn_estimated = (
                    _estimated_part(recon_cost, recon_source)
                    + _estimated_part(plan_cost, plan_source)
                )
                self._emit_for_run(
                    run, self._on_stream_done, provider_name, talked,
                    recon_in + plan_in,
                    recon_out + plan_out,
                    (),
                    # No flat cost: the participants below carry every figure
                    # with the model that spent it, and crediting both would
                    # double-count the turn.
                    (),
                    None,
                    ESTIMATED if turn_estimated else REPORTED,
                    0,
                    tuple(live_run.participants),
                    planning_wire,
                    terminal=True,
                )
                return

            plan = session.request.plan
            tier = session.request.tier
            self._emit_for_run(run, self._on_cascade_start, prompt)

            # Scout first. Without it the orchestrator plans from the prompt
            # alone and guesses at paths and layout; those guesses become task
            # prompts, and every worker then rediscovers the same repository in
            # isolation. Looking once up front is far cheaper than N times.
            # No separate recon pass: the orchestrator just spent the whole
            # planning conversation reading this repository with the same
            # read-only tools, so scouting again would pay twice for what it
            # already knows. run_recon stays for the unattended path.
            phase("launching", f"{len(plan)} tasks")
            plan_block = describe_plan(plan, budget_tier_of(plan, tier), plan.notes)
            shown.append(plan_block)
            launched = True
            plan_path = str(session.saved_path or "")
            self._emit_for_run(run, self._on_stream_chunk, plan_block + "\n\n")

            result = run_cascade(
                cli_app,
                prompt,
                worker_provider=lane(WORKER),
                worker_model=roles[WORKER].model,
                orchestrator_plan=plan,
                budget_tier=budget_tier_of(plan, tier),
                escalation_provider=lane(VERIFIER),
                escalation_model=roles[VERIFIER].model,
                on_event=on_event,
                cancel_token=live_run.token,
                run_context=live_run,
                context=context,
                # The run log's forensic extras, known here before the run:
                # the plan that produced it and what recon read out of the repo.
                plan_path=session.saved_path,
                recon_findings=report.findings,
                recon_rounds=report.rounds,
                recon_error=report.error,
                # The tree the patch will be judged stale against.
                root=self.app.state.cwd or ".",
                # Keep going until the objective is met, not until the first
                # wave is over: after each round the orchestrator reads what
                # landed and either says it is done or writes the next plan.
                # A fresh lane, deliberately -- the planning turn's own
                # last_usage is read below to price the plan, and reusing that
                # instance would overwrite it with the follow-up's.
                orchestrator=lane(ORCHESTRATOR),
            )
            live_run.checkpoint()
            # This session watched the run happen, so bare /apply may reach for
            # it; a run left in the log by an earlier session may not. The run
            # id is the log's directory name, and a run whose log never made it
            # to disk simply is not registered.
            log_path = str(getattr(result, "run_log_path", "") or "")
            handler = self._command_handler()
            run_log_id = Path(log_path).parent.name if log_path else ""
            if handler is not None and run_log_id:
                handler.note_cascade_run(run_log_id)

            # Ask before printing: a run that is about to land itself must not
            # also print the command that lands it. The predicate reads the same
            # gate the landing does, so the two cannot disagree.
            landable = (RunOutcome.SUCCEEDED, RunOutcome.PARTIAL)
            land_cwd = self.app.state.cwd or "."
            will_land = (
                handler is not None
                and bool(run_log_id)
                and result.outcome in landable
                and handler.can_auto_land(run_log_id, land_cwd)
            )

            summary = "\n".join(transcript_lines(result.events))
            if will_land:
                summary = _without_land_hint(summary)
            # A multi-round run has to say so: the transcript alone reads as one
            # long wave, and a run that stopped early owes the user the reason
            # rather than a silently short result.
            summary = _joined(summary, _rounds_note(result))
            shown.append(summary)
            self._emit_for_run(run, self._on_stream_chunk, summary)
            # Land it. A run that stops at "land: /apply <id>" has finished the
            # work and then handed the last, mechanical step back to the user;
            # when the run was built on the commit the tree is still sitting on,
            # there is nothing left to decide. auto_land_cascade_run declines
            # (leaving the hint above standing) whenever that is not true.
            if will_land:
                # A partial run names what it left behind. `integrated` is the
                # honest test: a task can pass in its worktree and still lose
                # its merge, and the user needs the tasks, not the outcomes.
                unlanded = tuple(
                    outcome.task.description or outcome.task.id
                    for outcome in result.outcomes
                    if not outcome.integrated
                )
                self.app.call_from_thread(
                    handler.auto_land_cascade_run,
                    run_log_id,
                    land_cwd,
                    unlanded,
                )
            # What is persisted must match what was shown -- the whole turn,
            # not its conclusion. Recording only the summary dropped the plan
            # block; recording plan and summary dropped the orchestrator's
            # reading, which now renders live. Either way /resume replayed a
            # turn whose first half had silently gone missing.
            full_text = _joined(narration(plan_parts), plan_block, summary)
            from ..conversation import close_wire_turn
            planning_wire = close_wire_turn(planning_wire, _joined(plan_block, summary))
            if hasattr(cli_app, "record_turn"):
                cli_app.record_turn(provider_name, prompt, full_text)

            spend = result.spend
            live_run.annotate(
                changed_files=list(result.changed_files),
                diff_stat=result.diff_stat,
                worktree_path=result.worktree_path,
                tasks=len(result.plan),
                budget_tier=budget_tier_of(plan, tier),
                # Run identity: which plan file produced this run, and the commit
                # it started from -- so a run in the ledger links back to both.
                plan_path=session.saved_path,
                base_sha=git_head(self.app.state.cwd or "."),
            )
            # A launched run's spend is the WORKERS'. Recon and the orchestrator's
            # planning turn ran too and used to be dropped here -- fold them in on
            # top so the row reflects recon + planning + workers. Planning cost is
            # priced on the orchestrator MODEL (opus reports no usage.cost); the
            # run row's single `model` label is left unchanged on purpose.
            plan_usage = getattr(orchestrator, "last_usage", None)
            plan_in = getattr(plan_usage, "prompt_total", 0) or 0
            plan_out = getattr(plan_usage, "output", 0) or 0
            plan_cost, plan_source = (
                priced_cost(
                    roles[ORCHESTRATOR].provider, roles[ORCHESTRATOR].model, plan_usage,
                )
                if isinstance(plan_usage, Usage) else (None, UNKNOWN_SOURCE)
            )
            plan_cost = plan_cost or 0.0
            plan_cache_read = getattr(plan_usage, "cache_read", 0) or 0
            plan_cache_write = getattr(plan_usage, "cache_write", 0) or 0
            plan_turns = getattr(orchestrator, "last_rounds", None) or 0
            participant(
                ORCHESTRATOR, input_tokens=plan_in, output_tokens=plan_out,
                cache_read=plan_cache_read, cache_write=plan_cache_write,
                turns=plan_turns, cost=plan_cost, cost_source=plan_source,
            )
            # The workers are one participant with a count: they all ran the
            # same model, and `spend` is their shared running total. An
            # escalation that took a task over is folded in here too -- the
            # Spend has no per-model split to give -- which is why the count
            # is tasks, not models.
            participant(
                WORKER,
                input_tokens=spend.input_tokens if spend else 0,
                output_tokens=spend.output_tokens if spend else 0,
                cache_read=spend.cache_read if spend else 0,
                cache_write=spend.cache_write if spend else 0,
                turns=getattr(spend, "turns", 0) if spend else 0,
                cost=spend.cost if spend else 0.0,
                cost_source=(
                    ESTIMATED if (spend and spend.estimated_cost) else REPORTED
                ),
                count=max(1, len(result.plan)),
            )
            live_run.finish(
                result.outcome,
                input_tokens=(spend.input_tokens if spend else 0) + recon_in + plan_in,
                output_tokens=(spend.output_tokens if spend else 0) + recon_out + plan_out,
                cache_read=(spend.cache_read if spend else 0)
                + recon_cache_read + plan_cache_read,
                cache_write=(spend.cache_write if spend else 0)
                + recon_cache_write + plan_cache_write,
                cost=(spend.cost if spend else 0.0) + recon_cost + plan_cost,
                cost_estimated=(spend.estimated_cost if spend else 0.0)
                + _estimated_part(recon_cost, recon_source)
                + _estimated_part(plan_cost, plan_source),
                turns=(getattr(spend, "turns", 0) if spend else 0)
                + recon_turns + plan_turns,
            )
            # Orchestration ran in lane clones, so the base provider's context
            # anchor is stale for this turn. Unknown is the honest display.
            self._emit_for_run(run, self.app.state.set_context_anchor, None)
            self._emit_for_run(run, self._refresh_context_display)
            # The session cost indicator learns what the run row learned: an
            # empty cost_breakdown here left the status bar at $0.00 for the
            # whole cascade session while the ledger was correct. The figures
            # travel as participants; this is only the provenance label.
            run_estimated = (
                (spend.estimated_cost if spend else 0.0)
                + _estimated_part(recon_cost, recon_source)
                + _estimated_part(plan_cost, plan_source)
            )
            self._emit_for_run(
                run, self._on_stream_done, provider_name, full_text,
                (spend.input_tokens if spend else 0) + recon_in + plan_in,
                (spend.output_tokens if spend else 0) + recon_out + plan_out,
                (),
                # See the conversation branch: participants carry the figures,
                # so a flat credit here would count the run twice.
                (),
                None,
                ESTIMATED if run_estimated else REPORTED,
                0,
                tuple(live_run.participants),
                planning_wire,
                terminal=True,
            )
        except RunCancelled as exc:
            live_run.finish(RunOutcome.CANCELLED, error=str(exc))
            # Unconditional, NOT _emit_for_run, for the reason the finally
            # block below is: cancelling is what CLEARS the run identity the
            # dispatch gate checks, so routing the one path that always
            # cancels through that gate banked nothing at all.
            self.app.call_from_thread(
                self._record_failed_run, provider_name,
                _joined(narration(plan_parts), *shown), f"run cancelled: {exc}",
            )
            self._emit_for_run(run, self._on_stream_error, str(exc), terminal=True)
        except Exception as exc:  # noqa: BLE001 - one run, not the session
            live_run.finish(RunOutcome.FAILED, error=str(exc))
            # Bank what was displayed before framing the failure: the plan she
            # read is part of this turn whether or not the run survived it.
            self._emit_for_run(
                run, self._record_failed_run, provider_name,
                _joined(narration(plan_parts), *shown), f"run failed: {exc}",
            )
            self._emit_for_run(
                run, self._on_stream_error, str(exc),
                describe_run_failure(
                    str(exc), launched=launched, plan_path=plan_path,
                ),
                terminal=True,
            )
        finally:
            # Unconditional, NOT _emit_for_run: that path drops callbacks once
            # _active_run is None, and the terminal stream_done/stream_error
            # above clears it. Routing teardown through the same gate meant the
            # dock was never removed on ANY path -- it stayed pinned above the
            # composer, frozen mid-run, through every later turn. Cancellation
            # was worse, since _interrupt_active_run clears _active_run first.
            self.app.call_from_thread(self._on_cascade_stop)

    @contextmanager
    def _transcript_anchored(self):
        """Keep the newest transcript lines in view across a dock resize.

        The run dock grows as tasks and worker tails arrive, and it grows out
        of the transcript's 1fr share -- so what she was reading walks off the
        top (Norman pp.19-21). Only while she is following: a deliberate scroll
        back is not something a dock resize may undo.
        """
        try:
            chat = self.query_one(ChatHistory)
            following = self._should_follow_chat(chat)
        except Exception:
            chat, following = None, False
        yield
        if following and chat is not None:
            self.call_after_refresh(self._scroll_chat_end, chat, True)

    def _on_cascade_start(self, objective: str) -> None:
        # One dock, one clock: the checklist takes over from the turn
        # indicator, which otherwise stayed stacked above it -- frozen at its
        # last planning label, running an elapsed timer of its own.
        if self._thinking:
            self._thinking.stop()
        try:
            with self._transcript_anchored():
                self.query_one(CascadeRunPanel).start(objective)
        except Exception:
            pass

    def _on_cascade_event(self, events: list) -> None:
        if self._thinking:
            self._thinking.note_event()
        try:
            checklist = self.query_one(CascadeRunPanel)
        except Exception:
            return
        with self._transcript_anchored():
            checklist.update_from(events)
        if checklist.active or not events or not isinstance(events[-1], RunPhase):
            return
        # Until launch the checklist is hidden, so a phase folded into it alone
        # is invisible. The turn indicator is the one dock on screen then: it
        # carries the run's true workflow and the phase as its label. Recon
        # used to spend its whole minute behind a frozen "routing" row.
        phase = events[-1]
        run = self._active_run
        self._on_run_route(
            "cascade", run.id if run else "", run.model if run else "",
        )
        self._on_stream_activity(
            f"{phase.phase}: {phase.detail}" if phase.detail else phase.phase,
        )

    def _on_cascade_stop(self) -> None:
        """The dock vanishes; the appended summary is the permanent record."""
        try:
            with self._transcript_anchored():
                self.query_one(CascadeRunPanel).stop()
        except Exception:
            pass

    def _auto_orchestration_worker(
        self,
        cli_app,
        prompt: str,
        provider_name: str,
        decision,
        run: RunContext | None = None,
        *,
        context: str = "",
    ) -> None:
        """Execute and record a model-selected non-chat workflow."""
        from ..swarm.auto import execute_auto

        live_run = run or RunContext(
            objective=prompt,
            workflow=decision.workflow.value,
            provider=provider_name,
        )
        live_run.start(workflow=decision.workflow.value)
        self._emit_for_run(
            run,
            self._on_run_route,
            decision.workflow.value,
            live_run.id,
            getattr(live_run, "model", ""),
        )

        def _progress(stage: str, detail: str) -> None:
            live_run.checkpoint()
            self._emit_for_run(
                run,
                self._on_stream_activity,
                f"{stage}: {detail}",
            )

        def _tool_event(event: ToolEvent) -> None:
            live_run.checkpoint()
            self._emit_for_run(run, self._on_tool_event, event)

        try:
            result = execute_auto(
                cli_app,
                prompt,
                provider_name,
                decision,
                mode=self._mode,
                context=context,
                on_progress=_progress,
                on_tool_event=_tool_event,
                cancel_token=live_run.token,
                run_context=live_run,
            )
            live_run.checkpoint()
            response_text = result.text
            self._emit_for_run(run, self._on_stream_chunk, response_text)

            if hasattr(cli_app, "record_turn"):
                cli_app.record_turn(provider_name, prompt, response_text)

            # Orchestration ran in lane clones; the base provider's anchor
            # is stale for this turn. Honest display: unknown until the
            # next direct response.
            self._emit_for_run(run, self.app.state.set_context_anchor, None)
            self._emit_for_run(run, self._refresh_context_display)
            total_tokens = result.input_tokens + result.output_tokens
            episode = generate_episode(
                user_content=prompt,
                assistant_content=response_text,
                provider=provider_name,
                tokens=total_tokens,
            )
            self._emit_for_run(run, self.app.state.add_episode, episode)
            cli_app.hook_runner.emit(
                HookEvent.EPISODE_GENERATED,
                HookContext(
                    event=HookEvent.EPISODE_GENERATED.value,
                    provider=provider_name,
                    episode_id=episode.id,
                ),
            )
            # A routed solve is what /apply should land. Without this the
            # command handler learned nothing from the routed path and bare
            # /apply reached back to whatever run was newest on disk, possibly
            # from another session entirely. The gate matches /solve's: only a
            # run that actually passed verification is offered.
            handler = self._command_handler()
            if result.patch and result.outcome == RunOutcome.SUCCEEDED and handler:
                handler.stash_solve_patch(result.patch, result.changed_files, prompt)

            live_run.annotate(
                execution_provider=result.execution_provider,
                changed_files=list(result.changed_files),
                diff_stat=result.diff_stat,
                verification_kind=result.verification_kind,
                iterations=result.iterations,
                tokens_by_provider=[list(item) for item in result.tokens_by_provider],
                cost_by_provider=[list(item) for item in result.cost_by_provider],
            )
            live_run.finish(
                result.outcome,
                input_tokens=result.input_tokens,
                output_tokens=result.output_tokens,
                cost=result.cost,
            )
            self._emit_for_run(
                run,
                self._on_stream_done,
                provider_name,
                response_text,
                result.input_tokens,
                result.output_tokens,
                # Per-provider breakdown so an escalation's tokens are credited to
                # the model that incurred them, not lumped under the base provider.
                result.tokens_by_provider,
                result.cost_by_provider,
                terminal=True,
            )
            cli_app.hook_runner.emit(
                HookEvent.AFTER_RESPONSE,
                HookContext(
                    event=HookEvent.AFTER_RESPONSE.value,
                    provider=provider_name,
                    response=response_text,
                    metadata=(
                        ("tool_calls", "orchestrated"),
                        ("workflow", decision.workflow.value),
                        ("outcome", result.outcome.value),
                    ),
                ),
            )
        except RunCancelled as exc:
            live_run.finish(RunOutcome.CANCELLED, error=str(exc))
        except Exception as exc:
            live_run.finish(RunOutcome.FAILED, error=str(exc))
            cli_app.hook_runner.emit(
                HookEvent.ON_ERROR,
                HookContext(
                    event=HookEvent.ON_ERROR.value,
                    provider=provider_name,
                    prompt=prompt,
                    error=str(exc),
                    metadata=(("workflow", decision.workflow.value),),
                ),
            )
            self._emit_for_run(
                run, self._on_stream_error, str(exc), terminal=True,
            )

    def _stream_worker(
        self,
        cli_app,
        prov,
        messages,
        provider_name,
        final_system,
        run: RunContext | None = None,
    ):
        """Streaming path -- token-by-token output."""
        full_response = []
        # Extract the user prompt for record_turn (last user message)
        prompt = messages[-1]["content"] if messages else ""
        live_run = run or RunContext(
            objective=prompt, workflow="chat", provider=provider_name,
        )
        live_run.start(workflow="chat", model=prov.config.model)
        try:
            cancellation_scope = getattr(prov, "cancellation_scope", None)
            scope = cancellation_scope(live_run.token) if callable(cancellation_scope) else nullcontext()
            with scope:
                last_time = time.monotonic()
                ended_sentence = False
                for chunk in self._coalesce_stream_chunks(prov.stream(messages, final_system)):
                    live_run.checkpoint()
                    now = time.monotonic()
                    chunk = self._pause_paragraph_break(
                        chunk, ended_sentence, now - last_time, self._PAUSE_NEWLINE_SECONDS
                    )
                    last_time = now
                    stripped = chunk.rstrip()
                    if stripped:
                        ended_sentence = stripped[-1] in ".!?:"
                    full_response.append(chunk)
                    self._emit_for_run(run, self._on_stream_chunk, chunk)

            live_run.checkpoint()
            response_text = "".join(full_response)
            if hasattr(cli_app, "record_turn"):
                cli_app.record_turn(provider_name, prompt, response_text)

            # Generate episode for this interaction
            usage = prov.last_usage or Usage()
            live_run.add_tokens(
                usage.prompt_total, usage.output,
                usage.cache_read, usage.cache_write,
            )
            # Turn count is its own cost term: the round trips this call took.
            live_run.add_turns(getattr(prov, "last_rounds", None) or 0)
            # Non-zero only where the provider reported a cost of its own.
            live_run.add_cost(usage.cost or 0.0, REPORTED)
            total_tokens = usage.total
            episode = generate_episode(
                user_content=prompt,
                assistant_content=response_text,
                provider=provider_name,
                tokens=total_tokens,
            )
            self._emit_for_run(run, self.app.state.add_episode, episode)
            cli_app.hook_runner.emit(
                HookEvent.EPISODE_GENERATED,
                HookContext(
                    event=HookEvent.EPISODE_GENERATED.value,
                    provider=provider_name,
                    episode_id=episode.id,
                ),
            )

            self._emit_for_run(run, self.app.state.set_context_anchor, prov.last_round_usage)
            live_run.finish(RunOutcome.SUCCEEDED)
            # A latency fallback ran this on a different, paid provider.
            served = getattr(prov, "last_served_by", None)
            billed_provider = served[0] if served else provider_name
            billed_model = (served[1] if served else None) or prov.config.model
            turn_cost, cost_source = self._price_turn(
                billed_provider, billed_model, usage,
            )
            self._emit_for_run(
                run,
                self._on_stream_done,
                provider_name,
                response_text,
                usage.prompt_total,
                usage.output,
                (),
                ((billed_provider, float(turn_cost or 0.0)),),
                usage,
                cost_source,
                getattr(prov, "last_rounds", None) or 0,
                (),
                getattr(prov, "last_wire_turn", {}) or {},
                terminal=True,
            )

            cli_app.hook_runner.emit(
                HookEvent.AFTER_RESPONSE,
                HookContext(
                    event=HookEvent.AFTER_RESPONSE.value,
                    provider=provider_name,
                    prompt=prompt,
                    response=response_text,
                ),
            )

        except RunCancelled as exc:
            usage = prov.last_usage or Usage()
            live_run.add_tokens(
                usage.prompt_total, usage.output,
                usage.cache_read, usage.cache_write,
            )
            # Turn count is its own cost term: the round trips this call took.
            live_run.add_turns(getattr(prov, "last_rounds", None) or 0)
            live_run.add_cost(usage.cost or 0.0, REPORTED)
            live_run.finish(RunOutcome.CANCELLED, error=str(exc))
        except Exception as e:
            usage = prov.last_usage or Usage()
            live_run.add_tokens(
                usage.prompt_total, usage.output,
                usage.cache_read, usage.cache_write,
            )
            # Turn count is its own cost term: the round trips this call took.
            live_run.add_turns(getattr(prov, "last_rounds", None) or 0)
            live_run.add_cost(usage.cost or 0.0, REPORTED)
            live_run.finish(RunOutcome.FAILED, error=str(e))
            cli_app.hook_runner.emit(
                HookEvent.ON_ERROR,
                HookContext(
                    event=HookEvent.ON_ERROR.value,
                    provider=provider_name,
                    prompt=prompt,
                    error=str(e),
                    metadata=(("workflow", "chat"),),
                ),
            )
            self._emit_for_run(run, self._on_stream_error, str(e), terminal=True)

    @staticmethod
    def _pause_paragraph_break(
        chunk: str, ended_sentence: bool, gap: float, threshold: float
    ) -> str:
        """Prefix *chunk* with a paragraph break after a long, sentence-ending pause.

        A model that stops between thoughts then reads as separate paragraphs. Only
        breaks when the previous text ended a sentence (``.!?:``) -- never mid-sentence
        -- and never doubles an existing leading newline, so it can't mangle output.
        """
        if ended_sentence and gap > threshold and not chunk.startswith("\n"):
            return "\n\n" + chunk
        return chunk

    @classmethod
    def _coalesce_stream_chunks(cls, chunks: Iterator[str]) -> Iterator[str]:
        """Batch rapid streaming chunks before they cross into the TUI thread.

        This preserves fast first-token feedback while reducing `call_from_thread`
        traffic and expensive StreamMessage re-layouts for providers that emit
        many tiny fragments. The batching rule lives in ``stream_coalesce`` so the
        provider's text_delta path shares one policy with this generator.
        """
        yield from coalesce_stream_chunks(chunks)

    def _tool_worker(
        self,
        cli_app,
        prov,
        messages,
        provider_name,
        final_system,
        tools,
        run: RunContext | None = None,
    ):
        """Tool-calling path -- non-streaming with tool progress events."""
        # Extract the user prompt for record_turn (last user message)
        prompt = messages[-1]["content"] if messages else ""
        live_run = run or RunContext(
            objective=prompt, workflow="chat", provider=provider_name,
        )
        live_run.start(workflow="chat", model=prov.config.model)

        # The turn's ordered parts, accumulated as they happen rather than
        # reconstructed at the end -- so a turn that errors, is cancelled, or
        # is aborted by the permission engine still records what it did.
        parts: list[dict] = []
        # The row is opened BEFORE any work so each part can be committed the
        # moment it happens. A turn killed by SIGKILL or an OOM then leaves its
        # work on disk as an interrupted turn, instead of vanishing entirely
        # while its edits stay in the working tree.
        turn_id = ""
        try:
            turn_id = self.app.begin_turn(provider_name)
        except Exception:
            turn_id = ""
        # Snapshot the worktree before the model touches anything, so a turn
        # that goes wrong is recoverable. Best-effort by design: no checkpoint
        # is a worse turn, a raised exception here would be no turn at all.
        try:
            self._capture_checkpoint()
        except Exception:
            pass

        def _persist(part: dict) -> None:
            if not turn_id:
                return
            try:
                self.app.record_turn_part(turn_id, len(parts) - 1, part)
            except Exception:
                pass  # a history hiccup must never abort live work

        def on_tool_event(event: ToolEvent) -> None:
            live_run.checkpoint()
            if event.kind == "assistant_text":
                part = text_part(event.text)
                if part:
                    parts.append(part)
                    _persist(part)
            elif event.kind == "tool_done":
                part = tool_part(event.tool_name, event.tool_input, event.tool_output)
                parts.append(part)
                _persist(part)
            self._emit_for_run(run, self._on_tool_event, event)

        try:
            cancellation_scope = getattr(prov, "cancellation_scope", None)
            scope = cancellation_scope(live_run.token) if callable(cancellation_scope) else nullcontext()
            with scope:
                response_text, tool_log = prov.ask_with_tools(
                    messages,
                    tools,
                    system=final_system,
                    max_rounds=self._CHAT_TOOL_MAX_ROUNDS,
                    on_tool_event=on_tool_event,
                    on_pending_message=self._pull_queued_prompt,
                )
            live_run.checkpoint()
            final = text_part(response_text)
            if final:
                parts.append(final)
                _persist(final)

            if hasattr(cli_app, "record_turn"):
                cli_app.record_turn(provider_name, prompt, response_text)

            # Generate episode with tool call data
            usage = prov.last_usage or Usage()
            live_run.add_tokens(
                usage.prompt_total, usage.output,
                usage.cache_read, usage.cache_write,
            )
            # Turn count is its own cost term: the round trips this call took.
            live_run.add_turns(getattr(prov, "last_rounds", None) or 0)
            # Non-zero only where the provider reported a cost of its own.
            live_run.add_cost(usage.cost or 0.0, REPORTED)
            total_tokens = usage.total
            episode = generate_episode(
                user_content=prompt,
                assistant_content=response_text,
                provider=provider_name,
                tokens=total_tokens,
                tool_log=tool_log,
            )
            self._emit_for_run(run, self.app.state.add_episode, episode)
            cli_app.hook_runner.emit(
                HookEvent.EPISODE_GENERATED,
                HookContext(
                    event=HookEvent.EPISODE_GENERATED.value,
                    provider=provider_name,
                    episode_id=episode.id,
                ),
            )

            self._emit_for_run(run, self.app.state.set_context_anchor, prov.last_round_usage)
            live_run.finish(RunOutcome.SUCCEEDED)
            self._emit_for_run(
                run,
                self._on_tool_done,
                provider_name, response_text, usage.prompt_total, usage.output,
                tool_log, usage, bound(parts), turn_id,
                getattr(prov, "last_rounds", None) or 0,
                getattr(prov, "last_wire_turn", {}) or {},
                terminal=True,
            )

            cli_app.hook_runner.emit(
                HookEvent.AFTER_RESPONSE,
                HookContext(
                    event=HookEvent.AFTER_RESPONSE.value,
                    provider=provider_name,
                    prompt=prompt,
                    response=response_text,
                    tool_log=tuple(dict(entry) for entry in tool_log),
                ),
            )

        except RunCancelled as exc:
            usage = prov.last_usage or Usage()
            live_run.add_tokens(
                usage.prompt_total, usage.output,
                usage.cache_read, usage.cache_write,
            )
            # Turn count is its own cost term: the round trips this call took.
            live_run.add_turns(getattr(prov, "last_rounds", None) or 0)
            live_run.add_cost(usage.cost or 0.0, REPORTED)
            live_run.finish(RunOutcome.CANCELLED, error=str(exc))
            self.app.call_from_thread(
                self._record_partial_turn, provider_name, bound(parts), "cancelled", turn_id,
                getattr(prov, "last_wire_turn", {}) or {},
            )
        except Exception as e:
            usage = prov.last_usage or Usage()
            live_run.add_tokens(
                usage.prompt_total, usage.output,
                usage.cache_read, usage.cache_write,
            )
            # Turn count is its own cost term: the round trips this call took.
            live_run.add_turns(getattr(prov, "last_rounds", None) or 0)
            live_run.add_cost(usage.cost or 0.0, REPORTED)
            live_run.finish(RunOutcome.FAILED, error=str(e))
            # An interrupted turn still did real work -- reads, edits, commands
            # that already touched the filesystem. Recording it keeps history
            # honest about what happened before the failure, instead of
            # resuming into a session where the turn never occurred.
            self._emit_for_run(
                run, self._record_partial_turn,
                provider_name, bound(parts), f"failed: {e}", turn_id,
                getattr(prov, "last_wire_turn", {}) or {},
            )
            cli_app.hook_runner.emit(
                HookEvent.ON_ERROR,
                HookContext(
                    event=HookEvent.ON_ERROR.value,
                    provider=provider_name,
                    prompt=prompt,
                    error=str(e),
                    metadata=(("workflow", "chat-tools"),),
                ),
            )
            self._emit_for_run(run, self._on_stream_error, str(e), terminal=True)

    def _generate_compaction_summary(
        self,
        prov,
        provider_name: str,
        compacted,
        custom: str = "",
    ):
        """Tier-2 structured summary of a compacted range, breaker-guarded.

        Runs on a fast-tier immutable clone of the active provider (never
        mutates shared config). Two consecutive failures disable the
        summarizer for the session; episodes still carry the content.
        Returns the validated summary text or None.
        """
        if not self._compaction_summary_enabled:
            return None
        from dataclasses import replace as dc_replace

        from ..conversation import SUMMARY_MIN_CHARS, summarize_for_compaction

        if sum(len(m.content) for m in compacted) < SUMMARY_MIN_CHARS:
            return None

        cli_app = getattr(self.app, "cli_app", None)
        clone = None
        summary = None
        try:
            cfg = prov.config
            fast_model = cfg.model
            if cli_app is not None:
                candidate = cli_app.config.get_model_for(
                    provider_name, self._mode, fast=True,
                )
                if isinstance(candidate, str) and candidate:
                    fast_model = candidate
            clone = type(prov)(
                dc_replace(cfg, model=fast_model, temperature=0.2, max_tokens=8000)
            )
            summary = summarize_for_compaction(
                clone.ask_single,
                compacted,
                previous_summary=self.app.state.compaction_summary,
                custom_instructions=custom,
            )
        except Exception:
            summary = None
        finally:
            client = getattr(clone, "client", None)
            if client is not None:
                try:
                    client.close()
                except Exception:
                    pass

        if summary is None:
            self._summary_failures += 1
            if self._summary_failures >= 2:
                self._compaction_summary_enabled = False
        else:
            self._summary_failures = 0
        return summary

    def _compaction_reason(self, prov) -> str:
        """' · at the N-token price cliff' when the cliff, not the window, fired.

        Compaction normally means the window filled up. When a tiered-price
        model made us compact early to stay on the cheaper side, say so --
        otherwise an early compaction looks like a bug.
        """
        from ..context.budget import cliff_governs, window_for

        try:
            cliff = prov.config.effective_price_cliff
            if not cliff:
                return ""
            window = window_for(
                self.app.state.active_provider,
                prov.config.model or "",
                prov.config.context_window,
            )
            if not cliff_governs(window, cliff=cliff):
                return ""
            return f" · staying under the {cliff:,}-token price cliff"
        except Exception:
            return ""

    def _post_compaction_note(self, text: str) -> None:
        """Mount a dim one-line separator noting a compaction event."""
        try:
            chat = self.query_one(ChatHistory)
            note = Static(
                Text(f"─── {text} ───", style=PALETTE.text_dim),
                classes="bookmark",
            )
            chat.mount(note)
            chat.scroll_end(animate=False)
        except Exception:
            pass

    def _refresh_context_display(self) -> None:
        """Push current context occupancy into the status bar and input frame.

        One accounting source: budget thresholds + the state anchor (the
        last round's real usage). Anchor None renders as "ctx ?".
        """
        from ..context.budget import compact_threshold, warn_threshold, window_for

        state = self.app.state
        provider_name = state.active_provider
        cli_app = getattr(self.app, "cli_app", None)
        prov = cli_app.providers.get(provider_name) if cli_app else None
        model = (prov.config.model if prov else "") or ""
        configured = prov.config.context_window if prov else None
        window = window_for(provider_name, model, configured)
        cliff = getattr(prov.config, "effective_price_cliff", None) if prov else None
        threshold = compact_threshold(window, cliff=cliff)
        warn = warn_threshold(window, cliff=cliff)
        anchor = state.context_anchor

        try:
            bar = self.query_one(StatusBar)
        except Exception:
            return

        if anchor is None:
            bar.update_context(None, threshold, warn, state.compaction_count)
            return

        from ..conversation import unsent_tail_chars
        from ..context.budget import estimate_tokens_from_chars

        active = [m for m in state.messages if not m.metadata.get("compacted")]
        tokens = anchor.total + estimate_tokens_from_chars(unsent_tail_chars(active))
        bar.update_context(tokens, threshold, warn, state.compaction_count)

    def _open_answer_slot(self) -> "StreamMessage | None":
        """The turn's answer block, mounted on demand.

        Lazy for the same reason ``_open_narration`` is: a turn that streams
        nothing must leave no empty labelled block behind. The gutter names the
        MODEL from the first frame -- waiting for the closing receipt to supply
        one left every live answer labelled with a clipped billing lane
        ("openrout...") for its whole duration.
        """
        existing = getattr(self, "_stream_msg", None)
        if existing is not None:
            return existing
        try:
            chat = self.query_one(ChatHistory)
            lane = self._active_provider
            body = StreamMessage(
                lane,
                model=self._effective_provider(lane)[1],
                started_at=getattr(self, "_turn_started_at", None),
            )
            chat.mount(body)
            self._stream_msg = body
            self._scroll_chat_end(chat)
            return body
        except Exception:
            return None

    def _on_stream_chunk(self, chunk: str) -> None:
        """Called from worker thread via app.call_from_thread."""
        # Guarded like the tool-event renderer: a chunk that arrives while the
        # screen is being torn down must not raise back into the worker thread.
        try:
            chat = self.query_one(ChatHistory)
        except Exception:
            return
        if self._thinking:
            # Text arriving IS the run doing something. Feeding the dock only
            # from activity/tool callbacks left a turn that was visibly writing
            # an answer -- every CLI-proxy turn, and any turn with no tools --
            # ageing past the silence threshold and reporting itself stuck.
            self._thinking.note_event()
        follow = self._should_follow_chat(chat)
        body = self._open_answer_slot()
        if body is None:
            return
        body.feed(chunk)
        if follow:
            self._scroll_chat_end(chat, force=True)

    def _on_stream_activity(self, activity: str) -> None:
        """Show live provider activity while waiting for model output."""
        if self._thinking:
            # A real event, so the dock's liveness figure resets: it reports
            # work, never the passage of time.
            self._thinking.note_event()
            if len(activity) > 100:
                activity = activity[:97] + "..."
            self._thinking.set_label(activity)
            if "escalat" in activity.lower():
                self._thinking.set_run(escalation=f"↑ {activity}")

    def _announce_route(self, decision, actual=None) -> None:
        """Post the route as one transcript row, the moment it is decided.

        The reason used to ride the RESULT, so it reached the user after the
        money was spent (Norman p.37). One row, in the ledger idiom, naming
        where the work will run and the key that stops it.
        """
        from ..swarm.auto import route_decision_line
        from ..widgets.run_panel import lane_description

        try:
            workflow = decision.workflow.value
        except AttributeError:
            return
        row = route_decision_line(
            decision, lane=lane_description(workflow), stop_hint="esc stops it",
            actual=actual,
        )
        try:
            chat = self.query_one(ChatHistory)
            follow = self._should_follow_chat(chat)
            chat.mount(MessageWidget("system", row))
            if follow:
                self._scroll_chat_end(chat, force=True)
        except Exception:
            pass

    def _on_run_route(self, workflow: str, run_id: str, model: str) -> None:
        if self._thinking:
            self._thinking.set_run(
                workflow=workflow,
                run_id=run_id,
                model=model or self._current_model(),
            )

    def _on_tool_event(self, event: ToolEvent) -> None:
        """Handle tool progress events on the main thread."""
        if self._thinking:
            self._thinking.note_event()
        if event.kind == "text_delta":
            # A prose fragment as it streams. Append it to the one open live
            # widget so a summary that arrives in many pieces renders as a
            # single growing block, not a stack of one-line messages.
            self._append_narration(event.text)
            return
        if event.kind == "assistant_text":
            # Narration from a round that then called tools. Rendering it here
            # (rather than folding it into the final answer) keeps the
            # scrollback in true order: what it planned, what it ran, what it
            # found -- instead of every tool row followed by a wall of prose.
            # A whole-round text event also seals any open streamed narration.
            self._close_narration()
            self._mount_narration(event.text)
        elif event.kind == "notice":
            # Transient status -- a retry wait, a cache break. Shown, never
            # persisted: it describes the run, not the conversation. An
            # unexplained wait is indistinguishable from a hang, which is the
            # whole reason it is surfaced at all.
            if self._thinking:
                self._thinking.set_label(event.text)
            try:
                chat = self.query_one(ChatHistory)
                follow = self._should_follow_chat(chat)
                chat.mount(MessageWidget("system", event.text))
                if follow:
                    self._scroll_chat_end(chat, force=True)
            except Exception:
                pass
        elif event.kind == "tool_pending":
            # A streamed tool call's name is known but its arguments (for a
            # write, the whole file body) are still arriving. Label which tool
            # is being prepared so a long write does not look idle. Pre-tool, not
            # a result: it must NOT close an open narration widget -- tool_start
            # does that when the call executes, overwriting this label.
            if self._thinking:
                self._thinking.set_label(_tool_pending_label(event.tool_name))
        elif event.kind == "tool_start":
            # A tool begins: seal any open streamed narration above it so the
            # scrollback reads narration -> tool, not tool interleaved into prose.
            self._close_narration()
            if self._thinking:
                self._thinking.set_label(f"calling {event.tool_name}...")
        elif event.kind == "tool_done":
            self._close_narration()
            if self._thinking:
                self._thinking.set_label(f"{event.tool_name} done")
            # Guarded like the notice branch: the planning worker dispatches
            # here from a thread, so a teardown-time miss would raise back
            # into that worker and end the turn.
            try:
                chat = self.query_one(ChatHistory)
                follow = self._should_follow_chat(chat)
                # Consecutive calls stay in a visible 12-row ledger table; rich
                # writes/edits remain standalone and failures add one diagnostic.
                append_tool_activity(
                    chat, event.tool_name, event.tool_input, event.tool_output,
                )
                if follow:
                    self._scroll_chat_end(chat, force=True)
            except Exception:
                pass

    def _capture_checkpoint(self) -> None:
        """Pin the pre-turn worktree under Cascade's private ref namespace."""
        from ..history.checkpoint import capture, prune

        session_id = str(getattr(self.app.state, "session_id", "") or "")
        if not session_id:
            return
        turn = sum(1 for m in self.app.state.messages if m.role == "you")
        cwd = str(getattr(self.app.state, "cwd", "") or os.getcwd())
        if capture(cwd, session_id, turn) is not None:
            # Each pinned object is held against gc, so an unbounded history
            # is a slow repo leak.
            prune(cwd, session_id, keep=100)

    def _mount_narration(self, text: str, provider: str = "") -> None:
        """Render one whole round's prose at the bottom of the scrollback.

        The one-shot path, for narration that arrives complete (``assistant_
        text``). Streamed narration uses open/append/close instead.
        """
        if not text or not text.strip():
            return
        try:
            chat = self.query_one(ChatHistory)
            follow = self._should_follow_chat(chat)
            # A StreamMessage (not a plain MessageWidget) so fenced code and
            # tables in mid-turn narration render the same as in a final answer.
            lane = provider or self._active_provider
            body = StreamMessage(lane, model=self._effective_provider(lane)[1])
            chat.mount(body)
            body.feed(text)
            body.finish()
            if follow:
                self._scroll_chat_end(chat, force=True)
        except Exception:
            pass

    def _open_narration(self, provider: str = "") -> "StreamMessage | None":
        """The live widget streamed fragments append to, mounting it once.

        Opened lazily on the first fragment so a round that streams nothing
        leaves no empty block. Kept open until ``_close_narration`` seals it.
        """
        if self._live_narration is not None:
            return self._live_narration
        try:
            chat = self.query_one(ChatHistory)
            lane = provider or self._active_provider
            body = StreamMessage(lane, model=self._effective_provider(lane)[1])
            chat.mount(body)
            self._live_narration = body
            return body
        except Exception:
            return None

    def _append_narration(self, text: str) -> None:
        """Feed one streamed fragment to the open live narration widget."""
        if not text:
            return
        body = self._open_narration()
        if body is None:
            return
        try:
            body.feed(text)
            chat = self.query_one(ChatHistory)
            if self._should_follow_chat(chat):
                self._scroll_chat_end(chat, force=True)
        except Exception:
            pass

    def _close_narration(self) -> None:
        """Seal the open live narration, leaving it on screen.

        Called when a non-delta event or a new round arrives: the streamed
        prose becomes a finished block so the next thing renders after it. The
        turn-final open narration is instead REMOVED in ``_on_tool_done``,
        because the return value re-renders it as the answer.
        """
        body = self._live_narration
        if body is None:
            return
        self._live_narration = None
        try:
            body.finish()
        except Exception:
            pass

    def _reopen_answer_slot(self) -> None:
        """Close out planning's live rendering before the turn's conclusion.

        Two jobs. A still-open streamed narration is the final round's prose,
        which the reply repeats or the launch discards; it is dropped for the
        same reason ``_on_tool_done`` drops it. And any answer widget already
        opened by a chunk sits ABOVE the narration and tool rows planning
        rendered beneath it, so it is moved to the bottom -- the conclusion
        reads after the reading, as ``_on_tool_done`` arranges for a chat turn.
        """
        # Dropping the narration and moving the answer slot are two jobs, and
        # only the second needs a slot. Gating both on ``_stream_msg`` -- which
        # is None until the first chunk, so None for every planning turn --
        # left the final round's prose on screen to be rendered again as the
        # reply, and leaking into the next turn's stream.
        # getattr for the same reason ``_stream_msg`` is read that way: this
        # runs from a worker callback, and the screen may not be fully built.
        live = getattr(self, "_live_narration", None)
        if live is not None:
            self._live_narration = None
            try:
                live.remove()
            except Exception:
                pass
        stream = getattr(self, "_stream_msg", None)
        if stream is None:
            return
        try:
            chat = self.query_one(ChatHistory)
            # Moved, not replaced. A StreamMessage starts its elapsed-time
            # clock at construction, so minting a new slot here would date the
            # turn from the end of planning -- a ten-minute wait reporting
            # 0.0s, erasing the one number that made the wait legible.
            chat.move_child(stream, after=-1)
            self._scroll_chat_end(chat, force=True)
        except Exception:
            pass

    def _on_tool_done(
        self,
        provider: str,
        full_text: str,
        input_tokens: int,
        output_tokens: int,
        tool_log: list[dict],
        usage: "Usage | None" = None,
        parts: "tuple[dict, ...]" = (),
        turn_id: str = "",
        rounds: int = 0,
        wire_turn: dict | None = None,
    ) -> None:
        """Called when tool-calling loop completes.

        ``full_text`` is the turn's FINAL answer -- the only piece not already
        rendered, since interstitial narration arrived live as parts. ``parts``
        is the whole ordered turn, and it is what gets persisted: recording
        only ``full_text`` is what reduced hours of work to one sentence.
        """
        self._stop_activity_poll()

        # Remove thinking indicator
        if self._thinking:
            self._thinking.stop()
        self.app.state.set_thinking(provider, False)
        self._set_input_locked(False)

        # The stream widget was pre-mounted ABOVE the tool-call rows, but the
        # final answer belongs AFTER them (you read the tools, then the
        # conclusion). Drop the empty pre-mounted widget and render the answer
        # fresh at the bottom so reading order is tools -> answer.
        stream = getattr(self, "_stream_msg", None)
        # That widget was mounted when the turn began, so it -- not the
        # replacement built below -- knows how long the turn ran. Keep its
        # clock, or a turn of tool rounds reports 0.0s on its receipt.
        turn_started_at = (
            stream.started_at if stream is not None else self._turn_started_at
        )
        if stream is not None:
            try:
                stream.remove()
            except Exception:
                pass
            self._stream_msg = None
        # A live narration still open at turn end holds the turn's final streamed
        # prose (the wrap-up summary), which ``full_text`` re-renders below --
        # drop it so the answer is not shown twice.
        live = self._live_narration
        if live is not None:
            self._live_narration = None
            try:
                live.remove()
            except Exception:
                pass
        try:
            chat = self.query_one(ChatHistory)
            if full_text.strip():
                # Render through a StreamMessage (feed + finish) so the answer
                # gets the SAME fenced-code-block and table handling as the
                # streaming path -- a plain MessageWidget renders raw ``` as
                # text, losing code blocks.
                answer = StreamMessage(
                    provider,
                    model=self._effective_provider(provider)[1],
                    started_at=turn_started_at,
                )
                chat.mount(answer)
                answer.feed(full_text)
                answer.set_metadata(
                    # Name the model that actually answered, not the lane's.
                    model=self._effective_provider(provider)[1],
                    tokens=output_tokens,
                )
                answer.finish()
            self._scroll_chat_end(chat)
        except Exception:
            pass

        # Record in state + history DB. The recorded prose is the turn's WHOLE
        # narration, not just its closing answer -- that is what the model gets
        # back on resume, and what makes a long working turn legible later.
        total = input_tokens + output_tokens
        prose = narration(parts) if parts else full_text
        # State feeds the model on the next turn, so it gets the projection
        # that includes what was RUN -- prose alone invites the model to redo
        # reads and edits it already performed.
        # Credit the endpoint that actually served the turn: a latency
        # fallback runs on a PAID provider, and crediting it to the free
        # self-hosted lane would report $0.00 for real spend. The source
        # rides along so the receipt can mark a rate-table figure as one.
        billed_provider, billed_model = self._effective_provider(provider)
        turn_cost, cost_source = 0.0, ""
        if usage is not None:
            turn_cost, cost_source = self._price_turn(
                billed_provider, billed_model, usage,
            )
        # Tufte pp.179-181: the label belongs on the datum. The model and the
        # provenance are stamped onto the message as it is written, so a
        # resumed session reads them back instead of reconstructing them from
        # whatever the lane happens to be configured with later.
        facts = {"model": billed_model, "cost_source": cost_source or ESTIMATED}
        if wire_turn:
            facts["wire_turn"] = wire_turn
            if wire_turn.get("format") == "responses":
                from ..providers._responses import portable_context
                facts["portable_context"] = portable_context(wire_turn.get("messages", []))
            elif wire_turn.get("format") == "antigravity-acp":
                from ..providers._antigravity_acp import portable_context as acp_context
                facts["portable_context"] = acp_context(wire_turn)
        self.app.state.add_message(
            provider, to_context(parts) if parts else full_text, tokens=total,
            metadata=dict(facts),
        )
        self.app.state.update_tokens(
            provider, input_tokens, output_tokens,
            cache_read=usage.cache_read if usage else 0,
            cache_write=usage.cache_write if usage else 0,
            model=billed_model,
        )
        self.app.state.update_rounds(provider, rounds, billed_model)
        # A subscription turn has no figure and is still recorded: its
        # provenance is what makes the session read "incl." rather than
        # "$0.00", and dropping it loses the only evidence the turn happened.
        if turn_cost or cost_source == SUBSCRIPTION:
            self.app.state.update_cost(
                billed_provider, turn_cost, billed_model, cost_source,
            )
        if turn_id:
            # The row and its parts are already on disk; just close it out.
            self.app.finish_turn(turn_id, prose, token_count=total, metadata=facts)
        else:
            self.app.record_message(
                provider, prose, token_count=total, parts=list(parts),
                metadata=facts,
            )

        # Update status bar
        try:
            bar = self.query_one(StatusBar)
            bar.update_tokens(self.app.state.provider_tokens)
            bar.update_cost(*self.app.state.cost_reading())
        except Exception:
            pass

        self._refresh_context_display()

    def _record_partial_turn(
        self, provider: str, parts: "tuple[dict, ...]", reason: str,
        turn_id: str = "",
        wire_turn: dict | None = None,
    ) -> None:
        """Persist the work of a turn that ended without a final answer.

        A cancel, a provider error, or a permission abort leaves real changes
        on disk. Without this the turn vanishes from history entirely and the
        next resume contradicts the working tree.
        """
        if not parts and not wire_turn:
            return
        facts = {}
        if isinstance(wire_turn, dict) and wire_turn:
            from ..providers._responses import portable_context
            facts = {"wire_turn": wire_turn, "model": wire_turn.get("model", "")}
            if wire_turn.get("format") == "responses":
                facts["portable_context"] = portable_context(wire_turn.get("messages", []))
            elif wire_turn.get("format") == "antigravity-acp":
                from ..providers._antigravity_acp import portable_context as acp_context
                facts["portable_context"] = acp_context(wire_turn)
        note = f"[turn {reason}]"
        prose = narration(parts)
        content = f"{prose}\n\n{note}" if prose else note
        try:
            self.app.state.add_message(
                provider, f"{to_context(parts)}\n\n{note}".strip(), metadata=facts,
            )
            if turn_id:
                self.app.finish_turn(turn_id, content, metadata=facts)
            else:
                self.app.record_message(provider, content, parts=list(parts), metadata=facts)
        except Exception:
            pass

    def _record_failed_run(self, provider: str, shown: str, reason: str) -> None:
        """Persist what a failed run displayed, with the reason it stopped.

        The sibling of ``_record_partial_turn`` for the run path, which had no
        parts to hand it: a cascade that failed outside its own containment
        recorded nothing at all, so the plan the user had just read vanished
        from history along with the failure (Norman pp.39-40).
        """
        note = f"[{reason}]"
        content = f"{shown}\n\n{note}" if shown.strip() else note
        try:
            self.app.state.add_message(provider, content)
            self.app.record_message(provider, content)
        except Exception:
            pass

    def _on_stream_done(
        self, provider: str, full_text: str, input_tokens: int, output_tokens: int,
        token_breakdown: "tuple[tuple[str, int, int], ...]" = (),
        cost_breakdown: "tuple[tuple[str, float], ...]" = (),
        usage: "Usage | None" = None,
        cost_source: str = ESTIMATED,
        rounds: int = 0,
        participants: "tuple[dict, ...]" = (),
        wire_turn: dict | None = None,
    ) -> None:
        """Called when streaming is complete.

        ``token_breakdown`` -- present on an orchestrated turn that ran across
        more than one provider (e.g. a solve that escalated) -- credits each
        provider its own tokens instead of lumping the whole turn under the
        active provider. The flat totals are still used for the single-provider
        message record.

        ``cost_source`` says where the figures in ``cost_breakdown`` came from.
        It defaults to ``estimated`` so a caller that says nothing is never
        recorded as having produced a receipt.

        ``rounds`` is the turn's round-trip count, 0 when the caller does not
        know it -- the receipt then omits the figure instead of showing a zero.

        ``participants`` is an orchestrated turn's roles, each with its OWN
        lane, model and figures. When it is given it replaces the flat
        credit entirely: a cascade's cost belongs to the models that spent it,
        not to whichever lane happened to be active when it was launched.
        """
        self._stop_activity_poll()

        # Remove thinking indicator
        if self._thinking:
            self._thinking.stop()
        self.app.state.set_thinking(provider, False)
        self._set_input_locked(False)

        # Finalize the stream message. A turn whose text arrives whole (a
        # blocked replay, a lane that never streamed) has no block yet, so one
        # is opened here -- and a turn with nothing to say still leaves none.
        try:
            chat = self.query_one(ChatHistory)
            follow = self._should_follow_chat(chat)
        except Exception:
            chat, follow = None, True
        stream = getattr(self, "_stream_msg", None)
        if stream is None and chat is not None and full_text.strip():
            stream = self._open_answer_slot()
            if stream is not None:
                stream.feed(full_text)
        if stream is not None:
            stream.set_metadata(
                model=self._effective_provider(provider)[1],
                tokens=output_tokens,
                route=(
                    str(getattr(self._last_route_decision, "reason", "") or "")
                    if self._last_route_decision is not None else ""
                ),
            )
            stream.finish()
            self._stream_msg = None

        if chat is not None:
            try:
                self._scroll_chat_end(chat)
                self.call_later(chat.trim_overflow)
            except Exception:
                pass
        if not follow:
            # It landed where she is not looking. A long wait invites scrolling
            # away, and a silent mount is no signal at all (Norman pp.19-21).
            self.flash_status("↓ run finished", 4.0)

        # Record in state + history DB
        total = input_tokens + output_tokens
        answering_model = self._effective_provider(provider)[1]
        facts = {"model": answering_model, "cost_source": cost_source}
        if isinstance(wire_turn, dict) and wire_turn:
            facts["wire_turn"] = wire_turn
            if wire_turn.get("format") == "responses":
                from ..providers._responses import portable_context
                facts["portable_context"] = portable_context(wire_turn.get("messages", []))
            elif wire_turn.get("format") == "antigravity-acp":
                from ..providers._antigravity_acp import portable_context as acp_context
                facts["portable_context"] = acp_context(wire_turn)
            facts["model"] = wire_turn.get("model", answering_model)
        self.app.state.add_message(
            provider, full_text, tokens=total, metadata=dict(facts),
        )
        if participants:
            self.app.state.record_participants(participants)
        elif token_breakdown:
            for label, in_tokens, out_tokens in token_breakdown:
                self.app.state.update_tokens(
                    label, in_tokens, out_tokens,
                    model=self._current_model(label),
                )
        else:
            self.app.state.update_tokens(
                provider, input_tokens, output_tokens,
                cache_read=usage.cache_read if usage else 0,
                cache_write=usage.cache_write if usage else 0,
                model=answering_model,
            )
        if not participants:
            self.app.state.update_rounds(provider, rounds, answering_model)
            for label, cost in cost_breakdown:
                # The same resolver the token branch above uses. Keying cost
                # to "" for every non-active lane split one participant into
                # two rows: a phantom holding the money and a real one
                # holding none.
                self.app.state.update_cost(
                    label, cost, self._current_model(label), cost_source,
                )
        self.app.record_message(
            provider, full_text, token_count=total, metadata=facts,
        )

        # Update status bar
        try:
            bar = self.query_one(StatusBar)
            bar.update_tokens(self.app.state.provider_tokens)
            bar.update_cost(*self.app.state.cost_reading())
        except Exception:
            pass

        self._refresh_context_display()


    def _on_stream_error(self, error_msg: str, notice: str = "") -> None:
        """Called when streaming fails.

        ``notice`` is an outcome already framed for the user -- what stopped,
        what it left behind, what to do next. Given one, it is shown instead of
        the raw exception text, which names an event and no consequence.
        """
        self._stop_activity_poll()

        if self._thinking:
            self._thinking.stop()
        self.app.state.set_thinking(self._active_provider, False)
        self._set_input_locked(False)

        stream = getattr(self, "_stream_msg", None)
        if stream is not None:
            stream.finish()
            self._stream_msg = None
        # Whatever was said before the failure stays on screen, sealed. Left
        # open it would leak into the next turn, which appends its own prose
        # into the widget it finds.
        self._close_narration()

        chat = self.query_one(ChatHistory)
        follow = self._should_follow_chat(chat)
        chat.mount(MessageWidget("system", notice or f"Error: {error_msg}"))
        if follow:
            self._scroll_chat_end(chat, force=True)
        else:
            self.flash_status("↓ error", 4.0)

    # ------------------------------------------------------------------
    # Mode cycling
    # ------------------------------------------------------------------

    def set_cascade_mode(self, on: bool) -> None:
        """Reflect a /cascade toggle in the chrome above the composer."""
        try:
            self.query_one(InputFrame).set_cascade(on)
        except Exception:
            pass

    def _available_modes(self) -> tuple[str, ...]:
        # In cascade mode there is exactly one mode, so Shift+Tab still opens
        # the strip and the strip visibly offers one thing -- the cycling code
        # below needs no special case, it just gets a one-element sequence.
        # Planning and testing happen inside the run now, not as modes you
        # switch between by hand.
        if getattr(self.app.state, "cascade_mode", False) is True:
            from ..theme import CASCADE_MODE

            return (CASCADE_MODE,)
        cli_app = getattr(self.app, "cli_app", None)
        if cli_app is not None and hasattr(cli_app, "config"):
            candidates = cli_app.config.get_available_modes(self._providers.keys())
            if isinstance(candidates, tuple):
                available = tuple(mode for mode in candidates if mode in MODES)
                if available:
                    return available
        from ..theme import get_available_modes

        return get_available_modes(self._providers.keys()) or MODE_CYCLE

    def _lane_is_subscription(self, lane: str) -> bool:
        """True when *lane* proxies through a flat-rate CLI rather than an API.

        Only the live provider object knows this -- it is a property of how the
        lane authenticates, never of the model id -- so the rate table must be
        told rather than left to guess. Untold, a ``claude -p`` turn was priced
        from the table (dollars nobody was billed) or fell to UNKNOWN and
        rendered as "$0.00".
        """
        from ..models import is_subscription_lane

        return is_subscription_lane(self._providers.get(lane))

    def _price_turn(self, lane: str, model: str, usage) -> "tuple[float | None, str]":
        """A turn's cost and its provenance, with the lane's billing understood."""
        from ..context.pricing import priced_cost

        return priced_cost(
            lane, model, usage, subscription=self._lane_is_subscription(lane),
        )

    def _effective_provider(self, provider: str) -> tuple[str, str]:
        """The (provider, model) that really served the last turn.

        Normally the active provider itself. When its latency fallback fired,
        the work ran somewhere else entirely -- and both the receipt and the
        transcript margin must say so rather than naming a model that never
        saw the request.
        """
        prov = self._providers.get(provider)
        served_by = getattr(prov, "last_served_by", None)
        if served_by:
            return served_by[0], served_by[1] or self._current_model(provider)
        return provider, self._current_model(provider)

    def _current_model(self, provider: str = "") -> str:
        """The model configured on *provider*, defaulting to the active lane.

        It used to ignore its caller entirely and read the ACTIVE lane, so the
        margin and the receipt disagreed about a turn served anywhere else.
        One reading of one fact, asked of the lane that answered.
        """
        lane = self._providers.get(provider or self._active_provider)
        configured = getattr(getattr(lane, "config", None), "model", "")
        return str(configured or MODES.get(self._mode, {}).get("model", ""))

    def _mode_preview(self, mode: str) -> tuple[str, str]:
        cli_app = getattr(self.app, "cli_app", None)
        provider = MODES[mode]["provider"]
        model = MODES[mode]["model"]
        if cli_app is not None and hasattr(cli_app, "config"):
            configured = cli_app.config.get_mode_provider(mode)
            if isinstance(configured, str) and configured in self._providers:
                provider = configured
            resolved = cli_app.config.get_model_for(provider, mode, fast=False)
            if isinstance(resolved, str) and resolved:
                model = resolved
        return provider, model

    def action_cycle_mode(self) -> None:
        """Open the strip first; further presses stage the next available mode."""
        available = self._available_modes()
        if not available:
            return
        if self._pending_mode is None:
            self._pending_mode = self._mode if self._mode in available else available[0]
        elif len(available) > 1:
            index = available.index(self._pending_mode)
            self._pending_mode = available[(index + 1) % len(available)]
        composer = self.query_one(InputFrame)
        composer.show_mode_switcher(self._pending_mode)
        provider, model = self._mode_preview(self._pending_mode)
        composer.active_provider = provider
        self.query_one(StatusBar).set_mode(self._pending_mode, provider, model)

    def _commit_pending_mode(self) -> None:
        next_mode = self._pending_mode
        self._pending_mode = None
        try:
            self.query_one(InputFrame).hide_mode_switcher()
        except Exception:
            pass
        if next_mode is not None and next_mode != self._mode:
            self._apply_mode(next_mode)
        elif next_mode is not None:
            # A first press only opened the strip. Restore the committed view
            # as it collapses, even if a custom binding changed underneath it.
            self._restore_committed_mode_view()

    def _cancel_pending_mode(self) -> None:
        """Drop the staged mode and put the committed one back on screen.

        The strip previews its staged mode in the composer and the status bar,
        so backing out has to undo the preview as well as the staging.
        """
        if self._pending_mode is None:
            return
        self._pending_mode = None
        try:
            self.query_one(InputFrame).hide_mode_switcher()
        except Exception:
            pass
        self._restore_committed_mode_view()

    def _restore_committed_mode_view(self) -> None:
        try:
            self.query_one(InputFrame).active_provider = self._active_provider
            self.query_one(StatusBar).set_mode(
                self._mode, self._active_provider, self._current_model()
            )
        except Exception:
            pass

    def _apply_mode(self, next_mode: str) -> None:
        """Commit one staged binding and refresh its live indicators."""
        previous_provider = self._active_provider
        cli_app = getattr(self.app, "cli_app", None)
        self._mode = next_mode
        if cli_app is not None and hasattr(cli_app, "config"):
            configured_provider = cli_app.config.get_mode_provider(self._mode)
            if isinstance(configured_provider, str) and configured_provider in self._providers:
                self._active_provider = configured_provider
            else:
                self._active_provider = MODES[self._mode]["provider"]
            prov = cli_app.providers.get(self._active_provider)
            if prov is not None:
                model = cli_app.config.get_model_for(self._active_provider, self._mode, fast=False)
                if isinstance(model, str) and model:
                    prov.config.model = model
        else:
            self._active_provider = MODES[self._mode]["provider"]

        # Update state
        self.app.state.fast_mode = False
        self.app.state.set_provider(self._active_provider, self._mode)

        # Update widgets
        try:
            inp = self.query_one(InputFrame)
            inp.active_provider = self._active_provider
            inp.mode = self._mode
        except Exception:
            pass

        try:
            self.query_one(StatusBar).set_mode(
                self._mode,
                self._active_provider,
                self._current_model(),
            )
        except Exception:
            pass

        if previous_provider != self._active_provider:
            # Fire PROVIDER_SWITCH hook
            cli_app = getattr(self.app, "cli_app", None)
            if cli_app is not None:
                cli_app.hook_runner.emit(
                    HookEvent.PROVIDER_SWITCH,
                    HookContext(
                        event=HookEvent.PROVIDER_SWITCH.value,
                        provider=self._active_provider,
                        mode=self._mode,
                        metadata=(("previous_provider", previous_provider),),
                    ),
                )

            # Auto-branch on provider switch
            try:
                bs = self.app.get_branching_session()
                label = f"{previous_provider}->{self._active_provider}"
                bs.create_branch(label=label, provider=self._active_provider)
            except Exception:
                pass  # branching failure is non-fatal


    # ------------------------------------------------------------------
    # Exit
    # ------------------------------------------------------------------

    def action_exit_app(self) -> None:
        """Ctrl+C: interrupt a run, else clear a filled input, else confirm-exit.

        Mirrors Claude Code -- a first press interrupts an in-flight generation
        or clears typed input; only a second press on an empty input exits, so a
        stray Ctrl+C (or a terminal folding Ctrl+Shift+C into it) never quits.
        """
        if self._interrupt_active_run():
            self._disarm_exit()
            return

        inp = self._input_widget()
        if inp is not None and inp.text.strip():
            inp.load_text("")
            self._disarm_exit()
            return

        if not self._exit_armed:
            self._exit_armed = True
            self.flash_status(self._EXIT_HINT, self._EXIT_WINDOW)
            try:
                self._exit_timer = self.set_timer(self._EXIT_WINDOW, self._disarm_exit)
            except Exception:
                # No running loop (or scheduling failed): keep the arm, just
                # without an auto-expiry. The exit handler must never crash.
                self._exit_timer = None
            return

        self._disarm_exit()
        self._perform_exit()

    def _input_widget(self):
        """The prompt Input widget, or None if it is not mounted."""
        try:
            return self.query_one("#main_input", ChatTextArea)
        except Exception:
            return None

    def on_resize(self, event: events.Resize) -> None:
        """Re-fit the composer when the terminal resizes.

        Its row cap is half the viewport, but its own height is pinned by an
        inline style -- so a height-only resize (a tmux split, a window drag)
        changes the cap while delivering no Resize to the composer itself. Left
        alone, a tall composer keeps its old height and pushes its own top
        border off-screen.
        """
        del event
        composer = self._input_widget()
        if composer is not None:
            composer._refresh_size()

    def on_text_area_changed(self, event) -> None:
        """Keep the transcript pinned while the autocomplete menu opens/closes.

        The menu sits in the flow above the composer, so showing it shrinks the
        1fr transcript. Pinnedness is sampled before the layout pass applies,
        then re-asserted after it.
        """
        try:
            chat = self.query_one(ChatHistory)
        except Exception:
            return
        if self._should_follow_chat(chat):
            self.call_after_refresh(chat.scroll_end, animate=False)

    def on_chat_text_area_resized(self, event: ChatTextArea.Resized) -> None:
        """Keep the transcript pinned to the bottom when the composer grows.

        Only re-anchor if it was already at the bottom: the delta tells us how
        far max_scroll_y just moved, so a user who deliberately scrolled back
        is left where they are.
        """
        try:
            chat = self.query_one(ChatHistory)
        except Exception:
            return
        slack = max(0, event.delta) + 1
        if chat.scroll_offset.y >= chat.max_scroll_y - slack:
            self.call_after_refresh(chat.scroll_end, animate=False)

    def _disarm_exit(self) -> None:
        """Cancel a pending second-press-to-exit."""
        self._exit_armed = False
        if self._exit_timer is not None:
            self._exit_timer.stop()
            self._exit_timer = None

    def flash_status(self, message: str, timeout: float = 1.5) -> None:
        """Show a brief, unobtrusive note in the bottom-right status corner."""
        try:
            self.query_one(StatusBar).flash(message, timeout)
        except Exception:
            pass

    def _perform_exit(self) -> None:
        from .exit import ExitScreen

        active_run = self._active_run
        if active_run is not None:
            reason = "cancelled because Cascade is exiting"
            active_run.cancel(reason)
            active_run.finish(RunOutcome.CANCELLED, error=reason)
            self._active_run = None
            try:
                self.workers.cancel_all()
            except Exception:
                pass

        if not self._exit_hook_fired:
            cli_app = getattr(self.app, "cli_app", None)
            if cli_app is not None:
                session_id = (
                    self.app._db_session["id"]
                    if getattr(self.app, "_db_session", None) is not None
                    else self.app.state.session_id
                )
                cli_app.hook_runner.emit(
                    HookEvent.ON_EXIT,
                    HookContext(
                        event=HookEvent.ON_EXIT.value,
                        provider=self._active_provider,
                        mode=self._mode,
                        session_id=session_id,
                        metadata=(("messages", str(self.app.state.message_count)),),
                    ),
                )
            self._exit_hook_fired = True

        elapsed = self.app.state.elapsed
        minutes = int(elapsed) // 60
        seconds = int(elapsed) % 60
        uptime = f"{minutes:02d}:{seconds:02d}"

        db_session = getattr(self.app, "_db_session", None)
        ledger_session_id = (
            db_session["id"] if isinstance(db_session, dict) else self.app.state.session_id
        )
        try:
            runs = self.app.run_ledger.list_runs(
                session_id=ledger_session_id,
                limit=100,
            )
        except Exception:
            runs = []
        route_counts: dict[str, int] = {}
        worktree = ""
        apply_command = ""
        for run in reversed(runs):
            route = str(run.get("workflow") or "")
            if route and route != "routing":
                route_counts[route] = route_counts.get(route, 0) + 1
            candidate = str(run.get("worktree_path") or "")
            if candidate and Path(candidate).exists():
                worktree = candidate
                apply_command = f"/apply {str(run.get('id') or '')[:8]}"
        routes = " · ".join(
            f"{count} {name}" for name, count in route_counts.items()
        )
        receipt_usage = {
            name: dict(values) for name, values in self.app.state.provider_usage.items()
        }
        for name, values in receipt_usage.items():
            if values.get("model"):
                continue
            provider = self._providers.get(name)
            values["model"] = str(
                getattr(getattr(provider, "config", None), "model", "") or ""
            )

        # One row per (lane, model): a session that ran two models through one
        # gateway is two participants, and one row named after whichever spoke
        # last was a caption on the wrong picture.
        receipt_rows = self.app.state.usage_rows()
        for row in receipt_rows:
            if row.get("model"):
                continue
            provider = self._providers.get(str(row.get("lane") or ""))
            row["model"] = str(
                getattr(getattr(provider, "config", None), "model", "") or ""
            )

        self.app.push_screen(ExitScreen(
            session_id=self.app.state.session_id,
            uptime=uptime,
            messages_sent=self.app.state.message_count,
            messages_received=self.app.state.response_count,
            tokens=dict(self.app.state.provider_tokens),
            usage=receipt_usage,
            rows=receipt_rows or None,
            routes=routes,
            worktree=worktree,
            apply_command=apply_command,
        ))

    def action_escape(self) -> None:
        """Esc interrupts a running generation (like Claude Code). Idle, it
        closes whatever is open above the composer -- the mode strip, the
        command menu -- and leaves focus where typing goes. It used to move
        focus to the transcript instead, so the next keystrokes went nowhere
        until Tab; the transcript scrolls from PgUp/PgDn (priority bindings,
        so they work from the composer) and from the wheel.

        Dismissing the strip *discards* the staged mode. Every other key
        commits it; Escape is the one that backs out.
        """
        if self._active_run is not None:
            self._interrupt_active_run()
            return
        self._cancel_pending_mode()
        try:
            self.query_one(AutocompleteDropdown).hide()
        except Exception:
            pass
        try:
            self.query_one("#main_input").focus()
        except Exception:
            pass

    def action_scroll_up(self) -> None:
        try:
            self.query_one(ChatHistory).scroll_page_up(animate=False)
        except Exception:
            pass

    def action_scroll_down(self) -> None:
        try:
            self.query_one(ChatHistory).scroll_page_down(animate=False)
        except Exception:
            pass

    def action_scroll_home(self) -> None:
        try:
            self.query_one(ChatHistory).scroll_home(animate=False)
        except Exception:
            pass

    def action_scroll_end(self) -> None:
        try:
            self.query_one(ChatHistory).scroll_end(animate=False)
        except Exception:
            pass

    def on_mouse_scroll_up(self, event: events.MouseScrollUp) -> None:
        try:
            self.query_one(ChatHistory).scroll_relative(y=-6, animate=False, force=True)
            event.stop()
            event.prevent_default()
        except Exception:
            pass

    def on_mouse_scroll_down(self, event: events.MouseScrollDown) -> None:
        try:
            self.query_one(ChatHistory).scroll_relative(y=6, animate=False, force=True)
            event.stop()
            event.prevent_default()
        except Exception:
            pass

    def _set_input_locked(self, locked: bool) -> None:
        # Type-ahead: the composer stays editable during generation so the
        # next prompt can be drafted/queued. On unlock (turn end) refocus it
        # and drain any queued prompt.
        try:
            inp = self.query_one("#main_input", ChatTextArea)
            inp.disabled = False
            if not locked:
                inp.focus()
        except Exception:
            pass
        if not locked and self._queued_prompts:
            # Defer: the terminal callback that unlocked us clears _active_run
            # only after it returns, so drain on the next cycle when idle.
            self.call_later(self._drain_prompt_queue)

    def _drain_prompt_queue(self) -> None:
        """Dispatch the oldest queued prompt when fully idle."""
        if self._is_busy() or not self._queued_prompts:
            return
        prompt = self._queued_prompts.popleft()
        self._refresh_queue_preview()
        self._dispatch_prompt(prompt)

    def _refresh_queue_preview(self) -> None:
        """Mirror the type-ahead deque into its preview widget."""
        try:
            preview = self.query_one(QueuePreview)
        except Exception:
            return
        preview.refresh_queue(list(self._queued_prompts))

    def _pull_queued_prompt(self) -> "str | None":
        """Worker-thread pull for the tool loop.

        Hands over the oldest queued prompt so a follow-up the user typed
        mid-turn lands at the next tool-call boundary (codex-style) instead of
        only after the whole turn. ``deque.popleft`` is atomic under the GIL;
        the UI reflection is marshaled to the app thread. Only the OpenAI-family
        loop consults this today; other providers fall back to the drain on
        completion, so a queued prompt is never lost either way.
        """
        if not self._queued_prompts:
            return None
        # A slash command must run through the CommandHandler at the completion
        # drain (which dispatches it properly), never be injected into the model
        # as literal chat text. If the head is a command, inject nothing this
        # round and leave the whole queue for _drain_prompt_queue -- preserving
        # order and keeping behavior identical across provider families.
        if self._cmd_handler and self._cmd_handler.is_command(self._queued_prompts[0]):
            return None
        try:
            prompt = self._queued_prompts.popleft()
        except IndexError:
            return None
        self.app.call_from_thread(self._reflect_injected_prompt, prompt)
        return prompt

    def _reflect_injected_prompt(self, prompt: str) -> None:
        """App thread: record + show an injected prompt as a real user turn."""
        self.app.state.add_message("you", prompt)
        self.app.record_message("user", prompt)
        try:
            chat = self.query_one(ChatHistory)
            chat.mount(MessageWidget(
                "you",
                summarize_user_prompt(prompt),
                timestamp=time.strftime("%H:%M"),
            ))
            self._scroll_chat_end(chat, force=True)
        except Exception:
            pass
        self._refresh_queue_preview()

    def on_queue_preview_retract_requested(
        self, event: QueuePreview.RetractRequested,
    ) -> None:
        """Drop a queued prompt the user clicked, before it is dispatched."""
        event.stop()
        if 0 <= event.index < len(self._queued_prompts):
            del self._queued_prompts[event.index]
            self._refresh_queue_preview()
            self.app.notify("Retracted a queued prompt.")

    @staticmethod
    def _should_follow_chat(chat: ChatHistory, threshold: float = 2.0) -> bool:
        try:
            return (chat.max_scroll_y - chat.scroll_y) <= threshold
        except Exception:
            return True

    def _scroll_chat_end(self, chat: ChatHistory, force: bool = False) -> None:
        if force or self._should_follow_chat(chat):
            chat.scroll_end(animate=False)

    def _start_activity_poll(self, provider) -> None:
        self._stop_activity_poll()
        self._activity_provider = provider
        self._last_seen_activity = None
        if provider is None:
            return

        def _tick() -> None:
            if self._thinking is None or self._activity_provider is None:
                return
            activity = getattr(self._activity_provider, "last_activity", None)
            if activity and activity != self._last_seen_activity:
                self._last_seen_activity = activity
                self._on_stream_activity(activity)

        self._activity_timer = self.set_interval(0.2, _tick)

    def _stop_activity_poll(self) -> None:
        if self._activity_timer is not None:
            self._activity_timer.stop()
            self._activity_timer = None
        self._activity_provider = None
        self._last_seen_activity = None
