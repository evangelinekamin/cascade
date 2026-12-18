"""Slash command parsing and dispatch for the Cascade TUI.

Commands post state messages rather than manipulating widgets directly.
"""

import datetime
import json
import re
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from .context.cost_source import format_ledger_cost
from .models import DEFAULT_MODELS, FAST_MODELS, display_name
from .theme import MODES, PALETTE, PROVIDER_TINT, WORK_MODES, normalize_work_mode

if TYPE_CHECKING:
    from .swarm.scoring import Leaderboard


def _solve_token_lines(result) -> list[str]:
    """Token/cost summary lines, attributed per provider on an escalation.

    A /solve that escalates runs on two providers; lumping all tokens under
    the base provider (and labeling the cost "OpenRouter") mis-attributed the
    escalation model's usage -- e.g. millions of claude tokens shown as
    deepseek. This breaks it out, and only shows a metered cost for providers
    that actually reported one (a subscription-proxied model reports none).
    """
    by_prov = tuple(getattr(result, "tokens_by_provider", ()) or ())
    costs = dict(getattr(result, "cost_by_provider", ()) or ())
    lines: list[str] = []
    if len(by_prov) > 1:
        lines.append("Tokens by provider:")
        for prov, tin, tout in by_prov:
            c = costs.get(prov, 0.0)
            tail = f" · {c:.6f} credits" if c else " · (no metered cost, e.g. subscription)"
            lines.append(f"  {prov}: {tin:,} in / {tout:,} out{tail}")
        lines.append(f"Total: {result.input_tokens:,} in / {result.output_tokens:,} out")
        return lines
    # Single provider: flat line, cost labeled by the provider (not hardcoded).
    lines.append(f"Tokens: {result.input_tokens:,} in / {result.output_tokens:,} out")
    cost = float(getattr(result, "cost", 0.0) or 0.0)
    if cost:
        label = by_prov[0][0] if by_prov else (getattr(result, "provider", "") or "provider")
        lines.append(f"{label} cost: {cost:.6f} credits")
    return lines


def _stored_clock(msg: dict) -> str:
    """The HH:MM a stored message was written at, or "" if unrecoverable.

    A restored row must carry its OWN clock. Where the stored value cannot be
    read the margin shows nothing, which is honest; the current wall time
    would be a fabricated fact about a week-old message.
    """
    when = _parse_iso_timestamp(msg.get("timestamp"))
    return time.strftime("%H:%M", time.localtime(when)) if when else ""


def _parse_iso_timestamp(value) -> "float | None":
    """Epoch seconds for a stored ISO-8601 message timestamp, else None.

    None lets add_message fall back to the current time (older rows or
    unparseable values simply lose timeline fidelity, never crash).
    """
    if not isinstance(value, str) or not value:
        return None
    try:
        return datetime.datetime.fromisoformat(value).timestamp()
    except (ValueError, TypeError):
        return None


def _unknown_command_line(name: str) -> str:
    """The answer to a mistyped command: what missed, and what was probably meant.

    A dead end that only says "unknown" leaves the reader to guess whether the
    command exists under another spelling; naming the nearest registered one
    turns the miss into a correction (WCAG SC 3.2.4, consistent identification).
    """
    from difflib import get_close_matches

    nearest = get_close_matches(name.lower(), list(_COMMANDS_BY_NAME), n=1, cutoff=0.6)
    suggestion = f" · nearest: /{nearest[0]}" if nearest else ""
    return f"unknown command /{name}{suggestion} · /help lists commands"


def result_action_lines(
    worktree_path: str,
    ref: str = "",
    *,
    appliable: bool = False,
    run_id: str = "",
) -> list[str]:
    """The rows a finished lane offers: "review:" displays, "land:" writes.

    One idea carried four labels here, and the loudest of them offered review
    and apply together on a git diff -- a command that can only ever display,
    so the row that read as the way to land work was the one that never landed
    any (IBM Carbon action labels pp.68-70). The wording is not restated here:
    the swarm lanes and these slash lanes print the same two rows because they
    are built by the same function, which is the only way two formatters stay
    one vocabulary.
    """
    from .swarm.events import apply_command, landing_lines

    land = apply_command(run_id) if (appliable or run_id) else ""
    return landing_lines(worktree_path, ref, land)


# The keys, written down. Every binding carries a description Textual would
# render in a footer, Cascade has no footer, and the composer's own hint
# disappears under 80 columns -- so a chord registered only in the source is a
# control nobody can find (Universal Principles, Recognition over Recall p.17;
# Norman p.37). Each line says what the key DOES here: ctrl+x ctrl+k cancels
# the run rather than killing a line of text, and a hint that borrowed the
# readline meaning would be the same lie as an exit screen promising a close.
_KEYS_BLOCK = """

Keys:
  esc stop · ctrl+c clear then exit · shift+tab mode
  shift+enter newline · up history · pgup/pgdn scroll
  ctrl+x ctrl+k cancel the run · ctrl+x ctrl+e export · ctrl+x ctrl+h hooks"""


@dataclass(frozen=True)
class CommandDef:
    """Definition of a slash command for autocomplete."""
    name: str
    usage: str
    description: str


@dataclass
class ProgressHandle:
    """Command progress indicator plus its title-spinner source.

    ``docked`` marks the shared bottom-anchored RunPanel, which is
    start()/stop()ed rather than mounted/removed, so a long /solve spinner
    stays pinned above the input instead of scrolling off the transcript.
    """

    indicator: object | None
    title_source: str | None
    provider: str
    docked: bool = False


# Canonical list of available commands (used by autocomplete and /help)
COMMANDS: tuple[CommandDef, ...] = (
    CommandDef("exit", "/exit", "Exit cascade"),
    CommandDef("rewind", "/rewind [turn]", "List pre-turn snapshots, or restore one"),
    CommandDef("quit", "/quit", "Exit cascade"),
    CommandDef("cascade", "/cascade", "Toggle the orchestrator and its workers"),
    CommandDef("fast", "/fast", "Toggle fast model for current provider"),
    CommandDef("ultrafast", "/ultrafast", "Switch to the ultrafast model (step-3.7-flash via openrouter)"),
    CommandDef("model", "/model [list|pick|set|name|reset]", "Search models or switch the active provider"),
    CommandDef("mode", "/mode <name>", "Switch workflow (general, cascade, goal)"),
    CommandDef("mode-provider", "/mode-provider <mode> <provider>", "Assign a provider to a mode"),
    CommandDef("mode-model", "/mode-model <mode> <model|reset>", "Set or clear a mode-specific model"),
    CommandDef("providers", "/providers", "List available providers"),
    CommandDef("agent", "/agent <name> <prompt>", "Run a named agent"),
    CommandDef("agents", "/agents", "List available agents"),
    CommandDef("workflow", "/workflow <name> <prompt>", "Run a named workflow"),
    CommandDef("verify", "/verify", "Run lint/test/build and summarize"),
    CommandDef("review", "/review [ref]", "Code review of uncommitted changes"),
    CommandDef("checkpoint", "/checkpoint <label>", "Test-gated git commit"),
    CommandDef("shannon", "/shannon <url>", "Launch Shannon pentesting"),
    CommandDef("init", "/init [type]", "Initialize .cascade/ project config"),
    CommandDef("index", "/index [status]", "Build the semantic search index for this directory"),
    CommandDef("upload", "/upload [stop|status]", "Start drag-and-drop upload server"),
    CommandDef("image", "/image <path-or-url>", "Attach an image to send with your next message"),
    CommandDef("context", "/context [clear]", "Show or clear uploaded context"),
    CommandDef("status", "/status", "Show model, context, permissions, route, and last run"),
    CommandDef("doctor", "/doctor [refresh]", "Check provider CLIs and that each credential works"),
    CommandDef("login", "/login [provider]", "Sync provider auth from installed CLIs"),
    CommandDef("config", "/config reload", "Reload config from disk"),
    CommandDef("clear", "/clear [screen]", "Start a fresh conversation, or wipe only the display"),
    CommandDef("compact", "/compact", "Compact conversation memory now"),
    CommandDef("permissions", "/permissions [posture <p>]", "Permission posture + audit trail"),
    CommandDef("hooks", "/hooks", "Show registered hooks and recent outcomes"),
    CommandDef("history", "/history [limit]", "List this directory's recent sessions"),
    CommandDef("resume", "/resume [id]", "Resume a session (opens a picker if no id)"),
    CommandDef("export", "/export [id] [--json]", "Export messages and reproducible run receipts"),
    CommandDef("solve", "/solve <task>", "Code a task in an isolated worktree, verified by tests"),
    CommandDef("apply", "/apply", "Land the last passing /solve's changes on your working tree"),
    CommandDef("pipeline", "/pipeline <objective>", "Decompose a build into ordered steps, each verified by tests"),
    CommandDef("fanout", "/fanout <objective>", "Split into independent subtasks, build each verified in its own worktree, then merge"),
    CommandDef("log", "/log", "Scroll the last /solve's full activity + verified diff"),
    CommandDef(
        "compete",
        "/compete [--providers a,b | --models m1,m2] [--judge x] [--list] <task>",
        "Build a coding task across models/providers in worktrees; judge + keep the winner (--list keeps all + a manifest)",
    ),
    CommandDef(
        "compete-chat",
        "/compete-chat [--providers a,b] [--judge x] <prompt>",
        "Run a chat prompt across providers and pick a winner (no code changes)",
    ),
    CommandDef(
        "score",
        '/score <manifest-or-run-root>... [--verify "<cmd>"]',
        "Score a --list competition's worktrees into a ranked leaderboard",
    ),
    CommandDef("episodes", "/episodes", "Show episode history"),
    CommandDef("tree", "/tree", "Show session branch tree"),
    CommandDef("branch", "/branch [label]", "Create a branch at current point"),
    CommandDef("mark", "/mark [label]", "Insert a bookmark separator"),
    CommandDef("time", "/time", "Show current time"),
    CommandDef("help", "/help", "Show available commands"),
)

_COMMANDS_BY_NAME: dict[str, CommandDef] = {c.name: c for c in COMMANDS}

# The normal interface is ordinary language plus a small set of memorable
# controls. The complete registry remains available for explicit power-user
# overrides and `/help all`. The order is the completion order: what a session
# reaches for most often is offered first, and exit is deliberately last so a
# stray Tab on a bare "/" never lands on it.
_EVERYDAY_COMMANDS: tuple[str, ...] = (
    "status",
    "model",
    "mode",
    "resume",
    "history",
    "compact",
    "apply",
    "help",
    "fast",
    "image",
    "context",
    "login",
    "doctor",
    "export",
    "init",
    "exit",
)

_PROGRESS_DETAIL_RE = re.compile(r"^\[(?P<provider>[^\]]+)\]\s*(?P<message>.*)$")

# Provider that /ultrafast jumps to. The concrete model slug lives in that
# provider's fast_model config, so ultrafast rides the existing fast-model
# plumbing rather than hardcoding a model here.
_ULTRAFAST_PROVIDER = "openrouter"


def get_matching_commands(prefix: str) -> list[CommandDef]:
    """Autocomplete the intentionally small everyday command surface."""
    prefix = prefix.lower()
    return [
        _COMMANDS_BY_NAME[name]
        for name in _EVERYDAY_COMMANDS
        if name.startswith(prefix)
    ]


def is_known_command(name: str) -> bool:
    """True when *name* is exactly a registered command, everyday or advanced.

    "Still partial" is decided against the full registry, not the everyday
    list: /log is complete even though only /login is ever offered, and /mode
    is complete even though /model is a match. Dispatch lowercases, so this
    does too.
    """
    return name.lower() in _COMMANDS_BY_NAME


def live_mode_bindings(cli_app) -> dict[str, dict[str, str]]:
    """The mode table as this session actually runs it.

    ``MODES`` is frozen at import from repo defaults; the user's config rebinds
    modes underneath it (the bug class of commit ff5a15b). Every surface that
    names a mode's provider or model reads the live binding through here, so
    none can show a default the run will not use. With no core behind the UI
    -- unit tests, the render sweep -- the static table is the truth.
    """
    config = getattr(cli_app, "config", None)
    if config is None:
        return MODES
    return {
        mode: _live_binding(config, mode, default) for mode, default in MODES.items()
    }


def _live_binding(config, mode: str, default: dict[str, str]) -> dict[str, str]:
    """One mode's live pair, each half falling back to the static one.

    The isinstance guards are what keep a stand-in config (a MagicMock answers
    every call with a MagicMock) from leaking non-strings into a render.
    """
    provider = config.get_mode_provider(mode)
    if not isinstance(provider, str) or not provider:
        provider = default["provider"]
    model = config.get_model_for(provider, mode, fast=False)
    if not isinstance(model, str) or not model:
        model = default["model"]
    return {"provider": provider, "model": model}


class CommandHandler:
    """Parses and dispatches slash commands from user input."""

    # Above this many competitors a single judge comparing every diff is
    # unreliable, so /compete instead keeps all worktrees and reports the raw
    # per-model data for external review.
    _COMPETE_JUDGE_MAX = 6

    def __init__(self, app) -> None:
        self.app = app
        self._shannon = None
        self._upload_server = None
        # Full activity + diff of the most recent /solve, shown by /log.
        self._last_solve_log: list[str] = []
        self._last_solve_title = ""
        # The most recent passing /solve's re-appliable patch, landed by /apply,
        # with the objective it was for -- /apply names the object before it
        # touches the tree, and an unnamed patch cannot be confirmed.
        self._last_solve_patch: str = ""
        self._last_solve_changed: tuple[str, ...] = ()
        self._last_solve_objective: str = ""
        # Cascade runs produced in THIS session. Bare /apply only reaches for a
        # run it watched happen; an older one has to be named by id, so a run
        # from a different day can never land by accident.
        self._session_run_ids: tuple[str, ...] = ()
        # What the last bare /apply named. A second bare /apply on the same
        # object lands it; a different object re-names instead of landing.
        self._apply_armed: tuple = ()
        # Count of long-running lane workers (/solve, /pipeline, ...) in flight,
        # so the composer's type-ahead gate knows the session is busy and
        # queues a chat prompt instead of cancelling the lane's worker.
        self._active_lane_workers = 0

    def is_command(self, text: str) -> bool:
        return text.startswith("/")

    def is_busy(self) -> bool:
        """True while a long-running lane worker (/solve, ...) is in flight."""
        return self._active_lane_workers > 0

    @contextmanager
    def _lane_worker(self):
        """Mark a long-running lane worker active for the type-ahead gate."""
        self._active_lane_workers += 1
        try:
            yield
        finally:
            self._active_lane_workers = max(0, self._active_lane_workers - 1)

    def _make_run_context(self, objective: str, workflow: str, provider: str):
        """A ledgered RunContext for a slash lane, or None if unavailable.

        Gives /pipeline and /fanout the same crash-recovery trace as the
        chat lane. The command worker owns the terminal finish().
        """
        try:
            from .swarm.lifecycle import RunContext

            session = getattr(self.app, "_db_session", None)
            return RunContext(
                objective=objective,
                workflow=workflow,
                provider=provider or "",
                session_id=session["id"] if session else "",
                ledger=getattr(self.app, "run_ledger", None),
            )
        except Exception:
            return None

    def _launch_lane(self, worker, screen, *, exclusive: bool = True) -> None:
        """Run *worker* on a thread, tracked so is_busy() reflects the lane.

        A chat prompt submitted while a lane runs is then queued by the
        composer's type-ahead gate instead of dispatching a chat turn whose
        exclusive worker would cancel this lane.
        """
        def _tracked() -> None:
            with self._lane_worker():
                worker()

        screen.run_worker(_tracked, thread=True, exclusive=exclusive)

    def handle(self, text: str) -> bool:
        """Handle the command. Returns True if it was a command."""
        if not self.is_command(text):
            return False

        parts = text.split()
        cmd = parts[0][1:].lower()
        args = parts[1:]

        handler = {
            "exit": self._cmd_exit,
            "quit": self._cmd_exit,
            "cascade": self._cmd_cascade,
            "fast": self._cmd_fast,
            "ultrafast": self._cmd_ultrafast,
            "model": self._cmd_model,
            "mode": self._cmd_mode,
            "mode-provider": self._cmd_mode_provider,
            "mode-model": self._cmd_mode_model,
            "help": self._cmd_help,
            "providers": self._cmd_providers,
            "agent": self._cmd_agent,
            "agents": self._cmd_agents,
            "workflow": self._cmd_workflow,
            "verify": self._cmd_verify,
            "review": self._cmd_review,
            "checkpoint": self._cmd_checkpoint,
            "shannon": self._cmd_shannon,
            "init": self._cmd_init,
            "index": self._cmd_index,
            "upload": self._cmd_upload,
            "image": self._cmd_image,
            "context": self._cmd_context,
            "status": self._cmd_status,
            "doctor": self._cmd_doctor,
            "login": self._cmd_login,
            "config": self._cmd_config,
            "clear": self._cmd_clear,
            "compact": self._cmd_compact,
            "permissions": self._cmd_permissions,
            "hooks": self._cmd_hooks,
            "history": self._cmd_history,
            "rewind": self._cmd_rewind,
            "resume": self._cmd_resume,
            "export": self._cmd_export,
            "solve": self._cmd_solve,
            "apply": self._cmd_apply,
            "pipeline": self._cmd_pipeline,
            "fanout": self._cmd_fanout,
            "log": self._cmd_log,
            "compete": self._cmd_compete_code,       # it obviously competes on code
            "compete-code": self._cmd_compete_code,  # alias / muscle memory
            "compete-chat": self._cmd_compete,       # the no-code chat competition
            "score": self._cmd_score,
            "episodes": self._cmd_episodes,
            "tree": self._cmd_tree,
            "branch": self._cmd_branch,
            "mark": self._cmd_mark,
            "time": self._cmd_time,
        }.get(cmd)

        if handler:
            handler(args)
        else:
            self._post_system(_unknown_command_line(cmd))

        return True

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _post_system(self, text: str, *, force_scroll: bool = True) -> None:
        """Answer in the transcript, falling back to a toast only if there is none.

        Everything that answers a typed command comes through here: an answer
        that vanishes after five seconds cannot be re-read, and the same class
        of message arriving on two channels is what taught a reader to watch
        both (Pickering, Inclusive Components pp.58-62). The toast survives for
        hosts that have no transcript at all -- a stand-in app in a test, an
        early boot -- where it is the only channel there is.
        """
        try:
            from .widgets.message import ChatHistory, MessageWidget
            chat = self.app.screen.query_one(ChatHistory)
            if not isinstance(chat, ChatHistory):
                raise TypeError("no transcript is mounted")
            chat.mount(MessageWidget("system", text))
            screen = getattr(self.app, "screen", None)
            if screen is not None and hasattr(screen, "_scroll_chat_end"):
                screen._scroll_chat_end(chat, force=force_scroll)
            else:
                chat.scroll_end(animate=False)
        except Exception:
            self.app.notify(text)

    def _mount_progress_indicator(self, label: str):
        """Attach a live spinner row for long-running slash commands."""
        provider = getattr(getattr(self.app, "state", None), "active_provider", "gemini")
        title_source = f"command:{id(self)}:{datetime.datetime.now().timestamp()}"
        starter = getattr(self.app, "start_title_activity", None)
        if callable(starter):
            try:
                starter(title_source, provider, label)
            except Exception:
                title_source = None
        # Prefer the shared bottom-anchored RunPanel so progress does
        # not scroll off during a long command; fall back to an inline row.
        docked = self._docked_indicator()
        if docked is not None:
            try:
                docked.start(provider, label)
                return ProgressHandle(
                    indicator=docked, title_source=title_source,
                    provider=provider, docked=True,
                )
            except Exception:
                pass
        try:
            from .widgets.message import ChatHistory, ThinkingIndicator

            chat = self.app.screen.query_one(ChatHistory)
            indicator = ThinkingIndicator(provider=provider, label=label)
            chat.mount(indicator)
            screen = getattr(self.app, "screen", None)
            if screen is not None and hasattr(screen, "_scroll_chat_end"):
                screen._scroll_chat_end(chat, force=True)
            else:
                chat.scroll_end(animate=False)
            return ProgressHandle(indicator=indicator, title_source=title_source, provider=provider)
        except Exception:
            return ProgressHandle(indicator=None, title_source=title_source, provider=provider)

    def _docked_indicator(self):
        """The screen's persistent RunPanel, if one is mounted."""
        indicator = getattr(getattr(self.app, "screen", None), "_thinking", None)
        if indicator is not None and hasattr(indicator, "start") and hasattr(indicator, "stop"):
            return indicator
        return None

    def _set_progress_indicator_label(self, handle, label: str) -> None:
        """Safely update a long-running command spinner label."""
        if handle is None:
            return
        updater = getattr(handle, "set_label", None)
        if not callable(updater):
            updater = getattr(getattr(handle, "indicator", None), "set_label", None)
        if callable(updater):
            try:
                updater(label)
            except Exception:
                pass
        activity_updater = getattr(self.app, "update_title_activity", None)
        if callable(activity_updater) and getattr(handle, "title_source", None):
            try:
                activity_updater(handle.title_source, label, getattr(handle, "provider", None))
            except Exception:
                pass

    def _clear_progress_indicator(self, handle) -> None:
        """Remove a live spinner row if it was mounted."""
        if handle is None:
            return
        stopper = getattr(self.app, "stop_title_activity", None)
        title_source = getattr(handle, "title_source", None)
        if callable(stopper) and title_source:
            try:
                stopper(title_source)
            except Exception:
                pass
        try:
            indicator = getattr(handle, "indicator", None)
            if getattr(handle, "docked", False):
                # The docked RunPanel is persistent: collapse it, do not
                # unmount it.
                stop = getattr(indicator, "stop", None)
                if callable(stop):
                    stop()
                return
            remover = getattr(handle, "remove", None)
            if not callable(remover):
                remover = getattr(indicator, "remove", None)
            if callable(remover):
                remover()
        except Exception:
            pass

    @staticmethod
    def _format_progress_label(
        providers: list[str],
        provider_states: dict[str, str],
        judge_status: str = "",
    ) -> str:
        """Render a compact one-line status summary for multi-provider commands."""
        parts = [
            f"{provider} {provider_states.get(provider, 'queued')}"
            for provider in providers
        ]
        if judge_status:
            parts.append(judge_status)
        return " | ".join(parts)

    @staticmethod
    def _update_progress_states(
        stage: str,
        detail: str,
        provider_states: dict[str, str],
        judge_provider: str | None = None,
    ) -> str:
        """Apply an on_progress event to the provider-state summary."""
        if stage == "judging":
            return f"judge {judge_provider or 'running'}"

        match = _PROGRESS_DETAIL_RE.match(detail or "")
        if not match:
            return ""

        provider = match.group("provider").strip().lower()
        message = match.group("message").strip().lower()

        if stage == "workspace":
            provider_states[provider] = "prepared"
        elif stage == "competing":
            provider_states[provider] = "running"
        elif stage == "result":
            if message.startswith("done"):
                provider_states[provider] = "done"
            elif message.startswith("failed"):
                provider_states[provider] = "failed"
            else:
                provider_states[provider] = message or "done"

        return ""

    def _record_history_message(self, role: str, content: str, token_count: int = 0) -> None:
        """Persist a message to history when the app exposes record_message()."""
        recorder = getattr(self.app, "record_message", None)
        if not callable(recorder):
            return
        try:
            recorder(role, content, token_count=token_count)
        except TypeError:
            recorder(role, content, token_count)
        except Exception:
            pass

    def _seed_session_title(self, title: str) -> None:
        """Set a session title for slash-command-only sessions when needed."""
        session = getattr(self.app, "_db_session", None)
        db = getattr(self.app, "db", None)
        if not session or session.get("title") or db is None:
            return
        short = title[:60]
        try:
            db.update_session_title(session["id"], short)
            session["title"] = short
        except Exception:
            pass

    def _record_command_line(self, command_line: str, title: str | None = None) -> None:
        """Persist the slash command invocation as a user message."""
        self._record_history_message("user", command_line)
        if title:
            self._seed_session_title(title)

    @staticmethod
    def _history_provider_for_message(message: dict, session_provider: str) -> str:
        """Resolve the provider label for a persisted history message."""
        stored_role = str(message.get("role", "assistant"))
        if stored_role == "assistant":
            return str(message.get("metadata", {}).get("provider") or session_provider or "assistant")
        return stored_role

    @classmethod
    def _state_role_for_history_message(cls, message: dict, session_provider: str) -> str:
        """Map a persisted history role onto the in-memory chat role."""
        stored_role = str(message.get("role", "assistant"))
        if stored_role == "user":
            return "you"
        if stored_role == "assistant":
            return cls._history_provider_for_message(message, session_provider)
        return stored_role

    @staticmethod
    def _configured_providers(cli_app) -> list[str]:
        """Return configured providers from the live CLI app."""
        return list(getattr(cli_app, "providers", {}).keys())

    @staticmethod
    def _mode_for_provider(cli_app, provider: str) -> str:
        """Return the default mode associated with a provider."""
        if cli_app is not None and hasattr(cli_app, "config"):
            mode_name = cli_app.config.get_default_mode_for_provider(provider)
            if isinstance(mode_name, str) and mode_name in MODES:
                return mode_name
        for mode_name, mode_cfg in MODES.items():
            if mode_cfg.get("provider") == provider:
                return mode_name
        return "build"

    @staticmethod
    def _mode_provider(cli_app, mode_name: str) -> str:
        """Return the configured provider for a mode."""
        if cli_app is not None and hasattr(cli_app, "config"):
            provider_name = cli_app.config.get_mode_provider(mode_name)
            if isinstance(provider_name, str) and provider_name in PROVIDER_TINT:
                return provider_name
        return MODES.get(mode_name, {}).get("provider", "kimi")

    @classmethod
    def _available_modes(cls, cli_app) -> tuple[str, ...]:
        """Return modes available with the currently configured providers."""
        configured = cls._configured_providers(cli_app)
        if cli_app is not None and hasattr(cli_app, "config"):
            modes = cli_app.config.get_available_modes(configured)
            if isinstance(modes, tuple) and all(isinstance(mode, str) for mode in modes):
                return tuple(mode for mode in modes if mode in MODES)
        from .theme import get_available_modes
        return get_available_modes(configured)

    @staticmethod
    def _apply_provider_model(app, provider_name: str, mode_name: str, *, fast: bool = False) -> str:
        """Sync a provider object's active model from config and return the chosen model."""
        cli_app = getattr(app, "cli_app", None)
        if cli_app is None:
            return ""
        prov = cli_app.providers.get(provider_name)
        if prov is None:
            return ""
        model = cli_app.config.get_model_for(
            provider_name, None if mode_name in WORK_MODES else mode_name, fast=fast,
        )
        if isinstance(model, str) and model:
            prov.config.model = model
        return model or str(getattr(getattr(prov, "config", None), "model", "") or "")

    def _set_active_mode_and_provider(self, provider_name: str, mode_name: str, *, fast: bool = False) -> None:
        """Apply provider/mode selection to state, widgets, and model config."""
        self._apply_provider_model(self.app, provider_name, mode_name, fast=fast)
        self.app.state.set_provider(provider_name, mode_name)
        self.app.state.fast_mode = fast
        try:
            screen = self.app.screen
            screen._active_provider = provider_name
            screen._mode = mode_name
            inp = screen.query_one("InputFrame")
            inp.active_provider = provider_name
            inp.mode = mode_name
            inp.set_cascade(mode_name == "cascade")
            screen._restore_committed_mode_view()
        except Exception:
            pass
        try:
            from .widgets.header import ProviderGhostTable
            self.app.screen.query_one(ProviderGhostTable).set_active(provider_name)
            self.app.screen.query_one(ProviderGhostTable).refresh()
        except Exception:
            pass
        return None

    @staticmethod
    def _parse_compete_args(
        args: list[str],
    ) -> tuple[list[str] | None, list[str] | None, str | None, bool, str | None]:
        """Parse optional --providers / --models / --judge / --list flags.

        --providers a,b competes those configured providers (one model each).
        --models m1,m2 competes several OpenRouter model ids through the one
        openrouter provider/key. --judge x picks the judge. --list forces list
        mode -- keep every worktree and write a manifest, no judge -- even for a
        small heat. Returns (providers, models, judge, list_mode, objective), or
        all-None/False on a malformed flag.
        """
        fail = (None, None, None, False, None)
        providers: list[str] | None = None
        models: list[str] | None = None
        judge: str | None = None
        list_mode = False
        index = 0

        def _list(raw: str, lower: bool) -> list[str]:
            items = [(x.strip().lower() if lower else x.strip()) for x in raw.split(",")]
            return [x for x in items if x]

        while index < len(args):
            token = args[index]
            # A flag takes its value from "--flag=v" or the next token.
            key, _, inline = token.partition("=")
            if key == "--list":  # valueless boolean flag
                list_mode = True
                index += 1
                continue
            if key in ("--providers", "--models", "--judge"):
                if inline:
                    value = inline
                    index += 1
                else:
                    index += 1
                    if index >= len(args):
                        return fail
                    value = args[index]
                    index += 1
                if key == "--providers":
                    providers = _list(value, lower=True) or None
                    if providers is None:
                        return fail
                elif key == "--models":
                    models = _list(value, lower=False) or None
                    if models is None:
                        return fail
                else:
                    judge = value.strip().lower() or None
                    if judge is None:
                        return fail
                continue
            break

        objective = " ".join(args[index:]).strip()
        if not objective:
            return fail
        return providers, models, judge, list_mode, objective

    def _resolve_compete_request(
        self,
        args: list[str],
        command_name: str,
        label: str,
    ):
        providers_arg, models_arg, judge_arg, list_mode, objective = self._parse_compete_args(args)
        if objective is None:
            self._post_system(
                f"Usage: /{command_name} [--providers a,b | --models m1,m2] "
                f"[--judge x] [--list] <task description>"
            )
            return None

        cli_app = getattr(self.app, "cli_app", None)
        if cli_app is None:
            self._post_system(f"{label} requires CLI app.")
            return None
        available = list(cli_app.providers.keys())

        # --models competes several OpenRouter model ids through the ONE openrouter
        # provider/key -- the shape needed to A/B bulk models. Each becomes a clone
        # labelled by a filesystem-safe form of its id.
        if models_arg:
            built = self._build_model_overrides(cli_app, models_arg, label)
            if built is None:
                return None
            selected, overrides = built
        else:
            overrides = {}
            if len(available) < 2:
                self._post_system(
                    f"{label} needs 2+ providers (or use --models). Have: {available}. "
                    f"Use /login to add more."
                )
                return None
            selected = providers_arg or available
            deduped: list[str] = []
            for provider_name in selected:
                if provider_name not in deduped:
                    deduped.append(provider_name)
            selected = deduped
            invalid = [p for p in selected if p not in cli_app.providers]
            if invalid:
                self._post_system(
                    f"{label} provider(s) not found: {', '.join(invalid)}. "
                    f"Available: {', '.join(available)}"
                )
                return None
            if len(selected) < 2:
                self._post_system(
                    f"{label} needs 2+ selected providers. Selected: {', '.join(selected)}"
                )
                return None

        if judge_arg and judge_arg not in cli_app.providers:
            self._post_system(
                f"{label} judge '{judge_arg}' not found. Available: {', '.join(available)}"
            )
            return None

        return cli_app, selected, judge_arg, objective, overrides, list_mode

    def _build_model_overrides(self, cli_app, models: list[str], label: str):
        """Clone the openrouter provider once per model id (single-key model A/B).

        Returns (labels, overrides) -- labels are filesystem-safe competitor names,
        overrides maps each to a provider clone running that model -- or None
        (after posting why) on failure.
        """
        import re
        from dataclasses import replace

        base = cli_app.providers.get("openrouter")
        if base is None:
            self._post_system(
                f"{label} --models runs through the 'openrouter' provider, which "
                f"isn't configured. Add it with /login."
            )
            return None
        # Each model routes to ITS OWN best endpoints, not the base provider's
        # pinned order: drop the inherited provider order and window so every
        # clone's live metadata fetch ranks that model's hosts on its own merits
        # (unquantized, cheap-per-cached-token, fast). Other preferences
        # (require_parameters, allow_fallbacks) carry through.
        base_prefs = dict(base.config.provider_preferences or {})
        base_prefs.pop("order", None)
        labels: list[str] = []
        overrides: dict = {}
        seen_models: set[str] = set()
        for model in models:
            if model in seen_models:
                continue  # exact-duplicate id typed twice -- dedup silently
            seen_models.add(model)
            safe = re.sub(r"[^A-Za-z0-9._-]+", "-", model).strip("-") or "model"
            # Distinct ids can normalize to the same filesystem-safe label; keep
            # every requested model as its own competitor rather than dropping one.
            if safe in overrides:
                base_safe, suffix = safe, 2
                while safe in overrides:
                    safe = f"{base_safe}-{suffix}"
                    suffix += 1
            try:
                clone = type(base)(
                    replace(
                        base.config,
                        model=model,
                        context_window=None,
                        provider_preferences=dict(base_prefs) or None,
                        # A benchmark competitor must run as itself or FAIL -- never
                        # silently retry on the default fallback model (which would
                        # be scored under the requested model's name). Pinning the
                        # fallback to the model itself disables the swap.
                        fallback_model=model,
                    )
                )
                clone.hook_runner = getattr(base, "hook_runner", None)
                clone.permission_engine = getattr(base, "permission_engine", None)
            except Exception as exc:
                self._post_system(f"{label} could not set up model '{model}': {exc}")
                return None
            labels.append(safe)
            overrides[safe] = clone
        if len(labels) < 2:
            self._post_system(f"{label} --models needs 2+ distinct models.")
            return None
        return labels, overrides

    @staticmethod
    def _diff_summary(diff_stat: str, changed_files: list[str]) -> str:
        """Return a short one-line diff summary for competition output."""
        lines = [line.strip() for line in diff_stat.splitlines() if line.strip()]
        if lines:
            return lines[-1]
        file_count = len(changed_files)
        if file_count == 1:
            return "1 file changed"
        if file_count > 1:
            return f"{file_count} files changed"
        return "no diff"

    def _get_shannon(self):
        """Lazy-init Shannon integration via entry point discovery."""
        if self._shannon is None:
            from .integrations import get_integration
            cls = get_integration("shannon")
            if cls is None:
                return None
            cli_app = getattr(self.app, "cli_app", None)
            cfg = {}
            if cli_app:
                cfg = cli_app.config.get_integrations_config().get("shannon", {})
            self._shannon = cls(
                config_path=cfg.get("path", ""),
                print_fn=self._post_system,
            )
        return self._shannon

    # ------------------------------------------------------------------
    # Commands
    # ------------------------------------------------------------------

    def _cmd_exit(self, args: list[str]) -> None:
        """A typed /exit exits. The press-again guard belongs to ctrl+c alone.

        action_exit_app is that guard: a first press on an empty composer only
        arms a second one, and the composer is always empty by the time a
        command runs -- so routing /exit through it never exited, it showed the
        "press ctrl+c again" hint. The screen's exit routine cancels any active
        run itself before the receipt goes up.
        """
        screen = getattr(self.app, "screen", None)
        perform = getattr(screen, "_perform_exit", None)
        if callable(perform):
            perform()
        else:
            self.app.exit()

    def _cmd_cascade(self, args: list[str]) -> None:
        """Toggle cascade mode, and say plainly what changed.

        Deliberately a toggle with no arguments and no inference. A run costs
        several times a chat turn, so entering one is the user's decision; the
        alternative -- guessing from the prompt that this one deserves a swarm --
        gets it wrong in the expensive direction.
        """
        from .swarm.roles import describe_roles
        from .theme import CASCADE_MODE

        cli_app = getattr(self.app, "cli_app", None)
        if cli_app is None:
            self._post_system("No app available")
            return

        state = self.app.state
        if args and args[0] == "replay":
            self._cascade_replay(args[1:])
            return
        turning_on = state.mode != CASCADE_MODE
        previous = normalize_work_mode(state.mode_before_cascade or "general")
        target = CASCADE_MODE if turning_on else previous
        self.app.screen._apply_mode(target)
        if turning_on:
            roles = "\n".join(f"  {line}" for line in describe_roles(cli_app.config))
            self._post_system(f"cascade mode ON -- plan with your orchestrator.\n{roles}")
        else:
            self._post_system(f"cascade mode OFF -- back to {target}.")

    def _cascade_replay(self, args: list[str]) -> None:
        """Queue a previously saved plan, so the next prompt runs it directly.

        The orchestrator is skipped entirely. Planning is the expensive half of
        a cascade, and a run that died on a harness bug should not have to buy
        the same plan twice.
        """
        from .swarm.plan_session import session_from_file
        from .swarm.plan_store import latest_plan, saved_plans

        if args and args[0] == "list":
            plans = saved_plans()
            if not plans:
                self._post_system("No saved plans yet.")
                return
            listing = "\n".join(f"  {path}" for path in plans[:10])
            self._post_system(f"Saved plans, newest first:\n{listing}")
            return

        path = args[0] if args else latest_plan()
        if not path:
            self._post_system(
                "No saved plan to replay. Plans are saved automatically when "
                "the orchestrator launches one."
            )
            return

        session = session_from_file(path)
        if session.request.error:
            self._post_system(f"Cannot replay that plan: {session.request.error}")
            return

        state = self.app.state
        state.pending_plan_path = session.saved_path
        if state.mode != "cascade":
            self._cmd_cascade([])
        plan = session.request.plan
        self._post_system(
            f"Queued {len(plan)} task(s) from {session.saved_path}.\n"
            "Send any message to launch them -- no orchestrator, nothing spent "
            "on planning."
        )

    def _cmd_fast(self, args: list[str]) -> None:
        cli_app = getattr(self.app, "cli_app", None)
        if cli_app is None:
            self._post_system("No app available")
            return

        provider_name = self.app.state.active_provider
        prov = cli_app.providers.get(provider_name)
        if prov is None:
            self._post_system(f"Provider '{provider_name}' not active")
            return

        provider_data = cli_app.config.data.get("providers", {}).get(provider_name, {})
        fast_model = str(provider_data.get("fast_model", "") or "").strip()

        if not fast_model:
            self._post_system(f"No fast_model configured for {provider_name}")
            return

        # Toggle
        state = self.app.state
        if state.fast_mode:
            label = self._apply_provider_model(
                self.app,
                provider_name,
                state.mode,
                fast=False,
            )
            state.fast_mode = False
        else:
            label = self._apply_provider_model(
                self.app,
                provider_name,
                state.mode,
                fast=True,
            ) or fast_model
            state.fast_mode = True

        # Update ghost table to show new model
        try:
            from .widgets.header import ProviderGhostTable
            self.app.screen.query_one(ProviderGhostTable).refresh()
        except Exception:
            pass

        mode_label = "fast" if state.fast_mode else "default"
        self._post_system(f"{provider_name}: {label} ({mode_label})")

    def _cmd_model(self, args: list[str]) -> None:
        """Browse configured lanes, show bindings, or select a model by ID."""
        from textual.app import App

        cli_app = getattr(self.app, "cli_app", None)
        providers = getattr(cli_app, "providers", {})
        configured = self._configured_providers(cli_app)
        name = args[0].lower() if args else ""
        interactive = isinstance(self.app, App) and self.app.is_running
        if name == "list" or (not name and not interactive):
            self._post_system(self._model_ledger_text(cli_app))
            return
        if name in {"", "pick"}:
            if not interactive:
                self._post_system(self._model_ledger_text(cli_app))
                return
            scope = args[1].lower() if len(args) == 2 else None
            if len(args) > 2 or (scope is not None and scope not in providers):
                self._post_system(f"Usage: /model pick [provider] · providers: {', '.join(configured)}")
                return
            if not configured:
                self._post_system("No configured providers available")
                return
            from .screens.model_picker import ModelPickerScreen

            lanes = {scope: providers[scope]} if scope else dict(providers)

            def select(choice):
                if choice is None:
                    return
                if getattr(cli_app, "providers", {}).get(choice.provider) is not lanes[choice.provider]:
                    self._post_system("Provider changed while the picker was open. Reopen /model.")
                    return
                self._set_active_model(cli_app, choice.model, provider_name=choice.provider)

            self.app.push_screen(ModelPickerScreen(
                lanes, self.app.state.active_provider, live_mode_bindings(cli_app),
                cascade_mode=self.app.state.mode == "cascade",
            ), select)
            return
        if name == "set":
            if len(args) not in (2, 3):
                self._post_system("Usage: /model set [provider] <model-id>")
                return
            provider_name = args[1].lower() if len(args) == 3 else None
            if provider_name is not None and provider_name not in providers:
                self._post_system(f"Provider '{provider_name}' is not configured. Available: {', '.join(configured)}")
                return
            self._set_active_model(cli_app, args[-1], provider_name=provider_name)
            return
        raw = args[0]
        if name == "reset":
            mode_name = self.app.state.mode
            provider_name = (self.app.state.active_provider if mode_name in WORK_MODES
                             else self._mode_provider(cli_app, mode_name))
            if configured and provider_name not in configured:
                available_modes = self._available_modes(cli_app)
                if not available_modes:
                    self._post_system("No configured providers available")
                    return
                mode_name = available_modes[0]
                provider_name = self._mode_provider(cli_app, mode_name)
            self._set_active_mode_and_provider(provider_name, mode_name, fast=False)
            self._post_system(f"Provider reset to {provider_name} for {mode_name} mode")
            return
        lanes = configured or list(PROVIDER_TINT)
        if name in lanes:
            mode_name = self.app.state.mode
            if mode_name not in WORK_MODES:
                mode_name = self._mode_for_provider(cli_app, name)
            self._set_active_mode_and_provider(name, mode_name, fast=False)
            self._post_system(f"Switched to {name} ({mode_name} mode)")
            return
        if name in PROVIDER_TINT:
            # A lane that exists but carries no credentials: the answer is
            # about configuration, not about spelling.
            self._post_system(
                f"Provider '{name}' is not configured. Available: {', '.join(configured)}"
            )
            return
        if self._looks_like_model_id(raw, cli_app):
            self._set_active_model(cli_app, raw)
            return
        self._post_system(
            f"no provider or model named '{raw}'"
            f" · providers: {', '.join(lanes)}"
            f" · a model id names the model for the active provider"
            f" (/model {DEFAULT_MODELS.get('openrouter', 'vendor/model-id')})"
        )

    def _model_ledger_text(self, cli_app) -> str:
        """Show the selected model and persistent mode bindings."""
        from .swarm.roles import format_participant_line

        state = self.app.state
        provider_name = str(getattr(state, "active_provider", "") or "")
        mode_name = str(getattr(state, "mode", "") or "")
        lines = [
            "Model:",
            "  " + format_participant_line(
                "active",
                self._provider_model(cli_app, provider_name),
                provider_name or "no provider",
                source=f"mode:{mode_name}" if mode_name else "",
            ),
        ]
        active = getattr(cli_app, "providers", {}).get(provider_name) if cli_app else None
        catalog = getattr(active, "last_acp_models", [])
        if isinstance(catalog, list) and catalog:
            lines.append("  Antigravity account models:")
            lines.extend("    " + m["modelId"] for m in catalog if isinstance(m, dict) and m.get("modelId"))
        lines.append("  modes")
        for mode, binding in live_mode_bindings(cli_app).items():
            lines.append("  " + format_participant_line(
                mode, binding["model"], binding["provider"],
            ))
        lines.append(
            "  /model pick [provider] opens the picker"
            " · /model set [provider] <model-id> switches"
            " · /mode-model <mode> <model-id> rebinds a mode"
        )
        return "\n".join(lines)

    @staticmethod
    def _provider_model(cli_app, provider_name: str) -> str:
        """The model a lane is set to right now, or "" when there is no lane."""
        prov = getattr(cli_app, "providers", {}).get(provider_name) if cli_app else None
        return str(getattr(getattr(prov, "config", None), "model", "") or "")

    @staticmethod
    def _looks_like_model_id(candidate: str, cli_app) -> bool:
        """True when *candidate* can only be meant as a model, not a lane.

        A routed id ("vendor/model") is unmistakable in shape, though not
        checked against any catalogue -- gateways route ids this install has
        never heard of, so a whitelist here would reject working models.
        Anything else has to be a model this install already knows, because
        accepting free-form words as model ids would take a plain typo for an
        instruction.
        """
        if "/" in candidate:
            return True
        known = {
            *DEFAULT_MODELS.values(),
            *FAST_MODELS.values(),
            *(binding["model"] for binding in live_mode_bindings(cli_app).values()),
        }
        for prov in getattr(cli_app, "providers", {}).values() if cli_app else ():
            model = getattr(getattr(prov, "config", None), "model", "")
            if isinstance(model, str) and model:
                known.add(model)
            catalog = getattr(prov, "last_acp_models", [])
            if isinstance(catalog, list):
                known.update(m["modelId"] for m in catalog if isinstance(m, dict) and m.get("modelId"))
        return candidate in known

    def _set_active_model(self, cli_app, model: str, *, provider_name: str | None = None) -> None:
        """Select an exact model ID for the session."""
        state = self.app.state
        active = str(getattr(state, "active_provider", "") or "")
        provider_name = provider_name or active
        prov = getattr(cli_app, "providers", {}).get(provider_name) if cli_app else None
        if prov is None or getattr(prov, "config", None) is None:
            self._post_system(f"no active provider to run '{model}' · /model <provider> first")
            return
        if provider_name != active:
            mode_name = state.mode
            if mode_name not in WORK_MODES:
                mode_name = self._mode_for_provider(cli_app, provider_name)
            self._set_active_mode_and_provider(provider_name, mode_name, fast=False)
        prov.config.model = model
        state.fast_mode = False
        if state.mode == "cascade":
            # The status bar shows the orchestrator while Cascade is active.
            try:
                from .widgets.header import ProviderGhostTable

                self.app.screen.query_one(ProviderGhostTable).refresh()
            except Exception:
                pass
        else:
            self._refresh_model_chrome(provider_name, model)
        usage = "General / Goal model · " if state.mode == "cascade" else ""
        self._post_system(
            f"{usage}{provider_name}: {display_name(model)}"
            f" · {model}"
            " · until the next provider or model switch"
        )

    def _refresh_model_chrome(self, provider_name: str, model: str) -> None:
        """Point the always-visible readouts at the pair that will run next."""
        try:
            from .widgets.status_bar import StatusBar

            self.app.screen.query_one(StatusBar).set_mode(
                self.app.state.mode, provider_name, model,
            )
        except Exception:
            pass
        try:
            from .widgets.header import ProviderGhostTable

            self.app.screen.query_one(ProviderGhostTable).refresh()
        except Exception:
            pass

    def _cmd_ultrafast(self, args: list[str]) -> None:
        """Switch to the ultrafast model for quick, speed-over-quality one-shots.

        Reuses the provider-switch plumbing: jumps to the ultrafast provider
        (openrouter) with its fast_model (step-3.7-flash) engaged -- a
        speed-over-quality one-shot mode that still caches well.
        """
        provider_name = _ULTRAFAST_PROVIDER
        cli_app = getattr(self.app, "cli_app", None)
        configured = self._configured_providers(cli_app)
        if configured and provider_name not in configured:
            self._post_system(
                f"Provider '{provider_name}' is not configured. "
                f"Available: {', '.join(configured)}"
            )
            return
        mode_name = self.app.state.mode
        if mode_name not in WORK_MODES:
            mode_name = self._mode_for_provider(cli_app, provider_name)
        self._set_active_mode_and_provider(provider_name, mode_name, fast=True)
        model = ""
        if cli_app is not None and hasattr(cli_app, "config"):
            model = cli_app.config.get_model_for(provider_name, mode_name, fast=True)
        self._post_system(f"Ultrafast: {model or provider_name} ({mode_name} mode)")

    def _cmd_mode(self, args: list[str]) -> None:
        if not args:
            self._post_system("Usage: /mode general|cascade|goal")
            return
        mode_name = normalize_work_mode(args[0].lower())
        cli_app = getattr(self.app, "cli_app", None)
        if mode_name in WORK_MODES:
            self.app.screen._apply_mode(mode_name)
            self._post_system(f"Switched to {mode_name} mode")
            return
        configured = self._configured_providers(cli_app)
        available_modes = self._available_modes(cli_app)
        if mode_name not in MODES:
            self._post_system(f"Mode '{mode_name}' not found. Available: {', '.join(available_modes)}")
            return
        provider = self._mode_provider(cli_app, mode_name)
        if configured and provider not in configured:
            self._post_system(
                f"Mode '{mode_name}' is unavailable because provider '{provider}' is not configured. "
                f"Available modes: {', '.join(available_modes)}"
            )
            return
        self._set_active_mode_and_provider(provider, mode_name, fast=False)
        self._post_system(f"Switched to {mode_name} mode")

    def _cmd_mode_provider(self, args: list[str]) -> None:
        if len(args) != 2:
            self._post_system("Usage: /mode-provider <mode> <provider>")
            return
        mode_name = args[0].lower()
        provider_name = args[1].lower()
        if mode_name not in MODES:
            self._post_system(f"Mode '{mode_name}' not found. Available: {', '.join(MODES)}")
            return
        if provider_name not in PROVIDER_TINT:
            self._post_system(
                f"Provider '{provider_name}' not found. Available: {', '.join(PROVIDER_TINT)}"
            )
            return

        cli_app = getattr(self.app, "cli_app", None)
        if cli_app is None:
            self._post_system("No app available")
            return

        modes = cli_app.config.data.setdefault("modes", {})
        entry = modes.setdefault(mode_name, {})
        entry["provider"] = provider_name
        cli_app.config.save()

        if self.app.state.mode == mode_name:
            configured = self._configured_providers(cli_app)
            if configured and provider_name in configured:
                self._set_active_mode_and_provider(provider_name, mode_name, fast=False)
                self._post_system(f"{mode_name} mode now uses {provider_name}")
                return

        self._post_system(f"Saved {mode_name} provider: {provider_name}")

    def _cmd_mode_model(self, args: list[str]) -> None:
        if len(args) < 2:
            self._post_system("Usage: /mode-model <mode> <model|reset>")
            return
        mode_name = args[0].lower()
        if mode_name not in MODES:
            self._post_system(f"Mode '{mode_name}' not found. Available: {', '.join(MODES)}")
            return

        cli_app = getattr(self.app, "cli_app", None)
        if cli_app is None:
            self._post_system("No app available")
            return

        raw_model = " ".join(args[1:]).strip()
        modes = cli_app.config.data.setdefault("modes", {})
        entry = modes.setdefault(mode_name, {})
        if raw_model.lower() == "reset":
            entry["model"] = ""
            cli_app.config.save()
            provider_name = self._mode_provider(cli_app, mode_name)
            if self.app.state.mode == mode_name and self.app.state.active_provider == provider_name:
                self._set_active_mode_and_provider(provider_name, mode_name, fast=False)
            self._post_system(f"Cleared {mode_name} mode model override")
            return

        entry["model"] = raw_model
        cli_app.config.save()

        provider_name = self._mode_provider(cli_app, mode_name)
        if self.app.state.mode == mode_name and self.app.state.active_provider == provider_name:
            self._set_active_mode_and_provider(provider_name, mode_name, fast=False)
            self._post_system(f"{mode_name} mode now uses {raw_model}")
            return

        self._post_system(f"Saved {mode_name} mode model: {raw_model}")

    def _cmd_help(self, args: list[str]) -> None:
        show_all = bool(args and args[0].lower() in {"all", "advanced"})
        lines = []
        for c in COMMANDS:
            if c.name == "quit" or (not show_all and c.name not in _EVERYDAY_COMMANDS):
                continue
            lines.append(f"  {c.usage:<22s} {c.description}")
        intro = (
            "Just describe the outcome you want; Cascade automatically chooses "
            "chat, repository inspection, a verified solve, a sequential pipeline, "
            "or safe parallel fanout.\n\nEveryday commands:\n"
            if not show_all
            else "All commands (advanced workflows are optional overrides):\n"
        )
        suffix = "\n\nUse /help all for advanced/debug overrides." if not show_all else ""
        self._post_system(intro + "\n".join(lines) + _KEYS_BLOCK + suffix)

    def _provider_list_text(self, header: str = "Available providers:") -> str:
        """Every lane and the model it is set to, in the one column order.

        The same triple used to be written three ways -- "provider · model ·
        mode" in /status, "lane: model" here, "role model from-source" in
        /cascade -- so a reader had to re-learn the line on each screen
        (Universal Principles, Consistency pp.1996-1997). One formatter now.
        """
        from .swarm.roles import format_participant_line

        cli_app = getattr(self.app, "cli_app", None)
        if not (cli_app and cli_app.providers):
            return "No providers configured."
        lines = [
            "  " + format_participant_line(
                "active" if name == self.app.state.active_provider else "",
                str(getattr(getattr(prov, "config", None), "model", "") or ""),
                name,
            )
            for name, prov in cli_app.providers.items()
        ]
        return f"{header}\n" + "\n".join(lines)

    def _cmd_providers(self, args: list[str]) -> None:
        self._post_system(self._provider_list_text())

    # ------------------------------------------------------------------
    # Agent / Workflow commands
    # ------------------------------------------------------------------

    def _run_in_worker(self, fn, label: str = "agent") -> None:
        """Run *fn* in a worker thread and post the result as a system message.

        Uses the same ThinkingIndicator + StreamMessage pattern as
        _send_to_provider.
        """
        try:
            handle = self._mount_progress_indicator(label)
            title_source = handle.title_source

            def _worker():
                try:
                    result = fn()
                    self.app.call_from_thread(self._finish_worker, handle, result, title_source)
                except Exception as e:
                    self.app.call_from_thread(self._finish_worker, handle, f"Error: {e}", title_source)

            self.app.screen.run_worker(_worker, thread=True, exclusive=False)
        except Exception:
            # Fallback: run synchronously
            try:
                result = fn()
                self._post_system(result)
            except Exception as e:
                self._post_system(f"Error: {e}")

    def _finish_worker(self, handle, result: str, title_source: str | None = None) -> None:
        """Clear the progress indicator and post the result."""
        del title_source  # _clear_progress_indicator owns the title-source teardown
        self._clear_progress_indicator(handle)
        self._post_system(result)

    def _cmd_agent(self, args: list[str]) -> None:
        if len(args) < 2:
            self._post_system("Usage: /agent <name> <prompt>")
            return

        cli_app = getattr(self.app, "cli_app", None)
        if cli_app is None:
            self._post_system("No app available")
            return

        name = args[0]
        if name not in cli_app.agents:
            available = ", ".join(sorted(cli_app.agents)) or "(none)"
            self._post_system(f"Unknown agent '{name}'. Available: {available}")
            return

        prompt = " ".join(args[1:])
        agent = cli_app.agents[name]

        def _do():
            return cli_app._agent_runner.run(agent, prompt)

        self._run_in_worker(_do, label=f"agent:{name}")

    def _cmd_agents(self, args: list[str]) -> None:
        cli_app = getattr(self.app, "cli_app", None)
        if cli_app is None or not cli_app.agents:
            self._post_system("No agents configured. Add them to .cascade/agents.yaml")
            return

        lines = ["Available agents:"]
        for agent in cli_app.agents.values():
            lines.append(f"  {agent.to_summary()}")
        self._post_system("\n".join(lines))

    def _cmd_workflow(self, args: list[str]) -> None:
        if len(args) < 2:
            self._post_system("Usage: /workflow <name> <prompt>")
            return

        cli_app = getattr(self.app, "cli_app", None)
        if cli_app is None:
            self._post_system("No app available")
            return

        name = args[0]
        if name not in cli_app.workflows:
            available = ", ".join(sorted(cli_app.workflows)) or "(none)"
            self._post_system(f"Unknown workflow '{name}'. Available: {available}")
            return

        prompt = " ".join(args[1:])
        workflow = cli_app.workflows[name]

        def _do():
            return cli_app._workflow_runner.run(workflow, prompt)

        self._run_in_worker(_do, label=f"workflow:{name}")

    def _cmd_verify(self, args: list[str]) -> None:
        cli_app = getattr(self.app, "cli_app", None)
        if cli_app is None:
            self._post_system("No app available")
            return

        verify_config = cli_app.config.get_workflows_config().get("verify", {})

        def _do():
            from .agents.builtins import cmd_verify
            return cmd_verify(cli_app, verify_config, print_fn=None)

        self._run_in_worker(_do, label="verify")

    def _cmd_review(self, args: list[str]) -> None:
        cli_app = getattr(self.app, "cli_app", None)
        if cli_app is None:
            self._post_system("No app available")
            return

        base_ref = args[0] if args else ""

        def _do():
            from .agents.builtins import cmd_review
            return cmd_review(cli_app, base_ref=base_ref, print_fn=None)

        self._run_in_worker(_do, label="review")

    def _cmd_checkpoint(self, args: list[str]) -> None:
        cli_app = getattr(self.app, "cli_app", None)
        if cli_app is None:
            self._post_system("No app available")
            return

        label = " ".join(args) if args else "checkpoint"

        def _do():
            from .agents.builtins import cmd_checkpoint
            return cmd_checkpoint(cli_app, label=label, print_fn=None)

        self._run_in_worker(_do, label="checkpoint")

    def _cmd_shannon(self, args: list[str]) -> None:
        if not args:
            self._post_system(
                "Usage: /shannon <url> [repo] | /shannon logs [id] "
                "| /shannon workspaces | /shannon stop"
            )
            return

        shannon = self._get_shannon()
        if shannon is None:
            self._post_system(
                "Shannon integration not available. "
                "Install it with: pip install cascade-cli  (it registers via entry points)"
            )
            return
        subcmd = args[0].lower()

        if subcmd == "stop":
            shannon.cmd_stop()
        elif subcmd == "logs":
            wf_id = args[1] if len(args) > 1 else ""
            shannon.cmd_logs(wf_id)
        elif subcmd == "workspaces":
            shannon.cmd_workspaces()
        elif subcmd.startswith("http://") or subcmd.startswith("https://"):
            repo = args[1] if len(args) > 1 else ""
            shannon.cmd_start(subcmd, repo)
        else:
            self._post_system(f"Unknown shannon subcommand: {subcmd}")

    def _cmd_init(self, args: list[str]) -> None:
        from pathlib import Path
        from .agents.templates import detect_project_type
        from .agents.init import run_init

        project_dir = Path(".").resolve()

        # Check if .cascade/ already fully exists
        cascade_dir = project_dir / ".cascade"
        if cascade_dir.is_dir() and (cascade_dir / "agents.yaml").is_file():
            self._post_system(
                ".cascade/ already exists with agents.yaml. "
                "Use /config reload to pick up changes."
            )
            return

        project_type = args[0] if args else detect_project_type(project_dir)

        def _do():
            return run_init(project_dir, project_type)

        self._run_in_worker(_do, label="init")

    def _index_root(self) -> Path:
        """The directory /index and search_semantic agree to index."""
        return Path(self._current_cwd() or Path.cwd()).expanduser().resolve()

    def _cmd_index(self, args: list[str]) -> None:
        """Build or refresh the semantic search index for this directory.

        Indexing is an explicit command rather than something search_semantic
        triggers on first use: the embedding pass over a repo costs real money
        (this one measured at $0.138 for 1.15M tokens), and a tool that spends
        it as a side effect of a chat turn is one the user cannot budget for.
        Re-running is cheap -- unchanged files are content-hash cached and cost
        nothing.
        """
        from .context.semantic_index import (
            OpenRouterEmbedder,
            build_index,
            index_path_for,
            load_numpy,
            openrouter_key,
        )

        root = self._index_root()
        if args and args[0] == "status":
            db_path = index_path_for(root)
            state = "built" if db_path.is_file() else "not built"
            self._post_system(f"Semantic index for {root}: {state}\n{db_path}")
            return
        if load_numpy() is None:
            self._post_system(
                "Semantic indexing needs numpy: pip install 'cascade-cli[semantic]'"
            )
            return
        api_key = openrouter_key()
        if not api_key:
            self._post_system(
                "Semantic indexing needs an enabled OpenRouter provider with an API key."
            )
            return

        def _do():
            stats = build_index(root, embedder=OpenRouterEmbedder(api_key=api_key))
            cost = stats["cost"]
            billed = (
                f"{cost:.4f} credits ({stats['cost_source']})"
                if cost is not None
                else "cost not reported"
            )
            return (
                f"Indexed {root}\n"
                f"{stats['files_reindexed']} file(s) embedded, "
                f"{stats['files_unchanged']} unchanged, "
                f"{stats['chunks_embedded']} chunk(s) · {billed}\n"
                f"{stats['db']}"
            )

        self._post_system(
            f"Building the semantic index for {root}. Unchanged files are free; "
            "new ones cost a few cents in embeddings."
        )
        self._run_in_worker(_do, label="index")

    def _cmd_upload(self, args: list[str]) -> None:
        cli_app = getattr(self.app, "cli_app", None)
        if cli_app is None:
            self._post_system("No app available")
            return

        ctx = cli_app.context_builder

        # /upload stop
        if args and args[0].lower() == "stop":
            if self._upload_server and self._upload_server.running:
                self._upload_server.stop()
                self._post_system("Upload server stopped.")
            else:
                self._post_system("Upload server is not running.")
            return

        # /upload status
        if args and args[0].lower() == "status":
            running = self._upload_server and self._upload_server.running
            status = "running" if running else "stopped"
            self._post_system(
                f"Upload server: {status}\n"
                f"Sources: {ctx.source_count}\n"
                f"Tokens: ~{ctx.token_estimate}"
            )
            return

        # /upload [--host H] [--port P]
        if self._upload_server and self._upload_server.running:
            url = f"http://{self._upload_server.host}:{self._upload_server.port}"
            self._post_system(f"Upload server already running at {url}")
            return

        try:
            from .web.server import FileUploaderServer
        except ImportError:
            self._post_system(
                "Web dependencies not installed. Run: pip install cascade-cli[web]"
            )
            return

        # Loopback by default: unauthenticated endpoint. /upload --host
        # 0.0.0.0 exposes it on the LAN deliberately (e.g. phone uploads).
        host = "127.0.0.1"
        port = 9222
        for i, p in enumerate(args):
            if p == "--host" and i + 1 < len(args):
                host = args[i + 1]
            elif p == "--port" and i + 1 < len(args):
                try:
                    port = int(args[i + 1])
                except ValueError:
                    pass

        self._upload_server = FileUploaderServer(ctx, host=host, port=port)
        url = self._upload_server.start()
        self._post_system(f"Upload server started at {url}")

    def _cmd_image(self, args: list[str]) -> None:
        """Queue an image (local path or http(s) url) for the next message.

        Validates the reference cheaply here (extension/scheme, existence,
        size) and guards the active lane: a lane that cannot see images (a
        text-only model, or a subscription CLI proxy that flattens the turn to
        text) drops the attachment with a visible notice rather than sending it
        as silent text-only. The bytes are resolved later, at the wire seam.
        """
        import mimetypes
        from urllib.parse import urlparse

        from .providers._image_parts import IMAGE_EXTENSIONS, MAX_IMAGE_BYTES
        from .models import lane_supports_vision

        arg = " ".join(args).strip()
        if not arg:
            self._post_system("Usage: /image <path-or-url>")
            return

        if arg.startswith(("http://", "https://")):
            parsed = urlparse(arg)
            if parsed.scheme not in ("http", "https") or not parsed.hostname:
                self._post_system(f"Not a valid http(s) image url: {arg}")
                return
            mime = mimetypes.guess_type(parsed.path)[0] or "image/png"
            ref = {"kind": "url", "ref": arg, "mime": mime}
            name = parsed.path.rsplit("/", 1)[-1] or parsed.hostname
        else:
            path = Path(arg).expanduser()
            if path.suffix.lower() not in IMAGE_EXTENSIONS:
                allowed = ", ".join(sorted(IMAGE_EXTENSIONS))
                self._post_system(
                    f"'{arg}' is not a recognized image (expected one of: {allowed})."
                )
                return
            if not path.is_file():
                self._post_system(f"Image not found: {arg}")
                return
            size = path.stat().st_size
            if size > MAX_IMAGE_BYTES:
                self._post_system(
                    f"Image too large ({size:,} bytes; max {MAX_IMAGE_BYTES:,})."
                )
                return
            mime = mimetypes.guess_type(str(path))[0] or "image/png"
            ref = {"kind": "path", "ref": str(path.resolve()), "mime": mime}
            name = path.name

        cli_app = getattr(self.app, "cli_app", None)
        prov = (
            cli_app.providers.get(self.app.state.active_provider)
            if cli_app else None
        )
        if not lane_supports_vision(prov):
            self._post_system(
                "This lane can't see images -- switch to an API-key vision lane "
                "(claude, gemini, or a gpt-5 model). Not attached."
            )
            return

        self.app.state.pending_images.append(ref)
        self._post_system(f"Attached {name} -- will be sent with your next message.")

    def _context_occupancy_lines(self, cli_app) -> list[str]:
        """Window-occupancy breakdown, reconciled to the budget authority."""
        from .context.budget import (
            cliff_governs, compact_threshold, warn_threshold, window_for,
        )

        state = self.app.state
        provider_name = state.active_provider
        from .providers.usage import Usage

        prov = cli_app.providers.get(provider_name) if cli_app else None
        model = prov.config.model if prov else ""
        model = model if isinstance(model, str) else ""
        configured = prov.config.context_window if prov else None
        configured = configured if isinstance(configured, int) else None
        window = window_for(provider_name, model, configured)
        cliff = getattr(prov.config, "effective_price_cliff", None) if prov else None
        cliff = cliff if isinstance(cliff, int) else None
        threshold = compact_threshold(window, cliff=cliff)
        # Coerce state fields: tests (and partial apps) mock state wholesale.
        anchor = state.context_anchor
        anchor = anchor if isinstance(anchor, Usage) else None
        compactions = state.compaction_count
        compactions = compactions if isinstance(compactions, int) else 0
        episodes = state.episodes if isinstance(state.episodes, list) else []
        summary = state.compaction_summary
        summary = summary if isinstance(summary, str) else ""

        lines = [f"Context window ({provider_name} · {model or 'unknown model'}):"]
        if anchor is None:
            lines.append("  occupancy: unknown (no response yet"
                         + (" since compaction" if compactions else "")
                         + ")")
        else:
            pct = min(anchor.total * 100 // threshold, 999) if threshold else 0
            lines.append(
                f"  occupancy: {anchor.total:,} tok ({pct}% of the"
                f" {threshold:,}-tok compaction threshold)"
            )
            lines.append(
                f"    last round: in {anchor.input:,}"
                f" · cache read {anchor.cache_read:,}"
                f" · cache write {anchor.cache_write:,}"
                f" · out {anchor.output:,}"
            )
        lines.append(
            f"  window: {window:,} tok"
            f" · warn at {warn_threshold(window, cliff=cliff):,}"
            f" · compact at {threshold:,}"
        )
        if cliff:
            governs = cliff_governs(window, cliff=cliff)
            lines.append(
                f"  price cliff: {cliff:,} tok"
                + (" (compacting below it)" if governs
                   else " (above the window threshold -- inert)")
            )
        live = sum(1 for ep in episodes if ep.source == "live")
        lines.append(
            f"  compactions: {compactions}"
            f" · episodes: {len(episodes)}"
            f" ({live} live · {len(episodes) - live} carried)"
        )
        if summary:
            lines.append(
                f"  summary: {len(summary):,} chars carried forward"
            )
        return lines

    def _cmd_context(self, args: list[str]) -> None:
        cli_app = getattr(self.app, "cli_app", None)
        if cli_app is None:
            self._post_system("No app available")
            return

        ctx = cli_app.context_builder

        # /context clear
        if args and args[0].lower() == "clear":
            ctx.clear()
            self._post_system("Context cleared.")
            return

        occupancy = self._context_occupancy_lines(cli_app)

        # /context -- show occupancy + uploaded sources
        sources = ctx.list_sources()
        if not sources:
            self._post_system(
                "\n".join(occupancy) + "\n\nNo uploaded context sources."
            )
            return

        lines = occupancy + ["", f"Context sources ({ctx.source_count}, ~{ctx.token_estimate} tokens):"]
        for s in sources:
            lines.append(f"  [{s['type']}] {s['label']} ({s['size']} chars)")
        self._post_system("\n".join(lines))

    def _cmd_status(self, args: list[str]) -> None:
        """One compact answer for the state users otherwise hunt across commands."""
        from .swarm.lifecycle import describe_participants
        from .swarm.roles import format_participant_line

        del args
        cli_app = getattr(self.app, "cli_app", None)
        state = self.app.state
        provider_name = str(getattr(state, "active_provider", "") or "")
        prov = cli_app.providers.get(provider_name) if cli_app else None
        model = str(getattr(getattr(prov, "config", None), "model", "") or "")
        mode = str(getattr(state, "mode", "") or "unknown")
        if mode == "cascade" and cli_app is not None:
            provider_name = cli_app.config.get_mode_provider("plan")
            model = cli_app.config.get_model_for(provider_name, "plan")
        lines = [
            "Status:",
            "  " + format_participant_line(
                "active", model, provider_name or "no provider",
                source=f"mode:{mode}",
            ),
        ]
        if cli_app is not None:
            try:
                lines.extend(self._context_occupancy_lines(cli_app)[1:3])
            except Exception:
                pass
            engine = getattr(cli_app, "permission_engine", None)
            if engine is not None:
                lines.append(
                    f"  permissions: {engine.posture} · popup-free"
                    f" · {engine.total_denials} denied"
                )

        screen = getattr(self.app, "screen", None)
        decision = getattr(screen, "_last_route_decision", None)
        if decision is not None:
            lines.append("  " + format_participant_line(
                "router",
                str(decision.router_model or ""),
                str(decision.router_provider or ""),
                note=f"{decision.workflow.value} ({decision.confidence:.0%})",
            ))
            lines.append(f"    why: {decision.reason}")
            if decision.history_hint:
                lines.append(f"    history tie-breaker: {decision.history_hint}")

        ledger = getattr(self.app, "run_ledger", None)
        if ledger is not None:
            session = getattr(self.app, "_db_session", None)
            session_id = session.get("id", "") if isinstance(session, dict) else ""
            try:
                runs = ledger.list_runs(
                    session_id=session_id if session_id else None, limit=1
                )
            except Exception:
                runs = []
            if runs:
                run = runs[0]
                # Cache reads are most of the volume on a warm chain and bill
                # at a fraction of fresh input, so the split is shown, not
                # folded away. An estimated cost is marked as one.
                cached = int(run.get("cache_read") or 0)
                cache_note = f" ({cached:,} cached)" if cached else ""
                lines.append(
                    f"  last run: {run['status']} · {run['workflow']}"
                    f" · {run['input_tokens'] + run['output_tokens']:,} tok"
                    f"{cache_note}"
                    f" · cost {format_ledger_cost(run['cost'], run.get('cost_estimated', 0.0))}"
                )
                crew = describe_participants(
                    (run.get("metadata") or {}).get("participants") or []
                )
                if crew:
                    lines.append(f"    ran: {crew}")
                if run.get("worktree_path"):
                    lines.append(f"    worktree: {run['worktree_path']}")
                    receipt = Path(run["worktree_path"]).parent / "goal-results" / "best.json"
                    if receipt.is_file():
                        lines.append(f"    saved benchmark winner: {receipt}")
                if run.get("error"):
                    lines.append(f"    error: {run['error']}")
        self._post_system("\n".join(lines))

    def _cmd_doctor(self, args: list[str]) -> None:
        cli_app = getattr(self.app, "cli_app", None)
        if cli_app is None:
            self._post_system("No Cascade core is available.")
            return
        from .capabilities import format_doctor, run_doctor

        refresh = bool(args and args[0].lower() == "refresh")
        # Credential checks go over the network: keep them off the UI thread.
        self._run_in_worker(
            lambda: format_doctor(run_doctor(cli_app.config, refresh=refresh)),
            label="doctor",
        )

    def _cmd_login(self, args: list[str]) -> None:
        """Sync provider credentials from installed CLI tools."""
        cli_app = getattr(self.app, "cli_app", None)
        if cli_app is None:
            self._post_system("No app available")
            return

        from .auth import detect_claude, detect_codex, detect_gemini

        detectors = {
            "gemini": (
                detect_gemini,
                "Run `cascade-cli login gemini` to sign in through Antigravity ACP.",
            ),
            "claude": (detect_claude, "claude login"),
            "openai": (detect_codex, "Run `cascade-cli login openai` to sign in natively."),
        }

        if not args:
            lines = ["Auth status:"]
            for provider, (detect_fn, _hint) in detectors.items():
                if provider == "gemini":
                    config = cli_app.config.get_provider_config("gemini")
                    if config and config.auth_mode == "antigravity-acp":
                        from .providers._antigravity_acp import agent_home
                        saved = (agent_home(config) / "antigravity-acp/acp_token.json").is_file()
                        lines.append("  gemini: Antigravity ACP " + ("login saved" if saved else "sign-in required"))
                        continue
                cred = detect_fn()
                if cred:
                    label = cred.source
                    if cred.email:
                        label += f" ({cred.email})"
                    if cred.plan:
                        label += f" [{cred.plan}]"
                    lines.append(f"  {provider}: detected via {label}")
                else:
                    lines.append(f"  {provider}: not detected")
            lines.append("")
            lines.append("Use /login <provider> to sync detected CLI credentials.")
            self._post_system("\n".join(lines))
            return

        provider = args[0].lower()
        if provider not in detectors:
            self._post_system("Usage: /login <gemini|claude|openai>")
            return

        if provider == "gemini":
            self._post_system(
                "Run `cascade-cli login gemini` in a terminal for Google Antigravity sign-in, "
                "then `/config reload` here. Existing API-key configurations remain available."
            )
            return
        detect_fn, login_hint = detectors[provider]
        cred = detect_fn()
        if cred is None:
            self._post_system(
                f"No {provider} CLI credentials found. "
                f"{login_hint} Then retry /login {provider}."
            )
            return

        cli_app.config.apply_credential(provider, cred.token, overwrite=True)
        cli_app.config.save()

        # Reinitialize providers and prompt pipeline so changes apply immediately.
        cli_app._init_providers()
        cli_app.prompt_pipeline = cli_app._build_prompt_pipeline()

        try:
            from .widgets.header import ProviderGhostTable
            table = self.app.screen.query_one(ProviderGhostTable)
            table._providers = cli_app.providers
            table.refresh()
        except Exception:
            pass

        def _do() -> str:
            try:
                prov = cli_app.get_provider(provider)
            except Exception as e:
                return f"{provider} credential synced, but provider is unavailable: {e}"
            ok = prov.ping()
            if ok:
                return f"{provider} credential synced and verified."
            return (
                f"{provider} credential synced, but ping failed. "
                f"Re-run `{login_hint}` and try again."
            )

        self._run_in_worker(_do, label=f"login:{provider}")

    def _cmd_config(self, args: list[str]) -> None:
        if not args or args[0].lower() != "reload":
            self._post_system("Usage: /config reload")
            return

        cli_app = getattr(self.app, "cli_app", None)
        if cli_app is None:
            self._post_system("No app available")
            return

        # Re-read config from disk
        old_providers = set(cli_app.providers.keys())
        cli_app.config = type(cli_app.config)()
        if hasattr(cli_app, "memory_config") and hasattr(cli_app.config, "get_memory_config"):
            cli_app.memory_config = cli_app.config.get_memory_config()

        # Re-detect credentials and re-init providers.
        # _apply_detected_credentials mutates config and returns None.
        from .auth import detect_all
        cli_app.credentials = detect_all()
        cli_app._apply_detected_credentials()
        # Rebuild policy + hooks from the fresh config BEFORE provider init so
        # the trailing _wire_provider_hooks attaches both new objects.
        if hasattr(cli_app, "_build_permission_engine"):
            cli_app.permission_engine = cli_app._build_permission_engine()
        if hasattr(cli_app, "_build_hook_runner"):
            cli_app.hook_runner = cli_app._build_hook_runner()
        cli_app._init_providers()

        # Rebuild prompt pipeline
        cli_app.prompt_pipeline = cli_app._build_prompt_pipeline()

        new_providers = set(cli_app.providers.keys())
        added = new_providers - old_providers
        removed = old_providers - new_providers

        # Update provider token counters in state
        for name in new_providers:
            if name not in self.app.state.provider_tokens:
                self.app.state.provider_tokens[name] = 0

        # Refresh ghost table
        try:
            from .widgets.header import ProviderGhostTable
            table = self.app.screen.query_one(ProviderGhostTable)
            table._providers = cli_app.providers
            table.refresh()
        except Exception:
            pass

        parts = ["Config reloaded."]
        if added:
            parts.append(f"Added: {', '.join(sorted(added))}")
        if removed:
            parts.append(f"Removed: {', '.join(sorted(removed))}")
        parts.append(f"Active providers: {', '.join(sorted(new_providers))}")
        self._post_system("\n".join(parts))

    # ------------------------------------------------------------------
    # Clear / Compact
    # ------------------------------------------------------------------

    def _cmd_clear(self, args: list[str]) -> None:
        """Start a fresh conversation; "screen" wipes only the display.

        Everywhere else /clear resets the conversation, so a hand trained on
        that types it to STOP PAYING for the context it has accumulated
        (Universal Principles, Consistency pp.1995-1997). Removing the widgets
        and keeping every token attached to the next turn answered the gesture
        with its opposite -- and said so in a toast that was gone before the
        next prompt. The cosmetic wipe is still available, under the name that
        describes it.
        """
        if args and args[0].lower() == "screen":
            self._clear_transcript_widgets()
            self._post_system(
                "screen cleared · the conversation and its context are untouched"
            )
            return

        state = self.app.state
        previous = getattr(self.app, "_db_session", None)
        previous_id = str((previous or {}).get("id") or "")
        # What /clear drops is the CONTEXT -- the last round's real occupancy,
        # the same anchor the context indicator reads. `total_tokens` is the
        # running bill summed over every turn, so reporting it under the word
        # "context" overstated the release by the number of turns taken.
        anchor = getattr(state, "context_anchor", None)
        shed = int(getattr(anchor, "total", 0) or 0) if anchor is not None else 0
        dropped_todos = len(getattr(getattr(self.app, "cli_app", None), "todos", ()) or ())
        new_id = self._start_fresh_session()
        self._clear_transcript_widgets(reset=True)

        lines = ["new conversation · nothing carried over"]
        if shed:
            lines.append(f"  context   {shed:,} tokens released")
        if dropped_todos:
            lines.append(f"  tasks     {dropped_todos} dropped")
        if previous_id:
            lines.append(f"  previous  {previous_id} · /resume {previous_id} to return")
        if new_id:
            lines.append(f"  session   {new_id}")
        self._post_system("\n".join(lines))

    def _clear_transcript_widgets(self, *, reset: bool = False) -> None:
        """Empty the visible transcript, leaving state and history alone.

        *reset* also drops the trimmed-row buffer behind the overflow banner:
        those rows belong to the conversation being left, not to the one
        replacing it.
        """
        try:
            from .widgets.message import ChatHistory
            history = self.app.screen.query_one(ChatHistory)
            history.reset() if reset else history.remove_children()
        except Exception:
            pass

    def _start_fresh_session(self) -> str:
        """Reset conversation state onto a NEW history session; return its id.

        The context a turn pays for is rebuilt from state, so shedding it means
        emptying state -- every part of it, including the pieces the next turn
        re-derives outside `CascadeState`: the agent's task list rides in each
        payload as a system-reminder, and a queued plan would fire into the
        wrong conversation.

        The new session row is what keeps the shed conversation reachable from
        /resume instead of merely discarded -- but only where there was
        something to shed. On an untouched conversation /clear is a no-op
        gesture, and minting a row for it filled /history and the /resume
        picker with empty sessions.
        """
        from .history.wordid import generate_word_id

        state = self.app.state
        spoken = bool(getattr(state, "messages", None)) or (
            getattr(self.app, "_db_session", None) is not None
        )
        state.reset_session(session_id=generate_word_id())
        state.pending_plan_path = ""
        cli_app = getattr(self.app, "cli_app", None)
        if cli_app is not None and hasattr(cli_app, "set_todos"):
            cli_app.set_todos([])
        try:
            self.app._db_session = None
            self.app._branching_session = None
            if not spoken:
                self._refresh_session_chrome()
                return ""
            session = self.app.ensure_session()
        except Exception:
            return str(getattr(state, "session_id", "") or "")
        new_id = str(session["id"]) if isinstance(session, dict) else ""
        self._refresh_session_chrome()
        return new_id

    def _refresh_session_chrome(self) -> None:
        """Point the token and context readouts at the conversation that exists now."""
        try:
            from .widgets.status_bar import StatusBar

            self.app.screen.query_one(StatusBar).update_tokens(
                self.app.state.provider_tokens
            )
        except Exception:
            pass
        try:
            refresh = getattr(self.app.screen, "_refresh_context_display", None)
            if callable(refresh):
                refresh()
        except Exception:
            pass

    def _cmd_permissions(self, args: list[str]) -> None:
        """Show the permission posture and audit trail, or switch posture.

        Usage: /permissions [posture auto|yolo|safe|readonly]
        """
        cli_app = getattr(self.app, "cli_app", None)
        engine = getattr(cli_app, "permission_engine", None) if cli_app else None
        if engine is None:
            self._post_system("Permission engine not available.")
            return

        if len(args) >= 2 and args[0].lower() == "posture":
            new_posture = args[1].lower()
            if new_posture not in ("auto", "yolo", "safe", "readonly"):
                self._post_system(
                    "Posture must be auto, yolo, safe, or readonly."
                )
                return
            engine.posture = new_posture
            self._post_system(
                f"Permission posture: {new_posture} · popup-free "
                "(this session; "
                "set permissions.posture in config to persist)"
            )
            return

        lines = [
            f"Permission posture: {engine.posture} · popup-free",
            f"Denials: {engine.total_denials} total"
            f" · {engine.consecutive_denials} consecutive",
        ]
        if engine.audit:
            lines.append("")
            lines.append("Recent decisions:")
            for tool_name, hint, decision, rule in list(engine.audit)[-15:]:
                arg = f" {hint}" if hint else ""
                lines.append(f"  [{decision}] {tool_name}{arg}  ({rule})")
        else:
            lines.append("No tool calls gated yet this session.")
        self._post_system("\n".join(lines))

    def _cmd_hooks(self, args: list[str]) -> None:
        """Show hook configuration and recent execution diagnostics."""
        cli_app = getattr(self.app, "cli_app", None)
        runner = getattr(cli_app, "hook_runner", None) if cli_app else None
        if runner is None:
            self._post_system("Hook runner not available.")
            return

        state = "enabled" if runner.enabled else "disabled"
        definitions = runner.describe()
        lines = [f"Hooks: {state} · {len(definitions)} registered"]
        for hook in definitions:
            status = "on" if hook["enabled"] else "off"
            policy = "closed" if hook["fail_closed"] else "open"
            matcher = f" · if {hook['if']}" if hook["if"] else ""
            lines.append(
                f"  [{status}] {hook['name']} · {hook['event']} · "
                f"{hook['type']} · p{hook['priority']} · fail-{policy}{matcher}"
            )

        recent = runner.recent_results[-10:]
        if recent:
            lines.extend(("", "Recent outcomes:"))
            for result in recent:
                if result.get("blocked"):
                    status = "blocked"
                elif result.get("success"):
                    status = "ok"
                else:
                    status = "failed"
                lines.append(
                    f"  [{status}] {result.get('event', '?')} · "
                    f"{result.get('name', '?')} · {result.get('duration', 0):.3f}s"
                )
        self._post_system("\n".join(lines))

    def _cmd_compact(self, args: list[str]) -> None:
        """Compact older turns into episodes; optional focus steers the summary.

        Usage: /compact [focus instructions for the summary]
        """
        from .conversation import compact_messages_with_episodes

        state = self.app.state
        active = [m for m in state.messages if not m.metadata.get("compacted")]
        episodes, remaining = compact_messages_with_episodes(
            state.messages, keep_recent=6,
        )
        compacted_count = max(len(active) - len(remaining), 0)
        if compacted_count <= 0 or not episodes:
            self._post_system("Nothing to compact (6 or fewer active messages)")
            return
        remaining_ids = {id(m) for m in remaining}
        compacted_msgs = [m for m in active if id(m) not in remaining_ids]
        state.apply_episode_compaction(compacted_count, episodes)
        state.prune_live_episodes(sum(1 for m in remaining if m.role == "you"))
        state.mark_compaction()
        if hasattr(self.app, "persist_context"):
            self.app.persist_context()
        screen_now = self.app.screen
        if hasattr(screen_now, "_refresh_context_display"):
            screen_now._refresh_context_display()
        self._post_system(
            f"Compacted {compacted_count} messages into {len(episodes)} episodes"
            f" (kept last {len(remaining)})"
        )

        # Tier-2 summary in a worker (model call must not block the UI).
        screen = self.app.screen
        cli_app = getattr(self.app, "cli_app", None)
        prov = cli_app.providers.get(state.active_provider) if cli_app else None
        if prov is None or not hasattr(screen, "_generate_compaction_summary"):
            return
        custom = " ".join(args).strip()

        def _summarize() -> str:
            summary = screen._generate_compaction_summary(
                prov, state.active_provider, compacted_msgs, custom=custom,
            )
            if summary:
                def _apply() -> None:
                    state.set_compaction_summary(summary)
                    if hasattr(self.app, "persist_context"):
                        self.app.persist_context()

                # _run_in_worker normally puts us on a worker thread, but
                # tests (and future call sites) may run this inline on the
                # app thread, where call_from_thread raises.
                try:
                    self.app.call_from_thread(_apply)
                except Exception:
                    _apply()
                return "Compaction summary updated"
            return "Compaction summary skipped (range too small or summarizer unavailable)"

        self._run_in_worker(_summarize, label="compact:summary")

    # ------------------------------------------------------------------
    # History / Resume / Export
    # ------------------------------------------------------------------

    def _current_cwd(self) -> str:
        """The directory the current session belongs to, for dir-scoped lists."""
        return str(getattr(getattr(self.app, "state", None), "cwd", "") or "")

    def _cmd_history(self, args: list[str]) -> None:
        """List this directory's recent chat sessions."""
        limit = 10
        if args:
            try:
                limit = int(args[0])
            except ValueError:
                pass

        sessions = self.app.db.list_sessions_for_cwd(
            self._current_cwd(), limit=limit, include_unknown=True
        )
        if not sessions:
            self._post_system("No sessions found for this directory.")
            return

        lines = ["Recent sessions in this directory:"]
        for s in sessions:
            title = (s.get("title") or "")[:40] or "(untitled)"
            created = s.get("created_at", "")[:16]
            count = int(s.get("message_count") or 0)
            sid = s["id"]
            lines.append(f"  {sid}  {created}  {title}  ({count} msgs)")
        lines.append("")
        lines.append("Use /resume for a picker, or /resume <id> to jump directly.")
        self._post_system("\n".join(lines))

    def _restore_compaction_coverage(self, boundary: str, count: int) -> None:
        """Re-flag compacted messages on the rebuilt (DB-derived) list.

        The live list and the DB round-trip differ in composition (command
        lines, system rows), so a positional count alone is unreliable.
        Primary key: the content prefix of the newest compacted chat message
        (stable across the round-trip). Fallback: flag the first ``count``
        chat messages oldest-first.
        """
        messages = self.app.state.messages
        boundary_idx = -1
        if boundary:
            for i, m in enumerate(messages):
                if m.role != "system" and m.content[:200] == boundary:
                    boundary_idx = i
        if boundary_idx >= 0:
            for m in messages[: boundary_idx + 1]:
                if m.role != "system":
                    m.metadata["compacted"] = True
            return
        flagged = 0
        for m in messages:
            if flagged >= count:
                break
            if m.role != "system":
                m.metadata["compacted"] = True
                flagged += 1

    def _open_resume_picker(self) -> None:
        """Open the recent-chats picker: Cascade, Claude Code, and Codex.

        Foreign sessions are discovered lazily here (never at boot) and only
        for the current directory. Ones already imported are hidden -- their
        Cascade twin is in the list instead.
        """
        cwd = self._current_cwd()
        sessions = self.app.db.list_sessions_for_cwd(cwd, limit=20)
        try:
            from .history.foreign import discover_foreign_sessions

            foreign = [
                row for row in discover_foreign_sessions(cwd)
                if self.app.db.get_session(self._foreign_import_id(row["id"])) is None
            ]
        except Exception:
            foreign = []
        merged = sorted(
            sessions + foreign,
            key=lambda s: str(s.get("updated_at") or ""),
            reverse=True,
        )[:20]
        if not merged:
            self._post_system("No sessions to resume in this directory.")
            return
        from .screens.session_picker import SessionPickerScreen

        def _on_pick(session_id: "str | None") -> None:
            if not session_id:
                return
            if session_id.startswith(("claude:", "codex:")):
                self._resume_foreign_session(session_id)
            else:
                self._resume_session_id(session_id)

        self.app.push_screen(SessionPickerScreen(merged), _on_pick)

    @staticmethod
    def _foreign_import_id(picker_id: str) -> str:
        """Deterministic Cascade session id for a foreign session.

        Hashing the source path makes re-importing the same chat resume its
        existing Cascade twin instead of creating a duplicate.
        """
        from hashlib import sha1

        source, _, path = picker_id.partition(":")
        digest = sha1(path.encode(), usedforsecurity=False).hexdigest()[:10]
        return f"{source}-{digest}"

    def _resume_foreign_session(self, picker_id: str) -> None:
        """Import a Claude Code / Codex chat as a Cascade session and resume it."""
        from .history.foreign import load_foreign_messages

        source, _, path = picker_id.partition(":")
        import_id = self._foreign_import_id(picker_id)
        if self.app.db.get_session(import_id) is not None:
            self._resume_session_id(import_id)
            return

        messages = load_foreign_messages(source, path)
        if not messages:
            self._post_system(f"Could not read any messages from that {source} session.")
            return

        first_user = next((t for r, t in messages if r == "user"), messages[0][1])
        title = " ".join(first_user.split())[:76]
        self.app.db.create_session(
            provider="claude" if source == "claude" else "openai",
            model="claude code" if source == "claude" else "codex",
            title=f"[{source}] {title}",
            session_id=import_id,
            metadata={"source": source, "path": str(path)},
        )
        for role, text in messages:
            self.app.db.add_message(
                import_id,
                "user" if role == "user" else "assistant",
                text,
            )
        self._resume_session_id(import_id)

    def _cmd_resume(self, args: list[str]) -> None:
        """Resume a session: /resume opens a picker, /resume <id> jumps directly."""
        if not args:
            self._open_resume_picker()
            return
        self._resume_session_id(args[0])

    def _resume_session_id(self, session_id: str) -> None:
        """Resume a previous session by loading its messages."""
        session = self.app.db.get_session(session_id)
        if session is None:
            self._post_system(f"Session '{session_id}' not found.")
            return

        # A row still marked 'running' belongs to a process that died mid-turn.
        # Its work is on disk (parts are committed as they happen); only the
        # claim that the turn finished is wrong.
        try:
            self.app.db.abandon_running_messages(session_id)
        except Exception:
            pass
        messages = self.app.db.get_session_messages(session_id)
        if not messages:
            self._post_system(f"Session '{session_id}' has no messages.")
            return

        session_provider = str(session.get("provider", "assistant") or "assistant")

        # Adopt this session as the current one and reset in-memory conversation state.
        self.app.adopt_session(session)
        self.app.state.reset_session(session_id=session["id"])
        cli_app = getattr(self.app, "cli_app", None)
        if session_provider in getattr(cli_app, "providers", {}):
            restored_mode = "general"
            self._apply_provider_model(self.app, session_provider, restored_mode, fast=False)
            # Pick up the session's last-used model, not just the mode default,
            # so resuming a session lands you back on the exact model you left.
            session_model = str(session.get("model", "") or "").strip()
            if session_model:
                prov = cli_app.providers.get(session_provider)
                if prov is not None and getattr(prov, "config", None) is not None:
                    prov.config.model = session_model
            self.app.state.set_provider(session_provider, restored_mode)
            try:
                self.app.screen._active_provider = session_provider
                self.app.screen._mode = restored_mode
            except Exception:
                pass

        # Load messages into state
        from .transcript import to_context

        for msg in messages:
            role = self._state_role_for_history_message(msg, session_provider)
            token_count = int(msg.get("token_count", 0))
            # State is the model's view of the conversation, so a turn that
            # ran tools is replayed as prose PLUS what it ran. Restoring the
            # prose alone is what let a resumed session re-read files the
            # model had already read earlier in the same session.
            content = to_context(msg["parts"]) if msg.get("parts") else msg["content"]
            # The model that produced a turn is stored ON the turn, so a
            # resumed session reads it back rather than reconstructing it from
            # whatever the lane happens to be set to now (Tufte pp.179-181).
            stored = msg.get("metadata") or {}
            facts = {
                key: stored[key]
                for key in ("model", "cost_source", "wire_turn", "portable_context", "images")
                if stored.get(key)
            }
            self.app.state.add_message(
                role, content, tokens=token_count,
                metadata=facts or None,
                # Preserve the original send time so the restored session's
                # timeline is faithful instead of collapsed to the resume moment.
                timestamp=_parse_iso_timestamp(msg.get("timestamp")),
            )
            if msg["role"] != "user" and token_count > 0 and role != "system":
                self.app.state.provider_tokens[role] = (
                    self.app.state.provider_tokens.get(role, 0) + token_count
                )
                self.app.state.total_tokens += token_count

        # Restore carried context: persisted episodes + compaction summary
        # survive restarts with full fidelity (including tier-2 summaries the
        # heuristic regeneration below cannot reproduce).
        restored = False
        try:
            stored = self.app.db.load_context(session["id"])
            if stored["episodes"] or stored["compaction_summary"]:
                self.app.state.episodes = list(stored["episodes"])
                if stored["compaction_summary"]:
                    self.app.state.set_compaction_summary(
                        stored["compaction_summary"]
                    )
                self.app.state.compaction_count = int(
                    stored["compaction_count"] or 0
                )
                self._restore_compaction_coverage(
                    stored["compaction_boundary"], stored["compacted_through"],
                )
                restored = True
        except Exception:
            restored = False

        if not restored and len(self.app.state.messages) > 12:
            try:
                from .conversation import compact_messages_with_episodes

                new_episodes, remaining = compact_messages_with_episodes(
                    self.app.state.messages,
                    keep_recent=6,
                )
                compacted_count = max(len(self.app.state.messages) - len(remaining), 0)
                self.app.state.apply_episode_compaction(compacted_count, new_episodes)
                self.app.state.prune_live_episodes(
                    sum(1 for m in remaining if m.role == "you")
                )
            except Exception:
                pass

        # Mount message widgets in chat history
        try:
            from .screens.main import WelcomeHeader
            from .widgets.header import ProviderGhostTable
            from .widgets.input_frame import InputFrame
            from .widgets.message import ChatHistory, MessageWidget
            from .widgets.status_bar import StatusBar

            chat = self.app.screen.query_one(ChatHistory)
            chat.remove_children()
            for msg in messages:
                role = self._state_role_for_history_message(msg, session_provider)
                # A restored row shows what it RECORDED: the model that spoke
                # and the clock it spoke at. Reconstructing either from the
                # resume moment renamed the speaker and invented a time
                # (Tufte pp.53-54).
                stamped = _stored_clock(msg)
                named = str((msg.get("metadata") or {}).get("model", "") or "")
                if role == "you":
                    content = msg["content"]
                    line_count = content.count("\n") + 1
                    display = (
                        f"[pasted content 1 + {line_count - 1} lines]"
                        if line_count >= 2
                        else content
                    )
                    chat.mount(MessageWidget("you", display, timestamp=stamped))
                elif msg.get("parts") or msg.get("status") == "interrupted":
                    # Replay the turn as it happened -- narration, then the
                    # tools it ran, then more narration -- instead of only its
                    # closing sentence. This is the whole point of storing
                    # parts: a resumed session shows the work, not just a
                    # summary of it.
                    self._replay_turn(
                        chat, role, msg.get("parts") or [],
                        model=named, timestamp=stamped,
                    )
                    if msg.get("status") == "interrupted":
                        chat.mount(MessageWidget(
                            "system",
                            "[turn interrupted -- Cascade exited before it "
                            "finished; the work above did happen]",
                        ))
                else:
                    chat.mount(MessageWidget(
                        role, msg["content"], model=named, timestamp=stamped,
                    ))
            chat.scroll_end(animate=False)

            if hasattr(self.app.screen, "_header_visible"):
                self.app.screen._header_visible = False
            self.app.screen.query_one(WelcomeHeader).display = False
            self.app.screen.query_one(StatusBar).update_tokens(self.app.state.provider_tokens)
            frame = self.app.screen.query_one(InputFrame)
            frame.active_provider = self.app.state.active_provider
            frame.mode = self.app.state.mode
            frame.set_cascade(frame.mode == "cascade")
            self.app.screen._restore_committed_mode_view()
            try:
                self.app.screen.query_one(ProviderGhostTable).set_active(self.app.state.active_provider)
            except Exception:
                pass
        except Exception:
            pass

        cli_app = getattr(self.app, "cli_app", None)
        if cli_app is not None:
            from .hooks import HookEvent, HookContext
            cli_app.hook_runner.emit(
                HookEvent.SESSION_RESUME,
                HookContext(
                    event=HookEvent.SESSION_RESUME.value,
                    provider=self.app.state.active_provider,
                    mode=self.app.state.mode,
                    session_id=session["id"],
                    metadata=(("message_count", str(len(messages))),),
                ),
            )

        title = session.get("title", "(untitled)")
        # Re-print the provider/model list on resume -- otherwise, after loading
        # a session, there is no on-screen record of what is active.
        self._post_system(
            f"Resumed session: {title} ({len(messages)} messages)\n"
            + self._provider_list_text("Models:")
        )

    def _replay_turn(
        self, chat, role: str, parts: list[dict],
        *, model: str = "", timestamp: str = "",
    ) -> None:
        """Re-mount a stored turn's ordered narration and tool calls."""
        from .transcript import PART_TEXT
        from .widgets.message import MessageWidget
        from .widgets.tool_call import append_tool_activity

        for part in parts:
            # Per-part isolation: one unrenderable row (a tool whose widget
            # has since changed shape, a malformed stored payload) must not
            # abort the replay and leave the rest of the turn invisible.
            try:
                if part.get("kind") == PART_TEXT:
                    text = str(part.get("text", "")).strip()
                    if text:
                        chat.mount(MessageWidget(
                            role, text, model=model, timestamp=timestamp,
                        ))
                else:
                    append_tool_activity(
                        chat,
                        str(part.get("tool", "")),
                        part.get("input", {}),
                        str(part.get("output", "")),
                    )
            except Exception:
                continue

    def _cmd_rewind(self, args: list[str]) -> None:
        """/rewind lists pre-turn snapshots; /rewind <turn> restores one.

        Restoring writes the snapshot's version of changed files back over the
        current ones. It never resets and never deletes: files created since
        are reported so you can remove the ones you do not want, because an
        unwanted new file is a nuisance and a deleted one is a catastrophe.
        """
        import os as _os

        from .history.checkpoint import (
            capture, changed_since, created_since, list_checkpoints, restore,
        )

        cwd = str(getattr(self.app.state, "cwd", "") or _os.getcwd())
        session_id = str(getattr(self.app.state, "session_id", "") or "")
        points = list_checkpoints(cwd, session_id)
        if not points:
            self._post_system(
                "No snapshots for this session yet -- one is taken before each "
                "turn, in a git repository."
            )
            return

        if not args:
            lines = ["Pre-turn snapshots (newest first):"]
            for point in points:
                changed = changed_since(cwd, point)
                summary = f"{len(changed)} file(s) changed since" if changed else "no changes since"
                lines.append(f"  turn {point.turn:<4} {point.sha[:10]}  {summary}")
            lines.append("")
            lines.append("/rewind <turn> restores that snapshot's files.")
            self._post_system("\n".join(lines))
            return

        try:
            wanted = int(args[0])
        except ValueError:
            self._post_system(f"'{args[0]}' is not a turn number. Try /rewind.")
            return
        target = next((p for p in points if p.turn == wanted), None)
        if target is None:
            self._post_system(
                f"No snapshot for turn {wanted}. Available: "
                + ", ".join(str(p.turn) for p in points)
            )
            return

        # Snapshot the CURRENT state first: rewinding is itself a change worth
        # being able to undo.
        capture(cwd, session_id, max(p.turn for p in points) + 1)
        pending = created_since(cwd, target)
        restored, created = restore(cwd, target)
        if not restored and not created:
            self._post_system(f"Turn {wanted} snapshot already matches the tree.")
            return
        lines = [f"Restored {len(restored)} file(s) from before turn {wanted}:"]
        lines += [f"  {path}" for path in restored[:20]]
        if len(restored) > 20:
            lines.append(f"  ... and {len(restored) - 20} more")
        if created or pending:
            names = sorted(set(created) | set(pending))
            lines.append("")
            lines.append(
                f"{len(names)} file(s) created since then were left in place "
                f"(delete them yourself if unwanted):"
            )
            lines += [f"  {path}" for path in names[:20]]
        lines.append("")
        lines.append("The state before this rewind was snapshotted too.")
        self._post_system("\n".join(lines))

    def _cmd_export(self, args: list[str]) -> None:
        """Export transcript plus durable run/task receipts."""
        import json

        as_json = "--json" in args
        positional = [arg for arg in args if arg != "--json"]
        if not positional:
            session = self.app._db_session
            if session is None:
                ensure_session = getattr(self.app, "ensure_session", None)
                if callable(ensure_session):
                    try:
                        session = ensure_session()
                    except Exception:
                        session = None
            if session is None:
                self._post_system("No active session. Use /export <session_id>.")
                return
            session_id = session["id"]
        else:
            session_id = positional[0]

        session = self.app.db.get_session(session_id)
        if session is None:
            self._post_system(f"Session '{session_id}' not found.")
            return

        # A row still marked 'running' belongs to a process that died mid-turn.
        # Its work is on disk (parts are committed as they happen); only the
        # claim that the turn finished is wrong.
        try:
            self.app.db.abandon_running_messages(session_id)
        except Exception:
            pass
        messages = self.app.db.get_session_messages(session_id)
        if not messages:
            self._post_system(f"No messages found for session {session_id}.")
            return

        provider = session.get("provider", "assistant")
        model = session.get("model", "")
        model_label = model or provider
        normalized_messages = []
        for msg in messages:
            provider_label = self._history_provider_for_message(msg, provider)
            if provider_label == "user":
                role = "USER"
            elif provider_label == provider:
                role = model_label
            else:
                role = provider_label
            normalized_messages.append(
                {
                    "role": role,
                    "timestamp": msg.get("timestamp", ""),
                    "content": msg["content"],
                }
            )

        ledger = getattr(self.app, "run_ledger", None)
        runs = ledger.list_runs(session_id=session_id, limit=200) if ledger else []
        tasks_by_run = {
            run["id"]: ledger.list_tasks(run["id"]) for run in runs
        } if ledger else {}
        from .receipts import build_receipt_payload, format_receipt_markdown

        payload = build_receipt_payload(
            session, normalized_messages, runs, tasks_by_run
        )
        suffix = "json" if as_json else "md"
        out_path = Path.cwd() / f"cascade-session-{session_id}.{suffix}"
        output = (
            json.dumps(payload, indent=2, sort_keys=True) + "\n"
            if as_json
            else format_receipt_markdown(payload)
        )
        out_path.write_text(output, encoding="utf-8")
        receipt_count = len(runs)
        if receipt_count:
            notice = (
                f"Exported {len(messages)} messages and {receipt_count} run receipt(s) "
                f"to {out_path}"
            )
        else:
            notice = f"Exported {len(messages)} messages to {out_path}"
        self._post_system(notice)

    def _cmd_mark(self, args: list[str]) -> None:
        label = " ".join(args) if args else datetime.datetime.now().strftime("%I:%M %p")
        command_line = f"/mark {' '.join(args)}".rstrip()
        self._record_command_line(command_line, title=command_line)
        try:
            from rich.text import Text
            from textual.widgets import Static
            from .widgets.message import ChatHistory

            chat = self.app.screen.query_one(ChatHistory)
            sep = Static(
                Text(f"\u2500\u2500\u2500 {label} \u2500\u2500\u2500", style=PALETTE.text_dim),
                classes="bookmark",
            )
            chat.mount(sep)
            chat.scroll_end(animate=False)
            self._record_history_message("system", f"--- {label} ---")
        except Exception:
            pass

    def _cmd_time(self, args: list[str]) -> None:
        try:
            from .utils.time import formatted_time, get_timezone
            now = formatted_time(tz=get_timezone())
        except Exception:
            now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self._post_system(f"Time: {now}")

    def _cmd_log(self, args: list[str]) -> None:
        """Open a scrollable view of the last /solve's activity + verified diff."""
        if not self._last_solve_log:
            self._post_system("No /solve log yet -- run /solve first.")
            return
        try:
            from .screens.log_viewer import LogViewerScreen

            self.app.push_screen(
                LogViewerScreen(
                    self._last_solve_title or "/solve log", self._last_solve_log
                )
            )
        except Exception as e:
            self._post_system(f"Could not open log viewer: {e}")

    def stash_solve_patch(
        self, patch: str, changed_files, objective: str = ""
    ) -> None:
        """Make a finished verified change the target of the next bare /apply.

        The routed path (a prompt the router sent to a solve) and the explicit
        /solve command land here alike, so /apply always points at the thing
        that just ran rather than at whatever run is newest on disk.
        """
        self._last_solve_patch = patch
        self._last_solve_changed = tuple(changed_files)
        self._last_solve_objective = objective
        # A new object invalidates whatever the last /apply named.
        self._apply_armed = ()

    def note_cascade_run(self, run_id: str) -> None:
        """Remember a cascade run this session produced.

        Bare /apply reaches only for runs in this set: the run log outlives the
        session, and reaching into an earlier one unasked lands work the user
        never saw start.
        """
        run_id = (run_id or "").strip()
        if run_id and run_id not in self._session_run_ids:
            self._session_run_ids = self._session_run_ids + (run_id,)

    @staticmethod
    def _already_applied_line(run: dict) -> str:
        """Why a named run will not be landed twice.

        The patch is a diff against the run's base commit, so re-applying it to
        a tree that already holds it fails with git's "patch does not apply" --
        an error that reads like the run is broken when in fact it succeeded.
        Naming the files it landed answers the question the user actually has.
        """
        files = ", ".join(run.get("landed_files") or ()) or "no files recorded"
        run_ref = str(run.get("run_id") or "")[:8]
        return f"Run {run_ref} was already applied ({files}). Nothing to do."

    def auto_land_cascade_run(
        self, run_id: str, cwd: str, unlanded: tuple[str, ...] = (),
    ) -> bool:
        """Land a just-finished cascade run without waiting to be asked.

        A run whose base commit is still HEAD is landing on exactly the tree it
        was built against, which is the only case where the patch is guaranteed
        to be meaningful; anything else (HEAD moved on, no patch, already
        landed) declines and leaves the ``/apply`` hint standing, because there
        the user has a judgement to make that this cannot make for them.

        Partial runs land too: the tasks that passed are finished work, and
        withholding them until the failures are fixed is what made a partial run
        feel like a failed one. The tasks that did not land are named instead.
        """
        run = self._landable_run(run_id, cwd)
        if run is None:
            return False
        if not self._apply_cascade_run(run, cwd):
            return False
        # A landed run is no longer what a bare /apply would mean, and whatever
        # that command had armed is now stale.
        self._apply_armed = ()
        if unlanded:
            named = "; ".join(unlanded[:6])
            more = f" (+{len(unlanded) - 6} more)" if len(unlanded) > 6 else ""
            self._post_system(f"Did not land: {named}{more}")
        return True

    @staticmethod
    def _landable_run(run_id: str, cwd: str) -> "dict | None":
        """The run's record when it can land itself right now, else None.

        One gate, read by two callers: the landing itself and the predicate the
        screen asks BEFORE printing the run summary, so the "land: /apply <id>"
        hint is never printed next to the message saying it already happened.
        """
        from .swarm.run_log import git_head, load_run

        run = load_run(run_id)
        if run is None or not run.get("integration_patch"):
            return None
        if run.get("landed_at"):
            return None
        if run.get("verification_passed") is False:
            return None
        base_sha = str(run.get("base_sha") or "")
        if not base_sha or base_sha != git_head(cwd):
            return None
        return run

    def can_auto_land(self, run_id: str, cwd: str) -> bool:
        """Whether :meth:`auto_land_cascade_run` would attempt this run."""
        return self._landable_run(run_id, cwd) is not None

    @staticmethod
    def _apply_naming_line(
        workflow: str, description: str, files: int, origin: str
    ) -> str:
        """Name the action AND the object, before either one is acted on.

        A confirmation that shows only the verb ("apply?") tells the user
        nothing about what is about to change; the object is the half that
        carries the risk (Norman, The Design of Everyday Things, pp. 108-109).
        """
        desc = " ".join((description or "").split())
        if len(desc) > 60:
            desc = desc[:57] + "..."
        named = f' "{desc}"' if desc else ""
        noun = "file" if files == 1 else "files"
        return (
            f"apply: {workflow}{named} · {files} {noun} · {origin}"
            "   run /apply again to land"
        )

    def _cmd_apply(self, args: list[str]) -> None:
        """Land a finished cascade run, or the most recent /solve, on the tree.

        ``/apply <run-id>`` always lands that cascade run's merged diff: the id
        the user typed already names the object, so it acts at once. Bare
        ``/apply`` has to work out what it would land, so it names that first
        and lands it on the next bare ``/apply`` -- and it will only ever
        consider work from this session, because the run log outlives the
        session and an unnamed reach into an earlier one is exactly the silent
        mistake this command must not make. Either way the apply is a plain
        ``git apply`` (atomic: it changes nothing on conflict), so a failed
        apply leaves the tree exactly as it was.
        """
        import os

        from .swarm.run_log import latest_unlanded_run_id, load_run

        cwd = os.getcwd()
        arg = args[0].strip() if args else ""

        # An explicit argument is a run id (or its 8-char prefix from the exit
        # screen), and always targets that cascade run.
        if arg:
            self._apply_armed = ()
            run = load_run(arg)
            if run is None:
                self._post_system(
                    f"No cascade run found matching '{arg}'. Check the id shown "
                    "on the exit screen, or run /apply with no id."
                )
                return
            if run.get("landed_at"):
                self._post_system(self._already_applied_line(run))
                return
            if run.get("integration_patch"):
                self._apply_cascade_run(run, cwd)
            else:
                self._post_system(
                    f"Run '{arg}' produced no merged changes to apply."
                )
            return

        # No argument: a solve patch from this session is the most recent, most
        # explicit thing the user did, so it wins over a run sitting in the log.
        if self._last_solve_patch:
            self._confirm_then(
                ("solve", self._last_solve_objective, self._last_solve_changed),
                self._apply_naming_line(
                    "solve",
                    self._last_solve_objective,
                    len(self._last_solve_changed),
                    "this session",
                ),
                lambda: self._apply_solve_patch(cwd),
            )
            return

        run_id = latest_unlanded_run_id()
        run = load_run(run_id) if run_id else None
        if run is None or not run.get("integration_patch"):
            self._apply_armed = ()
            # Nothing appliable anywhere: _apply_solve_patch owns that wording.
            self._apply_solve_patch(cwd)
            return

        full_id = str(run.get("run_id") or "")
        if full_id not in self._session_run_ids:
            self._apply_armed = ()
            short = full_id[:8]
            self._post_system(
                f"The newest appliable run {short} is from an earlier session; "
                f"run /apply {short} to land it deliberately."
            )
            return

        from .swarm.worktree import WorktreeManager

        patch = run.get("integration_patch") or ""
        self._confirm_then(
            ("cascade", full_id),
            self._apply_naming_line(
                "cascade",
                str(run.get("objective") or ""),
                len(WorktreeManager._patched_paths(patch)),
                "this session",
            ),
            lambda: self._apply_cascade_run(run, cwd),
        )

    def _confirm_then(self, key: tuple, line: str, land) -> None:
        """Name *key* on the first bare /apply; run *land* on the second.

        Cascade has no in-transcript keypress prompt, so the second invocation
        of the same command is the confirmation: it is explicit, it needs no
        new modal, and the naming line stays in the scrollback as the record of
        what was agreed to.
        """
        if self._apply_armed == key:
            self._apply_armed = ()
            land()
            return
        self._apply_armed = key
        self._post_system(line)

    def _apply_cascade_run(self, run: dict, cwd: str) -> bool:
        """Land a finished cascade run's merged diff on the working tree.

        Warns when the run's base commit no longer matches HEAD -- the patch was
        built on a different tree and may not apply -- but still attempts it,
        because ``apply_to_tree`` is atomic and reports its own clean failure.

        Returns whether the tree actually changed, so the automatic landing at
        the end of a run can fall back to the ``/apply`` hint when it did not.
        """
        from .swarm.service import apply_run

        applied, message = apply_run(run, cwd)
        self._post_system(message)
        return applied

    def _apply_solve_patch(self, cwd: str) -> None:
        """Land the most recent passing /solve or /compete-code patch."""
        from .swarm.worktree import WorktreeManager

        if not self._last_solve_patch:
            self._post_system(
                "Nothing to apply. Run /cascade, /solve, or /compete-code first; "
                "/apply lands the finished run (or verified change) here."
            )
            return

        applied, message = WorktreeManager.apply_to_tree(cwd, self._last_solve_patch)
        if applied:
            files = ", ".join(self._last_solve_changed[:8]) or "changes"
            self._post_system(f"Applied to your working tree: {files}")
            # One-shot: clear so a second /apply doesn't double-apply.
            self._last_solve_patch = ""
            self._last_solve_changed = ()
            self._last_solve_objective = ""
        else:
            self._post_system(f"Apply failed: {message}")

    def _lane_context(self, state, provider: str) -> str:
        """Bounded conversation digest for a slash-lane, honoring memory policy.

        Mirrors the chat path: carries the prior conversation (with the active
        cross-model memory policy, live episodes, and compaction summary) so a
        referential /solve, /pipeline, or /fanout can resolve its referent, and
        so an ``off`` policy still excludes other-provider reports.
        """
        from .conversation import build_lane_context

        if state is None:
            return ""
        cli_app = getattr(self.app, "cli_app", None)
        policy = "summary"
        if cli_app is not None:
            try:
                policy = str(
                    cli_app.config.get_memory_config().get("cross_model_memory", "summary")
                )
            except Exception:
                policy = "summary"
        return build_lane_context(
            list(state.messages), provider or "",
            policy=policy,
            episodes=list(getattr(state, "episodes", []) or []),
            compaction_summary=getattr(state, "compaction_summary", "") or "",
        )

    def _cmd_solve(self, args: list[str]) -> None:
        """Code a task in an isolated worktree, verified by tests (iterate to green)."""
        if not args:
            self._post_system("Usage: /solve <task description>")
            return

        objective = " ".join(args)
        cli_app = getattr(self.app, "cli_app", None)
        if cli_app is None:
            self._post_system("Solve requires CLI app.")
            return

        provider = getattr(getattr(self.app, "state", None), "active_provider", None)

        # Carry the prior conversation into the otherwise history-free worktree so
        # "/solve fix the errors codex found" can resolve its referent. Built
        # before the command line is recorded, so it reflects genuine context.
        solve_state = getattr(self.app, "state", None)
        lane_context = self._lane_context(solve_state, provider)

        self._post_system(f"Solving: {objective}")
        self._record_command_line(f"/solve {objective}", title=f"[Solve] {objective}")
        progress = self._mount_progress_indicator(f"solving: {objective[:60]}")
        solve_activity: list[str] = []  # full feed captured for /log

        def _call_ui(fn, *call_args) -> None:
            caller = getattr(self.app, "call_from_thread", None)
            if callable(caller):
                caller(fn, *call_args)
            else:
                fn(*call_args)

        def _on_progress(stage: str, detail: str) -> None:
            solve_activity.append(f"[{stage}] {detail}")
            label = f"{stage}: {detail}"
            label = label[:100] if len(label) > 100 else label
            if progress is None:
                _call_ui(self._post_system, f"[{stage}] {detail}")
            else:
                _call_ui(self._set_progress_indicator_label, progress, label)

        def _on_tokens(in_tokens: int, out_tokens: int) -> None:
            def _apply() -> None:
                state = getattr(self.app, "state", None)
                if state is None or not provider:
                    return
                state.update_tokens(provider, in_tokens, out_tokens)
                try:
                    from .widgets.status_bar import StatusBar
                    self.app.screen.query_one(StatusBar).update_tokens(
                        state.provider_tokens
                    )
                except Exception:
                    pass
            _call_ui(_apply)

        def _on_tool_event(event) -> None:
            # Surface the agent's live tool activity on the progress line -- what
            # file it's reading, what command it's running -- instead of a static
            # "editing: <model>". Only the start of each call, to keep it legible.
            if progress is None or getattr(event, "kind", "") != "tool_start":
                return
            name = getattr(event, "tool_name", "") or "tool"
            tool_input = getattr(event, "tool_input", None) or {}
            detail = ""
            if isinstance(tool_input, dict):
                detail = str(tool_input.get("path") or tool_input.get("command") or "")
            label = f"{name} {detail}".strip()[:100]
            solve_activity.append(f"  - {label}")
            _call_ui(self._set_progress_indicator_label, progress, label)

        # Ledger coverage: a slash-lane run gets a RunContext like the chat
        # lane, so a crash mid-/solve leaves a recoverable ledger trace
        # (marked interrupted on next startup) instead of an orphaned
        # worktree. The command worker owns the full lifecycle -- run_solve
        # start()s + task_status()es it, we finish() it here.
        run_ctx = None
        try:
            from .swarm.lifecycle import RunContext

            session = getattr(self.app, "_db_session", None)
            run_ctx = RunContext(
                objective=objective,
                workflow="solve",
                provider=provider or "",
                session_id=session["id"] if session else "",
                ledger=getattr(self.app, "run_ledger", None),
            )
        except Exception:
            run_ctx = None

        def _worker() -> None:
            from .swarm.outcome import RunOutcome

            outcome = RunOutcome.FAILED
            try:
                from .swarm.solve import run_solve

                result = run_solve(
                    cli_app,
                    objective,
                    provider_name=provider,
                    escalate_to=cli_app.config.get_escalation_target(provider),
                    on_progress=_on_progress,
                    on_tokens=_on_tokens,
                    on_tool_event=_on_tool_event,
                    run_context=run_ctx,
                    context=lane_context,
                )
                outcome = result.outcome

                if result.error and result.iterations == 0 and not result.passed:
                    lines = [f"Solve could not start on {result.provider}"]
                else:
                    outcome = result.outcome.value.upper()
                    lines = [
                        f"Solve {outcome} after {result.iterations} "
                        f"iteration(s) on {result.provider}"
                    ]
                if result.guardrail_fired:
                    lines.append(
                        "Guardrail: reverted the worker's needless edits to shared "
                        "code to keep the suite green"
                    )
                if result.models_used:
                    seq: list[str] = []
                    for m in result.models_used:
                        if not seq or seq[-1] != m:
                            seq.append(m)
                    lines.append("Models: " + " -> ".join(seq))
                # Only surface the provider line on an actual cross-provider handoff.
                if len(set(result.providers_used)) > 1:
                    pseq: list[str] = []
                    for p in result.providers_used:
                        if not pseq or pseq[-1] != p:
                            pseq.append(p)
                    lines.append("Providers: " + " -> ".join(pseq))
                if result.input_tokens or result.output_tokens:
                    lines.extend(_solve_token_lines(result))
                if result.error:
                    lines.append(f"Error: {result.error}")
                    if "did not run" in result.error:
                        lines.append(
                            "Hint: add a .cascade.yml with 'verify: {test: ...}' in "
                            "this repo (or set workflows.verify.test globally) to a "
                            "command that runs here, e.g. 'uv run pytest'."
                        )
                if result.diff_stat:
                    # The per-file stat is the compact "what changed" -- keep it;
                    # the full diff stays in the worktree rather than flooding chat.
                    lines.append(result.diff_stat.strip())
                elif result.changed_files:
                    lines.append("Files: " + ", ".join(result.changed_files[:8]))
                if result.passed and getattr(result, "patch", ""):
                    self.stash_solve_patch(
                        result.patch, result.changed_files, objective,
                    )
                    lines.extend(result_action_lines(
                        result.worktree_path, appliable=True,
                    ))
                elif result.worktree_path:
                    lines.extend(result_action_lines(result.worktree_path))

                final = "\n".join(lines)
                _call_ui(self._clear_progress_indicator, progress)
                _call_ui(self._post_system, final)
                _call_ui(self._record_history_message, "system", final)
                _call_ui(self.app.state.add_message, "system", f"[Solve] {objective}")
                # Stash the full run for /log: activity feed, result card, full diff.
                solve_log = [f"/solve {objective}", ""] + solve_activity
                solve_log += ["", "-" * 48, ""] + lines
                if result.diff_excerpt:
                    solve_log += ["", "== verified diff =="] + result.diff_excerpt.splitlines()
                self._last_solve_log = solve_log
                self._last_solve_title = (
                    f"/solve  {result.outcome.value.upper()}  -  {objective[:60]}"
                )
            except Exception as e:
                _call_ui(self._clear_progress_indicator, progress)
                _call_ui(self._post_system, f"Solve error: {e}")
                _call_ui(self._record_history_message, "system", f"Solve error: {e}")
            finally:
                if run_ctx is not None:
                    try:
                        run_ctx.finish(outcome)
                    except Exception:
                        pass

        screen = self.app.screen
        self._launch_lane(_worker, screen, exclusive=True)

    def _cmd_pipeline(self, args: list[str]) -> None:
        """Decompose a build into ordered steps, each run as a verified worker."""
        if not args:
            self._post_system("Usage: /pipeline <objective>")
            return

        objective = " ".join(args)
        cli_app = getattr(self.app, "cli_app", None)
        if cli_app is None:
            self._post_system("Pipeline requires CLI app.")
            return

        provider = getattr(getattr(self.app, "state", None), "active_provider", None)

        # Carry the prior conversation into the history-free worktrees so a
        # referential objective can resolve its referent -- the director gets it
        # too, not just the workers. Built before the command line is recorded,
        # so it reflects genuine context.
        pipeline_state = getattr(self.app, "state", None)
        lane_context = self._lane_context(pipeline_state, provider)

        self._post_system(f"Pipeline: {objective}")
        self._record_command_line(f"/pipeline {objective}", title=f"[Pipeline] {objective}")
        progress = self._mount_progress_indicator(f"pipeline: {objective[:60]}")

        def _call_ui(fn, *call_args) -> None:
            caller = getattr(self.app, "call_from_thread", None)
            if callable(caller):
                caller(fn, *call_args)
            else:
                fn(*call_args)

        def _on_progress(stage: str, detail: str) -> None:
            label = f"{stage}: {detail}"
            label = label[:100] if len(label) > 100 else label
            if progress is None:
                _call_ui(self._post_system, f"[{stage}] {detail}")
            else:
                _call_ui(self._set_progress_indicator_label, progress, label)

        run_ctx = self._make_run_context(objective, "pipeline", provider)

        def _worker() -> None:
            from .swarm.outcome import RunOutcome

            outcome = RunOutcome.FAILED
            try:
                from .swarm.pipeline import run_pipeline

                result = run_pipeline(
                    cli_app, objective, provider_name=provider,
                    on_progress=_on_progress, run_context=run_ctx,
                    context=lane_context,
                )
                outcome = result.outcome

                passed_steps = sum(1 for s in result.steps if s.passed)
                outcome = result.outcome.value.upper()
                lines = [
                    f"Pipeline {outcome}: {passed_steps}/{len(result.steps)} "
                    f"steps verified on {result.provider}"
                ]
                if result.error:
                    lines.append(f"Error: {result.error}")
                for step in result.steps:
                    mark = "OK" if step.passed else "FAIL"
                    lines.append(
                        f"  [{step.id}] {mark} ({step.iterations} iter): {step.description}"
                    )
                    if step.error:
                        lines.append(f"    {step.error}")
                if result.input_tokens or result.output_tokens:
                    lines.extend(_solve_token_lines(result))
                if result.diff_stat:
                    # The per-file stat is the compact "what changed" -- keep it;
                    # the full diff stays in the worktree rather than flooding chat.
                    lines.append(result.diff_stat.strip())
                elif result.changed_files:
                    lines.append("Files: " + ", ".join(result.changed_files[:8]))
                # A green run over an empty diff reads as a silent failure
                # unless it says why -- the same line the auto lane prints.
                from .swarm.auto import no_change_note

                explanation = no_change_note(result)
                if explanation:
                    lines.append(explanation)
                if result.worktree_path:
                    lines.extend(result_action_lines(
                        result.worktree_path, getattr(result, "apply_ref", "") or "",
                    ))

                final = "\n".join(lines)
                _call_ui(self._clear_progress_indicator, progress)
                _call_ui(self._post_system, final)
                _call_ui(self._record_history_message, "system", final)
                _call_ui(self.app.state.add_message, "system", f"[Pipeline] {objective}")
            except Exception as e:
                _call_ui(self._clear_progress_indicator, progress)
                _call_ui(self._post_system, f"Pipeline error: {e}")
                _call_ui(self._record_history_message, "system", f"Pipeline error: {e}")
            finally:
                if run_ctx is not None:
                    try:
                        run_ctx.finish(outcome)
                    except Exception:
                        pass

        screen = self.app.screen
        self._launch_lane(_worker, screen, exclusive=True)

    def _cmd_fanout(self, args: list[str]) -> None:
        """Decompose into independent subtasks, build each verified, merge the result."""
        if not args:
            self._post_system("Usage: /fanout <objective>")
            return

        objective = " ".join(args)
        cli_app = getattr(self.app, "cli_app", None)
        if cli_app is None:
            self._post_system("Fanout requires CLI app.")
            return

        provider = getattr(getattr(self.app, "state", None), "active_provider", None)

        # Carry the prior conversation into the history-free worktrees so a
        # referential objective can resolve its referent -- the director gets it
        # too, not just the workers. Built before the command line is recorded,
        # so it reflects genuine context.
        fanout_state = getattr(self.app, "state", None)
        lane_context = self._lane_context(fanout_state, provider)

        self._post_system(f"Fanout: {objective}")
        self._record_command_line(f"/fanout {objective}", title=f"[Fanout] {objective}")
        progress = self._mount_progress_indicator(f"fanout: {objective[:60]}")

        def _call_ui(fn, *call_args) -> None:
            caller = getattr(self.app, "call_from_thread", None)
            if callable(caller):
                caller(fn, *call_args)
            else:
                fn(*call_args)

        def _on_progress(stage: str, detail: str) -> None:
            label = f"{stage}: {detail}"[:100]
            if progress is None:
                _call_ui(self._post_system, f"[{stage}] {detail}")
            else:
                _call_ui(self._set_progress_indicator_label, progress, label)

        run_ctx = self._make_run_context(objective, "fanout", provider)

        def _worker() -> None:
            from .swarm.outcome import RunOutcome

            run_outcome = RunOutcome.FAILED
            try:
                from .swarm.fanout import run_fanout

                result = run_fanout(
                    cli_app, objective, provider_name=provider,
                    on_progress=_on_progress, run_context=run_ctx,
                    context=lane_context,
                )
                run_outcome = result.outcome

                merged = sum(1 for s in result.subs if s.integrated)
                outcome = result.outcome.value.upper()
                lines = [
                    f"Fanout {outcome}: {merged}/{len(result.subs)} "
                    f"subtasks merged + verified on {result.provider}"
                ]
                if result.error:
                    lines.append(f"Error: {result.error}")
                for sub in result.subs:
                    mark = "MERGED" if sub.integrated else ("CONFLICT" if sub.passed else "FAIL")
                    lines.append(f"  [{sub.id}] {mark}: {sub.description}")
                    if sub.error:
                        lines.append(f"    {sub.error}")
                if result.input_tokens or result.output_tokens:
                    lines.extend(_solve_token_lines(result))
                if result.diff_stat:
                    lines.append(result.diff_stat.strip())
                elif result.changed_files:
                    lines.append("Files: " + ", ".join(result.changed_files[:8]))
                # A green run over an empty diff reads as a silent failure
                # unless it says why -- the same line the auto lane prints.
                from .swarm.auto import no_change_note

                explanation = no_change_note(result)
                if explanation:
                    lines.append(explanation)
                if result.worktree_path:
                    lines.extend(result_action_lines(
                        result.worktree_path, getattr(result, "apply_ref", "") or "",
                    ))

                final = "\n".join(lines)
                _call_ui(self._clear_progress_indicator, progress)
                _call_ui(self._post_system, final)
                _call_ui(self._record_history_message, "system", final)
                _call_ui(self.app.state.add_message, "system", f"[Fanout] {objective}")
            except Exception as e:
                _call_ui(self._clear_progress_indicator, progress)
                _call_ui(self._post_system, f"Fanout error: {e}")
                _call_ui(self._record_history_message, "system", f"Fanout error: {e}")
            finally:
                if run_ctx is not None:
                    try:
                        run_ctx.finish(run_outcome)
                    except Exception:
                        pass

        screen = self.app.screen
        self._launch_lane(_worker, screen, exclusive=True)

    def _cmd_compete(self, args: list[str]) -> None:
        """Run the same task across providers and let a judge pick a winner."""
        request = self._resolve_compete_request(args, "compete", "Competition")
        if request is None:
            return
        # Chat competition always judges (no worktrees to keep), so --list is n/a.
        cli_app, selected, judge_arg, objective, overrides, _list_mode = request
        provider_states = {provider: "queued" for provider in selected}
        judge_status = ""

        self._post_system(
            f"Competition dispatching: {objective}\n"
            f"Providers: {', '.join(selected)}\n"
            f"Judge: {judge_arg or 'auto'}"
        )
        self._record_command_line(
            f"/compete {' '.join(args)}",
            title=f"[Compete] {objective}",
        )
        progress = self._mount_progress_indicator(
            self._format_progress_label(selected, provider_states)
        )

        def _call_ui(fn, *call_args) -> None:
            caller = getattr(self.app, "call_from_thread", None)
            if callable(caller):
                caller(fn, *call_args)
            else:
                fn(*call_args)

        def _on_progress(stage: str, detail: str) -> None:
            nonlocal judge_status
            judge_status = self._update_progress_states(
                stage,
                detail,
                provider_states,
                judge_arg or "auto",
            ) or judge_status
            label = self._format_progress_label(selected, provider_states, judge_status)
            label = label[:100] if len(label) > 100 else label
            if progress is None:
                _call_ui(self._post_system, f"[{stage}] {detail}")
            else:
                _call_ui(self._set_progress_indicator_label, progress, label)

        def _worker() -> None:
            try:
                from .swarm import CompetitionOrchestrator

                compete = CompetitionOrchestrator(
                    cli_app, judge_provider=judge_arg, provider_overrides=overrides
                )
                result = compete.execute(objective, providers=selected, on_progress=_on_progress)

                lines = [f"Competition complete. Judge: {result.judge_provider}"]
                winner_label = result.winner_provider or "none"
                lines.append(f"Winner: {winner_label}")
                lines.append(f"Total tokens: {result.total_tokens:,}")
                lines.append("")

                for entry in result.entries:
                    if entry.success:
                        status = "OK"
                    else:
                        status = f"FAIL: {entry.error}"
                    lines.append(
                        f"  [{entry.provider}] {status} "
                        f"({entry.duration_seconds:.2f}s, {entry.tokens:,} tokens)"
                    )

                if result.judgment and result.judgment.rationale:
                    lines.append("")
                    lines.append(f"Judge rationale: {result.judgment.rationale}")
                if result.judgment and result.judgment.summary:
                    lines.append(f"Judge summary: {result.judgment.summary}")
                if result.winner_response:
                    lines.append("")
                    lines.append("--- Winner ---")
                    lines.append(result.winner_response)

                final = "\n".join(lines)
                _call_ui(self._clear_progress_indicator, progress)
                _call_ui(self._post_system, final)
                _call_ui(self._record_history_message, "system", final)

                _call_ui(
                    self.app.state.add_message,
                    "system", f"[Compete] {objective}",
                )
                if result.winner_response:
                    from .episodes import generate_episode

                    episode = generate_episode(
                        user_content=f"[Compete] {objective}",
                        assistant_content=result.winner_response,
                        provider="compete",
                        tokens=result.total_tokens,
                        source="orchestration",
                    )
                    _call_ui(self.app.state.add_episode, episode)

            except Exception as e:
                _call_ui(self._clear_progress_indicator, progress)
                _call_ui(self._post_system, f"Competition error: {e}")
                _call_ui(self._record_history_message, "system", f"Competition error: {e}")

        screen = self.app.screen
        self._launch_lane(_worker, screen, exclusive=False)

    def _cmd_compete_code(self, args: list[str]) -> None:
        """Run the same coding task across providers in isolated git worktrees."""
        request = self._resolve_compete_request(args, "compete-code", "Code competition")
        if request is None:
            return
        cli_app, selected, judge_arg, objective, overrides, list_mode = request
        provider_states = {provider: "queued" for provider in selected}
        judge_status = ""
        # List mode (explicit --list, or more competitors than a judge compares
        # well) keeps every worktree + a manifest instead of judging a winner.
        use_judge = not list_mode and len(selected) <= self._COMPETE_JUDGE_MAX

        if use_judge:
            judge_line = f"Judge: {judge_arg or 'auto'}"
        elif list_mode:
            judge_line = "Judge: skipped (--list); keeping all worktrees + manifest"
        else:
            judge_line = (
                f"Judge: skipped ({len(selected)} > {self._COMPETE_JUDGE_MAX}); "
                "keeping all worktrees + manifest"
            )
        self._post_system(
            f"Code competition dispatching: {objective}\n"
            f"Providers: {', '.join(selected)}\n"
            f"{judge_line}"
        )
        self._record_command_line(
            f"/compete-code {' '.join(args)}",
            title=f"[Compete Code] {objective}",
        )
        progress = self._mount_progress_indicator(
            self._format_progress_label(selected, provider_states)
        )

        def _call_ui(fn, *call_args) -> None:
            caller = getattr(self.app, "call_from_thread", None)
            if callable(caller):
                caller(fn, *call_args)
            else:
                fn(*call_args)

        def _on_progress(stage: str, detail: str) -> None:
            nonlocal judge_status
            judge_status = self._update_progress_states(
                stage,
                detail,
                provider_states,
                judge_arg or "auto",
            ) or judge_status
            label = self._format_progress_label(selected, provider_states, judge_status)
            label = label[:100] if len(label) > 100 else label
            if progress is None:
                _call_ui(self._post_system, f"[{stage}] {detail}")
            else:
                _call_ui(self._set_progress_indicator_label, progress, label)

        def _worker() -> None:
            try:
                from .swarm import CompetitionOrchestrator

                compete = CompetitionOrchestrator(
                    cli_app, judge_provider=judge_arg, provider_overrides=overrides
                )
                result = compete.execute_code(
                    objective, providers=selected, on_progress=_on_progress, judge=use_judge
                )

                if result.judgment is None:
                    # List mode: report the raw per-model data below and leave
                    # every worktree in place for downstream review.
                    lines = [
                        f"Code competition complete. {len(result.entries)} models, "
                        "judging skipped; all worktrees kept for review."
                    ]
                    lines.append(f"Total tokens: {result.total_tokens:,}")
                    lines.append("")
                else:
                    lines = [f"Code competition complete. Judge: {result.judge_provider}"]
                    winner_label = result.winner_provider or "none"
                    lines.append(f"Winner: {winner_label}")
                    lines.append(f"Total tokens: {result.total_tokens:,}")

                    winner_entry = next(
                        (
                            entry for entry in result.entries
                            if entry.provider == result.winner_provider and entry.retained and entry.worktree_path
                        ),
                        None,
                    )
                    if winner_entry is not None:
                        # Stage the winner's patch so /apply can land it on the real
                        # working tree -- same mechanism /solve uses. A fresh manager
                        # diffs the worktree against HEAD (the competition base).
                        try:
                            from .swarm.worktree import WorktreeManager

                            winner_patch = WorktreeManager().diff_patch(
                                winner_entry.worktree_path
                            )
                        except Exception:
                            winner_patch = ""
                        if winner_patch:
                            self.stash_solve_patch(
                                winner_patch, winner_entry.changed_files, objective,
                            )
                        # The path used to be announced on its own labelled row
                        # as well; the review row names it, so one row is enough.
                        lines.extend(result_action_lines(
                            winner_entry.worktree_path, appliable=bool(winner_patch),
                        ))

                    lines.append("")

                for entry in result.entries:
                    status = "OK" if entry.success else f"FAIL: {entry.error}"
                    diff_summary = self._diff_summary(entry.diff_stat, entry.changed_files)
                    label = f"[{entry.provider}]"
                    if entry.model and entry.model != entry.provider:
                        label += f" ({entry.model})"
                    metrics = [f"{entry.duration_seconds:.1f}s", f"{entry.tokens:,} tok"]
                    # tok/s from OUTPUT tokens only (total - prompt); counting the
                    # prompt, which dwarfs output for a coding agent, inflates it.
                    output_tok = (
                        entry.tokens - entry.prompt_total if entry.prompt_total > 0 else None
                    )
                    if entry.duration_seconds > 0 and output_tok:
                        metrics.append(f"{output_tok / entry.duration_seconds:.0f} tok/s")
                    if entry.cost:
                        metrics.append(f"${entry.cost:.4f}")
                    lines.append(f"  {label} {status} ({', '.join(metrics)}) | {diff_summary}")
                    changed = ", ".join(entry.changed_files[:6]) if entry.changed_files else "no file changes"
                    lines.append(f"    Files: {changed}")
                    if entry.retained and entry.worktree_path:
                        lines.append(f"    worktree: {entry.worktree_path}")
                    elif entry.worktree_path:
                        lines.append("    worktree: removed")

                if result.judgment is None:
                    lines.append("")
                    if result.manifest_path:
                        lines.append(f"Per-model data (JSON): {result.manifest_path}")
                    lines.append(
                        "review any run with `git -C <worktree> diff`, or hand the "
                        "manifest / worktrees to subagents to score."
                    )
                    if result.run_root:
                        lines.append(
                            f"When done, remove all worktrees: "
                            f"rm -rf {result.run_root} && git worktree prune"
                        )
                if result.judgment and result.judgment.rationale:
                    lines.append("")
                    lines.append(f"Judge rationale: {result.judgment.rationale}")
                if result.judgment and result.judgment.summary:
                    lines.append(f"Judge summary: {result.judgment.summary}")
                if result.winner_response:
                    lines.append("")
                    lines.append("--- Winner ---")
                    lines.append(result.winner_response)

                final = "\n".join(lines)
                _call_ui(self._clear_progress_indicator, progress)
                _call_ui(self._post_system, final)
                _call_ui(self._record_history_message, "system", final)

                _call_ui(
                    self.app.state.add_message,
                    "system", f"[Compete Code] {objective}",
                )
                if result.winner_response:
                    from .episodes import generate_episode

                    episode = generate_episode(
                        user_content=f"[Compete Code] {objective}",
                        assistant_content=result.winner_response,
                        provider="compete-code",
                        tokens=result.total_tokens,
                        source="orchestration",
                    )
                    _call_ui(self.app.state.add_episode, episode)

            except Exception as e:
                _call_ui(self._clear_progress_indicator, progress)
                _call_ui(self._post_system, f"Code competition error: {e}")
                _call_ui(self._record_history_message, "system", f"Code competition error: {e}")

        screen = self.app.screen
        self._launch_lane(_worker, screen, exclusive=False)

    @staticmethod
    def _parse_score_args(args: list[str]) -> "tuple[list[str], str | None] | None":
        """Parse positional manifest/run-root paths plus an optional --verify override.

        Paths may be empty -- /score then falls back to auto-discovery -- so
        only a dangling ``--verify`` with no value is malformed (returns None).
        """
        paths: list[str] = []
        verify_override: str | None = None
        index = 0
        while index < len(args):
            token = args[index]
            key, _, inline = token.partition("=")
            if key == "--verify":
                if inline:
                    verify_override = inline
                    index += 1
                else:
                    index += 1
                    if index >= len(args):
                        return None
                    verify_override = args[index]
                    index += 1
                continue
            paths.append(token)
            index += 1
        return paths, verify_override

    @staticmethod
    def _render_leaderboard(leaderboard: "Leaderboard") -> str:
        """A markdown leaderboard table: Rank, Model, Gate, Quality, Cache%, ..."""
        lines = [
            f"Leaderboard ({len(leaderboard.rows)} competitor(s)):",
            "",
            "| Rank | Model | Gate | Quality | Cache% | $Cost | Turns | Tok/s | Files | Notes |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for index, row in enumerate(leaderboard.rows, start=1):
            quality = f"{row.quality_total}/15" if row.quality_total is not None else "-"
            rank = f"{index} (DQ)" if row.disqualified else str(index)
            cache = f"{row.cache_hit_pct:.1f}%" if row.cache_hit_pct is not None else "n/a"
            # Turn count is a cost term in its own right; "n/a" where the run
            # never recorded it, never a fabricated 0.
            turns = str(row.turns) if row.turns is not None else "n/a"
            tok_s = f"{row.tok_per_s:.0f}" if row.tok_per_s is not None else "n/a"
            notes = "; ".join(n for n in (row.quality_summary, *row.notes) if n)
            # A pipe or newline in the LLM summary would break the markdown row.
            notes = notes.replace("|", "/").replace("\n", " ")
            lines.append(
                f"| {rank} | {row.model or row.label} | {row.gate} | {quality} | "
                f"{cache} | ${row.cost:.4f} | {turns} | {tok_s} | "
                f"{len(row.changed_files)} | {notes} |"
            )
        return "\n".join(lines)

    @staticmethod
    def _write_scores_json(leaderboard: "Leaderboard") -> str:
        """Write the leaderboard as JSON next to the first manifest; "" on failure."""
        if not leaderboard.manifest_paths:
            return ""
        from dataclasses import asdict

        out_path = Path(leaderboard.manifest_paths[0]).with_name("scores.json")
        payload = {
            "manifest_paths": list(leaderboard.manifest_paths),
            "rows": [asdict(row) for row in leaderboard.rows],
        }
        try:
            out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        except OSError:
            return ""
        return str(out_path)

    def _cmd_score(self, args: list[str]) -> None:
        """Score a --list competition run's worktrees into a ranked leaderboard."""
        parsed = self._parse_score_args(args)
        if parsed is None:
            self._post_system('Usage: /score <manifest-or-run-root>... [--verify "<cmd>"]')
            return
        paths, verify_override = parsed

        cli_app = getattr(self.app, "cli_app", None)
        if cli_app is None:
            self._post_system("Score requires CLI app.")
            return

        if not paths:
            from .swarm.scoring import discover_latest_manifest

            discovered = discover_latest_manifest()
            if not discovered:
                self._post_system(
                    "No manifest path given and none found under the worktree "
                    "cache root. Run /compete --list first, or pass a "
                    "manifest/run-root path."
                )
                return
            paths = [discovered]

        from .swarm import CompetitionOrchestrator

        try:
            judge_name = CompetitionOrchestrator(cli_app)._judge_provider
        except Exception as exc:
            self._post_system(f"Score requires a judge provider: {exc}")
            return
        judge_provider = cli_app.providers.get(judge_name)
        if judge_provider is None:
            self._post_system(f"Judge provider '{judge_name}' is not available.")
            return

        self._post_system(f"Scoring: {', '.join(paths)}\nJudge: {judge_name}")
        self._record_command_line(f"/score {' '.join(args)}", title="[Score] competition")
        progress = self._mount_progress_indicator(f"scoring {len(paths)} manifest(s)")

        def _call_ui(fn, *call_args) -> None:
            caller = getattr(self.app, "call_from_thread", None)
            if callable(caller):
                caller(fn, *call_args)
            else:
                fn(*call_args)

        def _worker() -> None:
            try:
                from .swarm.scoring import CompetitionScorer

                scorer = CompetitionScorer(
                    paths, judge_provider, verify_command_override=verify_override,
                )
                leaderboard = scorer.score()

                if not leaderboard.manifest_paths:
                    final = f"No readable manifest found at: {', '.join(paths)}"
                elif not leaderboard.rows:
                    final = "Manifest(s) loaded but contained no competitors."
                else:
                    final = self._render_leaderboard(leaderboard)
                    scores_path = self._write_scores_json(leaderboard)
                    if scores_path:
                        final += f"\n\nScores written to: {scores_path}"

                _call_ui(self._clear_progress_indicator, progress)
                _call_ui(self._post_system, final)
                _call_ui(self._record_history_message, "system", final)
            except Exception as e:
                _call_ui(self._clear_progress_indicator, progress)
                _call_ui(self._post_system, f"Score error: {e}")
                _call_ui(self._record_history_message, "system", f"Score error: {e}")

        screen = self.app.screen
        self._launch_lane(_worker, screen, exclusive=False)

    def _cmd_episodes(self, args: list[str]) -> None:
        """Show episode history."""
        self._record_command_line("/episodes", title="/episodes")
        episodes = self.app.state.episodes
        if not episodes:
            self._post_system("No episodes recorded yet.")
            self._record_history_message("system", "No episodes recorded yet.")
            return

        lines = [f"Episode history ({len(episodes)} episodes):"]
        for ep in episodes[-10:]:  # Show last 10
            actions = ", ".join(ep.actions[:3]) if ep.actions else "none"
            artifacts = ", ".join(ep.artifacts[:3]) if ep.artifacts else "none"
            lines.append(
                f"\n  [{ep.id}] {ep.provider}\n"
                f"    Objective: {ep.objective[:80]}\n"
                f"    Actions: {actions}\n"
                f"    Files: {artifacts}\n"
                f"    Tokens: {ep.tokens_consumed:,}"
            )

        output = "\n".join(lines)
        self._post_system(output)
        self._record_history_message("system", output)

    def _get_branching_session(self):
        """Lazy-init branching session for the current session."""
        return self.app.get_branching_session()

    def _cmd_tree(self, args: list[str]) -> None:
        """Show the session branch tree."""
        self._record_command_line("/tree", title="/tree")
        try:
            bs = self._get_branching_session()
            tree_str = bs.format_tree()
            self._post_system(tree_str)
            self._record_history_message("system", tree_str)
        except Exception as e:
            self._post_system(f"Tree error: {e}")
            self._record_history_message("system", f"Tree error: {e}")

    def _cmd_branch(self, args: list[str]) -> None:
        """Create a branch at the current point."""
        label = " ".join(args) if args else f"branch-{len(self.app.state.messages)}"
        self._record_command_line(f"/branch {' '.join(args)}".rstrip(), title=f"/branch {label}")

        try:
            bs = self._get_branching_session()
            screen = self.app.screen
            provider = getattr(screen, "_active_provider", "")
            branch = bs.create_branch(label=label, provider=provider)
            output = (
                f"Branch '{branch.label}' created (id: {branch.branch_id})\n"
                f"Branching from message: {branch.leaf_id[:12] if branch.leaf_id else 'root'}"
            )
            self._post_system(output)
            self._record_history_message("system", output)
        except Exception as e:
            self._post_system(f"Branch error: {e}")
            self._record_history_message("system", f"Branch error: {e}")
