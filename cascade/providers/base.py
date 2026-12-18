"""Base provider interface for all AI models."""

from abc import ABC, abstractmethod
from contextlib import contextmanager
import os
import threading
from typing import Optional, Iterator, Callable, TypedDict, TYPE_CHECKING
from dataclasses import dataclass, field

from .usage import Usage
from ..context.cache_probe import CacheProbe

if TYPE_CHECKING:
    from ..hooks import HookRunner
    from ..tools.schema import ToolDef


# The chat tool-loop's round ceiling: a runaway backstop, NOT a work budget.
# Real loops are caught by the doom-loop guard (consecutive-identical calls) and
# the denial limit, both of which fire on behaviour rather than a step count. A
# lower cap (tried at 50) stopped genuine ports mid-file and forced "continue"
# every few minutes -- each resume re-sends the whole context, strictly worse
# than letting the turn finish. The interactive, headless, and sub-agent paths
# all pass this one value so they behave identically -- the base default of 5 on
# ``ask_with_tools`` is only for a caller that does not opt into a full turn.
CHAT_TOOL_MAX_ROUNDS = 400


class Message(TypedDict, total=False):
    """A single conversation message passed to providers."""

    role: str       # "user" | "assistant" | "system"
    content: str
    provider: str   # which provider generated this (for cross-model context)
    # Optional image attachments as provider-agnostic REFERENCES, resolved to
    # native image parts only at the wire seam (see providers._image_parts).
    # Each entry: {"kind": "path"|"url", "ref": <abspath-or-url>, "mime": <str>}.
    # `content` stays a plain string everywhere; images ride alongside it so the
    # ~10 sites that assume str content are untouched.
    images: list[dict]
    wire_turn: dict  # same-model native assistant/tool exchange; never cross-provider


@dataclass(frozen=True)
class ToolEvent:
    """Progress event emitted during tool-calling rounds."""

    # "assistant_text" carries narration the model produced on a round that
    # then went on to call tools. It is a turn event rather than a separate
    # channel so consumers receive one ordered stream: the UI can interleave
    # prose with tool rows in true order, and history can persist the whole
    # turn instead of only its final sentence.
    # "notice" is transient status (a retry, a wait) -- shown, never persisted.
    # "text_delta" carries a coalesced prose fragment as it streams (same channel
    # as "assistant_text", but incremental): the UI appends it to one open live
    # widget rather than mounting a fresh block per fragment.
    # "tool_pending" fires the moment a streamed tool call's name is known, while
    # its arguments (for a write, the file body) are still arriving: the UI labels
    # which tool is being prepared so a long write does not look idle. Pre-tool,
    # not a result -- it must not seal an open narration widget. The later
    # "tool_start" overwrites the label when the call actually executes.
    kind: str  # "tool_start" | "tool_done" | "assistant_text" | "notice" | "text_delta" | "tool_pending"
    tool_name: str
    round_num: int
    max_rounds: int
    tool_input: dict = field(default_factory=dict)
    tool_output: str = ""
    text: str = ""
    # Who produced the event: "" for the turn's own model, or the model of a
    # helper whose progress assign forwards onto its caller's stream. The UI
    # shows a helper's calls in that helper's own view, never as the turn's.
    agent: str = ""


ToolEventCallback = Optional[Callable[[ToolEvent], None]]


@dataclass
class ProviderConfig:
    """Configuration for a provider."""
    api_key: str = field(repr=False)
    model: str
    base_url: Optional[str] = None
    temperature: float = 0.7
    max_tokens: Optional[int] = None
    # Explicit OpenRouter reasoning controls; None preserves per-model defaults.
    reasoning: Optional[dict] = None
    fallback_model: Optional[str] = None
    # The model's real context window in tokens when explicitly configured
    # (local/glm ship 32768). None means "unknown" — resolve through
    # cascade.context.budget.window_for, the single accounting authority.
    context_window: Optional[int] = None
    # Prompt-token count above which this model's price steps up (luna doubles
    # prompt and cache-read above 272,000). Discovered from OpenRouter endpoint
    # metadata when unset; None means "prices flat", which is every other lane.
    price_cliff_tokens: Optional[int] = None
    # Whether compaction should PREFER to stay under that cliff. Default on: it
    # silently halves the dominant cost term. Off trades money for context that
    # is never interrupted before the window itself demands it.
    respect_price_cliff: bool = True
    # OpenRouter upstream-host routing preferences, passed straight through as
    # the request's "provider" field (e.g. {"order": [...], "allow_fallbacks":
    # True}). Pins good-quant hosts so throughput-sorted routing cannot silently
    # truncate completions. None means send no routing hint.
    provider_preferences: Optional[dict] = None
    # Transport-level fallback: the provider NAME a request reruns on when this
    # endpoint has produced nothing (connection failure, or no first token
    # within first_token_deadline seconds). Wired to a live instance by
    # CascadeCore after all providers are built.
    fallback_provider: Optional[str] = None
    first_token_deadline: Optional[float] = None
    # Stream the MAIN tool loop over SSE instead of a blocking POST per round.
    # Default ON: transport equivalence is differential-tested (streaming and
    # blocking return byte-identical (final_text, tool_log) and payload
    # sequences), so streaming is the safe default and it closes the 524 window
    # while putting prose on screen within a second. Only the OpenAI-compatible
    # lanes read this flag; claude/gemini ignore it in ``ask_with_tools`` (their
    # native loops always block), so the default is transport-neutral for them.
    # A live config (~/.config/cascade/config.yaml overrides repo defaults) can
    # still set it False to force the blocking transport.
    stream_tool_loop: bool = True
    auth_mode: str = "auto"
    auth_file: Optional[str] = None
    reasoning_effort: str = "low"
    acp_command: Optional[list[str]] = None
    acp_home: Optional[str] = None
    # Seconds an ACP agent may go silent -- no protocol message from it and no
    # bridged tool call executed for it -- before its turn fails. It bounds
    # silence, not work: a turn that keeps making progress may run longer.
    acp_timeout: float = 300.0
    acp_models: Optional[list[dict]] = None
    models: list[str] | dict[str, str] | None = None
    discover_models: bool = True

    @property
    def effective_price_cliff(self) -> Optional[int]:
        """The cliff budget accounting should honor, or None when it should not.

        One place resolves the toggle so every call site reads the same answer,
        whether the cliff came from config or from live endpoint metadata.
        """
        return self.price_cliff_tokens if self.respect_price_cliff else None


class BaseProvider(ABC):
    """Abstract base class for all AI providers."""

    _ACTIVITY_PREFIX = "[[cascade_activity]] "

    def __init__(self, config: ProviderConfig):
        self.config = config
        self.last_wire_turn: dict = {}
        self.name = self.__class__.__name__
        # The operator-configured baseline, captured before any provider
        # derives metadata into the live config (OpenRouter re-snapshots this
        # in its own __init__ for the same reason). Every clone site MUST
        # build from pristine_config, never from config: a derived context
        # window or price cliff copied onto a clone running a different model
        # reads as an operator pin for limits that model does not have.
        self.configured_baseline = config
        self._last_usage: Optional[Usage] = None
        self._last_round_usage: Optional[Usage] = None
        # How many tool-loop rounds the last call took. A turn-count cost
        # metric reads this; None until a tool loop has run.
        self._last_rounds: Optional[int] = None
        # Spans turns on purpose: the classic prefix-cache break is a tool
        # description or system edit made BETWEEN turns, invisible within one.
        # Claude overrides this in its own __init__; the OpenAI family threads
        # it into openai_ask_with_tools.
        self._cache_probe = CacheProbe()
        # Who ACTUALLY served the last request, as (provider name, model).
        # None means this provider served it itself. A latency fallback sets
        # this so cost and on-screen attribution follow the endpoint that did
        # the work -- crediting a paid fallback to a free self-hosted lane
        # would silently report $0.00 for real spend.
        self._last_served_by: Optional[tuple[str, str]] = None
        # Wired by CascadeCore after construction so TOOL_CALL/TOOL_RESULT
        # hooks fire inside every provider tool loop. None disables hooks.
        self.hook_runner: Optional["HookRunner"] = None
        # The shared PermissionEngine, wired alongside hook_runner. Every
        # tool loop passes it into its ToolExecutor; None disables gating.
        self.permission_engine = None
        self._last_activity: Optional[str] = None
        self._last_activity_key: Optional[str] = None
        self._emit_activity: bool = False
        self._workdir_override: Optional[str] = None
        self._cancellation = threading.local()

    def model_choices(self) -> list[tuple[str, str]]:
        """Return provider-specific (ID, label) pairs using metadata only.

        Adapters may implement this for a provider's API catalog or a local
        harness inventory. The picker calls it off the UI thread.
        """
        return []

    def record_wire_turn(self, messages: list[dict], format: str = "openai", *, model: str | None = None) -> None:
        """Keep a detached native turn for same-model continuation and persistence."""
        import json
        # Never let a partial/failed turn reuse a previous turn's state.
        self.last_wire_turn = {}
        if not messages:
            return
        encoded = json.dumps(messages, ensure_ascii=False)
        if len(encoded) <= 2_000_000:
            self.last_wire_turn = {"model": model or self.config.model, "format": format,
                                   "messages": json.loads(encoded)}
        checkpoint = getattr(self, "wire_checkpoint_callback", None)
        if checkpoint is not None:
            checkpoint()

    @property
    def last_usage(self) -> Optional[Usage]:
        """Usage accumulated over the last call (all tool rounds) — spend."""
        return self._last_usage

    @property
    def last_served_by(self) -> Optional[tuple[str, str]]:
        """``(provider, model)`` that served the last request, or None for self."""
        return self._last_served_by

    @property
    def last_round_usage(self) -> Optional[Usage]:
        """Usage of the final request round only — the context anchor.

        Its prompt side already covers the whole conversation the model
        saw, so context accounting must use this, never the accumulated
        ``last_usage`` (which re-counts the prompt once per tool round).
        """
        return self._last_round_usage

    @property
    def last_rounds(self) -> Optional[int]:
        """Number of tool-loop rounds the last call took, or None.

        A native single-shot response (no tool calls) is one round. The
        turn-count cost metric reads this to price a turn by its round trips.
        """
        return self._last_rounds

    @property
    def last_activity(self) -> Optional[str]:
        """Most recent activity status from CLI proxy, or None."""
        return self._last_activity

    def _activity(self, message: str) -> Optional[str]:
        """Encode a status line into a chunk the TUI can detect."""
        if not self._emit_activity:
            return None
        return f"{self._ACTIVITY_PREFIX}{message}"

    def reset_activity_state(self) -> None:
        """Clear cached activity so duplicate suppression is per-request."""
        self._last_activity = None
        self._last_activity_key = None

    def get_working_directory(self) -> str:
        """Return the provider's effective working directory."""
        return self._workdir_override or os.getcwd()

    @contextmanager
    def working_directory(self, path: str):
        """Temporarily override the provider working directory."""
        previous = self._workdir_override
        self._workdir_override = path
        try:
            yield
        finally:
            self._workdir_override = previous

    @contextmanager
    def cancellation_scope(self, token):
        """Attach a cooperative token to provider work in the current thread."""
        previous = getattr(self._cancellation, "token", None)
        self._cancellation.token = token
        try:
            yield
        finally:
            self._cancellation.token = previous

    def raise_if_cancelled(self) -> None:
        """Raise the attached token's cancellation exception, if any."""
        token = getattr(self._cancellation, "token", None)
        if token is not None:
            token.checkpoint()

    def is_cancelled(self) -> bool:
        token = getattr(self._cancellation, "token", None)
        return bool(token is not None and token.cancelled)

    def cancellation_token(self):
        """Return the token attached to this thread, if any."""
        return getattr(self._cancellation, "token", None)

    @contextmanager
    def cancellation_callback(self, callback):
        """Register resource cleanup for the current token for one context."""
        token = self.cancellation_token()
        remove = token.add_cancel_callback(callback) if token is not None else None
        try:
            yield
        finally:
            if remove is not None:
                remove()

    def _filter_activity(self, chunks: Iterator[str]) -> Iterator[str]:
        """Strip activity prefix messages from stream, storing them for TUI access."""
        for chunk in chunks:
            if isinstance(chunk, str) and chunk.startswith(self._ACTIVITY_PREFIX):
                activity = chunk[len(self._ACTIVITY_PREFIX):].strip()
                activity_key = " ".join(activity.split())
                if activity_key and activity_key == self._last_activity_key:
                    continue
                self._last_activity = activity_key or activity
                self._last_activity_key = activity_key or None
                continue
            yield chunk

    @staticmethod
    def _condense_system_for_cli(system: str) -> str:
        """Strip verbose boilerplate from system prompt for CLI proxy mode.

        CLI proxy passes system instructions inside the prompt text, so
        a multi-kilobyte system prompt overwhelms the actual user request.
        Keep identity and mode directive, drop quality gates / workflow /
        conventions that the underlying model already knows.
        """
        if not system:
            return ""
        lines = system.split("\n")
        kept: list[str] = []
        skip_sections = {
            "Quality Gates:", "Workflow:", "Tool Use:",
            "Conventions:", "Current date:",
        }
        skipping = False
        for line in lines:
            stripped = line.strip()
            if any(stripped.startswith(s) for s in skip_sections):
                skipping = True
                continue
            # A new non-indented non-empty line after a skipped section
            # means we hit the next section — check if it's also skippable
            if skipping and stripped and not line.startswith(" ") and not line.startswith("-"):
                if not any(stripped.startswith(s) for s in skip_sections):
                    skipping = False
            if not skipping:
                kept.append(line)
        # Collapse runs of blank lines
        result: list[str] = []
        for line in kept:
            if line.strip() == "" and result and result[-1].strip() == "":
                continue
            result.append(line)
        return "\n".join(result).strip()

    # Per-message cap for raw history sent to CLI proxies, and the overall
    # context budget (excluding the current request, which is always full).
    # The old 6-messages-at-500-chars condensation starved the dominant
    # subscription path of nearly all conversation memory.
    _CLI_CONTEXT_MESSAGE_CAP = 2_000
    _CLI_CONTEXT_BUDGET = 24_000

    # Injected context blocks are already compact by construction (episode
    # index + structured compaction summary) -- never truncate them.
    _CLI_CONTEXT_BLOCK_PREFIXES = (
        "[Prior session context]",
        "[Conversation summary]",
        "[Context from",
    )

    def _condense_for_cli(self, messages: list[Message]) -> str:
        """Build a single prompt string from a messages list for CLI proxy mode.

        The last message is the current request, sent in full. Earlier
        messages become context: injected context blocks (episodes /
        compaction summary) are preserved whole; raw turns are capped per
        message and fitted newest-first into an overall budget, then
        re-ordered chronologically.
        """
        if not messages:
            return ""
        current_prompt = messages[-1]["content"]
        earlier = messages[:-1]
        if not earlier:
            return current_prompt

        # Partition: injected context blocks are ALWAYS included (they are
        # the sole carrier of compacted history -- dropping them under
        # budget pressure would be silent amnesia); the budget governs raw
        # turns only, shrunk by whatever the blocks consume.
        blocks: list[tuple[int, str]] = []
        raw_turns: list[tuple[int, str]] = []
        for idx, msg in enumerate(earlier):
            content = msg["content"]
            if content.startswith(self._CLI_CONTEXT_BLOCK_PREFIXES):
                blocks.append((idx, content))
                continue
            role_label = "User" if msg["role"] == "user" else "Assistant"
            if len(content) > self._CLI_CONTEXT_MESSAGE_CAP:
                elided = len(content) - self._CLI_CONTEXT_MESSAGE_CAP
                content = (
                    content[: self._CLI_CONTEXT_MESSAGE_CAP]
                    + f" [... {elided} chars elided]"
                )
            raw_turns.append((idx, f"{role_label}: {content}"))

        block_chars = sum(len(text) for _, text in blocks)
        raw_budget = max(self._CLI_CONTEXT_BUDGET - block_chars, 4_000)

        kept: list[tuple[int, str]] = list(blocks)
        total = 0
        for idx, line in reversed(raw_turns):
            if total + len(line) > raw_budget and total > 0:
                break
            kept.append((idx, line))
            total += len(line) + 1
        kept.sort(key=lambda pair: pair[0])

        return (
            "Previous conversation context:\n"
            + "\n".join(text for _, text in kept)
            + "\n\nCurrent request:\n"
            + current_prompt
        )

    @abstractmethod
    def ask(self, messages: list[Message], system: Optional[str] = None) -> str:
        """Send messages and get a complete response."""
        pass

    def ask_single(self, prompt: str, system: Optional[str] = None) -> str:
        """Convenience: single-prompt call. Wraps ask()."""
        return self.ask([{"role": "user", "content": prompt}], system)

    @abstractmethod
    def stream(
        self,
        messages: list[Message],
        system: Optional[str] = None,
    ) -> Iterator[str]:
        """Stream tokens from the provider."""
        pass

    def stream_single(self, prompt: str, system: Optional[str] = None) -> Iterator[str]:
        """Convenience: single-prompt call. Wraps stream()."""
        return self.stream([{"role": "user", "content": prompt}], system)

    @abstractmethod
    def compare(self, prompt: str, system: Optional[str] = None) -> dict:
        """Generate and return structured comparison data."""
        pass

    def ask_with_tools(
        self,
        messages: list[Message],
        tools: dict[str, "ToolDef"],
        system: Optional[str] = None,
        max_rounds: int = 5,
        on_tool_event: ToolEventCallback = None,
        on_pending_message: "Optional[Callable[[], Optional[str]]]" = None,
    ) -> tuple[str, list[dict]]:
        """Ask with tool calling support.

        Subclasses implement provider-native tool calling. The default
        falls back to a plain ask() with no tool support.

        ``on_pending_message`` is consulted at each round boundary; when it
        returns text (a prompt the user queued mid-turn), the loop injects it
        so a follow-up lands at the next tool-call boundary (codex-style)
        instead of only after the turn. Providers that do not support it fall
        back to dispatch-on-completion.

        Returns:
            Tuple of (final_text_response, tool_calls_log).
        """
        self.raise_if_cancelled()
        response = self.ask(messages, system)
        self.raise_if_cancelled()
        return response, []

    def get_fallback_model(self) -> Optional[str]:
        """Return a cheaper/faster model to fall back to on rate limits.

        Subclasses override to provide provider-specific fallback logic.
        Returns None when no fallback is available.
        """
        return None

    def validate(self) -> bool:
        """Validate provider configuration and connectivity."""
        return bool(self.config.api_key and self.config.model)

    def ping(self) -> bool:
        """Test connectivity with a minimal API call. Returns True on success."""
        try:
            result = self.ask_single("Reply with the single word OK.")
            return bool(result and len(result.strip()) > 0)
        except Exception:
            return False
