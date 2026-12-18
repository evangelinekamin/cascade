"""Anthropic Claude provider implementation."""

from typing import Optional, Iterator, TYPE_CHECKING
import json
import os
import shutil
import subprocess
from tempfile import TemporaryDirectory
from ._interruptible_http import interruptible_stream
import httpx
from dataclasses import replace
from pathlib import Path
from .base import BaseProvider, ProviderConfig, Message, ToolEvent, ToolEventCallback
from ._cli_proxy import CLIProxyConfig, ClaudeEventHandler, stream_cli_proxy
from ._image_parts import content_for_anthropic
from ._model_catalog import fetch_model_rows, model_pairs
from ._openai_tools import (
    _CHARS_PER_TOKEN,
    _post_with_retry,
    _CONTEXT_BUDGET_FRACTION,
    _KEEP_RECENT_MESSAGES,
    _TRUNCATION_ABORT,
    _invalidates_read,
    _read_dedup_key,
)
from .registry import register_provider
from .usage import Usage
from ..context.budget import window_for
from ..context.cache_probe import CacheProbe
from ..swarm.lifecycle import RunCancelled

if TYPE_CHECKING:
    from ..tools.schema import ToolDef


# Opus 4.7+, Sonnet 5, and the Fable/Mythos family reject sampling params
# (temperature / top_p / top_k) with a 400. Older models still accept them.
_NO_SAMPLING_TAGS = ("opus-4-7", "opus-4-8", "sonnet-5", "fable-5", "mythos")


def _accepts_sampling(model: str) -> bool:
    return not any(tag in model for tag in _NO_SAMPLING_TAGS)


# Anthropic has no same-provider model fallback to absorb an overload the way
# OpenRouter does, so this lane retries the statuses that one delegates: 429
# (rate limit), 503, and 529 (overloaded_error) -- the last being Anthropic's
# own signal and the single most common way a long turn dies.
_ANTHROPIC_RETRY_STATUSES = frozenset({408, 409, 425, 429, 500, 502, 503, 504, 529})


class _AccumulatingClaudeEventHandler(ClaudeEventHandler):
    """Sum output across ``claude -p``'s internal turns.

    ``claude -p`` runs a whole agentic solve in one subprocess, emitting a
    message_start/message_delta pair per internal turn. The base handler keeps
    only the latest turn's usage, so an 8k-line solve reported a single turn's
    output. Bank each finished turn: ``total_usage`` is the accumulated spend,
    while the base ``last_usage`` stays the final-turn context anchor.
    """

    def __init__(self) -> None:
        super().__init__()
        self.total_usage: Optional[Usage] = None
        self._turn_usage: Optional[Usage] = None
        self.session_id = ""
        self.on_session = None

    def on_json_event(self, event: dict) -> Iterator[tuple[str, str]]:
        if isinstance(event.get("session_id"), str):
            self.session_id = event["session_id"]
            if self.on_session:
                self.on_session(self.session_id)
        inner = event.get("event") if event.get("type") == "stream_event" else None
        inner_type = inner.get("type") if isinstance(inner, dict) else None
        if inner_type == "message_start":
            self.bank_final_turn()  # a new turn begins: commit the finished one
        yield from super().on_json_event(event)
        # message_start seeds the turn's input; message_delta finalizes its
        # output. The result event (which overwrites last_usage with the final
        # turn only) is deliberately not folded in a second time.
        if inner_type in ("message_start", "message_delta"):
            self._turn_usage = self.last_usage

    def bank_final_turn(self) -> None:
        """Fold the in-flight turn into the accumulated total."""
        if self._turn_usage is not None:
            self.total_usage = (
                self._turn_usage
                if self.total_usage is None
                else self.total_usage.add(self._turn_usage)
            )
            self._turn_usage = None


def _estimate_anthropic_tokens(messages: list[dict]) -> int:
    """Rough token count (~1 token / 4 chars) for Anthropic api_message dicts.

    Counts string content, tool_use inputs, and tool_result content -- where
    accumulated file reads pile up. Mirrors the OpenAI-loop estimator.
    """
    chars = 0
    for message in messages:
        content = message.get("content")
        if isinstance(content, str):
            chars += len(content)
        elif isinstance(content, list):
            for block in content:
                if not isinstance(block, dict):
                    continue
                kind = block.get("type")
                if kind == "text":
                    chars += len(block.get("text") or "")
                elif kind == "tool_use":
                    chars += len(json.dumps(block.get("input") or {}, default=str))
                elif kind == "tool_result" and isinstance(block.get("content"), str):
                    chars += len(block["content"])
    return chars // _CHARS_PER_TOKEN


def _compact_anthropic_tool_results(
    messages: list[dict], budget: int, keep_recent: int,
) -> list[dict]:
    """Elide old, large tool_result blocks to a stub so *messages* fits *budget*.

    Only the inner content string of a tool_result is replaced -- the block, its
    ``tool_use_id``, and every tool_use stay in place, so the Anthropic
    tool_use/tool_result pairing contract is never broken. Protects the first
    user turn (the task) and the most recent *keep_recent* messages. Pure:
    returns new dicts on eviction; the input list is never mutated.
    """
    if _estimate_anthropic_tokens(messages) <= budget:
        return messages
    protected: set[int] = set()
    for idx, message in enumerate(messages):
        if message.get("role") == "user":
            protected.add(idx)
            break
    if keep_recent > 0:
        protected.update(range(max(0, len(messages) - keep_recent), len(messages)))

    result = [dict(message) for message in messages]
    for idx, message in enumerate(result):
        if _estimate_anthropic_tokens(result) <= budget:
            break
        if idx in protected or not isinstance(message.get("content"), list):
            continue
        new_blocks: list = []
        changed = False
        for block in message["content"]:
            if (
                isinstance(block, dict)
                and block.get("type") == "tool_result"
                and isinstance(block.get("content"), str)
            ):
                original = block["content"]
                stub = f"[elided to fit context: tool result, {len(original)} chars]"
                if len(stub) < len(original):
                    new_blocks.append({**block, "content": stub})
                    changed = True
                    continue
            new_blocks.append(block)
        if changed:
            result[idx] = {**message, "content": new_blocks}
    return result


def _supersede_anthropic_read(
    api_messages: list[dict], tool_use_id: str, path: str,
) -> None:
    """Retire the older copy of a re-read file, in place.

    The Anthropic twin of ``_supersede_read``: a tool_result lives as a block
    inside a user message's content list, so the block is rewritten rather than
    the message. Called only after the fresh read succeeded.
    """
    stub = f"[superseded by a newer read of {path} below]"
    for index, message in enumerate(api_messages):
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for position, block in enumerate(content):
            if (
                not isinstance(block, dict)
                or block.get("type") != "tool_result"
                or block.get("tool_use_id") != tool_use_id
            ):
                continue
            body = block.get("content")
            # Never grow the payload: an already-elided result stays as it is.
            if isinstance(body, str) and len(stub) < len(body):
                blocks = list(content)
                blocks[position] = {**block, "content": stub}
                api_messages[index] = {**message, "content": blocks}
            return


def _elided_read_ids(before: list[dict], after: list[dict]) -> set[str]:
    """tool_use ids whose tool_result content was elided by compaction.

    Compares the pre/post message lists block-by-block: a tool_result whose
    inner content string changed was stubbed to fit budget, so any read-dedup
    entry pointing at it must be dropped -- otherwise a repeat read is told
    "[already read above]" while the bytes it named are gone.
    """
    ids: set[str] = set()
    for old, new in zip(before, after):
        old_blocks = old.get("content")
        new_blocks = new.get("content")
        if not isinstance(old_blocks, list) or not isinstance(new_blocks, list):
            continue
        for ob, nb in zip(old_blocks, new_blocks):
            if (
                isinstance(ob, dict)
                and isinstance(nb, dict)
                and ob.get("type") == "tool_result"
                and ob.get("content") != nb.get("content")
            ):
                tid = nb.get("tool_use_id")
                if tid:
                    ids.add(tid)
    return ids


def _retry_notice(on_tool_event, max_rounds: int):
    """A callback that surfaces a retry wait, or None when nobody is listening."""
    if on_tool_event is None:
        return None

    def _notice(attempt: int, delay: float, reason: str) -> None:
        on_tool_event(ToolEvent(
            kind="notice", tool_name="", round_num=0, max_rounds=max_rounds,
            text=f"{reason} -- retrying in {delay:.0f}s (attempt {attempt})",
        ))

    return _notice


def _prefix_cache_control() -> dict:
    """cache_control for the STABLE prefix breakpoints (tools, system).

    Defaults to the 1-hour TTL: agent sessions routinely idle past the 5-minute
    window (a test run, a review, a meeting), and one cold miss on the full
    prefix costs far more than the 2x write premium. Set
    ``CASCADE_CACHE_RETENTION=short`` to restore the 5-minute default.

    The rolling history breakpoint stays 5-minute: Anthropic requires 1h
    entries to precede 5m ones, and tools/system render before messages, so
    the order is valid by construction.
    """
    if _long_cache_retention():
        return {"type": "ephemeral", "ttl": "1h"}
    return {"type": "ephemeral"}


def _long_cache_retention() -> bool:
    return os.getenv("CASCADE_CACHE_RETENTION", "long").lower() not in (
        "short", "5m", "off", "0",
    )


def _cache_last_message(api_messages: list[dict]) -> list[dict]:
    """Return a copy of *api_messages* with an ephemeral cache breakpoint on the
    last message's final content block.

    Anthropic caches the contiguous prefix up to each ``cache_control`` block.
    The system prompt and tools are already pinned, but the conversation history
    is not -- so without this every turn re-bills the entire growing message tail
    at full input price. Advancing a breakpoint to the tail each turn is the
    rolling-cache pattern: the next turn reads this whole prefix at cache rates
    and only the new delta is fresh.

    The breakpoint is added to a COPY (never mutating the caller's list), because
    the tool loop reuses ``api_messages`` across rounds and a persisted breakpoint
    would accumulate past Anthropic's four-breakpoint limit. Returns the input
    unchanged when there is nothing to mark.
    """
    if not api_messages:
        return api_messages
    *head, last = api_messages
    content = last.get("content")
    if isinstance(content, str):
        if not content:
            return api_messages
        new_content = [
            {"type": "text", "text": content, "cache_control": {"type": "ephemeral"}}
        ]
    elif isinstance(content, list) and content:
        new_content = list(content)
        new_content[-1] = {**new_content[-1], "cache_control": {"type": "ephemeral"}}
    else:
        return api_messages
    return [*head, {**last, "content": new_content}]


@register_provider("claude")
class ClaudeProvider(BaseProvider):
    """Anthropic Claude API provider.

    Supports both standard API keys and OAuth tokens from Claude Code CLI.
    OAuth tokens (``sk-ant-oat01`` prefix) are proxied through `claude -p`.
    """

    def __init__(self, config: ProviderConfig):
        super().__init__(config)
        self.base_url = config.base_url or "https://api.anthropic.com/v1"
        # Spans turns on purpose: the classic break is a tool description
        # or system-prompt edit BETWEEN turns, invisible within one.
        self._cache_probe = CacheProbe()
        self.client = httpx.Client(timeout=60.0)
        self._use_oauth_cli = config.api_key.startswith("sk-ant-oat01")
        self._claude_bin = shutil.which("claude")
        self._use_cli_proxy = self._use_oauth_cli and bool(self._claude_bin)
        default_activity = "1" if self._use_cli_proxy else "0"
        self._emit_activity = (
            os.getenv("CASCADE_CLAUDE_ACTIVITY", default_activity).lower()
            not in ("0", "false", "no", "off")
        )

    def get_fallback_model(self) -> Optional[str]:
        """Fall back from Claude Opus to Sonnet on rate limits."""
        if "opus" in self.config.model:
            # Newer Opus (4.7/4.8) has no matching Sonnet version -- use the current Sonnet.
            return "claude-sonnet-5"
        return None

    def model_choices(self) -> list[tuple[str, str]]:
        if self._use_oauth_cli:
            if not self._use_cli_proxy:
                return []
            choices = self._cli_model_choices()
            if choices is not None:
                return choices
            return [
                ("opus", "Opus (Claude Code alias)"),
                ("sonnet", "Sonnet (Claude Code alias)"),
                ("haiku", "Haiku (Claude Code alias)"),
            ]
        catalog = fetch_model_rows(
            self.client, f"{self.base_url.rstrip('/')}/models", self._headers(), params={"limit": 1000},
        )
        return model_pairs(catalog.get("data"), label_key="display_name")

    def _cli_model_choices(self) -> list[tuple[str, str]] | None:
        """Read Claude Code's model menu without starting an inference turn."""
        request = {"type": "control_request", "request_id": "cascade-models",
                   "request": {"subtype": "initialize"}}
        try:
            with TemporaryDirectory(prefix="cascade-claude-models-") as workdir:
                result = subprocess.run(
                    [self._claude_bin, "-p", "--input-format", "stream-json", "--output-format",
                     "stream-json", "--verbose", "--no-session-persistence", "--safe-mode",
                     "--strict-mcp-config", "--tools", ""],
                    cwd=workdir, input=json.dumps(request) + "\n",
                    env={**os.environ, "DISABLE_AUTOUPDATER": "1", "DISABLE_TELEMETRY": "1"},
                    capture_output=True, encoding="utf-8", errors="replace", timeout=6.0,
                )
        except (OSError, subprocess.TimeoutExpired):
            return None
        if result.returncode:
            return None
        for line in result.stdout.splitlines():
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if not isinstance(event, dict) or event.get("type") != "control_response":
                continue
            response = event.get("response")
            if not isinstance(response, dict) or response.get("request_id") != request["request_id"]:
                continue
            payload = response.get("response")
            if response.get("subtype") != "success" or not isinstance(payload, dict):
                return None
            rows = payload.get("models")
            if not isinstance(rows, list):
                return None
            labels = {}
            for row in rows:
                if not isinstance(row, dict) or not isinstance(row.get("value"), str):
                    continue
                model, resolved = row["value"], row.get("resolvedModel")
                label = row.get("displayName")
                label = label if isinstance(label, str) and label else model
                if isinstance(resolved, str) and resolved and resolved not in f"{model} {label}":
                    label = f"{label} ({resolved})"
                labels[model] = label
            return model_pairs(labels)
        return None

    def _headers(self) -> dict:
        headers = {
            "x-api-key": self.config.api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }
        if _long_cache_retention():
            headers["anthropic-beta"] = "extended-cache-ttl-2025-04-11"
        return headers

    def _stream_via_cli(
        self,
        messages: list[Message],
        system: Optional[str] = None,
    ) -> Iterator[str]:
        """Stream assistant text by proxying through ``claude -p``."""
        if not self._claude_bin:
            yield "Error: claude CLI not found in PATH for OAuth mode."
            return

        workdir = self.get_working_directory()
        scope = str(Path(workdir).resolve())
        previous = next((
            (index, message["wire_turn"])
            for index, message in reversed(list(enumerate(messages)))
            if message.get("wire_turn", {}).get("format") == "claude-cli"
            and message["wire_turn"].get("model") == self.config.model
            and message["wire_turn"].get("cwd") == scope
            and message["wire_turn"].get("session_id")
        ), None)
        prompt = self._condense_for_cli(messages[previous[0] + 1:] if previous else messages)
        self.last_wire_turn = {}
        # A CLI proxy owns its tools internally, so map Cascade's popup-free
        # posture to Claude's native modes. Auto uses Claude's background
        # classifier; yolo is the explicit unchecked escape hatch.
        posture = getattr(
            getattr(self, "permission_engine", None), "posture", "auto",
        )
        proxy_mode = {
            "auto": "auto",
            "yolo": "bypassPermissions",
            "safe": "auto",
            "readonly": "plan",
        }.get(posture, "auto")
        cmd = [
            self._claude_bin, "-p", prompt,
            "--output-format", "stream-json",
            "--include-partial-messages", "--verbose",
            "--add-dir", workdir,
            "--permission-mode", proxy_mode,
        ]
        if previous:
            cmd.extend(["--resume", previous[1]["session_id"]])
        if proxy_mode == "auto":
            # Prefer Claude's OS sandbox when available, but keep the classifier
            # usable on machines without bubblewrap/Seatbelt support.
            cmd.extend([
                "--settings",
                json.dumps({
                    "sandbox": {
                        "enabled": True,
                        "failIfUnavailable": False,
                        "autoAllowBashIfSandboxed": True,
                        "allowUnsandboxedCommands": False,
                    },
                }),
            ])
        if self.config.model:
            cmd.extend(["--model", self.config.model])
        if system:
            cmd.extend(["--system-prompt", system])

        handler = _AccumulatingClaudeEventHandler()

        def checkpoint_session(session_id):
            self.last_wire_turn = {"format": "claude-cli", "model": self.config.model,
                                   "cwd": scope, "session_id": session_id, "messages": []}
            callback = getattr(self, "wire_checkpoint_callback", None)
            if callback:
                callback()

        handler.on_session = checkpoint_session
        cfg = CLIProxyConfig(
            binary=self._claude_bin,
            cli_name="claude",
            cmd_args=cmd,
            cwd=workdir,
        )
        cancel_token = self.cancellation_token()
        try:
            if cancel_token is None:
                yield from stream_cli_proxy(cfg, handler, self._emit_activity)
            else:
                yield from stream_cli_proxy(cfg, handler, self._emit_activity, cancel_token)
        finally:
            if handler.session_id:
                self.last_wire_turn = {"format": "claude-cli", "model": self.config.model,
                                       "cwd": scope, "session_id": handler.session_id, "messages": []}
        handler.bank_final_turn()
        if handler.total_usage is not None:
            # Accumulated spend across every internal turn; the base handler's
            # last_usage is the final turn only -- the context-occupancy anchor.
            # NEVER fall back to total_usage for the anchor: it is the SUM over
            # all rounds (each re-sends the growing context), so using it as the
            # last-round size inflates the anchor ~Nx-rounds -- which showed as a
            # 7.4M-token "ctx 999%" and made should_compact strip real context.
            # If the final-turn usage is unknown, None -> honest "ctx ?".
            self._last_usage = handler.total_usage
            self._last_round_usage = handler.last_usage
        elif handler.last_usage:
            self._last_usage = handler.last_usage
            self._last_round_usage = handler.last_usage

    def ask(self, messages: list[Message], system: Optional[str] = None) -> str:
        """Get a complete response from Claude."""
        return "".join(self.stream(messages, system))

    def stream(self, messages: list[Message], system: Optional[str] = None) -> Iterator[str]:
        """Stream tokens from Claude."""
        self._last_usage = None
        self._last_round_usage = None
        self.reset_activity_state()
        if self._use_cli_proxy:
            yield from self._filter_activity(self._stream_via_cli(messages, system))
            return
        if self._use_oauth_cli and not self._claude_bin:
            raise RuntimeError(
                "Claude OAuth token detected, but claude CLI is not in PATH."
            )

        try:
            url = f"{self.base_url}/messages"
            api_messages = [
                {"role": m["role"], "content": content_for_anthropic(m)}
                for m in messages
            ]
            payload = {
                "model": self.config.model,
                "max_tokens": self.config.max_tokens or 2048,
                "stream": True,
                # Roll a cache breakpoint onto the newest message so the next turn
                # reads this whole conversation prefix at cache rates instead of
                # re-billing the growing history as fresh input.
                "messages": _cache_last_message(api_messages),
            }
            if _accepts_sampling(self.config.model):
                payload["temperature"] = self.config.temperature
            if system:
                # Cache the byte-stable system prompt so a long no-tool chat
                # re-reads it at cache rates (mirrors ask_with_tools). Anthropic
                # accepts system as a string or a content-block list.
                payload["system"] = [
                    {"type": "text", "text": system,
                     "cache_control": _prefix_cache_control()},
                ]

            with interruptible_stream(self.client, self.raise_if_cancelled,
                "POST", url, json=payload, headers=self._headers()
            ) as response, self.cancellation_callback(
                getattr(response, "close", lambda: None)
            ):
                response.raise_for_status()
                for line in response.iter_lines():
                    self.raise_if_cancelled()
                    if line.startswith("data: "):
                        try:
                            data = json.loads(line[6:])
                            if data.get("type") == "content_block_delta":
                                if "delta" in data and "text" in data["delta"]:
                                    yield data["delta"]["text"]
                            elif data.get("type") == "message_delta":
                                usage = data.get("usage", {})
                                out_tokens = usage.get("output_tokens", 0)
                                if out_tokens:
                                    prev = self._last_usage or Usage()
                                    self._last_usage = replace(prev, output=out_tokens)
                                    self._last_round_usage = self._last_usage
                            elif data.get("type") == "message_start":
                                usage = data.get("message", {}).get("usage", {})
                                self._last_usage = Usage.from_anthropic(usage)
                                self._last_round_usage = self._last_usage
                        except json.JSONDecodeError:
                            continue
        except httpx.HTTPStatusError as exc:
            raise RuntimeError(str(exc)) from exc
        except httpx.RequestError as exc:
            raise RuntimeError(str(exc)) from exc

    def ask_with_tools(
        self,
        messages: list[Message],
        tools: dict[str, "ToolDef"],
        system: Optional[str] = None,
        max_rounds: int = 5,
        on_tool_event: ToolEventCallback = None,
        on_pending_message=None,  # accepted for interface parity; this loop
        # uses dispatch-on-completion (a mid-loop user block would need to ride
        # the tool_result user turn to keep tool_use/tool_result paired).
    ) -> tuple[str, list[dict]]:
        """Claude-native tool calling using tools array + tool_use/tool_result."""
        if self._use_cli_proxy:
            return self.ask(messages, system), []
        self._last_usage = None
        self._last_round_usage = None
        self._last_rounds = None

        from ..tools.executor import ConcurrentToolExecutor
        from ..tools.permissions import (
            PermissionAbort,
            permission_context_from_messages,
        )

        executor = ConcurrentToolExecutor(
            tools,
            hook_runner=self.hook_runner,
            permissions=self.permission_engine,
            permission_context=permission_context_from_messages(
                messages,
                provider="claude",
                model=self.config.model,
            ),
            on_tool_event=on_tool_event,
        )
        tool_defs = [
            {
                "name": td.name,
                "description": td.description,
                "input_schema": td.parameters,
            }
            for td in tools.values()
        ]
        # Prompt caching (direct API only -- the CLI proxy manages its own).
        # Render order is tools -> system -> messages, so a breakpoint on the
        # last tool and one on the system block cache the whole stable prefix;
        # only the growing message tail pays full price each round.
        if tool_defs:
            tool_defs[-1] = {**tool_defs[-1], "cache_control": _prefix_cache_control()}
        system_blocks = (
            [{"type": "text", "text": system, "cache_control": _prefix_cache_control()}]
            if system
            else None
        )

        api_messages = [
            {"role": m["role"], "content": m["content"]}
            for m in messages
        ]
        tool_log = []
        # Bound accumulated tool results and skip re-reading a known path, as the
        # shared OpenAI loop does -- otherwise every file read is re-sent in full
        # on every round.
        budget = int(
            window_for("claude", self.config.model, self.config.context_window)
            * _CONTEXT_BUDGET_FRACTION
        )
        # dedup_key -> the tool_use id whose tool_result holds that read. When
        # budget compaction later ELIDES that result, the key is dropped so a
        # repeat read re-fetches the file instead of "[already read above]"
        # pointing at content that is gone. Mirrors the shared OpenAI loop.
        seen_reads: dict[tuple[str, str], str] = {}

        text_parts = []
        truncation_streak = 0
        truncation_streak = 0
        for round_num in range(max_rounds):
            self._last_rounds = round_num + 1
            self.raise_if_cancelled()
            _before = api_messages
            api_messages = _compact_anthropic_tool_results(
                api_messages, budget, _KEEP_RECENT_MESSAGES,
            )
            # Drop dedup keys whose read result was just elided.
            if seen_reads and _before is not api_messages:
                elided_ids = _elided_read_ids(_before, api_messages)
                if elided_ids:
                    seen_reads = {
                        key: tid
                        for key, tid in seen_reads.items()
                        if tid not in elided_ids
                    }
            payload = {
                "model": self.config.model,
                "max_tokens": self.config.max_tokens or 2048,
                # A rolling breakpoint on the tail (a fresh copy -- never persisted
                # into api_messages, which grows each round and would otherwise
                # accumulate breakpoints past Anthropic's limit of four) lets each
                # round read the prior round's prefix at cache rates. This is the
                # dominant cost in an agentic loop, which re-sends a growing
                # history every round.
                "messages": _cache_last_message(api_messages),
                "tools": tool_defs,
            }
            if _accepts_sampling(self.config.model):
                payload["temperature"] = self.config.temperature
            if system_blocks:
                payload["system"] = system_blocks

            url = f"{self.base_url}/messages"
            try:
                data = _post_with_retry(
                    self.client, url, payload, self._headers(),
                    self.raise_if_cancelled, _retry_notice(on_tool_event, max_rounds),
                    retry_statuses=_ANTHROPIC_RETRY_STATUSES,
                )
            except RunCancelled:
                raise
            except httpx.HTTPStatusError as exc:
                raise RuntimeError(str(exc)) from exc
            except httpx.RequestError as exc:
                raise RuntimeError(str(exc)) from exc
            self.raise_if_cancelled()

            # Capture token usage: accumulate for spend, keep the final
            # round separately as the context anchor.
            round_usage = Usage.from_anthropic(data.get("usage", {}))
            # Attribute a collapsed cache read to whatever actually changed.
            # Silent by design when nothing did: an expired TTL is not a bug.
            broke = self._cache_probe.observe(payload, round_usage.cache_read)
            if broke and on_tool_event:
                on_tool_event(ToolEvent(
                    kind="notice", tool_name="", round_num=round_num,
                    max_rounds=max_rounds, text=broke,
                ))
            if round_usage.total:
                prev = self._last_usage or Usage()
                self._last_usage = prev.add(round_usage)
                self._last_round_usage = round_usage

            # Extract text and tool_use blocks
            text_parts = []
            tool_uses = []
            for block in data.get("content", []):
                if block.get("type") == "text":
                    text_parts.append(block.get("text", ""))
                elif block.get("type") == "tool_use":
                    tool_uses.append(block)

            # Execute tool_use blocks whenever present, regardless of stop_reason:
            # Anthropic-compatible cheap endpoints (z.ai/GLM, Moonshot/Kimi) return
            # complete tool_use with stop_reason "end_turn"/"max_tokens", and the
            # exact-match gate dropped them -> the edits never ran ("no changes, no
            # error"). Only a genuinely tool-less round ends the turn.
            if not tool_uses:
                return "".join(text_parts), tool_log

            # ...with one exception: on the REAL Anthropic API, stop_reason
            # "max_tokens" is authoritative and means the response was cut off,
            # so a tool_use in it may carry truncated input -- a write that
            # silently lands short. Refuse the round and make the model
            # re-issue. Scoped to api.anthropic.com precisely because the
            # compat endpoints above mislabel a COMPLETE response this way;
            # refusing theirs would resurrect the "no changes, no error" bug.
            if data.get("stop_reason") == "max_tokens" and self._trusts_stop_reason():
                truncation_streak += 1
                if truncation_streak >= _TRUNCATION_ABORT:
                    return (
                        "".join(text_parts).rstrip()
                        + f"\n\n[stalled: the response hit its token limit "
                          f"{truncation_streak}x mid-tool-call -- handing off. "
                          f"max_tokens may be too small for this work.]"
                    ).strip(), tool_log
                api_messages.append({"role": "assistant", "content": data["content"]})
                api_messages.append({"role": "user", "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": use["id"],
                        "content": (
                            "[tool-call error] the response hit its output token "
                            "limit, so these arguments are truncated and were NOT "
                            "executed. Re-issue with complete arguments; split a "
                            "large payload into smaller writes."
                        ),
                        "is_error": True,
                    }
                    for use in tool_uses
                ]})
                continue
            truncation_streak = 0

            # What the model said on its way to calling these tools. `text_parts`
            # is rebuilt every round, so without this the prose from every round
            # but the last is discarded -- publish it on the ordered event stream
            # so the UI can interleave it and history can keep it.
            round_text = "".join(text_parts)
            if on_tool_event and round_text.strip():
                on_tool_event(ToolEvent(
                    kind="assistant_text",
                    tool_name="",
                    round_num=round_num,
                    max_rounds=max_rounds,
                    text=round_text,
                ))

            # Append the assistant message with all content blocks
            api_messages.append({"role": "assistant", "content": data["content"]})

            # Models often request several independent reads in one response.
            # Batch only when every call is explicitly concurrency-safe and no
            # same-round read would bypass the de-duplication contract.
            batch_calls = [
                (tool_use["name"], tool_use.get("input", {}))
                for tool_use in tool_uses
            ]
            batch_keys = [
                _read_dedup_key(tool_name, tool_input)
                for tool_name, tool_input in batch_calls
            ]
            concrete_keys = [key for key in batch_keys if key is not None]
            can_batch = (
                len(batch_calls) > 1
                and all(
                    (tool := executor.get_tool(tool_name)) is not None
                    and tool.concurrency_safe
                    for tool_name, _tool_input in batch_calls
                )
                and not any(key in seen_reads for key in concrete_keys)
                and len(concrete_keys) == len(set(concrete_keys))
            )
            if can_batch:
                for tool_name, tool_input in batch_calls:
                    if on_tool_event:
                        on_tool_event(ToolEvent(
                            kind="tool_start",
                            tool_name=tool_name,
                            round_num=round_num,
                            max_rounds=max_rounds,
                            tool_input=tool_input,
                        ))
                try:
                    batch_results = executor.execute_batch(batch_calls)
                except PermissionAbort as exc:
                    return (
                        "".join(text_parts) + f"\n\n[stopped: {exc}]"
                    ).strip(), tool_log

                tool_results = []
                for tool_use, tool_input, dedup_key, result in zip(
                    tool_uses,
                    (call[1] for call in batch_calls),
                    batch_keys,
                    batch_results,
                ):
                    self.raise_if_cancelled()
                    tool_name = tool_use["name"]
                    if dedup_key is not None:
                        seen_reads[dedup_key] = tool_use["id"]
                    else:
                        edited = _invalidates_read(tool_name, tool_input)
                        if edited is not None and seen_reads:
                            seen_reads = {
                                key: tid
                                for key, tid in seen_reads.items()
                                if key[1] != edited
                            }
                    tool_log.append({
                        "tool": tool_name,
                        "input": tool_input,
                        "output": result,
                    })
                    if on_tool_event:
                        on_tool_event(ToolEvent(
                            kind="tool_done",
                            tool_name=tool_name,
                            round_num=round_num,
                            max_rounds=max_rounds,
                            tool_input=tool_input,
                            tool_output=result,
                        ))
                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": tool_use["id"],
                        "content": result,
                    })
                api_messages.append({"role": "user", "content": tool_results})
                continue

            # Execute each tool call and build tool_result messages
            tool_results = []
            for tool_use in tool_uses:
                self.raise_if_cancelled()
                tool_name = tool_use["name"]
                tool_input = tool_use.get("input", {})
                tool_id = tool_use["id"]

                if on_tool_event:
                    on_tool_event(ToolEvent(
                        kind="tool_start",
                        tool_name=tool_name,
                        round_num=round_num,
                        max_rounds=max_rounds,
                        tool_input=tool_input,
                    ))

                # Read de-duplication, newest-wins -- see the shared OpenAI loop:
                # the repeat read is EXECUTED and the OLDER copy retired, so a
                # file changed outside Cascade (the user's editor, a checkout, a
                # formatter) cannot leave the model reading content that is gone.
                dedup_key = _read_dedup_key(tool_name, tool_input)
                superseded = seen_reads.get(dedup_key) if dedup_key else None
                try:
                    result = executor.execute(tool_name, tool_input)
                except PermissionAbort as exc:
                    return ("".join(text_parts) + f"\n\n[stopped: {exc}]").strip(), tool_log
                if dedup_key is not None:
                    if superseded is not None:
                        _supersede_anthropic_read(api_messages, superseded, dedup_key[1])
                    seen_reads[dedup_key] = tool_id
                else:
                    # A successful edit makes any cached read of that path
                    # stale: drop its dedup keys so the next read re-fetches.
                    edited = _invalidates_read(tool_name, tool_input)
                    if edited is not None and seen_reads:
                        seen_reads = {
                            key: tid
                            for key, tid in seen_reads.items()
                            if key[1] != edited
                        }
                self.raise_if_cancelled()
                tool_log.append({
                    "tool": tool_name,
                    "input": tool_input,
                    "output": result,
                })

                if on_tool_event:
                    on_tool_event(ToolEvent(
                        kind="tool_done",
                        tool_name=tool_name,
                        round_num=round_num,
                        max_rounds=max_rounds,
                        tool_input=tool_input,
                        tool_output=result,
                    ))

                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": tool_id,
                    "content": result,
                })

            api_messages.append({"role": "user", "content": tool_results})

        # Round budget exhausted. Returning bare text here meant an empty
        # bubble and no explanation -- text_parts is rebuilt each round and the
        # last round ended in tool calls, so it is almost always "". Say so,
        # the way the OpenAI loop does.
        tail = "".join(text_parts).strip()
        # A neutral pause marker, not a "/solve" nag -- this loop has no
        # tools-withheld synthesis, so the note still carries the pause even
        # when the last round left some narration behind.
        note = (
            f"[Paused after {max_rounds} tool steps -- send another message to "
            f"continue.]"
        )
        return (f"{tail}\n\n{note}" if tail else note), tool_log

    def _trusts_stop_reason(self) -> bool:
        """Whether this endpoint's stop_reason can be believed.

        Only Anthropic's own API. The Anthropic-compatible cheap endpoints
        (z.ai/GLM, Moonshot/Kimi) report "max_tokens" alongside a COMPLETE
        tool_use, so treating their stop_reason as authoritative would drop
        real work -- the "no changes, no error" failure this loop already
        guards against elsewhere.
        """
        return "api.anthropic.com" in (self.base_url or "")

    def compare(self, prompt: str, system: Optional[str] = None) -> dict:
        """Generate comparison data."""
        response = self.ask_single(prompt, system)
        return {
            "provider": self.name,
            "model": self.config.model,
            "response": response,
            "length": len(response),
        }

    def __del__(self):
        """Cleanup HTTP client."""
        try:
            self.client.close()
        except Exception:
            pass
