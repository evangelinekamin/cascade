"""Shared OpenAI-compatible tool calling logic.

Used by both OpenAIProvider and OpenRouterProvider since they share
the same chat completions API format for tool calling.
"""

import json
import re
import time
from typing import Callable, Optional, TYPE_CHECKING

import httpx

from .base import ToolEvent, ToolEventCallback
from ._image_parts import content_for_openai
from .model_settings import settings_for
from ..stream_coalesce import ChunkCoalescer
from ._anthropic_cache import apply_cache_breakpoints
from .usage import Usage
from ..context.cache_probe import CacheProbe
from ..tools.permissions import PermissionAbort
from ..swarm.lifecycle import RunCancelled

if TYPE_CHECKING:
    from .base import Message
    from ..tools.schema import ToolDef


# Keep tool-call context under this fraction of the model's window, leaving
# headroom for the response. Small-context local models (e.g. a 32K Qwen)
# otherwise 400 (context-length-exceeded) after a handful of file reads.
_CONTEXT_BUDGET_FRACTION = 0.7

# Recent messages eviction must never touch -- roughly the last couple of
# tool-calling rounds -- so the model always sees its latest work in full.
_KEEP_RECENT_MESSAGES = 6

# chars-per-token heuristic, mirroring cascade.conversation.estimate_tokens.
_CHARS_PER_TOKEN = 4

# Doom-loop guard: a model repeating the exact same tool call is stalled. Nudge it
# toward a new approach on the 3rd identical call; bail on the 4th so the verified
# loop can escalate instead of spinning to the round budget. The streak counts
# repeats after the first call, so streak 2 == the 3rd identical call.
_DOOM_INTERVENE = 2
_DOOM_ABORT = 3

# Edit-run cycle guard: a model that alternates editing one file and running a
# command makes no net progress yet never issues two identical calls in a row, so
# the consecutive-identical doom guard above never trips. Count file edits per
# path and command runs per normalized prefix across the whole loop; bail once a
# single file and a single command have both churned this many times.
_EDIT_RUN_THRESHOLD = 6

# What to say on the FIRST edit-run cycle detection. Naming untried approaches
# is kimchi's shape: an open "try something else" tends to produce the same
# something else, while asking for two candidates and a choice forces the model
# off the path it is stuck on.
_EDIT_RUN_STEER = (
    "Stop. You have edited {path} and re-run the same command repeatedly "
    "without the result changing, so the current approach is not working. Do "
    "not repeat it. In one sentence, state what is actually failing. Then name "
    "two approaches you have NOT tried yet, pick one, and do that instead. If "
    "you genuinely cannot make progress, say so plainly and stop."
)

# Runaway guard: a model can degenerate INSIDE one response. mimo-v2.6-flash
# did, twice in a 96-run eval: ~7,000 tool calls each, the same few repeated,
# ~140k output tokens -- and every call ran, then was replayed with its result
# on every later round, 69% of that model's spend. The doom guard above sees
# only back-to-back identical calls, which the same few calls in rotation never
# are. So within one response an identical call runs once, and at most this
# many distinct calls run. 32 is four full waves of the executor's eight
# workers, well past the batches the system prompt asks for ("read three files
# at once"), yet it caps a degenerate response's replay at a few dozen calls,
# not thousands.
_MAX_CALLS_PER_RESPONSE = 32

# Shell commands in one response that differ only in their numbers are a
# degenerate loop, not a batch: a live MiMo helper sent `grep -rn "def emit"
# -A 2803 runner.py` with the number counting up, 32 per response for 100
# rounds, and every call was distinct. Shell only: reading numbered files
# (test_01.py, test_02.py) in one response is ordinary work.
_MAX_NEAR_REPEATS = 3
_DIGITS = re.compile(r"\d+")

# Streaming can stop paying for a runaway instead of trimming it afterwards:
# nothing past the cap can ever run, so once a response has opened this many
# calls the stream is abandoned, which lets the upstream stop generating. Four
# times the cap because the cut costs the round's usage report (the terminal
# usage chunk never arrives), so it is kept for a response that has clearly
# run away. At ~20 output tokens a call, the 7,000-call responses would have
# stopped after ~2.5k tokens and a few seconds instead of ~140k and minutes.
_RUNAWAY_STREAM_CALLS = 4 * _MAX_CALLS_PER_RESPONSE

# The finish_reason an abandoned stream is sealed with: the client ended that
# response, not the model, and the loop says so.
_RUNAWAY_FINISH = "runaway"

# Narration guard: models flagged in the registry (cheap coders) tend to end a
# turn describing an edit instead of calling the tool. A text-only round is
# bounced back up to this many times before the text is accepted as final.
_NARRATION_LIMIT = 2

# Output-limit guard: a model whose response is cut off mid-tool-call gets its
# batch refused and re-issued, but a model whose max_tokens is simply too small
# for the work would do that forever -- so bail after this many in a row.
_TRUNCATION_ABORT = 3
_NARRATION_NUDGE = (
    "You ended your turn without calling a tool, so no files were changed and "
    "nothing ran -- describing an edit in text does not apply it. If the task is "
    "already complete, say so plainly; otherwise call the appropriate tool now to "
    "make the change."
)
# First-person future-action language that signals an intended-but-untaken step.
# Deliberately narrow (no bare "going to" / "let's", which appear in conclusions
# like "this lets you..." / "the tests are going to pass") to avoid bouncing a
# genuine final answer.
_NARRATION_RE = re.compile(
    r"\b(i'?ll|i will|let me|i'?m going to|i am going to|now i(?:'?ll| will| need)|"
    r"next[,]? i|first[,]? i|then i'?ll|i need to|i should)\b",
    re.IGNORECASE,
)


def _looks_like_narration(content: str) -> bool:
    """Whether a tool-less round reads as an intended-but-untaken action.

    An empty round (the model just stopped) counts; a conclusive answer with no
    future-action language does not; and a clarifying question is never a
    narration -- bouncing it would pressure the model to guess instead of ask.
    """
    stripped = content.strip()
    if not stripped:
        return True
    if stripped.endswith("?"):
        return False
    return bool(_NARRATION_RE.search(stripped))

# File-mutating tools whose repeated "path" edits count toward the cycle guard.
_EDIT_TOOLS = ("write_file", "append_file", "replace_in_file")


def _estimate_tokens(messages: list[dict]) -> int:
    """Rough token count for OpenAI api_message dicts (~1 token / 4 chars).

    Counts string content plus tool-call function names and arguments (where
    large writes accumulate). Robust to the ``content: None`` that assistant
    tool-call messages carry.
    """
    chars = 0
    for message in messages:
        content = message.get("content")
        if isinstance(content, str):
            chars += len(content)
        for call in message.get("tool_calls") or ():
            function = call.get("function", {}) or {}
            chars += len(function.get("name", "") or "")
            chars += len(function.get("arguments", "") or "")
    return chars // _CHARS_PER_TOKEN


def _tool_names_by_call_id(messages: list[dict]) -> dict[str, str]:
    """Map each tool_call_id to the tool name that issued it."""
    names: dict[str, str] = {}
    for message in messages:
        for call in message.get("tool_calls") or ():
            call_id = call.get("id")
            if not call_id:
                continue
            function = call.get("function", {}) or {}
            names[call_id] = function.get("name") or "tool"
    return names


def _protected_indices(messages: list[dict], keep_recent: int) -> set[int]:
    """Indices eviction must never elide: system, first task, and recent tail."""
    protected: set[int] = set()
    for idx, message in enumerate(messages):
        if message.get("role") == "system":
            protected.add(idx)
            break
    for idx, message in enumerate(messages):
        if message.get("role") == "user":
            protected.add(idx)
            break
    if keep_recent > 0:
        protected.update(range(max(0, len(messages) - keep_recent), len(messages)))
    return protected


def _compact_messages_to_budget(
    messages: list[dict],
    budget: int,
    keep_recent: int = 3,
) -> list[dict]:
    """Elide old, large tool results so *messages* fits within *budget* tokens.

    Walks oldest -> newest, replacing large ``tool``-role result contents with a
    short stub and recomputing until the estimate is under budget. Never touches
    the system message, the original first user task message, or the most recent
    ``keep_recent`` messages -- those always stay full. Eliding only content (not
    removing messages) keeps every tool_call_id paired with its result, so the
    OpenAI message contract stays valid.

    Pure: returns a new list of new dicts; the input is never mutated. Idempotent
    once nothing further can be beneficially elided.
    """
    if _estimate_tokens(messages) <= budget:
        return [dict(message) for message in messages]

    names = _tool_names_by_call_id(messages)
    protected = _protected_indices(messages, keep_recent)
    result = [dict(message) for message in messages]

    for idx, message in enumerate(result):
        if _estimate_tokens(result) <= budget:
            break
        if idx in protected or message.get("role") != "tool":
            continue
        content = message.get("content")
        if not isinstance(content, str):
            continue
        name = names.get(message.get("tool_call_id"), "tool")
        stub = f"[elided to fit context: {name} result, {len(content)} chars]"
        if len(stub) >= len(content):
            continue  # eliding would not save anything
        result[idx] = {**message, "content": stub}

    return result


_REASONING_KEYS = ("reasoning", "reasoning_content")
_DETAILS_KEY = "reasoning_details"
# Fields of a reasoning_details entry that stream in pieces and must be joined;
# everything else (type, format, id, index) identifies the slot and is last-wins.
_REASONING_CONCAT_FIELDS = ("text", "summary", "data")


def _requires_echo(entry: object) -> bool:
    """Whether one ``reasoning_details`` entry must be echoed back to the model.

    Gemini 3.x streams its thought signature as an opaque
    ``{"type": "reasoning.encrypted", "format": "google-gemini-v1",
    "data": ...}`` block beside its tool calls, and Google REFUSES to continue
    multi-turn function calling coherently unless that block comes back on the
    assistant message. It is a continuation token, not prose: it costs a few
    hundred bytes and cannot be reconstructed, so it is never a strip candidate.

    Matched structurally rather than by provider name so any future host using
    the same shape (an encrypted type, or an explicit ``signature``, or opaque
    ``data`` stamped with a ``format``) is covered. A plain
    ``reasoning.text``/``reasoning.summary`` entry carries ``text`` instead and
    is prose the model re-derives, so it stays strippable.
    """
    if not isinstance(entry, dict):
        return False
    kind = entry.get("type")
    if isinstance(kind, str) and "encrypted" in kind:
        return True
    if entry.get("signature"):
        return True
    return bool(entry.get("data") and entry.get("format"))


def _without_stale_reasoning(message: dict) -> dict:
    """One stale assistant message with its droppable reasoning removed."""
    kept = None
    details = message.get(_DETAILS_KEY)
    # Only a message that CALLS tools has anything for a signature to continue;
    # a plain prose turn's block is dead weight.
    if isinstance(details, list) and message.get("tool_calls"):
        kept = [entry for entry in details if _requires_echo(entry)] or None
    stripped = {
        k: v
        for k, v in message.items()
        if k not in _REASONING_KEYS and k != _DETAILS_KEY
    }
    if kept is not None:
        stripped[_DETAILS_KEY] = kept
    return stripped


def _strip_stale_reasoning(
    api_messages: list[dict], keep_recent: int = 1
) -> list[dict]:
    """Drop reasoning from all but the last *keep_recent* assistant messages.

    A reasoning-enabled model (payload carries ``reasoning``) returns an
    assistant message whose raw dict includes ``reasoning``/``reasoning_content``.
    The blocking loop re-appends that raw dict and re-POSTs the growing history
    every round, so stale reasoning is replayed quadratically -- inflating each
    request, feeding the model its own prior thinking (induced reasoning), and
    decaying the prefix cache. That remains true of reasoning PROSE.

    It is NOT true of every provider, as this docstring once claimed: Gemini
    3.x (through OpenRouter and through Google directly) returns an encrypted
    thought signature in ``reasoning_details`` and requires it echoed on the
    assistant message that made the tool calls. Dropping it measurably collapses
    the model -- 21,153 reasoning tokens to 82, and a turn that wrote files into
    one that only re-read the codebase. So ``_requires_echo`` entries are kept
    on EVERY assistant message with tool calls, however old, while prose is
    stripped exactly as before.

    Pure: returns the same list when there is nothing to strip, else a new list
    copying only the rewritten dicts.
    """
    assistant_indices = [
        i for i, m in enumerate(api_messages) if m.get("role") == "assistant"
    ]
    if keep_recent > 0:
        candidates = assistant_indices[:-keep_recent]
    else:
        candidates = assistant_indices
    rewritten = {}
    for i in candidates:
        stripped = _without_stale_reasoning(api_messages[i])
        if stripped != api_messages[i]:
            rewritten[i] = stripped
    if not rewritten:
        return api_messages
    return [rewritten.get(i, m) for i, m in enumerate(api_messages)]


_SUPERSEDED_STUB = "[superseded by a newer read of {path} below]"


def _supersede_read(api_messages: list[dict], call_id: str, path: str) -> None:
    """Retire the older copy of a re-read file, in place.

    Called only once the fresh read has succeeded, so the model is never left
    with neither copy. Mutates ``api_messages`` because that list IS the running
    conversation the loop re-sends each round -- the same list the budget
    compactor rewrites for the same reason.
    """
    stub = _SUPERSEDED_STUB.format(path=path)
    for index, message in enumerate(api_messages):
        if message.get("role") != "tool" or message.get("tool_call_id") != call_id:
            continue
        content = message.get("content")
        # Never grow the payload: a tiny earlier result (itself already a stub)
        # would otherwise be replaced by a longer one.
        if isinstance(content, str) and len(stub) < len(content):
            api_messages[index] = {**message, "content": stub}
        return


def _read_dedup_key(tool_name: str, tool_args: dict) -> Optional[tuple[str, str]]:
    """Return a ``(tool, path)`` key for a read-style call, else ``None``.

    A call counts as a read when its name starts with ``read`` and it targets a
    concrete path argument -- the shape we can safely serve from a prior result
    instead of re-appending the full file content again.
    """
    if not tool_name.startswith("read"):
        return None
    for key in ("path", "file", "filename", "file_path"):
        value = tool_args.get(key)
        if isinstance(value, str) and value:
            return (tool_name, value)
    return None


def _invalidates_read(tool_name: str, tool_args: dict) -> Optional[str]:
    """Return the path a write/append/replace targeted, else ``None``.

    Editing a file makes any earlier read-dedup entry for that path stale: a
    later read must re-fetch fresh bytes rather than be told "[already read
    above]" pointing at the pre-edit content. Shared by the Claude and Gemini
    native loops so all three invalidate identically.
    """
    if tool_name in _EDIT_TOOLS:
        path = tool_args.get("path")
        if isinstance(path, str) and path:
            return path
    return None


def _unterminated_string(raw: str) -> bool:
    """Whether *raw* ends inside an open string literal (a truncated value)."""
    in_string = False
    escaped = False
    for ch in raw:
        if escaped:
            escaped = False
        elif ch == "\\":
            escaped = True
        elif ch == '"':
            in_string = not in_string
    return in_string


def _repair_json(raw: str) -> Optional[dict]:
    """Recover a tool-argument object ONLY when doing so cannot fabricate content.

    Safe: an object whose strings are all terminated but whose closing brackets
    were cut (e.g. ``{"path": "a.py"``) -- appending ``}`` restores the true
    value. UNSAFE and refused (returns ``None``): a dangling string, which means
    a value was truncated mid-content -- closing the quote would invent a
    shorter string and, for write_file, silently write a truncated file to disk
    while reporting success. The caller reports the malformed call instead so the
    model re-issues it.
    """
    raw = (raw or "").strip()
    if not raw:
        return {}
    if _unterminated_string(raw):
        return None
    opens = raw.count("{") - raw.count("}")
    brackets = raw.count("[") - raw.count("]")
    if opens <= 0 and brackets <= 0:
        return None
    candidate = raw + ("]" * max(0, brackets)) + ("}" * max(0, opens))
    try:
        value = json.loads(candidate)
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def _refused_batch_message(message: dict) -> dict:
    """The assistant message to replay for a batch refused unexecuted.

    Each call keeps its id and name, so its refusal still pairs with it, but
    its arguments become ``{}``. A cut-off call's arguments are a JSON prefix,
    and strict upstreams (Anthropic models behind OpenRouter) reject a replayed
    tool_call whose arguments do not parse. Blanking every call, not only the
    one that fails to parse, also stops re-sending dead weight -- often the
    very payload that hit the limit -- on every later round of the turn.
    """
    return {
        **message,
        "tool_calls": [
            {**call, "function": {**(call.get("function") or {}), "arguments": "{}"}}
            for call in message.get("tool_calls") or ()
        ],
    }


def _call_signature(call: dict) -> tuple[str, str]:
    """What makes two tool calls in one response the same call.

    The name, plus the arguments as parsed JSON with sorted keys, so key order
    and whitespace never make a repeat look new. Arguments that do not parse
    compare as written; empty ones read as ``{}``, as the loop reads them.
    """
    function = call.get("function") or {}
    raw = function.get("arguments") or "{}"
    try:
        arguments = json.dumps(json.loads(raw), sort_keys=True)
    except json.JSONDecodeError:
        arguments = raw
    return function.get("name") or "", arguments


def _trim_tool_calls(tool_calls: list[dict]) -> tuple[list[dict], int, int]:
    """Which of one response's tool calls run: ``(kept, repeats, excess)``.

    ``kept`` is the first occurrence of each distinct call, in order, at most
    ``_MAX_CALLS_PER_RESPONSE`` of them. ``repeats`` counts calls identical to
    an earlier one in the same response, and ``excess`` the distinct calls
    past the cap; every call lands in exactly one of the three. Per response
    only: repeating a call in a later round (re-running tests after an edit)
    is legitimate, so nothing carries over between calls to this.
    """
    kept: list[dict] = []
    seen: set[tuple[str, str]] = set()
    shapes: dict[str, int] = {}
    repeats = excess = 0
    for call in tool_calls:
        signature = _call_signature(call)
        shape = _DIGITS.sub("#", signature[1]) if signature[0] == "run_command" else ""
        near_repeat = bool(shape) and shapes.get(shape, 0) >= _MAX_NEAR_REPEATS
        if signature in seen or near_repeat:
            repeats += 1
        elif len(kept) < _MAX_CALLS_PER_RESPONSE:
            if shape:
                shapes[shape] = shapes.get(shape, 0) + 1
            kept.append(call)
        else:
            excess += 1
        seen.add(signature)
    return kept, repeats, excess


def _dropped_calls_summary(repeats: int, excess: int, stopped: bool) -> str:
    """What a trimmed response lost, worded for the model and the user alike."""
    clauses = []
    if stopped:
        clauses.append(
            f"the response was stopped after {_RUNAWAY_STREAM_CALLS} tool calls"
        )
    if repeats:
        clauses.append(
            f"{repeats:,} calls repeated an earlier call in the same response "
            f"(or an earlier command with only its numbers changed) and were "
            f"not re-run"
        )
    if excess:
        clauses.append(
            f"{excess:,} distinct calls beyond the limit of "
            f"{_MAX_CALLS_PER_RESPONSE} per response were not run"
        )
    return "; ".join(clauses)


def _with_dropped_note(tool_message: dict, summary: str) -> dict:
    """A copy of a round's last tool result that tells the model what was dropped."""
    note = f"[tool calls dropped: {summary}. Re-issue any you still need.]"
    return {**tool_message, "content": f"{tool_message['content']}\n\n{note}"}


# Transient upstream conditions worth waiting out. A 400 is never retried: a
# context-overflow or a malformed payload returns the same way every time.
#
# Retry the current request before a provider considers fallback. This loop is
# also used by direct OpenAI and compatible hosts, which have no OpenRouter
# fallback. Retrying here preserves completed tool rounds and their evidence.
# 520/522/524 are Cloudflare's own: the edge could not get an answer out of the
# origin in time. 524 in particular is 504 by another number, and it is what a
# long single generation earns when nothing streams -- the gateway gives up
# while the model is still writing. Same class, same remedy.
from ._interruptible_http import InterruptibleHTTP

_RETRY_STATUSES = frozenset({408, 409, 425, 429, 500, 502, 503, 504, 520, 522, 524})
_RETRY_ATTEMPTS = 3
_RETRY_BASE_DELAY = 1.0
_RETRY_MAX_DELAY = 30.0


def _retry_after_seconds(response) -> Optional[float]:
    """The server's own backoff instruction, if it gave one."""
    headers = getattr(response, "headers", None) or {}
    raw_ms = headers.get("retry-after-ms")
    if raw_ms:
        try:
            return max(0.0, float(raw_ms) / 1000.0)
        except (TypeError, ValueError):
            pass
    raw = headers.get("retry-after")
    if raw:
        try:
            return max(0.0, float(raw))
        except (TypeError, ValueError):
            # The HTTP-date form. Rare from these hosts, and guessing a clock
            # skew is worse than falling back to our own backoff.
            return None
    return None


def _sleep_cancellably(seconds: float, check_cancelled) -> None:
    """Wait, staying responsive to Ctrl-C -- a 30s backoff must remain abortable."""
    deadline = time.monotonic() + seconds
    while True:
        if check_cancelled is not None:
            check_cancelled()
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return
        time.sleep(min(0.25, remaining))


def _post_with_retry(
    client, url, payload, headers, check_cancelled, on_retry,
    retry_statuses: frozenset = _RETRY_STATUSES,
):
    """POST one round, retrying transient upstream failures.

    Without this a single 429 or 502 ended a turn that might be 200 rounds deep
    -- the most expensive possible moment to fail -- and surfaced as a raw httpx
    string. Retries are bounded and honour the server's own ``Retry-After``.
    """
    last_exc = None
    for attempt in range(_RETRY_ATTEMPTS):
        if check_cancelled is not None:
            check_cancelled()
        try:
            with InterruptibleHTTP(check_cancelled) as io:
                options = {"extensions": {"trace": io.trace}} if isinstance(client, httpx.Client) else {}
                response = io.call(client.post, url, json=payload, headers=headers, **options)
                response.raise_for_status()
                return response.json()
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            if status not in retry_statuses or attempt == _RETRY_ATTEMPTS - 1:
                raise
            delay = _retry_after_seconds(exc.response)
            last_exc = exc
            reason = f"HTTP {status}"
        except httpx.RequestError as exc:
            if attempt == _RETRY_ATTEMPTS - 1:
                raise
            delay, last_exc = None, exc
            reason = type(exc).__name__
        if delay is None:
            # Deterministic per-attempt jitter (no RNG: a seeded test must stay
            # reproducible). Spreads retries so concurrent lanes recovering from
            # one upstream blip do not re-collide on the same second.
            spread = 1.0 + 0.25 * ((id(client) >> 4) % 4) / 3.0
            delay = _RETRY_BASE_DELAY * (2 ** attempt) * spread
        delay = min(delay, _RETRY_MAX_DELAY)
        if on_retry is not None:
            on_retry(attempt + 2, delay, reason)
        _sleep_cancellably(delay, check_cancelled)
    raise last_exc  # unreachable: the last attempt re-raises


def _stream_round(
    client, url, payload, headers, check_cancelled, on_retry, on_delta,
    on_tool_pending: Optional[Callable[[str], None]] = None,
    retry_statuses: frozenset = _RETRY_STATUSES,
) -> dict:
    """Stream one round over SSE and synthesize the blocking ``response.json()``.

    A sibling to ``_post_with_retry`` with the same return contract -- a dict
    shaped exactly like a non-streaming chat completion -- so every caller
    downstream is untouched. It does NOT build the payload: it receives the dict
    ``openai_ask_with_tools`` already assembled (host pinning, provider prefs,
    cache breakpoints) and adds only ``stream``/``stream_options`` to a COPY, so
    those markers survive identically.

    Text fragments are handed to ``on_delta`` as they arrive; the whole stream is
    also folded into a ``_ToolCallAccumulator`` whose ``finalize()`` becomes the
    synthesized ``choices[0].message``. ``on_tool_pending`` (optional) is called
    with a tool's name the moment the accumulator first learns it -- once per
    call -- so the UI can show which tool is being prepared while its arguments
    still stream. Both callbacks are listener-only: neither touches the payload
    or the return, so a headless lane passing both None is bit-identical.

    One deliberate difference from the blocking body: a response that opens
    more than ``_RUNAWAY_STREAM_CALLS`` tool calls is abandoned there and
    sealed with finish_reason ``_RUNAWAY_FINISH`` (see those constants).

    Retry is from birth only WHEN THE ROUND IS DISPLAYED: a non-200 status, a
    connect error, or a read timeout BEFORE the first ``data:`` byte is retried
    (reusing the shared backoff), because nothing was billed or shown yet. Once
    a byte has streamed to a listener, any failure raises -- replaying a
    partially-displayed generation is never safe. A HEADLESS round (no
    ``on_delta``, no ``on_tool_pending`` -- swarm workers, recon, agents) has
    shown nothing anywhere, so a mid-stream cut (a truncated transport, a
    dropped connection) retries from scratch too: one flaky SSE stream must not
    fail a worker task and cascade into its dependents. The partial bill is
    sunk either way. ``RunCancelled`` propagates unwrapped.
    """
    # Copy, never mutate: the caller's payload carries session_id / provider /
    # cache_control that must stay bit-identical across the loop's rounds.
    stream_payload = {
        **payload,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    headless = on_delta is None and on_tool_pending is None
    last_exc = None
    for attempt in range(_RETRY_ATTEMPTS):
        if check_cancelled is not None:
            check_cancelled()
        started = False
        try:
            acc = _ToolCallAccumulator()
            generation_id = None
            chunk_id = None
            with InterruptibleHTTP(check_cancelled) as io:
                options = {"extensions": {"trace": io.trace}} if isinstance(client, httpx.Client) else {}
                stream_context = client.stream("POST", url, json=stream_payload, headers=headers, **options)
                response = io.call(stream_context.__enter__)
                try:
                    # On an error status the body carries the provider's real reason;
                    # read it before raising so it is not lost with the unread stream.
                    if getattr(response, "status_code", 200) >= 400:
                        try:
                            io.call(response.read)
                        except Exception:
                            pass
                        response.raise_for_status()
                    generation_id = (getattr(response, "headers", None) or {}).get(
                        "X-Generation-Id"
                    )
                    for line in io.lines(response):
                        if check_cancelled is not None:
                            check_cancelled()
                        # Lenient parse: tolerate a missing space and skip comment /
                        # keep-alive lines (e.g. ": OPENROUTER PROCESSING").
                        if not line.startswith("data:"):
                            continue
                        started = True
                        body = line[len("data:"):].lstrip()
                        if body == "[DONE]":
                            break
                        try:
                            data = json.loads(body)
                        except json.JSONDecodeError:
                            continue
                        error = data.get("error")
                        if error:
                            # A mid-stream failure under HTTP 200: raise so it is
                            # never recorded as a merely-short success. Not retried
                            # -- output may already have been billed and shown.
                            raise RuntimeError(_api_error_text(error))
                        if chunk_id is None and data.get("id"):
                            chunk_id = data["id"]
                        learned = acc.add_chunk(data)
                        # Announce each tool the moment its name is known, before its
                        # arguments finish streaming, so a long write does not look
                        # idle. None-safe: headless lanes pass None and nothing fires.
                        if on_tool_pending is not None:
                            for name in learned:
                                on_tool_pending(name)
                        if on_delta is not None:
                            for choice in data.get("choices") or []:
                                fragment = (choice.get("delta") or {}).get("content")
                                if fragment:
                                    on_delta(fragment)
                        # A response that has opened far more calls than can ever
                        # run has run away. Stop reading: leaving the block closes
                        # the stream, so the upstream can stop generating (and
                        # billing) the rest. The loop then trims what was sealed.
                        if acc.call_count > _RUNAWAY_STREAM_CALLS:
                            acc.abandon(_RUNAWAY_STREAM_CALLS)
                            break
                except BaseException:
                    io.abort()
                    raise
                finally:
                    stream_context.__exit__(None, None, None)
            message = acc.finalize()
            return {
                "choices": [
                    {"message": message, "finish_reason": acc.finish_reason}
                ],
                "usage": acc.usage or {},
                "id": generation_id or chunk_id,
            }
        except RunCancelled:
            raise
        except StreamAssemblyError as exc:
            # Only the truncated-transport form, and only headless: nothing
            # was displayed, so the round replays whole.
            if (
                not headless
                or not getattr(exc, "retryable_transport", False)
                or attempt == _RETRY_ATTEMPTS - 1
            ):
                raise
            delay, last_exc = None, exc
            reason = "truncated stream"
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            if (
                started
                or status not in retry_statuses
                or attempt == _RETRY_ATTEMPTS - 1
            ):
                raise
            delay = _retry_after_seconds(exc.response)
            last_exc = exc
            reason = f"HTTP {status}"
        except httpx.RequestError as exc:
            if (started and not headless) or attempt == _RETRY_ATTEMPTS - 1:
                raise
            delay, last_exc = None, exc
            reason = type(exc).__name__
        if delay is None:
            # Deterministic per-attempt jitter, identical to _post_with_retry so
            # concurrent lanes recovering from one blip do not re-collide.
            spread = 1.0 + 0.25 * ((id(client) >> 4) % 4) / 3.0
            delay = _RETRY_BASE_DELAY * (2 ** attempt) * spread
        delay = min(delay, _RETRY_MAX_DELAY)
        if on_retry is not None:
            on_retry(attempt + 2, delay, reason)
        _sleep_cancellably(delay, check_cancelled)
    raise last_exc  # unreachable: the last attempt re-raises


class StreamAssemblyError(RuntimeError):
    """A streamed completion could not be assembled into a complete message.

    Subclasses RuntimeError so the loop's existing ``except Exception -> raise
    RuntimeError`` funnel (:710-711) keeps treating it as a normal round
    failure, while callers that care can still catch it by type. Raised, never
    returned: a truncated stream must not masquerade as a finished turn.

    ``retryable_transport`` marks the cut-transport form (no finish_reason, no
    [DONE]): the wire failed, not the model, so a headless round may replay it.
    A response the MODEL cut short (``length``, ``content_filter``) is not an
    assembly failure at all: it seals with that finish_reason, and the loop
    refuses its calls exactly as it does a blocking body's.
    """

    retryable_transport = False


class _ToolCallAccumulator:
    """Reassemble an OpenAI streaming chat completion into its non-streaming message.

    The streaming protocol scatters a tool call across chunks: ``id``, ``type``
    and ``function.name`` arrive only on the first fragment for a given
    ``index``, while ``function.arguments`` streams as raw string pieces to
    concatenate. Buckets are keyed by ``index`` -- never list position, never
    ``id`` -- because parallel calls interleave and a later index can open
    before an earlier one emits its next fragment. Arguments fragments are only
    ever concatenated, never parsed: a fragment is by definition incomplete
    JSON, and the whole payload is validated downstream.

    Pure and unwired: it consumes already-parsed SSE data objects and produces
    the exact ``choices[0].message`` dict a blocking ``response.json()`` carries.
    """

    def __init__(self) -> None:
        self._content_parts: list[str] = []
        # index -> {"id", "type", "name", "args_parts"}. A dict (not a list)
        # because indices need not be contiguous or arrive in order.
        self._calls: dict[int, dict] = {}
        # index -> the merged `reasoning_details` entry for that slot. Kept
        # apart from the tool-call buckets because a reasoning block and a tool
        # call can share an index while meaning different things.
        self._reasoning: dict[int, dict] = {}
        self._finish_reason: Optional[str] = None
        self._usage: Optional[dict] = None

    def add_chunk(self, chunk: dict) -> list[str]:
        """Fold one parsed SSE ``data:`` object into the running message.

        Returns the tool NAMES first learned in this chunk -- one entry per
        ``index`` that just captured its ``function.name``. A streaming caller
        uses this to announce which tool is being prepared while its arguments
        (for a whole-file write, the file body itself) still stream. Empty for
        every chunk that teaches no new name: content deltas, later argument
        fragments, the terminal usage chunk. A given index reports its name at
        most once over the whole stream, so the announcement never repeats.
        """
        # The terminal chunk carries usage and an empty ``choices`` list. Capture
        # the usage and stop -- it has no delta and must not disturb the message.
        usage = chunk.get("usage")
        if usage:
            self._usage = usage
        choices = chunk.get("choices") or []
        if not choices:
            return []
        choice = choices[0]
        delta = choice.get("delta") or {}
        content = delta.get("content")
        if content:
            self._content_parts.append(content)
        for entry in delta.get(_DETAILS_KEY) or []:
            self._absorb_reasoning(entry)
        learned: list[str] = []
        for fragment in delta.get("tool_calls") or []:
            name = self._absorb_fragment(fragment)
            if name is not None:
                learned.append(name)
        finish_reason = choice.get("finish_reason")
        if finish_reason is not None:
            self._finish_reason = finish_reason
        return learned

    def _absorb_reasoning(self, entry: dict) -> None:
        """Fold one ``reasoning_details`` fragment into its index bucket.

        Captured because Gemini 3.x carries its thought signature here and
        Google requires it echoed back on the assistant message; a stream that
        dropped it made the synthesized message differ from the blocking one in
        the single field the next round depends on. Text-bearing fields
        concatenate like tool arguments (a summary streams in pieces); identity
        fields (type, format, id) are last-wins and are identical anyway.
        """
        if not isinstance(entry, dict):
            return
        index = entry.get("index")
        if index is None:
            index = len(self._reasoning)
        bucket = self._reasoning.get(index)
        if bucket is None:
            self._reasoning[index] = dict(entry)
            return
        merged = dict(bucket)
        for key, value in entry.items():
            previous = merged.get(key)
            if (
                key in _REASONING_CONCAT_FIELDS
                and isinstance(value, str)
                and isinstance(previous, str)
            ):
                merged[key] = previous + value
            else:
                merged[key] = value
        self._reasoning[index] = merged

    def _absorb_fragment(self, fragment: dict) -> Optional[str]:
        index = fragment.get("index")
        if index is None:
            # The protocol always stamps an index; a host that omits it leaves us
            # arrival order as the only key. Better than collapsing every call
            # into one bucket.
            index = len(self._calls)
        bucket = self._calls.get(index)
        if bucket is None:
            bucket = {"id": None, "type": None, "name": None, "args_parts": []}
            self._calls[index] = bucket
        # id/type/name land only on the first fragment; take the first non-null
        # and never let a later bare fragment blank them back out.
        if bucket["id"] is None and fragment.get("id") is not None:
            bucket["id"] = fragment["id"]
        if bucket["type"] is None and fragment.get("type") is not None:
            bucket["type"] = fragment["type"]
        # A newly-learned name is reported to the caller (return value); a bare
        # continuation fragment leaves the name set and reports nothing.
        learned_name = None
        function = fragment.get("function") or {}
        if bucket["name"] is None and function.get("name") is not None:
            bucket["name"] = function["name"]
            learned_name = function["name"]
        arguments = function.get("arguments")
        if arguments:
            bucket["args_parts"].append(arguments)
        return learned_name

    @property
    def content(self) -> str:
        return "".join(self._content_parts)

    @property
    def finish_reason(self) -> Optional[str]:
        return self._finish_reason

    @property
    def usage(self) -> Optional[dict]:
        return self._usage

    @property
    def call_count(self) -> int:
        """How many tool calls the stream has opened so far."""
        return len(self._calls)

    def abandon(self, keep: int) -> None:
        """Seal a stream the caller stopped reading, keeping its first *keep* calls.

        Tool calls stream one after another, so every call but the last one
        opened is complete. The caller stops as soon as a call opens past
        *keep*, and everything past *keep* -- the call still streaming among
        it -- is dropped rather than sealed as a fragment. The finish_reason
        records that the client ended this response, not the model.
        """
        self._calls = dict(list(self._calls.items())[:keep])
        self._finish_reason = _RUNAWAY_FINISH

    def finalize(self) -> dict:
        """Return the assistant message in non-streaming shape, or raise.

        Raises ``StreamAssemblyError`` rather than returning a half object when
        the stream ended without a ``finish_reason`` (a truncated transport --
        no ``[DONE]``, no seal). Any ``finish_reason`` seals what arrived, since
        some OpenRouter upstreams end a tool-emitting turn with ``"stop"``
        rather than ``"tool_calls"`` -- ``length`` and ``content_filter``
        included, though their last call's arguments are only a prefix. Those
        come back exactly as a blocking body carries them, finish_reason and
        all: refusing a cut-off batch is the loop's decision, made once on the
        branch both transports share so it cannot drift between them.
        """
        if self._finish_reason is None:
            exc = StreamAssemblyError(
                "stream ended with no finish_reason and no [DONE]; the transport "
                "was truncated and the message is incomplete"
            )
            # A cut transport, not a model decision: a headless caller may
            # safely retry the whole round, since nothing was displayed.
            exc.retryable_transport = True
            raise exc
        # Empty accumulated content becomes None, matching the non-streaming
        # shape where a pure tool-call message carries content: null. Downstream
        # reads coerce with `... or ""`, so the two are interchangeable there,
        # but None is the honest wire form for a call-only turn.
        message: dict = {"role": "assistant", "content": self.content or None}
        if self._reasoning:
            message[_DETAILS_KEY] = [
                self._reasoning[index] for index in sorted(self._reasoning)
            ]
        if self._calls:
            # Emit in index order so a parallel batch matches the non-streaming
            # body regardless of the order fragments arrived in.
            message["tool_calls"] = [
                self._call_dict(index) for index in sorted(self._calls)
            ]
        return message

    def _call_dict(self, index: int) -> dict:
        bucket = self._calls[index]
        return {
            "id": bucket["id"],
            "type": bucket["type"] or "function",
            "function": {
                "name": bucket["name"],
                "arguments": "".join(bucket["args_parts"]),
            },
        }


def _parallel_call_records(tool_calls, executor, seen_reads, doom_sig):
    """Decode a round that is safe to execute as one concurrent batch.

    Any malformed, repeated, de-duplicated, unknown, or unsafe call falls back
    to the established sequential path, which preserves its richer recovery
    and loop-guard behavior.
    """
    if len(tool_calls) < 2:
        return None
    records = []
    batch_keys = set()
    signatures = set()
    for tool_call in tool_calls:
        function = tool_call.get("function", {})
        tool_name = function.get("name", "")
        raw_args = function.get("arguments", "") or "{}"
        try:
            tool_args = json.loads(raw_args)
        except json.JSONDecodeError:
            tool_args = _repair_json(raw_args)
        if not isinstance(tool_args, dict):
            return None
        tool = executor.get_tool(tool_name)
        if tool is None or not tool.concurrency_safe:
            return None
        signature = (tool_name, json.dumps(tool_args, sort_keys=True, default=str))
        if signature == doom_sig or signature in signatures:
            return None
        signatures.add(signature)
        dedup_key = _read_dedup_key(tool_name, tool_args)
        if dedup_key is not None:
            if dedup_key in seen_reads or dedup_key in batch_keys:
                return None
            batch_keys.add(dedup_key)
        records.append((tool_call, tool_name, tool_args, dedup_key, signature))
    return records


def _edit_run_target(tool_name: str, tool_args: dict) -> Optional[tuple[str, str]]:
    """Classify a call for the edit-run cycle guard.

    Returns ``("edit", path)`` for a file-mutating tool that names a ``path``, or
    ``("run", prefix)`` for ``run_command`` keyed by its first whitespace token (so
    ``pytest -x`` and ``pytest -v`` share one bucket), else ``None``.
    """
    if tool_name in _EDIT_TOOLS:
        path = tool_args.get("path")
        if isinstance(path, str) and path:
            return ("edit", path)
    elif tool_name == "run_command":
        command = tool_args.get("command")
        if isinstance(command, str):
            tokens = command.split()
            if tokens:
                return ("run", tokens[0])
    return None


def _hottest_over(counts: dict[str, int], threshold: int) -> Optional[str]:
    """Return the most-repeated key once it reaches *threshold*, else ``None``."""
    if not counts:
        return None
    key = max(counts, key=counts.get)
    return key if counts[key] >= threshold else None


def _api_error_text(error: object) -> str:
    """Return a useful normalized message for an in-band API error object."""
    if not isinstance(error, dict):
        return str(error or "provider request failed")
    message = str(error.get("message") or "provider request failed")
    metadata = error.get("metadata")
    if isinstance(metadata, dict) and metadata.get("error_type"):
        message = f"{message} ({metadata['error_type']})"
    return message


def _http_error_text(exc: "httpx.HTTPStatusError") -> str:
    """Message for a failed HTTP request that INCLUDES the provider's response body.

    httpx's own string is just the status line and URL; OpenRouter puts the real
    reason in the JSON body -- e.g. "No endpoints found matching your data policy"
    or a model/provider availability note -- which is exactly what makes a 404
    diagnosable. Falls back to the bare status line when there is no usable body.
    """
    base = str(exc)
    response = getattr(exc, "response", None)
    if response is None:
        return base
    try:
        body = response.json()
    except Exception:
        body = None
    if isinstance(body, dict) and body.get("error"):
        return f"{base} -- {_api_error_text(body['error'])}"
    try:
        text = (response.text or "").strip()
    except Exception:
        text = ""
    return f"{base} -- {text[:300]}" if text else base


def openai_ask_with_tools(
    client: httpx.Client,
    url: str,
    headers: dict,
    model: str,
    temperature: Optional[float],
    max_tokens: Optional[int],
    messages: list["Message"],
    tools: dict[str, "ToolDef"],
    system: Optional[str] = None,
    max_rounds: int = 5,
    on_tool_event: ToolEventCallback = None,
    on_pending_message: Optional[Callable[[], Optional[str]]] = None,
    on_usage: Optional[Callable[[Usage], None]] = None,
    on_round_usage: Optional[Callable[[Usage], None]] = None,
    on_rounds: Optional[Callable[[int], None]] = None,
    cache_probe: Optional[CacheProbe] = None,
    hook_runner=None,
    permissions=None,
    context_window: int = 128000,
    context_budget: Optional[int] = None,
    provider_preferences: Optional[dict] = None,
    session_id: Optional[str] = None,
    extra_payload: Optional[dict] = None,
    check_cancelled: Optional[Callable[[], None]] = None,
    stream: bool = False,
    on_conversation: Optional[Callable[[list[dict]], None]] = None,
) -> tuple[str, list[dict]]:
    """OpenAI-compatible tool calling loop.

    Args:
        client: httpx.Client instance.
        url: Chat completions endpoint URL.
        headers: Request headers with auth.
        model: Model identifier.
        temperature: Sampling temperature.
        max_tokens: Max response tokens.
        messages: Conversation history as Message dicts.
        tools: Mapping of tool_name -> ToolDef.
        system: Optional system prompt.
        max_rounds: Maximum tool-calling round trips.
        context_window: The model's real context window in tokens. Tool context
            is kept under a fraction of this before each request so small-window
            local models do not overflow as file reads accumulate.
        context_budget: The tool-context budget in tokens, for a lane whose
            window is already the input a request may carry; it replaces the
            fraction of ``context_window``.
        provider_preferences: Optional OpenRouter upstream-host routing hint,
            passed through as the request's "provider" field. None omits it.

    Returns:
        Tuple of (final_text_response, tool_calls_log).
    """
    from ..tools.executor import ConcurrentToolExecutor
    from ..tools.permissions import permission_context_from_messages

    executor = ConcurrentToolExecutor(
        tools,
        hook_runner=hook_runner,
        permissions=permissions,
        permission_context=permission_context_from_messages(
            messages,
            provider="openai-compatible",
            model=model,
        ),
        on_tool_event=on_tool_event,
    )

    # Build OpenAI tool definitions
    tool_defs = [
        {
            "type": "function",
            "function": {
                "name": td.name,
                "description": td.description,
                "parameters": td.parameters,
            },
        }
        for td in tools.values()
    ]

    api_messages = []
    if system:
        api_messages.append({"role": "system", "content": system})
    for m in messages:
        wire = m.get("wire_turn") or {}
        if wire.get("model") == model and wire.get("format") == "openai":
            api_messages.extend(json.loads(json.dumps(wire["messages"])))
        else:
            api_messages.append({"role": m["role"], "content": content_for_openai(m)})
    turn_start = len(api_messages)
    if on_conversation:
        on_conversation([])

    tool_log = []
    content = ""
    total_usage = Usage()
    round_usage = None
    # How many rounds this turn actually took, reported to on_rounds at finalize.
    rounds_used = 0
    # Attributes a collapsed prefix-cache read to whatever request component
    # changed. cached_tokens live in this family's usage (parsed by
    # Usage.from_openai), so the break-detector belongs here too. A provider
    # passes its own probe so a tool-description or model edit made BETWEEN turns
    # is caught -- the classic invisible break -- exactly as claude.py does; a
    # bare call (tests, one-shots) gets a fresh, harmless per-call probe.
    probe = cache_probe if cache_probe is not None else CacheProbe()
    budget = context_budget or int(context_window * _CONTEXT_BUDGET_FRACTION)
    # dedup_key -> the tool_call_id whose result holds that read. When budget
    # compaction later ELIDES that result, the key is dropped so a repeat read
    # re-fetches the file instead of being told "[already read above]" while the
    # content it points at is gone (the model could then neither see nor re-read
    # it -- a real hole in long loops).
    seen_reads: dict[tuple[str, str], str] = {}
    doom_streak = 0
    doom_sig = None
    edit_counts: dict[str, int] = {}
    run_counts: dict[str, int] = {}
    narration_streak = 0
    truncation_streak = 0
    edit_run_steered = False
    # Text this round owes the caller; rebound per round once the round's
    # narration is either published to the event stream or kept for the return.
    carry = ""
    # Whether the CURRENT round published its content incrementally as
    # text_delta events. Set by the streaming delta emitter, reset each round.
    # When true, _emit_text(content) must not re-publish the same prose -- the
    # stream already carried it -- yet must still report "published" so `carry`
    # drains to "" and the return value is unchanged. Never set on the headless
    # lanes (on_tool_event is None), so their return stays bit-identical.
    round_streamed = False
    # Rebuilt each round; the delta emitter reads whichever coalescer is current.
    round_coalescer = ChunkCoalescer()

    # Per-model tuning: cheap coders want near-0 sampling and narration bounces.
    settings = settings_for(model)
    if settings.temperature is not None:
        temperature = settings.temperature

    def _capture_usage(data: dict) -> None:
        nonlocal total_usage, round_usage
        usage = data.get("usage", {})
        if not isinstance(usage, dict):
            return
        parsed = Usage.from_openai(usage)
        if parsed.total or parsed.cost:
            total_usage = total_usage.add(parsed)
            round_usage = parsed

    def _finalize_usage() -> None:
        _save_conversation()
        if on_usage is not None and (total_usage.total or total_usage.cost):
            on_usage(total_usage)
        if on_round_usage is not None and round_usage is not None:
            on_round_usage(round_usage)
        if on_rounds is not None:
            on_rounds(rounds_used)

    def _checkpoint() -> None:
        _save_conversation()
        if check_cancelled is not None:
            try:
                check_cancelled()
            except RunCancelled:
                _finalize_usage()
                raise

    def _save_conversation() -> None:
        if on_conversation is None:
            return
        saved = list(api_messages[turn_start:])
        answered = {m.get("tool_call_id") for m in saved if m.get("role") == "tool"}
        for message in list(saved):
            for call in message.get("tool_calls", ()):
                if call.get("id") and call["id"] not in answered:
                    saved.append({"role": "tool", "tool_call_id": call["id"],
                                  "content": "Interrupted: execution not confirmed. Inspect the workspace before repeating."})
        on_conversation(saved)

    def _emit_text(text: str, round_num: int) -> bool:
        """Publish interstitial narration on the turn's ordered event stream.

        Returns whether it was published. A caller with no event stream
        (the headless CLI, agent runners) gets False and must therefore
        still carry the text out through the return value.

        When the current round already streamed its content (text_delta events
        fired), the prose is on the stream; report published WITHOUT re-emitting
        so `carry` still drains to "" and the same paragraph is not rendered
        twice. round_streamed is only ever true when there is a listener, so the
        headless path (on_tool_event is None) never reaches this short-circuit.
        """
        if round_streamed:
            return True
        if on_tool_event is None or not text.strip():
            return False
        on_tool_event(ToolEvent(
            kind="assistant_text",
            tool_name="",
            round_num=round_num,
            max_rounds=max_rounds,
            text=text,
        ))
        return True

    def _emit_delta(text: str, round_num: int) -> None:
        """Publish one coalesced prose fragment on the ordered event stream.

        The live counterpart of ``_emit_text``: where that ships a whole round's
        narration at once, this ships it as it streams. Same channel, so the UI
        appends to one open widget; silent when there is no listener.
        """
        if on_tool_event is None or not text:
            return
        on_tool_event(ToolEvent(
            kind="text_delta",
            tool_name="",
            round_num=round_num,
            max_rounds=max_rounds,
            text=text,
        ))

    def _round_delta(fragment: str) -> None:
        """Publish one streamed prose fragment during the current round.

        Coalesced provider-side (the one shared 30ms/1024-char policy, same as
        the wrap-up path) before crossing into the UI thread, so a per-token
        stream cannot flood ``call_from_thread``. Marks the round as streamed so
        the later ``_emit_text(content)`` becomes a no-op and ``carry`` drains
        without a double render. Reads the round's current coalescer/number.
        """
        nonlocal round_streamed
        round_streamed = True
        batch = round_coalescer.push(fragment)
        if batch:
            _emit_delta(batch, round_num)

    def _round_pending(name: str) -> None:
        """Announce which tool is being prepared while its arguments stream.

        A tool call's name arrives on its first fragment; its ``arguments``
        (for a whole-file write, the file itself) then stream over seconds with
        nothing shown. Emit one ``tool_pending`` per newly-named call so the UI
        can label the wait ("preparing write_file") instead of looking idle.
        Deliberately carries no arguments: a fragment is invalid mid-stream JSON
        and is never surfaced. Silent with no listener; the later ``tool_start``
        overwrites the label with "calling ..." when the call actually executes.
        """
        if on_tool_event is None:
            return
        on_tool_event(ToolEvent(
            kind="tool_pending",
            tool_name=name,
            round_num=round_num,
            max_rounds=max_rounds,
        ))

    def _on_retry(attempt: int, delay: float, reason: str) -> None:
        """Make a retry visible. An invisible wait is indistinguishable from a hang."""
        if on_tool_event is None:
            return
        on_tool_event(ToolEvent(
            kind="notice",
            tool_name="",
            round_num=0,
            max_rounds=max_rounds,
            text=(
                f"{reason} -- retrying in {delay:.0f}s "
                f"(attempt {attempt}/{_RETRY_ATTEMPTS})"
            ),
        ))

    for round_num in range(max_rounds):
        rounds_used = round_num + 1
        _checkpoint()
        # Land a prompt the user queued mid-turn at this round boundary
        # (codex-style), so a follow-up steers the very next model call instead
        # of waiting for the whole turn. A 'tool' message may precede it; a
        # following 'user' message is valid in the chat format.
        if on_pending_message is not None:
            pending = on_pending_message()
            if pending:
                api_messages.append({"role": "user", "content": pending})
        # Bound the running context before every request: evict old, large tool
        # results so accumulated file reads cannot overflow the model's window.
        _before = api_messages
        api_messages = _compact_messages_to_budget(
            api_messages, budget, keep_recent=_KEEP_RECENT_MESSAGES
        )
        # A read whose result was just elided must become re-readable: drop its
        # dedup key so the model can fetch the file again rather than be pointed
        # at content that no longer exists. (_compact returns a same-length list,
        # so a tool message whose content changed was elided.)
        if seen_reads and len(_before) == len(api_messages):
            elided_ids = {
                new.get("tool_call_id")
                for old, new in zip(_before, api_messages)
                if old.get("role") == "tool" and old.get("content") != new.get("content")
            }
            if elided_ids:
                seen_reads = {
                    key: cid for key, cid in seen_reads.items() if cid not in elided_ids
                }
        # Never re-send more than the last round's reasoning: a reasoning model's
        # raw assistant message carries its thinking, and replaying every prior
        # round's is quadratic, induces reasoning, and decays the prefix cache.
        api_messages = _strip_stale_reasoning(api_messages, keep_recent=1)
        payload = {
            "model": model,
            "messages": api_messages,
            "tools": tool_defs,
        }
        # Omitted (None) for reasoning models whose endpoints reject temperature;
        # sending it with require_parameters would filter out every endpoint.
        if temperature is not None:
            payload["temperature"] = temperature
        if max_tokens:
            payload["max_tokens"] = max_tokens
        # Ask a reasoning-capable model to think between tool calls rather than
        # chain them blindly. Gated per-model (settings_for) because with
        # require_parameters a model that does not support it would filter out
        # every endpoint -- the same reason temperature is omitted above.
        if settings.reasoning is not None:
            payload["reasoning"] = settings.reasoning
        if provider_preferences:
            payload["provider"] = provider_preferences
        # Gateway extensions (e.g. Vercel's top-level `models` failover array).
        # Applied before the cache breakpoints so it cannot clobber them.
        if extra_payload:
            payload.update(extra_payload)
        # Pin the whole conversation to one upstream host so its prompt cache stays
        # warm across the tool loop's growing rounds (OpenRouter sticky sessions).
        if session_id:
            payload["session_id"] = session_id
        # Anthropic caches only the prefix ending at an explicit marker, so a
        # claude-* model reached through this OpenAI-shaped lane pays full price
        # every round without one. A no-op for every other family.
        payload = apply_cache_breakpoints(payload)

        # Fresh per-round streaming state: the delta emitter reads these, and
        # round_streamed must start false so a round that streams nothing (or
        # the blocking transport) leaves the carry logic exactly as it was.
        round_streamed = False
        round_coalescer = ChunkCoalescer()

        try:
            if stream:
                # Same return contract as _post_with_retry -- a synthesized
                # blocking-shaped dict -- so every read below is untouched. The
                # payload (host pinning, provider prefs, cache breakpoints) is
                # copied, not rebuilt, inside _stream_round. With no listener
                # on_delta is None: nothing streams and the return stays
                # bit-identical to the blocking path.
                data = _stream_round(
                    client, url, payload, headers, check_cancelled, _on_retry,
                    _round_delta if on_tool_event is not None else None,
                    on_tool_pending=(
                        _round_pending if on_tool_event is not None else None
                    ),
                )
            else:
                data = _post_with_retry(
                    client, url, payload, headers, check_cancelled, _on_retry,
                )
            _capture_usage(data)
        except httpx.HTTPStatusError as exc:
            _finalize_usage()
            raise RuntimeError(_http_error_text(exc)) from exc
        except httpx.RequestError as exc:
            _finalize_usage()
            raise RuntimeError(str(exc)) from exc
        except RunCancelled:
            _finalize_usage()
            raise
        except Exception as exc:
            _finalize_usage()
            raise RuntimeError(str(exc)) from exc

        # Flush the coalesced prose tail held back during the round so the last
        # fragment reaches the stream before any tool row or the return value.
        if round_streamed:
            tail = round_coalescer.flush()
            if tail:
                _emit_delta(tail, round_num)

        _checkpoint()

        # OpenRouter and some OpenAI-compatible providers can commit an HTTP 200
        # before generation fails, then report the failure in the response body.
        # Treating that as an empty assistant message lets truncated agent work
        # masquerade as a normal round.
        if data.get("error"):
            _finalize_usage()
            raise RuntimeError(_api_error_text(data["error"]))

        choices = data.get("choices", [])
        if not choices:
            _finalize_usage()
            return "", tool_log

        choice_error = choices[0].get("error")
        if choices[0].get("finish_reason") == "error" or choice_error:
            _finalize_usage()
            raise RuntimeError(_api_error_text(choice_error))

        # Attribute a collapsed prefix-cache read to whatever request component
        # changed. Both transports funnel usage into this same `data`, so one
        # seam covers the blocking and streaming paths. Skip rounds that report
        # no usage so a missing count never corrupts the probe's baseline.
        _round_usage_dict = data.get("usage")
        if isinstance(_round_usage_dict, dict) and _round_usage_dict:
            broke = probe.observe(
                payload, Usage.from_openai(_round_usage_dict).cache_read
            )
            if broke and on_tool_event is not None:
                on_tool_event(ToolEvent(
                    kind="notice", tool_name="", round_num=round_num,
                    max_rounds=max_rounds, text=broke,
                ))

        message = choices[0].get("message", {})
        tool_calls = message.get("tool_calls", [])
        content = message.get("content", "") or ""
        finish_reason = choices[0].get("finish_reason")

        # Trim a runaway before anything acts on it -- the refusal below too,
        # so a cut-off runaway is replayed trimmed as well. What is dropped
        # never reaches api_messages, so later requests and the saved turn are
        # spared it; the count rides on the round's last tool result instead.
        tool_calls, repeats, excess = _trim_tool_calls(tool_calls or [])
        dropped = ""
        if repeats or excess:
            message = {**message, "tool_calls": tool_calls}
            dropped = _dropped_calls_summary(
                repeats, excess, stopped=finish_reason == _RUNAWAY_FINISH,
            )
            if on_tool_event is not None:
                on_tool_event(ToolEvent(
                    kind="notice", tool_name="", round_num=round_num,
                    max_rounds=max_rounds, text=f"tool calls dropped: {dropped}",
                ))

        # A response cut off at the output limit cannot have complete tool
        # arguments, and _repair_json only refuses a cut mid-STRING: a cut that
        # lands just after a closing quote repairs into well-formed JSON whose
        # last value is silently short -- a write_file that truncates a file on
        # disk and reports success. Refuse the whole batch and make the model
        # re-issue instead of guessing which calls survived intact. Both
        # transports land here with the same message, so they refuse alike.
        if finish_reason == "length" and tool_calls:
            truncation_streak += 1
            if truncation_streak >= _TRUNCATION_ABORT:
                _finalize_usage()
                note = (
                    f"[stalled: the model's output hit its token limit "
                    f"{truncation_streak}x in a row mid-tool-call -- handing "
                    f"off. Its `max_tokens` may be too small for this work.]"
                )
                return (carry if carry.strip() else note), tool_log
            _emit_text(content, round_num)
            api_messages.append(_refused_batch_message(message))
            for call in tool_calls:
                api_messages.append({
                    "role": "tool",
                    "tool_call_id": call["id"],
                    "content": (
                        "[tool-call error] your response hit its output token "
                        "limit, so these arguments are truncated and were NOT "
                        "executed. Re-issue the call with complete arguments; "
                        "if the payload was large, split it into smaller writes."
                    ),
                })
            if dropped:
                api_messages[-1] = _with_dropped_note(api_messages[-1], dropped)
            continue
        truncation_streak = 0

        # A content filter cuts a batch off just as partially, so nothing in it
        # runs -- but unlike a length cut, re-issuing cannot fix it: the same
        # content trips the same filter, and the length remedy (smaller
        # payloads) does not apply. Coaching the model to rephrase around the
        # provider's filter is not the harness's call to make either. So the
        # turn ends here, saying why, rather than spend rounds of full context
        # on retries that fail the same way; the user decides what comes next.
        if finish_reason == "content_filter" and tool_calls:
            carry = "" if _emit_text(content, round_num) else content
            _finalize_usage()
            note = (
                "\n\n[stopped: the provider's content filter cut this response "
                "off mid-tool-call, so none of its tool calls ran.]"
            )
            return (carry + note).strip(), tool_log

        if not tool_calls:
            # Reasoning can exhaust the output allowance before producing any
            # visible text or tool call. A narration nudge with the same cap
            # cannot recover that missing output; report the actual limit.
            if finish_reason == "length":
                api_messages.append(message)
                _finalize_usage()
                note = (
                    "[stopped: the response hit its output token limit before "
                    "producing a complete answer or tool call. Increase "
                    "max_tokens or hand off to another model.]"
                )
                return ((content.rstrip() + "\n\n" + note) if content.strip() else note), tool_log
            # Narration bounce: a registry-flagged model that ends a turn
            # describing an edit (or just stops) instead of calling a tool is
            # pushed to actually act, rather than the run silently ending with
            # no changes. Bounded so a genuine "done" still returns.
            if (
                settings.nudge_on_narration
                and narration_streak < _NARRATION_LIMIT
                and round_num < max_rounds - 1
                and _looks_like_narration(content)
            ):
                narration_streak += 1
                if content.strip():
                    api_messages.append({"role": "assistant", "content": content})
                    _emit_text(content, round_num)
                api_messages.append({"role": "user", "content": _NARRATION_NUDGE})
                continue
            _finalize_usage()
            if narration_streak > 0:
                # Bounced but the model still did not act -- flag that its
                # description was not applied, so it doesn't read as success.
                note = "[no changes made -- described the edit but did not perform it]"
                return ((content.rstrip() + "\n\n" + note) if content.strip() else note), tool_log
            if on_conversation:
                on_conversation(api_messages[turn_start:] + [message])
            return content, tool_log

        narration_streak = 0
        steer_after_round = ""

        # What the model said on its way to calling these tools. Emitted before
        # the calls so the ordered stream reads narration -> tools -> narration,
        # and so this round's prose survives the turn: `content` is rebound on
        # every round, so only the final round's text reaches the return value.
        #
        # Every early return below (a stall, a permission abort) happens AFTER
        # this point, so returning `content` again would render and store the
        # same paragraph twice. `carry` is the text still owed to the caller:
        # empty once published, the content itself when there is no listener.
        carry = "" if _emit_text(content, round_num) else content

        # Tool calls present -> execute them REGARDLESS of finish_reason. The old
        # `finish_reason != "tool_calls"` gate silently dropped calls from compat
        # hosts (vLLM-class: local Kimi/GLM and many OpenRouter endpoints) that
        # report finish_reason "stop" alongside tool calls, or "length" when the
        # output limit truncates the final call -- which is exactly the "produced
        # no changes, no error" failure. Truncated arguments are recovered or
        # reported per-call below rather than executed as empty.

        # Append the assistant message (must include tool_calls)
        api_messages.append(message)

        parallel_records = _parallel_call_records(
            tool_calls, executor, seen_reads, doom_sig,
        )
        if parallel_records is not None:
            batch_calls = []
            for _tc, tool_name, tool_args, _dedup_key, signature in parallel_records:
                doom_streak, doom_sig = 0, signature
                target = _edit_run_target(tool_name, tool_args)
                if target is not None:
                    kind, key = target
                    counts = edit_counts if kind == "edit" else run_counts
                    counts[key] = counts.get(key, 0) + 1
                    stuck_file = _hottest_over(edit_counts, _EDIT_RUN_THRESHOLD)
                    if stuck_file and _hottest_over(run_counts, _EDIT_RUN_THRESHOLD):
                        # Steer once before handing off -- see the serial branch.
                        if not edit_run_steered:
                            edit_run_steered = True
                            edit_counts.clear()
                            run_counts.clear()
                            steer_after_round = _EDIT_RUN_STEER.format(
                                path=stuck_file,
                            )
                        else:
                            _finalize_usage()
                            note = (
                                f"[stalled: edit-run cycle on {stuck_file} without "
                                f"progress -- handing off.]"
                            )
                            return (carry if carry.strip() else note), tool_log
                if on_tool_event:
                    on_tool_event(ToolEvent(
                        kind="tool_start",
                        tool_name=tool_name,
                        round_num=round_num,
                        max_rounds=max_rounds,
                        tool_input=tool_args,
                    ))
                batch_calls.append((tool_name, tool_args))

            try:
                batch_results = executor.execute_batch(batch_calls)
            except PermissionAbort as exc:
                _finalize_usage()
                note = f"\n\n[stopped: {exc}]"
                return (carry + note).strip(), tool_log

            for record, result in zip(parallel_records, batch_results):
                tool_call, tool_name, tool_args, dedup_key, _signature = record
                _checkpoint()
                if dedup_key is not None:
                    seen_reads[dedup_key] = tool_call["id"]
                else:
                    edited = _invalidates_read(tool_name, tool_args)
                    if edited is not None and seen_reads:
                        seen_reads = {
                            key: call_id
                            for key, call_id in seen_reads.items()
                            if key[1] != edited
                        }
                tool_log.append({
                    "tool": tool_name,
                    "input": tool_args,
                    "output": result,
                })
                if on_tool_event:
                    on_tool_event(ToolEvent(
                        kind="tool_done",
                        tool_name=tool_name,
                        round_num=round_num,
                        max_rounds=max_rounds,
                        tool_input=tool_args,
                        tool_output=result,
                    ))
                api_messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call["id"],
                    "content": result,
                })
            if dropped:
                api_messages[-1] = _with_dropped_note(api_messages[-1], dropped)
            if steer_after_round:
                api_messages.append({"role": "user", "content": steer_after_round})
            continue

        # Execute each tool call
        for tc in tool_calls:
            _checkpoint()
            fn = tc.get("function", {})
            tool_name = fn.get("name", "")
            raw_args = fn.get("arguments", "") or "{}"
            try:
                tool_args = json.loads(raw_args)
            except json.JSONDecodeError as exc:
                repaired = _repair_json(raw_args)
                if repaired is not None:
                    tool_args = repaired
                else:
                    # Repeated identical broken calls (a write that truncates the
                    # same way each round) must trip the stall guard rather than
                    # burn every round re-issuing it, so account for them here --
                    # the parse failed, so the doom signature keys on raw_args.
                    sig = (tool_name, raw_args)
                    doom_streak = doom_streak + 1 if sig == doom_sig else 0
                    doom_sig = sig
                    if doom_streak >= _DOOM_ABORT:
                        _finalize_usage()
                        note = (
                            f"[stalled: {tool_name} arguments were truncated "
                            f"{doom_streak + 1}x with no progress -- handing off.]"
                        )
                        return (carry if carry.strip() else note), tool_log
                    # Never fall back to {}: running a tool with empty arguments
                    # looks like a successful no-op. Report the malformed call so
                    # the model re-issues it (common when a large write_file payload
                    # is truncated at the output limit).
                    err = (
                        f"[tool-call error] arguments were not valid JSON: {exc}. "
                        f"Re-issue {tool_name} with complete, valid JSON arguments "
                        f"(make the payload smaller if it was cut off)."
                    )
                    tool_log.append({"tool": tool_name, "input": raw_args, "output": err})
                    api_messages.append(
                        {"role": "tool", "tool_call_id": tc["id"], "content": err}
                    )
                    continue

            # Doom-loop guard: the same tool + same args over and over is a stall.
            # A different call in between resets it (so read -> edit -> read is fine).
            sig = (tool_name, json.dumps(tool_args, sort_keys=True, default=str))
            if sig == doom_sig:
                doom_streak += 1
            else:
                doom_streak, doom_sig = 0, sig
            if doom_streak >= _DOOM_ABORT:
                _finalize_usage()
                note = (
                    f"[stalled: called {tool_name} with identical arguments "
                    f"{doom_streak + 1}x with no progress -- handing off.]"
                )
                return (carry if carry.strip() else note), tool_log

            # Edit-run cycle guard: the doom guard above only catches back-to-back
            # identical calls, so a model thrashing edit -> run -> edit slips past
            # it. Tally edits per file and runs per command prefix across the whole
            # loop; once one file and one command have both churned past the
            # threshold, bail so the verified loop can escalate instead of spinning.
            target = _edit_run_target(tool_name, tool_args)
            if target is not None:
                kind, key = target
                counts = edit_counts if kind == "edit" else run_counts
                counts[key] = counts.get(key, 0) + 1
                stuck_file = _hottest_over(edit_counts, _EDIT_RUN_THRESHOLD)
                if stuck_file and _hottest_over(run_counts, _EDIT_RUN_THRESHOLD):
                    # Steer once before giving up. Ending the turn here sends
                    # the user back to the prompt to re-explain a task the
                    # model has all the context for; asking it to change tack
                    # costs one round and usually breaks the cycle. Only a
                    # second detection hands off.
                    if not edit_run_steered:
                        # Queue the steer for AFTER this round's calls finish.
                        # Breaking out here would leave the triggering call
                        # without a tool result, and an unpaired tool_call_id
                        # is a 400 on the very next request.
                        edit_run_steered = True
                        edit_counts.clear()
                        run_counts.clear()
                        steer_after_round = _EDIT_RUN_STEER.format(path=stuck_file)
                    else:
                        _finalize_usage()
                        note = (
                            f"[stalled: edit-run cycle on {stuck_file} without "
                            f"progress -- handing off.]"
                        )
                        return (carry if carry.strip() else note), tool_log

            if on_tool_event:
                on_tool_event(ToolEvent(
                    kind="tool_start",
                    tool_name=tool_name,
                    round_num=round_num,
                    max_rounds=max_rounds,
                    tool_input=tool_args,
                ))

            if doom_streak == _DOOM_INTERVENE:
                # 3rd identical call: don't run it again -- nudge to change tack.
                result = (
                    f"You have called {tool_name} with identical arguments "
                    f"{doom_streak + 1} times with the same result. Stop repeating "
                    f"it and try a different approach."
                )
            else:
                # Read de-duplication, newest-wins: a repeat read is EXECUTED and
                # the older copy of that path is retired instead. Serving the
                # repeat from a stub (the old behaviour) kept the FIRST read
                # authoritative, so a file changed by anything Cascade did not do
                # itself -- the user's editor, a git checkout, a test run, a
                # formatter -- left the model reasoning over content that no
                # longer existed. Same context cost, current bytes.
                dedup_key = _read_dedup_key(tool_name, tool_args)
                superseded = seen_reads.get(dedup_key) if dedup_key else None
                try:
                    result = executor.execute(tool_name, tool_args)
                except PermissionAbort as exc:
                    _finalize_usage()
                    note = f"\n\n[stopped: {exc}]"
                    return (carry + note).strip(), tool_log
                if dedup_key is not None:
                    if superseded is not None:
                        _supersede_read(api_messages, superseded, dedup_key[1])
                    seen_reads[dedup_key] = tc["id"]
                else:
                    # A successful edit makes any cached read of that path
                    # stale: drop its dedup keys so the next read re-fetches
                    # fresh content instead of "[already read above]".
                    edited = _invalidates_read(tool_name, tool_args)
                    if edited is not None and seen_reads:
                        seen_reads = {
                            key: cid
                            for key, cid in seen_reads.items()
                            if key[1] != edited
                        }
            tool_log.append({
                "tool": tool_name,
                "input": tool_args,
                "output": result,
            })

            if on_tool_event:
                on_tool_event(ToolEvent(
                    kind="tool_done",
                    tool_name=tool_name,
                    round_num=round_num,
                    max_rounds=max_rounds,
                    tool_input=tool_args,
                    tool_output=result,
                ))

            api_messages.append({
                "role": "tool",
                "tool_call_id": tc["id"],
                "content": result,
            })
            _checkpoint()

        # The last result just appended belongs to the last kept call.
        if dropped:
            api_messages[-1] = _with_dropped_note(api_messages[-1], dropped)
        # Every tool_call_id is now paired, so a steering message is safe to
        # append -- a following user message is valid in the chat format.
        if steer_after_round:
            api_messages.append({"role": "user", "content": steer_after_round})

    # Only reachable by exhausting the round budget -- a turn that finishes
    # normally returns from the tool-less branch above. So the model was still
    # working when the budget ran out, and whatever narration the last round
    # produced is mid-work, not a conclusion. A bracket note here is a dead
    # end: it says work happened but not WHAT, so the only way to find out is
    # to re-prompt, which re-sends the entire context. Ask for a close-out
    # instead, with tools withheld so it cannot start more work.
    #
    # Wrap-up follows the loop's transport: when streaming, coalesce its prose
    # fragments provider-side (one policy, shared with the streaming chat path)
    # before they cross into the UI thread, then flush the tail once the round
    # returns. on_delta is None with no listener, so a headless caller's return
    # stays byte-identical to a POST.
    coalescer = ChunkCoalescer()

    def _wrap_delta(fragment: str) -> None:
        batch = coalescer.push(fragment)
        if batch:
            _emit_delta(batch, max_rounds)

    try:
        summary = _wrap_up(
            client, url, headers, model, api_messages, temperature, max_tokens,
            provider_preferences, session_id, max_rounds, check_cancelled,
            on_delta=(_wrap_delta if on_tool_event is not None else None),
            capture_usage=_capture_usage,
            stream=stream, extra_payload=extra_payload,
        )
    finally:
        _finalize_usage()
    tail = coalescer.flush()
    if tail:
        _emit_delta(tail, max_rounds)
    # `carry`, not `content`: the last round's narration is already published to
    # the event stream when there is a listener, and re-returning it there would
    # render the same paragraph twice.
    return (f"{carry}\n\n{summary}" if carry.strip() else summary), tool_log


_WRAP_UP_PROMPT = (
    "You have used every tool step available for this turn, so stop here. Do "
    "not call any more tools. In plain prose: what did you change, what did "
    "you verify, and what is still outstanding? Be specific about files. If "
    "the work is incomplete, say what the next step is."
)


def _wrap_up(
    client, url, headers, model, api_messages, temperature, max_tokens,
    provider_preferences, session_id, max_rounds, check_cancelled,
    on_delta=None, capture_usage=None, stream=True, extra_payload=None,
) -> str:
    """One tools-withheld request so an exhausted turn still ends in an answer.

    Withholding ``tools`` is what makes this safe: the model cannot begin more
    work it has no budget to finish, so the round can only produce prose -- which
    is also why it is the first slice to stream, with zero tool-assembly surface.
    Falls back to the old note if the call fails -- a failed summary must not
    also lose the turn.

    ``on_delta`` receives prose fragments as they stream (``None`` for a headless
    caller, which keeps this round's return contract identical to a blocking
    POST). ``capture_usage`` is handed the synthesized response so the wrap-up
    round's tokens -- historically invisible, since this path never counted them
    -- are folded into the turn's total. ``stream`` mirrors the loop's own
    transport flag: an endpoint configured ``stream_tool_loop: false`` cannot
    SSE, so the close-out goes over the blocking POST instead of being lost.
    """
    # Only the FALLBACK: reached when the wrap-up call fails or returns nothing.
    # A successful close-out already states what is outstanding and the next
    # step, so it stands alone -- no note, and no "/solve" nag on a plain turn.
    note = (
        f"[Paused after {max_rounds} tool steps -- send another message to "
        f"continue.]"
    )
    payload = {
        "model": model,
        "messages": api_messages + [{"role": "user", "content": _WRAP_UP_PROMPT}],
    }
    if temperature is not None:
        payload["temperature"] = temperature
    if max_tokens:
        payload["max_tokens"] = max_tokens
    if provider_preferences:
        payload["provider"] = provider_preferences
    if session_id:
        payload["session_id"] = session_id
    settings = settings_for(model)
    if settings.reasoning is not None:
        payload["reasoning"] = settings.reasoning
    if extra_payload:
        payload.update(extra_payload)
    payload.pop("tools", None)
    payload = apply_cache_breakpoints(payload)
    try:
        if stream:
            data = _stream_round(
                client, url, payload, headers, check_cancelled, None, on_delta,
            )
        else:
            # An endpoint configured ``stream_tool_loop: false`` cannot SSE;
            # the close-out must still arrive, over the same blocking
            # transport as the loop's own rounds.
            data = _post_with_retry(
                client, url, payload, headers, check_cancelled, None,
            )
        if capture_usage is not None:
            capture_usage(data)
        summary = (
            (data.get("choices") or [{}])[0].get("message", {}).get("content") or ""
        )
    except RunCancelled:
        raise
    except Exception:
        return note
    summary = summary.strip()
    return summary if summary else note
