"""Conversation history conversion and context window management.

Converts CascadeState ChatMessage objects into provider-ready Message dicts,
with support for cross-model context policies, episode-based compaction,
and automatic compaction when conversations approach the model's context limit.

Episode-based compaction (inspired by Slate's Thread Weaving) replaces
lossy LLM summarization with structured episode records that preserve
key decisions, artifacts, and outcomes without burning model tokens.
"""

import copy
import re
import json
import time
from typing import TYPE_CHECKING

from .context.budget import compact_threshold, current_tokens, window_for
from .episodes import (
    Episode,
    _extract_outcome,
    compact_to_episodes,
    episodes_to_context,
)

# Raw messages kept in the provider payload; older turns must be carried
# by compaction episodes, so exceeding this is itself a compaction trigger
# (otherwise the clip in state_messages_to_provider silently drops them).
RAW_MESSAGE_WINDOW = 40

# Even under the 'summary' policy, the most recent N other-provider turns are
# carried verbatim (not just as episodes), so a cross-model hand-off -- codex's
# found errors, a review, a plan -- is visible to the model asked to act on it.
_STICKY_CROSS_TURNS = 2

# A sticky cross turn rides verbatim EVERY turn, so an oversized hand-off (a
# whole file dump, a giant review) is clipped before emission -- the head and
# tail carry the referent while the middle is elided (see _clip).
_STICKY_CROSS_MAX_CHARS = 4_000

# Only these orchestration session-events are surfaced to the model as system
# notices; every other system-role record (command output, errors) stays UI-only.
_ORCH_NOTICE_RE = re.compile(r"^\s*\[(?:Solve|Pipeline|Fanout|Compete)\b", re.IGNORECASE)

# A gap at or above this (seconds) is worth marking in the timeline so the
# model can tell the user stepped away. Smaller consecutive gaps stay
# unmarked to avoid cluttering rapid back-and-forth.
TIMELINE_GAP_SECONDS = 600


def _humanize_gap(seconds: float) -> str:
    """'2h 15m later' / '3d later' -- coarse elapsed-time phrasing."""
    minutes = int(seconds // 60)
    if minutes < 60:
        return f"{minutes}m later"
    hours, minutes = divmod(minutes, 60)
    if hours < 24:
        return f"{hours}h {minutes}m later" if minutes else f"{hours}h later"
    days, hours = divmod(hours, 24)
    return f"{days}d {hours}h later" if hours else f"{days}d later"


def _timeline_marker(ts: float, prev_ts: float, force: bool) -> str:
    """A bracketed time marker to prepend to a message, or '' for none.

    Emitted on the first stamped message, on calendar-day changes, on gaps
    >= TIMELINE_GAP_SECONDS, and whenever ``force`` (the latest turn, so the
    model always knows the current time). Absolute timestamps make the
    payload a temporal transcript; a relative hint is added for large gaps.
    Markers depend only on immutable message timestamps, so the payload
    prefix stays byte-stable across turns.
    """
    if ts <= 0:
        return ""
    if prev_ts <= 0:
        return f"[{time.strftime('%Y-%m-%d %a %H:%M', time.localtime(ts))}]\n"
    same_day = time.localtime(ts)[:3] == time.localtime(prev_ts)[:3]
    gap = ts - prev_ts
    big_gap = gap >= TIMELINE_GAP_SECONDS
    if not same_day:
        suffix = f", {_humanize_gap(gap)}" if big_gap else ""
        return f"[{time.strftime('%Y-%m-%d %a %H:%M', time.localtime(ts))}{suffix}]\n"
    if big_gap:
        return f"[{time.strftime('%H:%M', time.localtime(ts))}, {_humanize_gap(gap)}]\n"
    if force:
        return f"[{time.strftime('%H:%M', time.localtime(ts))}]\n"
    return ""

if TYPE_CHECKING:
    from .providers.usage import Usage
    from .state import ChatMessage
    from .providers.base import Message


def _injectable_episodes(
    episodes: list[Episode],
    target_provider: str,
    policy: str = "summary",
) -> list[Episode]:
    """Episodes worth injecting for this provider under this policy.

    "live" episodes mirror turns that are still present as raw messages.
    Under "summary" the raw window drops other providers' turns, so live
    episodes inject cross-provider only. Under "full" every provider's
    raw turns are already included — live episodes never inject. Under
    "off" the user opted out of cross-model context entirely.

    Non-live episodes (compaction, orchestration) are the sole carrier of
    their content and inject everywhere — except that "off" restricts
    them to the target provider's own history plus orchestration results.
    """
    if policy == "full":
        return [ep for ep in episodes if ep.source != "live"]
    if policy == "off":
        return [
            ep for ep in episodes
            if ep.source != "live"
            and (ep.provider == target_provider or ep.source == "orchestration")
        ]
    return [
        ep for ep in episodes
        if ep.source != "live" or ep.provider != target_provider
    ]


def state_messages_to_provider(
    messages: list["ChatMessage"],
    target_provider: str,
    policy: str = "summary",
    episodes: list[Episode] | None = None,
    compaction_summary: str = "",
    max_messages: int = RAW_MESSAGE_WINDOW,
    max_chars: int = 80_000,
    with_timeline: bool = False,
) -> list["Message"]:
    """Convert CascadeState messages to provider-ready message list.

    Handles cross-model context injection based on policy:
    - "off": Only include messages from target_provider (and user messages)
    - "summary": Recent same-provider turns; other providers via episodes
    - "full": Include all recent messages regardless of provider

    Episodes are injected as structured context before the raw messages,
    filtered by provenance so live same-provider turns are never sent
    twice (see _injectable_episodes).

    With ``with_timeline``, messages carry bracketed time markers (from their
    immutable creation timestamps) at points where time meaningfully jumps,
    so the model has temporal awareness of the session.
    """
    result: list[dict] = []
    visible_messages = [
        msg for msg in messages
        if not msg.metadata.get("compacted")
    ]

    # Fix the message window and which cross-provider turns ride verbatim
    # (sticky) up front: a sticky turn's own live episode must be excluded from
    # injection below, or the same hand-off would appear twice -- once verbatim
    # and once as episode context.
    window = visible_messages[-max_messages:]
    cross_positions = [
        i for i, m in enumerate(window)
        if m.role not in ("you", "system", target_provider)
    ]
    # 'off' opts out of cross-model context entirely, so no sticky carry there.
    sticky_cross = (
        set(cross_positions[-_STICKY_CROSS_TURNS:]) if policy == "summary" else set()
    )
    # Identity of a sticky turn's mirroring live episode: same provider, same
    # extracted outcome (episodes derive their outcome from this same content).
    sticky_identities = {
        (window[i].role, _extract_outcome(window[i].content)) for i in sticky_cross
    }

    injectable = _injectable_episodes(episodes or [], target_provider, policy)
    if sticky_identities:
        injectable = [
            ep for ep in injectable
            if ep.source != "live"
            or (ep.provider, ep.outcome) not in sticky_identities
        ]
    context_parts: list[str] = []
    # The carried summary mixes providers by construction; policy "off"
    # opted out of cross-model context entirely, so it never injects there
    # (episodes get the same treatment in _injectable_episodes).
    if compaction_summary and policy == "off":
        compaction_summary = ""
    if compaction_summary:
        context_parts.append(
            "Structured summary of compacted earlier turns:\n"
            + compaction_summary
        )
    if injectable:
        episode_context = episodes_to_context(injectable, max_chars=max_chars // 4)
        if episode_context:
            context_parts.append(episode_context)
    if context_parts:
        body = "\n\n".join(context_parts)
        result.append({
            "role": "user",
            "content": (
                "[Prior session context]\n" + body + "\n\n"
                "Continue seamlessly from this context. Do not acknowledge, "
                "recap, or refer to this summary in your replies."
            ),
        })
        result.append({
            "role": "assistant",
            "content": "Understood, I have the episode context from prior interactions.",
        })

    # 'full' carries every other-provider turn inline. 'off'/'summary' rely on
    # episodes -- EXCEPT that the most recent cross-provider turns are kept
    # VERBATIM regardless of policy: a hand-off from another model (e.g. codex's
    # list of found errors) is exactly what the next model needs, and a
    # ~300-char episode outcome silently loses it. Older cross-provider turns
    # still fall back to episodes. One loop covers all three policies, plus the
    # optional timeline markers keyed to the last EMITTED message's timestamp.
    include_cross = policy == "full"
    prev_ts = 0.0
    for i, msg in enumerate(window):
        marker = (
            _timeline_marker(msg.timestamp, prev_ts, force=(i == len(window) - 1))
            if with_timeline else ""
        )
        emitted = True
        if msg.role == "you":
            user_msg = {"role": "user", "content": marker + msg.content}
            # Image references ride alongside the string content; the wire seam
            # resolves them to native parts (content stays a str everywhere).
            images = msg.metadata.get("images")
            if images:
                user_msg["images"] = images
            result.append(user_msg)
        elif msg.role == target_provider:
            projected = {"role": "assistant", "content": marker + msg.content}
            wire = msg.metadata.get("wire_turn")
            if wire:
                projected["wire_turn"] = wire
            result.append(projected)
        elif msg.role == "system":
            # ONLY orchestration session-events ("[Solve] <objective>", etc.) are
            # surfaced -- factual, provider-agnostic, and short. Other system
            # records (command output like /tree, errors, separators) are UI-only
            # and must never leak into the model's context.
            if _ORCH_NOTICE_RE.match(msg.content):
                result.append({
                    "role": "user",
                    "content": marker + f"[System notice]\n{msg.content}",
                })
                result.append({"role": "assistant", "content": "Noted."})
            else:
                emitted = False
        elif include_cross or i in sticky_cross:
            # A sticky turn rides verbatim every turn, so clip an oversized
            # hand-off; 'full' carries the turn as-is (the user opted in).
            portable = msg.metadata.get("portable_context", "")
            body = msg.content + ("\n[Prior tool evidence]\n" + portable if portable else "")
            content = _clip(body, _STICKY_CROSS_MAX_CHARS) if i in sticky_cross else body
            result.append({
                "role": "user",
                "content": marker + f"[Response from {msg.role}]\n{content}",
            })
            result.append({"role": "assistant", "content": "Noted."})
        else:
            emitted = False
        # Gap is measured between messages the model actually sees, so a
        # skipped cross-provider turn's elapsed time folds into the next
        # visible gap rather than being double-counted.
        if emitted and msg.timestamp > 0:
            prev_ts = msg.timestamp

    return _fit_history(result, max_chars)


# User-role rows the projection writes itself, not the user's own words. A
# timeline marker ("[2026-10-10 Sat 09:15]", "[09:15, 3h later]") may lead.
_SYNTHETIC_ROW_RE = re.compile(
    r"^(?:\[\d[^\]\n]*\]\n)?\[(?:Prior session context|System notice|Response from )"
)
_ACKNOWLEDGEMENTS = (
    "Noted.", "Understood, I have the episode context from prior interactions.",
)
# An ordinary reply is shorter than _OUTPUT_FLOOR: anything longer is a blob,
# and blobs give before any whole output is dropped. A clipped body keeps at
# least _BODY_FLOOR; the carried summary keeps more, because it is the only
# record of everything compaction folded away.
_OUTPUT_FLOOR = 4000
_BODY_FLOOR = 256
_SUMMARY_FLOOR = 2000


def _clip_largest(messages: list[dict], excess: int, floor: int) -> None:
    """Clip the longest bodies to one shared cap until *excess* chars are freed.

    The cap is the highest that frees enough, never below *floor*, so short
    messages survive intact and the largest give the most.
    """
    lengths = [len(m["content"]) for m in messages]
    if excess <= 0 or not lengths:
        return

    def freed(cap: int) -> int:
        return sum(max(0, n - cap) for n in lengths)

    cap, high = floor, max(lengths)
    if freed(cap) >= excess:
        while cap < high:
            middle = (cap + high + 1) // 2
            if freed(middle) >= excess:
                cap = middle
            else:
                high = middle - 1
    for message in messages:
        if len(message["content"]) > cap:
            message["content"] = _clip(message["content"], cap)


def _fit_history(messages: list[dict], budget: int) -> list[dict]:
    """Keep the objective, carried context and recent exchange when space runs out.

    What gives, in order: oversized model and relayed outputs are clipped to a
    shared cap, then the oldest outputs are dropped and what remains is
    clipped further, then the carried summary is clipped to a floor, and only
    then the user's own turns: old ones are clipped, then dropped, and the
    first instruction and the latest exchange are clipped last of all.
    Elisions are explicit, and synthetic acknowledgements travel with their
    preceding context message. This is a last-resort projection; stored
    history is never changed.
    """
    messages = [dict(m) for m in messages]
    native_size = sum(len(json.dumps(m.get("wire_turn", {}))) if m.get("wire_turn")
                      else len(m["content"]) for m in messages)
    if native_size > budget:
        # Drop oldest native exchanges atomically; the durable prose projection
        # still carries their actions. Never split tool-call/result pairs.
        for m in messages:
            if native_size <= budget:
                break
            if "wire_turn" in m:
                native_size -= len(json.dumps(m.pop("wire_turn"))) - len(m["content"])
    if not messages or sum(len(m["content"]) for m in messages) <= budget:
        return messages
    budget = max(1, budget)
    groups: list[list[dict]] = []
    for message in messages:
        if message["role"] == "assistant" and message["content"] in _ACKNOWLEDGEMENTS and groups:
            groups[-1].append(message)
        else:
            groups.append([message])
    carried = 0 if groups[0][0]["content"].startswith("[Prior session context]") else None
    users = [i for i, g in enumerate(groups) if g[0]["role"] == "user"
             and not _SYNTHETIC_ROW_RE.match(g[0]["content"])]
    outputs = [i for i in range(len(groups)) if i != carried and i not in set(users)]
    kept = {len(groups) - 1, len(groups) - 2, *users[:1]}

    def excess() -> int:
        return sum(len(m["content"]) for g in groups for m in g) - budget

    def drop_oldest(indices: list[int]) -> None:
        for i in indices:
            if excess() <= 0:
                return
            if i not in kept:
                groups[i] = []

    def output_bodies() -> list[dict]:
        return [m for i in outputs for m in groups[i] if m["content"] not in _ACKNOWLEDGEMENTS]

    _clip_largest(output_bodies(), excess(), _OUTPUT_FLOOR)
    drop_oldest(outputs)
    _clip_largest(output_bodies(), excess(), _BODY_FLOOR)
    if carried is not None and excess() > 0:
        summary = groups[carried][0]
        cap = max(_SUMMARY_FLOOR, len(summary["content"]) - excess())
        summary["content"] = _clip(summary["content"], cap)
    older = [i for i in users if i not in kept]
    _clip_largest([groups[i][0] for i in older], excess(), _BODY_FLOOR)
    drop_oldest(older)
    _clip_largest([groups[i][0] for i in users if i in kept], excess(), _BODY_FLOOR)
    return [m for g in groups for m in g]


def history_char_budget(provider, provider_name: str) -> int:
    """Use the selected model's working window, reserving room for tools/system.

    The window and price cliff come from the same inputs ``should_compact``
    reads -- the config key, not the provider's class name -- so the history
    is never clipped short of the point where compaction would have run.
    """
    config = getattr(provider, "config", None)
    if config is None:
        return 80000
    configured = getattr(config, "context_window", None)
    output = getattr(config, "max_tokens", None)
    model = getattr(config, "model", "")
    cliff = getattr(config, "effective_price_cliff", None)
    window = window_for(provider_name,
                        model if isinstance(model, str) else "",
                        configured if isinstance(configured, int) else None)
    threshold = compact_threshold(window, output if isinstance(output, int) else None,
                                  cliff=cliff if isinstance(cliff, int) else None)
    return max(4000, (threshold - min(8000, window // 8)) * 4)


# A focused lane (recon/solve/pipeline/fanout) executes one task prompt in a
# fresh worktree with no conversation history, so a referential request --
# "fix the errors codex found", "apply what you suggested" -- reaches it with no
# trace of its referent. build_lane_context carries the minimum prior context
# that makes such a request resolvable without turning the lane into a chat.
_LANE_CONTEXT_MAX_CHARS = 6000
_LANE_CONTEXT_USER_TURNS = 3


def _clip(text: str, cap: int) -> str:
    """Bound *text* to *cap* chars, eliding the middle so head and tail survive."""
    text = text.strip()
    if len(text) <= cap:
        return text
    marker = "\n[...]\n"
    if cap <= len(marker):
        return text[:max(0, cap)]
    head = (cap - len(marker)) // 2
    tail = cap - len(marker) - head
    return text[:head].rstrip() + marker + text[-tail:].lstrip()


def _recover_compacted_referent(
    episodes: list["Episode"],
    compaction_summary: str,
    target_provider: str,
    policy: str,
    cap: int,
) -> str:
    """A bounded, clearly-labeled excerpt of a referent lost to compaction.

    When no report survives among the visible messages (they were compacted
    away), the referent of "fix what X found" would otherwise vanish. Recover
    it from the most recent relevant episode's outcome, or failing that a
    bounded slice of the carried compaction summary. "off" never surfaces
    another model's content -- so only same-provider/orchestration episodes,
    and never the provider-mixed summary.
    """
    for ep in reversed(episodes):
        if (
            policy == "off"
            and ep.provider != target_provider
            and ep.source != "orchestration"
        ):
            continue
        outcome = ep.outcome.strip()
        if outcome:
            return f"[Compacted earlier context] {ep.provider}: {_clip(outcome, cap)}"
    if compaction_summary.strip() and policy != "off":
        return "[Compacted earlier context]\n" + _clip(compaction_summary, cap)
    return ""


def build_lane_context(
    history: list["ChatMessage"],
    target_provider: str = "",
    *,
    policy: str = "summary",
    episodes: list["Episode"] | None = None,
    compaction_summary: str = "",
    max_chars: int = _LANE_CONTEXT_MAX_CHARS,
    max_user_turns: int = _LANE_CONTEXT_USER_TURNS,
) -> str:
    """A bounded digest of the conversation for a context-free focused lane.

    Returns the minimum prior context that makes a referential task resolvable:
    the most recent cross-provider report (the classic "the errors codex found")
    and the most recent same-provider report ("apply what you suggested"), each
    verbatim but length-bounded, plus the last few user turns that frame the
    task. Ordered chronologically and wrapped so the model treats it as
    reference material, not fresh instructions. Returns "" when there is nothing
    worth carrying (e.g. a fresh first prompt).

    *policy* mirrors cross_model_memory: under "off" the digest excludes
    other-model reports entirely, carrying only user turns and same-provider
    reports. *episodes* and *compaction_summary* let the digest recover a
    referent that compaction dropped from the visible window -- when no report
    survives, a bounded, labeled excerpt from an episode (or the summary) is
    prepended so "fix what X found" still resolves.

    *history* is the conversation BEFORE the current task prompt (the caller
    slices off the just-submitted turn); *target_provider* names the lane's
    provider, used to tell same- from cross-provider reports apart.
    """
    msgs = [m for m in history if not m.metadata.get("compacted")]

    keep: set[int] = set()
    # Most recent cross-provider report -- the usual referent of "what X found".
    # "off" opts out of cross-model context, so it never carries other models.
    if policy != "off":
        for i in range(len(msgs) - 1, -1, -1):
            role = msgs[i].role
            if role not in ("you", "system") and role != target_provider:
                keep.add(i)
                break
    # Most recent same-provider report -- the referent of "what you suggested".
    if target_provider:
        for i in range(len(msgs) - 1, -1, -1):
            if msgs[i].role == target_provider:
                keep.add(i)
                break
    # No assistant turn matched (e.g. provider names differ from history): fall
    # back to the single most recent report of any kind -- but not under "off",
    # which must never surface another model's report.
    if not keep and policy != "off":
        for i in range(len(msgs) - 1, -1, -1):
            if msgs[i].role not in ("you", "system"):
                keep.add(i)
                break
    # Recent user turns frame the ongoing task.
    for i in [j for j, m in enumerate(msgs) if m.role == "you"][-max_user_turns:]:
        keep.add(i)

    # Reports get the bulk of the budget (they are the referent); user turns are
    # short imperatives. Split the report budget so multiple reports both fit.
    report_idx = [i for i in keep if msgs[i].role != "you"]
    user_idx = [i for i in keep if msgs[i].role == "you"]
    report_budget = max(1500, (max_chars - 400 * len(user_idx)) // max(1, len(report_idx)))

    lines: list[str] = []
    for i in sorted(keep):
        m = msgs[i]
        cap = 400 if m.role == "you" else report_budget
        portable = m.metadata.get("portable_context", "")
        body = m.content + ("\n[Prior tool evidence]\n" + portable if portable else "")
        lines.append(f"{m.role}: {_clip(body, cap)}")

    # No report survived among the visible turns (compacted away): recover the
    # referent from an episode outcome or the summary, prepended as the oldest
    # reference so the lane can still resolve what the task points at.
    if not report_idx:
        recovered = _recover_compacted_referent(
            episodes or [], compaction_summary, target_provider, policy, report_budget,
        )
        if recovered:
            lines.insert(0, recovered)

    if not lines:
        return ""

    body = "\n\n".join(lines)
    if len(body) > max_chars:  # safety net; per-item budgets already fit
        body = body[:max_chars].rstrip() + "\n[...]"
    return (
        "[Prior conversation, for reference only. The task below is your only "
        "instruction; use this to resolve what it refers to, and do not repeat "
        "or re-execute anything already done here.]\n\n" + body
    )


def estimate_tokens(messages: list["Message"]) -> int:
    """Rough token estimate. ~1 token per 4 chars for English text."""
    return sum(len(m.get("content", "")) for m in messages) // 4


def unsent_tail_chars(messages: list["ChatMessage"]) -> int:
    """Chars of messages appended after the last provider response.

    The occupancy anchor (last round's real usage) already accounts for
    every message the model has seen; only the trailing user/system tail
    since that response needs estimating.
    """
    tail = 0
    for msg in reversed(messages):
        if msg.role not in ("you", "system"):
            break
        tail += len(msg.content)
    return tail


def should_compact(
    chat_messages: list["ChatMessage"],
    provider: str,
    model: str = "",
    configured_window: int | None = None,
    anchor: "Usage | None" = None,
    cliff: int | None = None,
) -> bool:
    """Compaction decision for the live conversation (pre-clip).

    Fires when token occupancy (anchored on the last round's real usage
    plus a chars/4 estimate) exceeds the window's compaction threshold,
    OR when the active message count exceeds RAW_MESSAGE_WINDOW — beyond
    which state_messages_to_provider would silently drop turns that no
    episode carries yet.

    ``cliff`` is the model's price cliff, when it has one: it can pull the
    threshold down so the conversation prefers to stay on the cheaper side
    of a tiered price. None (every non-OpenRouter lane) changes nothing.
    """
    active = [m for m in chat_messages if not m.metadata.get("compacted")]
    if len(active) > RAW_MESSAGE_WINDOW:
        return True
    window = window_for(provider, model, configured_window)
    if anchor is not None:
        # The anchor already covers everything sent; estimating the whole
        # list on top of it double-counts (~2x) and fires compaction early.
        chars = unsent_tail_chars(active)
    else:
        chars = sum(len(m.content) for m in active)
    return current_tokens(anchor, chars) > compact_threshold(window, cliff=cliff)


def needs_compaction(
    messages: list["Message"],
    provider: str,
    model: str = "",
    configured_window: int | None = None,
    anchor: "Usage | None" = None,
    cliff: int | None = None,
) -> bool:
    """Return True when context occupancy exceeds the compaction threshold.

    With an ``anchor`` (the last provider response's Usage), occupancy is
    the anchored total plus a chars/4 estimate of ``messages`` — the
    caller passes only the un-sent tail. Without one, the whole message
    list is estimated (legacy behavior).
    """
    window = window_for(provider, model, configured_window)
    chars = sum(len(m.get("content", "")) for m in messages)
    return current_tokens(anchor, chars) > compact_threshold(window, cliff=cliff)


_SUMMARY_SECTIONS = """1. Primary Request and Intent
2. Key Technical Concepts
3. Files and Code Sections (exact paths; why each matters; short verbatim snippets only when load-bearing)
4. Errors and Fixes (include any user corrections verbatim)
5. Problem Solving (approaches tried, what worked, what was ruled out)
6. All User Messages (condensed, chronological)
7. Pending Tasks
8. Current Work and Next Step (quote the most recent instructions verbatim to prevent drift)"""

SUMMARY_SYSTEM_PROMPT = (
    "You produce structured context-compaction summaries for an ongoing "
    "coding session. Fidelity over brevity: preserve exact file paths, "
    "decisions, error messages, and user corrections. Output only the "
    "summary, nothing else."
)

# Compacted ranges smaller than this are carried fine by episodes alone --
# an LLM call would cost more than it preserves.
SUMMARY_MIN_CHARS = 4_000

# Defensive cap on the summarization request itself (~37k tokens). Beyond
# this the oldest turns are dropped with an explicit truncation marker.
SUMMARY_MAX_INPUT_CHARS = 150_000

_TRUNCATION_MARKER = "[earlier turns truncated to fit the compaction request]"


def build_compaction_summary_prompt(
    compacted: list["ChatMessage"],
    previous_summary: str = "",
    custom_instructions: str = "",
    max_input_chars: int = SUMMARY_MAX_INPUT_CHARS,
) -> str:
    """Build the tier-2 summarization prompt from FULL message contents.

    Never pre-truncates individual messages -- that destroys exactly what
    the summary needs. If the whole transcript exceeds ``max_input_chars``
    the oldest turns are dropped with an explicit marker instead.
    """
    blocks: list[str] = []
    for msg in compacted:
        label = "User" if msg.role == "you" else msg.role.capitalize()
        blocks.append(f"{label}: {msg.content}")

    transcript = "\n\n".join(blocks)
    if len(transcript) > max_input_chars:
        kept: list[str] = []
        total = 0
        for block in reversed(blocks):
            if total + len(block) > max_input_chars:
                break
            kept.append(block)
            total += len(block) + 2
        kept.reverse()
        transcript = _TRUNCATION_MARKER + "\n\n" + "\n\n".join(kept)

    parts = [
        "The following older conversation turns are being compacted out of "
        "the context window. Write a structured summary with EXACTLY these "
        "sections:",
        _SUMMARY_SECTIONS,
    ]
    if previous_summary:
        parts.append(
            "A previous summary already covers even earlier turns -- merge "
            "it forward so nothing is lost:\n" + previous_summary
        )
    if custom_instructions:
        parts.append("Additional instructions: " + custom_instructions)
    parts.append("Conversation to compact:\n\n" + transcript)
    return "\n\n".join(parts)


def validate_compaction_summary(summary: str) -> bool:
    """Reject empty, trivially short, or error-shaped summarizer output.

    Originals are never destroyed regardless (messages are only flagged
    compacted), but an invalid summary must not become injected context.
    """
    text = (summary or "").strip()
    if len(text) < 200:
        return False
    lowered = text.lower()
    if lowered.startswith(("error", "i cannot", "i can't", "sorry")):
        return False
    return True


def _looks_like_overflow(exc: Exception) -> bool:
    """Heuristic: does this provider error indicate a too-large request?"""
    text = str(exc).lower()
    return any(
        marker in text
        for marker in (
            "context", "token", "too large", "too long", "413",
            "length", "maximum", "exceed",
        )
    )


def summarize_for_compaction(
    ask,
    compacted: list["ChatMessage"],
    previous_summary: str = "",
    custom_instructions: str = "",
) -> str | None:
    """Run the tier-2 summary through ``ask(prompt, system) -> str``.

    Returns the validated summary, or None when the range is too small to
    be worth a model call, the call fails, or the output fails validation.
    One retry with the oldest half dropped covers request-overflow errors.
    """
    total_chars = sum(len(m.content) for m in compacted)
    if total_chars < SUMMARY_MIN_CHARS:
        return None

    prompt = build_compaction_summary_prompt(
        compacted, previous_summary, custom_instructions,
    )
    try:
        summary = ask(prompt, SUMMARY_SYSTEM_PROMPT)
    except Exception as exc:
        if _looks_like_overflow(exc):
            # Size-shaped failure: drop the oldest half with an explicit
            # marker so the gap is visible in the produced summary.
            half = compacted[len(compacted) // 2:]
            retry_prompt = build_compaction_summary_prompt(
                half, previous_summary, custom_instructions,
                max_input_chars=SUMMARY_MAX_INPUT_CHARS // 2,
            )
            retry_prompt = (
                retry_prompt
                + "\n\nNote: earlier turns were dropped to fit this request; "
                "state that explicitly in the Pending Tasks section."
            )
        else:
            # Transient failure: plain retry, full range intact.
            retry_prompt = prompt
        try:
            summary = ask(retry_prompt, SUMMARY_SYSTEM_PROMPT)
        except Exception:
            return None

    return summary.strip() if validate_compaction_summary(summary) else None


def compact_messages_with_episodes(
    chat_messages: list["ChatMessage"],
    keep_recent: int = 6,
) -> tuple[list[Episode], list["ChatMessage"]]:
    """Episode-based compaction: convert old messages to episodes.

    Instead of burning model tokens on summarization, this extracts
    structured episodes from older messages. Episodes are compact,
    lossless for key information, and work across model switches.

    Returns:
        Tuple of (episodes, recent_messages).
    """
    active_messages = [
        msg for msg in chat_messages
        if not msg.metadata.get("compacted")
    ]
    return compact_to_episodes(active_messages, keep_recent=keep_recent)


def close_wire_turn(wire: dict, text: str) -> dict:
    """A recorded native turn, closed by *text* as the model's final reply.

    A same-model next turn replays the wire instead of the stored record, so a
    report joined to the record after the turn -- a launched run's plan and
    summary -- must join the wire too, or the model that launched the run never
    sees what it did. The report merges into the final reply where it can,
    which keeps user/assistant turns alternating for strict chat templates. A
    format that cannot carry it is dropped, and the next turn falls back to
    the stored record.
    """
    if not wire or not text:
        return wire
    form = wire.get("format")
    if form not in ("openai", "responses", "gemini"):
        return {}
    closed = copy.deepcopy(wire)
    messages = closed["messages"]
    last = messages[-1] if messages else {}
    if form == "responses":
        messages.append({"type": "message", "role": "assistant",
                         "content": [{"type": "output_text", "text": text}]})
    elif form == "gemini" and last.get("role") == "model":
        last.setdefault("parts", []).append({"text": text})
    elif form == "gemini":
        messages.append({"role": "model", "parts": [{"text": text}]})
    elif (last.get("role") == "assistant" and isinstance(last.get("content"), str)
          and not last.get("tool_calls")):
        last["content"] = "\n\n".join(part for part in (last["content"], text) if part)
    else:
        messages.append({"role": "assistant", "content": text})
    return closed
