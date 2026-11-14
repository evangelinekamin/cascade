"""Prompt-cache breakpoints for Anthropic models reached through OpenRouter.

Anthropic does not cache anything on its own. It caches the contiguous prefix
ending at each ``cache_control`` marker, and a request without one pays full
price for every token every round. OpenAI-family models cache automatically,
which is why the OpenAI-shaped lane never needed to think about this -- and why
routing ``anthropic/claude-*`` through it silently cost ten times what it should
on the token category that dominates a tool loop.

Two breakpoints, deliberately:

- **the system prompt**, which never changes for the life of a run, so the
  cache entry it anchors is reusable across every round and every task; and
- **the last message**, which moves forward each round. That is the rolling
  one: marking it caches the whole conversation up to that point, so the next
  round -- whose prefix is exactly this round's conversation -- reads it back
  instead of re-sending it.

Anthropic allows four. Using two leaves headroom and avoids the failure mode
where breakpoints churn faster than they are reused, which costs write price
(1.25x) for entries nothing ever reads.
"""

from typing import Any

_MARK: dict[str, str] = {"type": "ephemeral"}

# Anthropic will not cache a prefix below its minimum, so marking a shorter one
# spends a breakpoint for nothing. Opus 5's floor is 512 tokens (half what 4.8
# required); at ~4 chars per token that is this many characters.
#
# Worth knowing what it excludes: Cascade's own system prompts are ~230-290
# tokens, so they sit UNDER the floor and are deliberately not marked. The
# rolling breakpoint on the conversation is what earns the discount here, which
# is also where the volume is -- a tool loop's transcript, re-sent every round.
MIN_CACHEABLE_CHARS = 2048


def is_anthropic_model(model: str) -> bool:
    """Whether *model* is served by Anthropic and therefore needs breakpoints."""
    name = (model or "").lower()
    return name.startswith("anthropic/") or "claude" in name.split("/")[-1]


def _as_parts(content: Any) -> "list[dict] | None":
    """Normalise message content to a text-part list, or None if not cacheable."""
    if isinstance(content, str):
        return [{"type": "text", "text": content}] if content else None
    if isinstance(content, list) and content:
        parts = [p for p in content if isinstance(p, dict)]
        return parts or None
    return None


def _mark(message: dict) -> "dict | None":
    """Return a copy of *message* with its final content part marked.

    Immutable: the caller's payload is left alone, because a marker written into
    the live message list would still be there next round, and the round after,
    until the request carried more breakpoints than Anthropic accepts.
    """
    parts = _as_parts(message.get("content"))
    if parts is None:
        return None
    text = "".join(str(p.get("text", "")) for p in parts)
    if len(text) < MIN_CACHEABLE_CHARS:
        return None
    marked = list(parts)
    marked[-1] = {**marked[-1], "cache_control": dict(_MARK)}
    return {**message, "content": marked}


def apply_cache_breakpoints(payload: dict) -> dict:
    """Return *payload* with Anthropic cache breakpoints, or unchanged.

    A no-op for non-Anthropic models, so the caller can apply it unconditionally
    rather than duplicating the model test at every call site.
    """
    if not is_anthropic_model(payload.get("model", "")):
        return payload
    messages = payload.get("messages")
    if not isinstance(messages, list) or not messages:
        return payload

    out = list(messages)
    marked_indices: set[int] = set()

    # The stable anchor. Its prefix is identical on every round of every task,
    # so it is the entry with the most reuse per write.
    for index, message in enumerate(out):
        if message.get("role") == "system":
            replacement = _mark(message)
            if replacement is not None:
                out[index] = replacement
                marked_indices.add(index)
            break

    # The rolling anchor: everything up to here becomes the next round's prefix.
    last = len(out) - 1
    if last not in marked_indices:
        replacement = _mark(out[last])
        if replacement is not None:
            out[last] = replacement
            marked_indices.add(last)

    if not marked_indices:
        return payload
    return {**payload, "messages": out}
