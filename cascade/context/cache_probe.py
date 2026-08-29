"""Detect and attribute prompt-cache breaks.

A cache break is invisible: the request succeeds, the answer looks normal, and
the only symptom is the bill. `cascade.context.budget` already claims to be the
accounting authority for the context window; this is the missing enforcement
half, which asks *why* a cache read collapsed rather than only counting it.

The method is Claude Code's: hash each component of the request separately, keep
the previous turn's hashes, and when `cache_read` falls off a cliff report which
component changed. Their own finding was that 77% of tool-cache breaks came from
tool *description* edits with nothing added or removed -- a cause nobody guesses
and only attribution finds.

Hashing the cache_control blocks separately from the content they sit on is
deliberate: it separates "the prompt changed" from "the caching policy changed",
which are different bugs with the same symptom.
"""

import hashlib
import json
from dataclasses import dataclass
from typing import Optional

# Below this the drop is noise -- a short turn, a trimmed message. Claude Code
# uses the same floor.
MIN_BREAK_TOKENS = 2000


def _digest(value) -> str:
    payload = json.dumps(value, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode()).hexdigest()[:12]


def _cache_shape(blocks) -> list:
    """Where the breakpoints sit and at what TTL, ignoring the content."""
    shape = []
    for index, block in enumerate(blocks or ()):
        if isinstance(block, dict) and block.get("cache_control"):
            shape.append((index, block["cache_control"].get("ttl", "5m")))
    return shape


@dataclass(frozen=True)
class RequestFingerprint:
    """Per-component hashes of one outbound request."""

    model: str
    system: str
    tools: str
    tool_names: str
    cache_shape: str

    @classmethod
    def of(cls, payload: dict) -> "RequestFingerprint":
        system = payload.get("system")
        if system is None:
            # OpenAI-family payloads carry the system prompt as the leading
            # chat message, not a top-level field; without this the system
            # hash is always the digest of None and a system-prompt change is
            # misread as an upstream eviction (silently unreported). The
            # top-level field stays authoritative for Anthropic-style payloads.
            messages = payload.get("messages") or []
            first = messages[0] if messages else None
            if isinstance(first, dict) and first.get("role") == "system":
                system = first.get("content")
        tools = payload.get("tools") or []
        return cls(
            model=str(payload.get("model", "")),
            system=_digest(
                [b.get("text") for b in system] if isinstance(system, list) else system
            ),
            # Full schemas AND names, separately: a renamed tool and a reworded
            # description both break the cache, but only one is worth flagging
            # to the user as a mistake.
            tools=_digest([
                {k: v for k, v in t.items() if k != "cache_control"} for t in tools
            ]),
            tool_names=_digest([t.get("name") or t.get("function", {}).get("name")
                                for t in tools]),
            cache_shape=_digest([
                _cache_shape(tools),
                _cache_shape(system if isinstance(system, list) else []),
            ]),
        )

    def differences(self, other: "RequestFingerprint") -> list[str]:
        """Which components changed, most likely-to-be-a-mistake first."""
        checks = (
            ("model", self.model, other.model),
            ("tool set", self.tool_names, other.tool_names),
            ("tool schemas/descriptions", self.tools, other.tools),
            ("system prompt", self.system, other.system),
            ("cache breakpoint placement", self.cache_shape, other.cache_shape),
        )
        return [name for name, mine, theirs in checks if mine != theirs]


class CacheProbe:
    """Tracks cache reads across turns and attributes a collapse to a cause."""

    def __init__(self, min_break_tokens: int = MIN_BREAK_TOKENS):
        self._min = min_break_tokens
        self._previous: Optional[RequestFingerprint] = None
        self._last_read = 0

    def observe(self, payload: dict, cache_read: int) -> Optional[str]:
        """Record one request/usage pair. Returns a diagnosis, or None.

        A diagnosis is returned only when the read dropped by more than the
        floor AND something in the request actually changed -- a drop with an
        identical fingerprint is an upstream eviction or an expired TTL, which
        is not a bug and not worth reporting as one.
        """
        current = RequestFingerprint.of(payload)
        previous, last_read = self._previous, self._last_read
        self._previous, self._last_read = current, cache_read
        if previous is None:
            return None
        drop = last_read - cache_read
        if drop < self._min:
            return None
        changed = current.differences(previous)
        if not changed:
            return None
        return (
            f"prompt cache broke (-{drop:,} cached tokens): "
            + ", ".join(changed)
            + " changed since the previous request"
        )

    def reset(self) -> None:
        self._previous = None
        self._last_read = 0
