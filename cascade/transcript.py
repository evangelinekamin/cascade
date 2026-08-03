"""An assistant turn as an ordered list of parts.

A tool-calling turn is not one message. The model narrates, calls a tool,
reads the result, narrates again, calls another -- for as many rounds as the
work takes. Recording only the last round's text (which is what a single
``content`` string captures) throws away everything the model said while it
was actually working: millions of tokens of reasoning reduced to one sentence.

A turn is therefore stored as the ordered sequence it really is::

    [text "Let me read the parser first"]
    [tool read_file(formats.py) -> "..."]
    [text "Now the rewritten src/index.ts:"]
    [tool write_file(src/index.ts) -> "ok"]

That single ordered list serves three consumers, which is why it is one
structure rather than three:

* the live UI renders each part as it arrives, so narration and tool rows
  interleave in true order instead of all text landing after all tools;
* history persists the list, so ``/resume`` replays the turn faithfully;
* the model-facing context takes :func:`narration`, the joined text parts.

Tool outputs are capped on the way in: a turn may run hundreds of rounds and
the stored copy exists to show what happened, not to be a second filesystem.
"""

import json
from typing import Any, Iterable

PART_TEXT = "text"
PART_TOOL = "tool"

# Enough to re-render a ledger row and to read the shape of a result, far
# short of re-storing whole files that are still on disk anyway.
TOOL_OUTPUT_CAP = 2000

# A backstop for a genuinely runaway turn. Parts beyond this are dropped
# from the middle, where a summary is least likely to be load-bearing.
MAX_PARTS = 600

_ELISION = "\n[... truncated ...]"


def text_part(text: str) -> dict:
    """A narration part. Empty/whitespace text yields an empty dict (skip it)."""
    body = (text or "").strip()
    return {"kind": PART_TEXT, "text": body} if body else {}


def tool_part(tool: str, tool_input: Any, output: str) -> dict:
    """A tool call part, with its output capped for storage."""
    return {
        "kind": PART_TOOL,
        "tool": tool or "",
        "input": tool_input if isinstance(tool_input, dict) else {"value": tool_input},
        "output": _cap(output),
    }


def _cap(output: Any) -> str:
    text = output if isinstance(output, str) else str(output)
    if len(text) <= TOOL_OUTPUT_CAP:
        return text
    return text[:TOOL_OUTPUT_CAP] + _ELISION


def narration(parts: Iterable[dict]) -> str:
    """The turn's prose: every text part, in order, blank-line separated.

    This is what the model said across the whole turn, and what a resumed
    session should carry as the assistant's contribution.
    """
    bodies = [
        str(part.get("text", "")).strip()
        for part in parts
        if part.get("kind") == PART_TEXT
    ]
    return "\n\n".join(body for body in bodies if body)


def bound(parts: Iterable[dict]) -> tuple[dict, ...]:
    """Cap a part list to :data:`MAX_PARTS`, eliding the middle.

    The opening establishes what the turn set out to do and the tail holds
    the outcome, so a turn too long to store whole keeps both ends.
    """
    items = [part for part in parts if part]
    if len(items) <= MAX_PARTS:
        return tuple(items)
    head = MAX_PARTS // 2
    tail = MAX_PARTS - head - 1
    dropped = len(items) - head - tail
    marker = {"kind": PART_TEXT, "text": f"[... {dropped} steps elided ...]"}
    return tuple(items[:head]) + (marker,) + tuple(items[-tail:])


def to_json(parts: Iterable[dict]) -> str:
    return json.dumps(list(parts), default=str)


def from_json(raw: str) -> tuple[dict, ...]:
    """Parse a stored part list. Malformed storage degrades to no parts."""
    try:
        data = json.loads(raw or "[]")
    except (TypeError, ValueError):
        return ()
    if not isinstance(data, list):
        return ()
    return tuple(part for part in data if isinstance(part, dict) and part.get("kind"))
