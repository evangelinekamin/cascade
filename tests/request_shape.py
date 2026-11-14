"""Render an outbound provider request as a stable, diffable one-line-per-item shape.

Every provider test in this suite monkeypatches the tool loop, so none of them
can see what is actually sent on the wire. That is the blind spot the transcript
bug lived in, and it is the blind spot three interacting mutators still live in:
``_compact_messages_to_budget`` (eviction), ``seen_reads`` (read de-duplication),
and the cache-breakpoint placement in ``claude.py``. Each is individually tested;
nothing asserts what the model finally receives after all three have run.

The rendering deliberately drops content and keeps *structure*: role order,
tool_call/tool_result pairing, message sizes, and cache-control placement with
its TTL. Sizes are kept because an eviction is exactly a size change, but the
text itself is scrubbed so a golden file does not churn on prose edits.

Adapted from codex's `context_snapshot.rs`, which scrubs volatile values to
`<UUID>`/`<CWD>` for the same reason.
"""

import json
import re

_ID_RE = re.compile(r"\b(?:call|toolu|tool)[-_][A-Za-z0-9]{6,}\b")


def _scrub(value: str) -> str:
    """Replace volatile identifiers so a golden file is stable across runs."""
    return _ID_RE.sub("<ID>", value)


def _cache_tag(block: dict) -> str:
    control = block.get("cache_control")
    if not isinstance(control, dict):
        return ""
    return f" cache={control.get('ttl', '5m')}"


def _openai_line(index: int, message: dict) -> str:
    role = message.get("role", "?")
    content = message.get("content")
    size = len(content) if isinstance(content, str) else 0
    label = role
    if role == "tool":
        label = f"tool/{_scrub(str(message.get('tool_call_id', '')))}"
    parts = [f"{index:02d} {label:<28} <{size} chars>"]
    calls = message.get("tool_calls") or ()
    if calls:
        names = ",".join((c.get("function", {}) or {}).get("name", "?") for c in calls)
        args = sum(
            len((c.get("function", {}) or {}).get("arguments", "") or "") for c in calls
        )
        parts.append(f"tool_calls=[{names}] <{args} arg chars>")
    return "  ".join(parts)


def _anthropic_line(index: int, message: dict) -> str:
    role = message.get("role", "?")
    content = message.get("content")
    if isinstance(content, str):
        return f"{index:02d} {role:<28} <{len(content)} chars>"
    blocks = []
    for block in content or ():
        if not isinstance(block, dict):
            continue
        kind = block.get("type")
        if kind == "text":
            blocks.append(f"text<{len(block.get('text') or '')}>{_cache_tag(block)}")
        elif kind == "tool_use":
            payload = json.dumps(block.get("input") or {}, sort_keys=True, default=str)
            blocks.append(f"tool_use/{block.get('name')}<{len(payload)}>")
        elif kind == "tool_result":
            body = block.get("content")
            size = len(body) if isinstance(body, str) else 0
            err = "!" if block.get("is_error") else ""
            blocks.append(f"tool_result{err}<{size}>{_cache_tag(block)}")
        else:
            blocks.append(str(kind))
    return f"{index:02d} {role:<28} " + " ".join(blocks)


def format_openai_request(payload: dict) -> str:
    """The wire shape of one OpenAI-compatible chat-completions request."""
    lines = [f"model={payload.get('model')}"]
    tools = payload.get("tools") or ()
    lines.append(f"tools=[{','.join(t.get('function', {}).get('name', '?') for t in tools)}]")
    for key in ("prompt_cache_key", "session_id", "temperature", "max_tokens"):
        if payload.get(key) is not None:
            lines.append(f"{key}={payload[key]}")
    lines += [
        _openai_line(i, m) for i, m in enumerate(payload.get("messages") or ())
    ]
    return "\n".join(lines) + "\n"


def format_anthropic_request(payload: dict) -> str:
    """The wire shape of one Anthropic messages request, cache placement included."""
    lines = [f"model={payload.get('model')}", f"max_tokens={payload.get('max_tokens')}"]
    tools = payload.get("tools") or ()
    lines.append(
        "tools=["
        + ",".join(f"{t.get('name', '?')}{_cache_tag(t)}" for t in tools)
        + "]"
    )
    system = payload.get("system")
    if isinstance(system, list):
        for block in system:
            lines.append(
                f"system <{len(block.get('text') or '')} chars>{_cache_tag(block)}"
            )
    elif system:
        lines.append(f"system <{len(system)} chars>")
    lines += [
        _anthropic_line(i, m) for i, m in enumerate(payload.get("messages") or ())
    ]
    return "\n".join(lines) + "\n"


def cache_breakpoints(payload: dict) -> list[str]:
    """Every cache_control TTL in the payload, in render order.

    Anthropic renders tools -> system -> messages and requires longer TTLs
    first; this is the list that has to come out non-increasing.
    """
    found: list[str] = []
    for tool in payload.get("tools") or ():
        if isinstance(tool, dict) and tool.get("cache_control"):
            found.append(tool["cache_control"].get("ttl", "5m"))
    system = payload.get("system")
    for block in system if isinstance(system, list) else ():
        if isinstance(block, dict) and block.get("cache_control"):
            found.append(block["cache_control"].get("ttl", "5m"))
    for message in payload.get("messages") or ():
        content = message.get("content")
        for block in content if isinstance(content, list) else ():
            if isinstance(block, dict) and block.get("cache_control"):
                found.append(block["cache_control"].get("ttl", "5m"))
    return found
