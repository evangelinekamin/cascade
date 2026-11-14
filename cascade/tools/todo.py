"""A single-turn task list the chat agent keeps for multi-step work.

This is the Claude Code TodoWrite pattern. The agent records its plan as a list
of items, sends the COMPLETE list on every update (whole-list replace), and the
list is appended to the outgoing payload as an ephemeral reminder near the tail
of the messages each request (not into the system prompt: the prompt is the
first cacheable block, so a todo edit there would invalidate the prefix cache
for the whole conversation). Because the reminder is rebuilt from live state
every request and never persisted to history, the plan stays visible to the
model and survives context compaction without any dedicated hook -- compaction
masks stored messages, not a freshly-derived reminder.

The list writes only to the agent's own in-session state on ``CascadeCore`` --
never a file, shell command, or network call -- so the tool is read-only with
respect to the user's system and safe to auto-approve. Marking it read-only is
deliberate: it keeps the permission engine from running a model-review round on
every list update.
"""

from __future__ import annotations

from .schema import ToolDef

# The three lifecycle states, in the order a task moves through them. Kept as a
# module constant so the schema enum, normalization, and rendering never drift.
_STATUSES = ("pending", "in_progress", "completed")

# Status -> checkbox marker for the rendered reminder block. Distinct glyphs so the
# model can tell at a glance what is done, in flight, and still queued.
_MARKERS = {"pending": "[ ]", "in_progress": "[~]", "completed": "[x]"}

# Explicit JSON Schema for the parameters. The introspection path
# (callable_to_tool_def) cannot describe a nested array-of-objects item shape
# from a bare ``list`` hint, so the schema is written out by hand: an array of
# objects, each with a required string ``content`` and an optional ``status``
# constrained to the enum.
_PARAMETERS: dict = {
    "type": "object",
    "properties": {
        "items": {
            "type": "array",
            "description": (
                "The COMPLETE task list, in order; it replaces the previous "
                "list wholesale. Send an empty array to clear the list."
            ),
            "items": {
                "type": "object",
                "properties": {
                    "content": {
                        "type": "string",
                        "description": "Short imperative description of the step.",
                    },
                    "status": {
                        "type": "string",
                        "enum": list(_STATUSES),
                        "description": (
                            "One of pending, in_progress, completed; "
                            "defaults to pending."
                        ),
                    },
                },
                "required": ["content"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["items"],
    "additionalProperties": False,
}

# Model-facing description. Written directly rather than pulled from a docstring
# because the ToolDef is constructed by hand (see build_todo_tool).
_DESCRIPTION = (
    "Record and update your task list for a multi-step job so the plan stays "
    "visible to you every turn and survives context compaction. Send the "
    "COMPLETE list each time -- it replaces the previous one. Mark exactly one "
    "item in_progress while you work it, and completed the moment it is done, "
    "before starting the next. Use this for any task with three or more steps "
    "or that spans several tool calls; skip it for trivial one-shot answers.\n"
    "\n"
    "Args:\n"
    "    items: The complete, ordered task list -- each an object with a "
    "'content' string and an optional 'status' of pending, in_progress, or "
    "completed (default pending); send an empty list to clear it."
)


def normalize_todos(items: object) -> list[dict]:
    """Coerce arbitrary input into a clean list of ``{content, status}`` dicts.

    Defensive by design: never raises. A non-list yields an empty list; items
    that are not dicts, or whose content is missing or blank after stripping,
    are dropped; an unknown or missing status becomes ``"pending"``.
    """
    if not isinstance(items, list):
        return []

    normalized: list[dict] = []
    for item in items:
        if not isinstance(item, dict):
            continue

        content = item.get("content")
        if not isinstance(content, str):
            continue
        content = content.strip()
        if not content:
            continue

        status = item.get("status")
        if status not in _STATUSES:
            status = "pending"

        normalized.append({"content": content, "status": status})

    return normalized


def render_todos(todos: list[dict]) -> str:
    """Render the task list as a compact prompt block, or "" when empty.

    Extracted from the system-prompt builder so it can be unit-tested in
    isolation; the builder just calls this and adds the result as one layer.
    """
    if not todos:
        return ""

    lines = [
        "Your current task list (keep it updated with the todo tool as you work):"
    ]
    for todo in todos:
        marker = _MARKERS.get(todo.get("status", "pending"), _MARKERS["pending"])
        lines.append(f"{marker} {todo.get('content', '')}")
    return "\n".join(lines)


def _summarize(todos: list[dict]) -> str:
    """A compact confirmation naming the count in each state."""
    counts = {status: 0 for status in _STATUSES}
    for todo in todos:
        counts[todo["status"]] += 1
    return (
        f"Task list updated: {counts['pending']} pending, "
        f"{counts['in_progress']} in progress, {counts['completed']} done."
    )


def build_todo_tool(app) -> ToolDef:
    """Build the ``todo`` tool bound to *app* (a ``CascadeCore``).

    The handler normalizes the incoming list, replaces the app's task list with
    it, and returns a short confirmation. It never raises: malformed input is
    normalized away or answered with an error string.
    """

    def todo(items: list) -> str:
        if not isinstance(items, list):
            return "The todo tool expects a list of items; nothing was updated."

        normalized = normalize_todos(items)
        app.set_todos(normalized)

        if not normalized:
            return "Task list cleared."
        return _summarize(normalized)

    # Constructed directly (not via callable_to_tool_def) so the nested array
    # schema is exact; is_read_only marks it safe to auto-approve (see module
    # docstring) so the permission engine skips its model-review round.
    return ToolDef(
        name="todo",
        description=_DESCRIPTION,
        parameters=_PARAMETERS,
        handler=todo,
        is_read_only=True,
    )
