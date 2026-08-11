"""The single-turn ``todo`` tool: an in-session task list the chat agent keeps.

The list is stored on ``CascadeCore`` and rendered into the system prompt every
turn, so it stays visible to the model and survives context compaction without
any special hook. These tests pin the tool's schema, its whole-list replace
semantics, its defensive normalization, and the prompt-block rendering.
"""

from cascade.cli import CascadeCore
from cascade.tools.schema import ToolDef
from cascade.tools.todo import build_todo_tool, normalize_todos, render_todos


class _FakeApp:
    """Minimal stand-in exposing only what the tool closes over."""

    def __init__(self):
        self.todos = []

    def set_todos(self, todos):
        self.todos = list(todos)


def test_the_tool_is_named_todo_and_is_read_only():
    tool = build_todo_tool(_FakeApp())

    assert isinstance(tool, ToolDef)
    assert tool.name == "todo"
    # It writes only to the agent's own task list -- nothing the permission
    # engine guards -- so it is read-only w.r.t. the user's system.
    assert tool.is_read_only
    assert tool.concurrency_safe


def test_the_params_schema_is_an_array_of_objects_with_a_status_enum():
    tool = build_todo_tool(_FakeApp())

    params = tool.parameters
    assert params["type"] == "object"
    assert params["required"] == ["items"]

    items = params["properties"]["items"]
    assert items["type"] == "array"

    item = items["items"]
    assert item["type"] == "object"
    assert item["required"] == ["content"]
    assert item["properties"]["content"]["type"] == "string"
    assert item["properties"]["status"]["enum"] == [
        "pending",
        "in_progress",
        "completed",
    ]


def test_a_valid_list_is_stored_and_the_counts_are_confirmed():
    app = _FakeApp()
    tool = build_todo_tool(app)

    out = tool.handler(
        [
            {"content": "scout the code", "status": "completed"},
            {"content": "write the tests", "status": "in_progress"},
            {"content": "implement", "status": "pending"},
            {"content": "review", "status": "pending"},
        ]
    )

    assert app.todos == [
        {"content": "scout the code", "status": "completed"},
        {"content": "write the tests", "status": "in_progress"},
        {"content": "implement", "status": "pending"},
        {"content": "review", "status": "pending"},
    ]
    assert "2 pending" in out
    assert "1 in progress" in out
    assert "1 done" in out


def test_a_second_call_fully_replaces_the_first():
    app = _FakeApp()
    tool = build_todo_tool(app)

    tool.handler([{"content": "old one", "status": "pending"}])
    tool.handler([{"content": "brand new", "status": "in_progress"}])

    assert app.todos == [{"content": "brand new", "status": "in_progress"}]


def test_an_empty_list_clears_the_task_list():
    app = _FakeApp()
    tool = build_todo_tool(app)

    tool.handler([{"content": "something", "status": "pending"}])
    out = tool.handler([])

    assert app.todos == []
    assert "cleared" in out.lower()


def test_a_non_list_argument_returns_an_error_and_never_raises():
    app = _FakeApp()
    tool = build_todo_tool(app)

    out = tool.handler("not a list")

    assert isinstance(out, str)
    # Nothing was stored, and the store was left untouched.
    assert app.todos == []


def test_items_missing_content_are_dropped_and_bad_status_becomes_pending():
    app = _FakeApp()
    tool = build_todo_tool(app)

    tool.handler(
        [
            {"content": "keep me", "status": "not-a-real-status"},
            {"content": "   ", "status": "pending"},
            {"status": "pending"},
            "junk item",
            {"content": "also keep", "status": "in_progress"},
        ]
    )

    assert app.todos == [
        {"content": "keep me", "status": "pending"},
        {"content": "also keep", "status": "in_progress"},
    ]


def test_status_defaults_to_pending_when_omitted():
    assert normalize_todos([{"content": "no status"}]) == [
        {"content": "no status", "status": "pending"}
    ]


def test_render_todos_uses_distinct_markers_for_each_status():
    block = render_todos(
        [
            {"content": "done thing", "status": "completed"},
            {"content": "doing thing", "status": "in_progress"},
            {"content": "todo thing", "status": "pending"},
        ]
    )

    assert "[x] done thing" in block
    assert "[~] doing thing" in block
    assert "[ ] todo thing" in block
    # A header line introduces the block so the model knows what it is.
    assert "task list" in block.lower()


def test_render_todos_is_empty_for_an_empty_list():
    assert render_todos([]) == ""


def test_core_todos_start_empty_and_set_todos_normalizes_and_stores():
    core = CascadeCore()

    assert core.todos == []

    core.set_todos(
        [
            {"content": "first", "status": "bogus"},
            {"content": "", "status": "pending"},
            "junk",
        ]
    )

    assert core.todos == [{"content": "first", "status": "pending"}]


def test_set_todos_is_a_whole_list_replace():
    core = CascadeCore()

    core.set_todos([{"content": "old", "status": "completed"}])
    core.set_todos([{"content": "new", "status": "in_progress"}])

    assert core.todos == [{"content": "new", "status": "in_progress"}]
