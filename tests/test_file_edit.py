"""Tests for the chat agent's surgical-edit + search plugin (Wave 2)."""

import pytest

from cascade.plugins.file_edit import FileEditPlugin
from cascade.tools import build_tool_registry
from cascade.tools.permissions import PermissionEngine
from cascade.tools.schema import ToolError


# -- str_replace: the surgical editor ---------------------------------------

def test_str_replace_exact_match(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "m.py").write_text("x = 1\ny = 2\n")

    result = FileEditPlugin.str_replace("m.py", "y = 2", "y = 3")

    assert "replaced (exact match) in m.py" in result
    assert (tmp_path / "m.py").read_text() == "x = 1\ny = 3\n"


def test_str_replace_refuses_ambiguous_match(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "m.py").write_text("x = 1\nx = 1\n")

    # A failed edit raises, so the executor reports it as an error rather than
    # a result -- which is what lets a batch stop editing a file it misjudged.
    with pytest.raises(ToolError, match="2 places"):
        FileEditPlugin.str_replace("m.py", "x = 1", "x = 2")

    # Nothing is written when the target is ambiguous.
    assert (tmp_path / "m.py").read_text() == "x = 1\nx = 1\n"


def test_str_replace_tolerates_indentation_difference(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "m.py").write_text("def f():\n        return 1\n")  # 8-space body

    # The model supplies 4-space indent: exact match fails, line-trim succeeds.
    result = FileEditPlugin.str_replace(
        "m.py", "def f():\n    return 1", "def f():\n    return 2"
    )

    assert "replaced" in result
    assert "return 2" in (tmp_path / "m.py").read_text()


def test_str_replace_flags_python_syntax_break(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "m.py").write_text("def ok():\n    return 1\n")

    # The edit is applied, but the file no longer parses: that is a failure.
    with pytest.raises(ToolError, match="syntax check failed.*Fix it"):
        FileEditPlugin.str_replace("m.py", "return 1", "return (")

    assert "return (" in (tmp_path / "m.py").read_text()


def test_str_replace_reports_missing_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    with pytest.raises(ToolError, match="not found"):
        FileEditPlugin.str_replace("nope.py", "a", "b")


def test_str_replace_reports_snippet_not_found(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "m.py").write_text("a = 1\n")

    with pytest.raises(ToolError, match="not found"):
        FileEditPlugin.str_replace("m.py", "missing", "x")

    assert (tmp_path / "m.py").read_text() == "a = 1\n"


def test_str_replace_preserves_crlf_line_endings(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    target = tmp_path / "crlf.txt"
    target.write_bytes(b"alpha\r\nbeta\r\ngamma\r\n")

    result = FileEditPlugin.str_replace("crlf.txt", "beta", "BETA")

    assert "replaced" in result
    raw = target.read_bytes()
    assert raw == b"alpha\r\nBETA\r\ngamma\r\n"
    # The whole file stays CRLF: no lone LF was introduced by the read/write.
    assert raw.count(b"\n") == raw.count(b"\r\n")


def test_str_replace_leaves_lf_file_as_lf(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    target = tmp_path / "lf.txt"
    target.write_bytes(b"alpha\nbeta\ngamma\n")

    FileEditPlugin.str_replace("lf.txt", "beta", "BETA")

    assert target.read_bytes() == b"alpha\nBETA\ngamma\n"


# -- search_code: literal, no-shell grep ------------------------------------

def test_search_code_finds_literal_with_glob_filter(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "a.py").write_text("Needle = 1\nother = 2\n")
    (tmp_path / "src" / "b.txt").write_text("a needle appears here\n")

    out = FileEditPlugin.search_code("needle", "src", "*.py")

    # Case-insensitive literal match, project-relative path, .txt excluded by glob.
    assert out == "src/a.py:1: Needle = 1"


def test_search_code_reports_no_matches(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "a.py").write_text("nothing here\n")

    assert FileEditPlugin.search_code("absent-token") == "No matches"


def test_an_empty_glob_and_path_mean_everything(tmp_path, monkeypatch):
    """Regression: models fill optional args with "", and an empty file_glob
    matched no file at all, so a live planner was told a function it was about
    to delete did not exist ("No matches") and dropped the step."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "run.py").write_text("def _dropped_paths():\n    pass\n")

    out = FileEditPlugin.search_code("_dropped_paths", path="", file_glob="", max_results=100)

    assert out == "pkg/run.py:1: def _dropped_paths():"


def test_search_code_skips_bytecode(tmp_path, monkeypatch):
    """A .pyc hit is binary noise in the model's context, never source."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "run.py").write_text("token = 1\n")
    (tmp_path / "__pycache__").mkdir()
    (tmp_path / "__pycache__" / "run.cpython-313.pyc").write_text("token = 1\n")

    assert FileEditPlugin.search_code("token") == "run.py:1: token = 1"


# -- glob_files: recursive glob ---------------------------------------------

def test_glob_files_recurses_and_ignores_junk_dirs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "mod.py").write_text("x = 1\n")
    (tmp_path / "top.py").write_text("y = 1\n")
    junk = tmp_path / "node_modules" / "dep"
    junk.mkdir(parents=True)
    (junk / "ignored.py").write_text("z = 1\n")
    cache = tmp_path / "__pycache__"
    cache.mkdir()
    (cache / "c.py").write_text("c = 1\n")

    lines = FileEditPlugin.glob_files("*.py").splitlines()

    assert "pkg/mod.py" in lines  # recursed into a subdirectory
    assert "top.py" in lines
    assert not any("node_modules" in line for line in lines)
    assert not any("__pycache__" in line for line in lines)


# -- registry + permission gating -------------------------------------------

def test_all_three_tools_present_in_chat_registry():
    registry = build_tool_registry()
    assert {"str_replace", "search_code", "glob_files"} <= set(registry)


def test_registry_flags_str_replace_write_and_reads_read_only():
    registry = build_tool_registry()
    assert registry["str_replace"].is_read_only is False
    assert registry["search_code"].is_read_only is True
    assert registry["glob_files"].is_read_only is True


def test_read_tools_auto_approve_via_permission_engine(tmp_path):
    registry = build_tool_registry()
    engine = PermissionEngine(posture="auto", workspace_root=str(tmp_path))

    search = engine.resolve(
        registry["search_code"], "search_code", {"query": "x", "path": str(tmp_path)}
    )
    glob = engine.resolve(
        registry["glob_files"], "glob_files", {"pattern": "*.py", "path": str(tmp_path)}
    )

    assert (search.decision, search.rule) == ("allow", "read-only")
    assert (glob.decision, glob.rule) == ("allow", "read-only")


def test_new_tools_match_edit_and_grep_glob_hooks():
    # So the owner's Edit/Grep hooks (py_compile + ruff + pytest) fire on them.
    from cascade.hooks.matchers import compile_matcher

    assert compile_matcher("Edit").matches("str_replace", {}) is True
    assert compile_matcher("Grep").matches("search_code", {}) is True
    assert compile_matcher("Glob").matches("glob_files", {}) is True


def test_str_replace_is_gated_as_a_workspace_write(tmp_path):
    registry = build_tool_registry()
    engine = PermissionEngine(posture="auto", workspace_root=str(tmp_path))
    tool = registry["str_replace"]

    # Inside the workspace it is a write the auto posture allows outright.
    inside = engine.evaluate(
        tool, "str_replace",
        {"path": str(tmp_path / "f.py"), "old_string": "a", "new_string": "b"},
    )
    assert inside.decision == "allow"

    # Outside the workspace the same write is gated for review -- the engine
    # extracts `path` and applies the outside-workspace floor with no change.
    outside = engine.evaluate(
        tool, "str_replace",
        {"path": "/etc/hosts", "old_string": "a", "new_string": "b"},
    )
    assert outside.decision == "review"
    assert outside.rule == "workspace"
