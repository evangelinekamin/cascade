"""Cross-CLI resume: discovery and import of Claude Code / Codex sessions."""

import json
from unittest.mock import MagicMock


from cascade.commands import CommandHandler
from cascade.history import HistoryDB
from cascade.history.foreign import (
    claude_project_dir,
    discover_claude_sessions,
    discover_codex_sessions,
    load_claude_messages,
    load_codex_messages,
)
from cascade.state import CascadeState


# ---------------------------------------------------------------------------
# Fixture builders
# ---------------------------------------------------------------------------

def _write_claude_session(dirpath, name, lines):
    dirpath.mkdir(parents=True, exist_ok=True)
    path = dirpath / f"{name}.jsonl"
    path.write_text("\n".join(json.dumps(line) for line in lines))
    return path


def _claude_user(text, sidechain=False):
    return {"type": "user", "isSidechain": sidechain,
            "message": {"role": "user", "content": text}}


def _claude_assistant(text):
    return {"type": "assistant",
            "message": {"role": "assistant",
                        "content": [{"type": "text", "text": text}]}}


def _write_codex_rollout(root, day, name, cwd, turns):
    daydir = root / "2026" / "07" / day
    daydir.mkdir(parents=True, exist_ok=True)
    path = daydir / f"rollout-{name}.jsonl"
    lines = [{"type": "session_meta", "payload": {"cwd": cwd}}]
    for role, text in turns:
        kind = "input_text" if role == "user" else "output_text"
        lines.append({
            "type": "response_item",
            "payload": {"type": "message", "role": role,
                        "content": [{"type": kind, "text": text}]},
        })
    path.write_text("\n".join(json.dumps(line) for line in lines))
    return path


# ---------------------------------------------------------------------------
# Claude Code discovery + parsing
# ---------------------------------------------------------------------------

def test_claude_project_dir_munges_path_like_claude_code(tmp_path):
    got = claude_project_dir("/home/eve/.cache/my_dir", base=tmp_path)
    assert got == tmp_path / "-home-eve--cache-my-dir"


def test_discover_claude_sessions_titles_and_skips_sidechains(tmp_path):
    project = claude_project_dir("/proj", base=tmp_path)
    _write_claude_session(project, "aaa", [
        {"type": "mode", "mode": "normal"},
        _claude_user("fix the login bug please"),
        _claude_assistant("On it."),
    ])
    _write_claude_session(project, "bbb", [
        _claude_user("agent scratch work", sidechain=True),
    ])
    found = discover_claude_sessions("/proj", base=tmp_path)
    assert [s.id for s in found] == ["aaa"]
    assert found[0].title == "fix the login bug please"
    assert found[0].provider == "claude"


def test_load_claude_messages_keeps_conversation_only(tmp_path):
    project = claude_project_dir("/proj", base=tmp_path)
    path = _write_claude_session(project, "aaa", [
        _claude_user("first question"),
        {"type": "assistant", "message": {"role": "assistant", "content": [
            {"type": "tool_use", "name": "bash", "input": {}},
        ]}},
        _claude_user("<system-reminder>noise</system-reminder>"),
        _claude_assistant("the answer"),
        _claude_user("scratch", sidechain=True),
    ])
    assert load_claude_messages(path) == [
        ("user", "first question"),
        ("assistant", "the answer"),
    ]


# ---------------------------------------------------------------------------
# Codex discovery + parsing
# ---------------------------------------------------------------------------

def test_discover_codex_sessions_filters_by_cwd(tmp_path):
    root = tmp_path / "sessions"
    _write_codex_rollout(root, "01", "match", "/proj", [
        ("user", "grow the eval set"),
        ("assistant", "sure"),
    ])
    _write_codex_rollout(root, "02", "other", "/elsewhere", [
        ("user", "different project"),
    ])
    found = discover_codex_sessions("/proj", base=root)
    assert [s.title for s in found] == ["grow the eval set"]
    assert found[0].provider == "openai"


def test_load_codex_messages_skips_env_blocks(tmp_path):
    root = tmp_path / "sessions"
    path = _write_codex_rollout(root, "01", "match", "/proj", [
        ("user", "<environment_context>stuff</environment_context>"),
        ("user", "real prompt"),
        ("assistant", "real answer"),
    ])
    assert load_codex_messages(path) == [
        ("user", "real prompt"),
        ("assistant", "real answer"),
    ]


# ---------------------------------------------------------------------------
# Import into Cascade
# ---------------------------------------------------------------------------

def _handler_with_db(tmp_path):
    app = MagicMock()
    app.cli_app = None
    app.state = CascadeState()
    app.db = HistoryDB(db_path=str(tmp_path / "h.db"))
    app.adopt_session = lambda session: None
    return CommandHandler(app), app


def test_foreign_import_id_is_deterministic():
    a = CommandHandler._foreign_import_id("claude:/x/y.jsonl")
    b = CommandHandler._foreign_import_id("claude:/x/y.jsonl")
    c = CommandHandler._foreign_import_id("codex:/x/y.jsonl")
    assert a == b
    assert a != c
    assert a.startswith("claude-") and c.startswith("codex-")


def test_resume_foreign_session_imports_and_loads_state(tmp_path):
    project = claude_project_dir("/proj", base=tmp_path)
    path = _write_claude_session(project, "aaa", [
        _claude_user("port the parser"),
        _claude_assistant("Ported."),
    ])
    handler, app = _handler_with_db(tmp_path)
    try:
        handler._resume_foreign_session(f"claude:{path}")

        import_id = handler._foreign_import_id(f"claude:{path}")
        session = app.db.get_session(import_id)
        assert session is not None
        assert session["title"].startswith("[claude] port the parser")
        stored = app.db.get_session_messages(import_id)
        assert [(m["role"], m["content"]) for m in stored] == [
            ("user", "port the parser"), ("assistant", "Ported."),
        ]
        # State was rebuilt through the normal resume path.
        assert [(m.role, m.content) for m in app.state.messages] == [
            ("you", "port the parser"), ("claude", "Ported."),
        ]

        # A second pick resumes the twin instead of duplicating it.
        handler._resume_foreign_session(f"claude:{path}")
        twins = [
            s for s in app.db.list_sessions(limit=50)
            if s["id"] == import_id
        ]
        assert len(twins) == 1
    finally:
        app.db.close()
