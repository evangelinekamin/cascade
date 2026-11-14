"""Discovery and import of sessions from other coding CLIs.

Cascade's /resume picker lists every chat that happened in the current
directory, whichever CLI it happened in: Cascade's own DB, Claude Code
(~/.claude/projects/<munged-cwd>/*.jsonl), and Codex
(~/.codex/sessions/**/rollout-*.jsonl, cwd recorded on the first line).

Discovery is cheap by design -- it runs when the picker opens, never at
boot. Listing reads only file heads (Claude titles) or first lines (Codex
cwd filter); a full transcript is parsed only after the user picks one.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

# Reading budget for a title probe: enough to find the first real user
# message without paying for a 100MB session.
_HEAD_BYTES = 262_144
# Imported transcripts keep the newest tail up to this budget, so resuming a
# giant session cannot blow out Cascade's own context accounting.
_IMPORT_CHAR_BUDGET = 120_000
_TITLE_LEN = 80

# Prompt scaffolding that must never become a title or an imported message.
_NOISE_MARKERS = (
    "<user_instructions>",
    "<environment_context>",
    "<system-reminder>",
    "<command-name>",
    "<local-command-caveat>",
    "<local-command-stdout>",
)


@dataclass
class ForeignSession:
    """One resumable chat found in another CLI's on-disk history."""

    source: str  # "claude" | "codex"
    id: str
    path: Path
    title: str
    updated_at: str
    provider: str = ""
    extra: dict = field(default_factory=dict)

    def as_picker_row(self) -> dict:
        """Shape compatible with the session picker's row dicts."""
        return {
            "id": f"{self.source}:{self.path}",
            "title": self.title,
            "message_count": 0,
            "provider": self.provider,
            "model": {"claude": "claude code", "codex": "codex"}[self.source],
            "updated_at": self.updated_at,
            "source": self.source,
        }


def _mtime_iso(path: Path) -> str:
    try:
        return datetime.fromtimestamp(
            path.stat().st_mtime, tz=timezone.utc
        ).isoformat()
    except OSError:
        return ""


def _is_noise(text: str) -> bool:
    return any(marker in text for marker in _NOISE_MARKERS)


def _clip_title(text: str) -> str:
    line = " ".join(text.split())
    return line[: _TITLE_LEN - 1] + "…" if len(line) > _TITLE_LEN else line


# ---------------------------------------------------------------------------
# Claude Code
# ---------------------------------------------------------------------------

def claude_project_dir(cwd: str, base: Path | None = None) -> Path:
    """Claude Code's per-project directory: the cwd with non-alnum -> ``-``."""
    root = base or Path.home() / ".claude" / "projects"
    return root / re.sub(r"[^A-Za-z0-9-]", "-", str(cwd))


def _claude_text(content) -> str:
    """Flatten a Claude Code message content field to plain text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [
            block.get("text", "")
            for block in content
            if isinstance(block, dict) and block.get("type") == "text"
        ]
        return "\n".join(p for p in parts if p)
    return ""


def _claude_head_title(path: Path) -> str:
    """First real user message in the file head, or '' when none surfaces."""
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            head = f.read(_HEAD_BYTES)
    except OSError:
        return ""
    for line in head.splitlines():
        try:
            obj = json.loads(line)
        except (json.JSONDecodeError, ValueError):
            continue
        if obj.get("type") != "user" or obj.get("isSidechain"):
            continue
        text = _claude_text(obj.get("message", {}).get("content"))
        if text and not _is_noise(text):
            return _clip_title(text)
    return ""


def discover_claude_sessions(
    cwd: str, *, base: Path | None = None, limit: int = 10
) -> list[ForeignSession]:
    """Claude Code sessions recorded for *cwd*, newest first."""
    project_dir = claude_project_dir(cwd, base)
    if not project_dir.is_dir():
        return []
    files = sorted(
        (p for p in project_dir.glob("*.jsonl") if p.is_file()),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    sessions = []
    for path in files[:limit]:
        title = _claude_head_title(path)
        if not title:
            continue  # agent scratch/sidechain-only files aren't resumable chats
        sessions.append(ForeignSession(
            source="claude",
            id=path.stem,
            path=path,
            title=title,
            updated_at=_mtime_iso(path),
            provider="claude",
        ))
    return sessions


def load_claude_messages(path: Path) -> list[tuple[str, str]]:
    """(role, text) pairs from a Claude Code session, tail-capped.

    Roles come back as ``"user"`` / ``"assistant"``. Tool calls, tool
    results, sidechains, and prompt scaffolding are dropped -- the import
    carries the conversation, not the machinery.
    """
    messages: list[tuple[str, str]] = []
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                try:
                    obj = json.loads(line)
                except (json.JSONDecodeError, ValueError):
                    continue
                kind = obj.get("type")
                if kind not in ("user", "assistant") or obj.get("isSidechain"):
                    continue
                text = _claude_text(obj.get("message", {}).get("content"))
                if not text or _is_noise(text):
                    continue
                messages.append(("user" if kind == "user" else "assistant", text))
    except OSError:
        return []
    return _tail_cap(messages)


# ---------------------------------------------------------------------------
# Codex
# ---------------------------------------------------------------------------

def _codex_meta_cwd(path: Path) -> str:
    """The cwd recorded on a Codex rollout's first line, or ''."""
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            first = f.readline(65536)
        obj = json.loads(first)
    except (OSError, json.JSONDecodeError, ValueError):
        return ""
    if obj.get("type") != "session_meta":
        return ""
    return str(obj.get("payload", {}).get("cwd", "") or "")


def _codex_text(content) -> str:
    if isinstance(content, list):
        parts = [
            block.get("text", "")
            for block in content
            if isinstance(block, dict)
            and block.get("type") in ("input_text", "output_text", "text")
        ]
        return "\n".join(p for p in parts if p)
    if isinstance(content, str):
        return content
    return ""


def _codex_message(obj) -> tuple[str, str] | None:
    """(role, text) for a response_item message line, else None."""
    if obj.get("type") != "response_item":
        return None
    payload = obj.get("payload", {})
    if payload.get("type") != "message":
        return None
    role = payload.get("role")
    if role not in ("user", "assistant"):
        return None
    text = _codex_text(payload.get("content"))
    if not text or _is_noise(text):
        return None
    return role, text


def _codex_head_title(path: Path) -> str:
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            head = f.read(_HEAD_BYTES)
    except OSError:
        return ""
    for line in head.splitlines():
        try:
            obj = json.loads(line)
        except (json.JSONDecodeError, ValueError):
            continue
        message = _codex_message(obj)
        if message and message[0] == "user":
            return _clip_title(message[1])
    return ""


def discover_codex_sessions(
    cwd: str, *, base: Path | None = None, limit: int = 10
) -> list[ForeignSession]:
    """Codex rollouts recorded for *cwd*, newest first.

    Newest-first by mtime, filtering on each file's first-line cwd; stops
    as soon as *limit* matches are found so an old, large archive costs
    nothing extra.
    """
    root = base or Path.home() / ".codex" / "sessions"
    if not root.is_dir():
        return []
    files = sorted(
        root.rglob("rollout-*.jsonl"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    sessions = []
    for path in files:
        if len(sessions) >= limit:
            break
        if _codex_meta_cwd(path) != str(cwd):
            continue
        title = _codex_head_title(path)
        if not title:
            continue
        sessions.append(ForeignSession(
            source="codex",
            id=path.stem,
            path=path,
            title=title,
            updated_at=_mtime_iso(path),
            provider="openai",
        ))
    return sessions


def load_codex_messages(path: Path) -> list[tuple[str, str]]:
    """(role, text) pairs from a Codex rollout, tail-capped."""
    messages: list[tuple[str, str]] = []
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                try:
                    obj = json.loads(line)
                except (json.JSONDecodeError, ValueError):
                    continue
                message = _codex_message(obj)
                if message:
                    messages.append(message)
    except OSError:
        return []
    return _tail_cap(messages)


# ---------------------------------------------------------------------------
# Shared
# ---------------------------------------------------------------------------

def _tail_cap(
    messages: list[tuple[str, str]], budget: int = _IMPORT_CHAR_BUDGET
) -> list[tuple[str, str]]:
    """Keep the newest messages whose combined text fits the import budget."""
    kept: list[tuple[str, str]] = []
    used = 0
    for role, text in reversed(messages):
        if used + len(text) > budget and kept:
            break
        if len(text) > budget:
            text = text[-budget:]
        kept.append((role, text))
        used += len(text)
    kept.reverse()
    return kept


def discover_foreign_sessions(cwd: str, *, limit_each: int = 10) -> list[dict]:
    """All foreign sessions for *cwd* as picker rows, newest first."""
    rows = [
        s.as_picker_row()
        for s in (
            discover_claude_sessions(cwd, limit=limit_each)
            + discover_codex_sessions(cwd, limit=limit_each)
        )
    ]
    rows.sort(key=lambda r: r.get("updated_at") or "", reverse=True)
    return rows


def load_foreign_messages(source: str, path: str | Path) -> list[tuple[str, str]]:
    """Transcript for a picked foreign session; [] when unreadable."""
    p = Path(path)
    if source == "claude":
        return load_claude_messages(p)
    if source == "codex":
        return load_codex_messages(p)
    return []
