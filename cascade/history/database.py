"""SQLite-backed conversation history.

Schema:
  sessions - one row per conversation session
  messages - one row per user/assistant message, FK to sessions
"""

import json
import os
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from .wordid import generate_word_id
from ..episodes import Episode
from ..transcript import PART_TEXT


_DEFAULT_DB_PATH = "~/.config/cascade/history.db"

# Bumped when _migrate() gains a new step. Guarded by PRAGMA user_version.
_SCHEMA_VERSION = 6


def _part_columns(message_id: str, seq: int, part: dict) -> tuple:
    """The stored column tuple for one transcript part."""
    return (
        message_id,
        seq,
        str(part.get("kind", "")),
        str(part.get("text", "") or part.get("tool", "")),
        json.dumps(
            {"input": part.get("input", {}), "output": part.get("output", "")},
            default=str,
        ),
    )


def _part_from_row(kind: str, body: str, payload: str) -> dict:
    """Rebuild a transcript part from its stored columns."""
    if kind == PART_TEXT:
        return {"kind": PART_TEXT, "text": body}
    try:
        data = json.loads(payload or "{}")
    except (TypeError, ValueError):
        data = {}
    return {
        "kind": kind,
        "tool": body,
        "input": data.get("input", {}),
        "output": data.get("output", ""),
    }


class HistoryDB:
    """Persistent conversation history stored in SQLite."""

    def __init__(self, db_path: Optional[str] = None):
        path = Path(db_path or _DEFAULT_DB_PATH).expanduser()
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = str(path)
        self._conn = sqlite3.connect(str(path))
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._create_tables()
        self._migrate()

    def _create_tables(self) -> None:
        self._conn.executescript("""
            CREATE TABLE IF NOT EXISTS sessions (
                id          TEXT PRIMARY KEY,
                title       TEXT NOT NULL DEFAULT '',
                provider    TEXT NOT NULL DEFAULT '',
                model       TEXT NOT NULL DEFAULT '',
                created_at  TEXT NOT NULL,
                updated_at  TEXT NOT NULL,
                metadata    TEXT NOT NULL DEFAULT '{}'
            );
            CREATE TABLE IF NOT EXISTS messages (
                id          TEXT PRIMARY KEY,
                session_id  TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
                role        TEXT NOT NULL,
                content     TEXT NOT NULL,
                timestamp   TEXT NOT NULL,
                token_count INTEGER NOT NULL DEFAULT 0,
                metadata    TEXT NOT NULL DEFAULT '{}'
            );
            CREATE INDEX IF NOT EXISTS idx_messages_session
                ON messages(session_id, timestamp);
            CREATE INDEX IF NOT EXISTS idx_sessions_updated
                ON sessions(updated_at DESC);
        """)

    def _migrate(self) -> None:
        """Apply guarded, versioned schema migrations."""
        version = self._conn.execute("PRAGMA user_version").fetchone()[0]
        if version < 1:
            self._conn.executescript("""
                CREATE TABLE IF NOT EXISTS episodes (
                    id          TEXT NOT NULL,
                    session_id  TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
                    timestamp   REAL NOT NULL,
                    provider    TEXT NOT NULL DEFAULT '',
                    objective   TEXT NOT NULL DEFAULT '',
                    actions     TEXT NOT NULL DEFAULT '[]',
                    outcome     TEXT NOT NULL DEFAULT '',
                    artifacts   TEXT NOT NULL DEFAULT '[]',
                    tokens      INTEGER NOT NULL DEFAULT 0,
                    turn_count  INTEGER NOT NULL DEFAULT 1,
                    source      TEXT NOT NULL DEFAULT 'live',
                    PRIMARY KEY (session_id, id)
                );
                CREATE INDEX IF NOT EXISTS idx_episodes_session
                    ON episodes(session_id, timestamp);
            """)
            self._conn.execute("PRAGMA user_version = 1")
            self._conn.commit()
            version = 1
        if version < 2:
            # Carried context lives in its OWN table: sessions.metadata is
            # rewritten wholesale by BranchingSession._save_state on every
            # recorded message, which silently wiped anything stored there.
            self._conn.executescript("""
                CREATE TABLE IF NOT EXISTS session_context (
                    session_id          TEXT PRIMARY KEY
                                        REFERENCES sessions(id) ON DELETE CASCADE,
                    compaction_summary  TEXT NOT NULL DEFAULT '',
                    compacted_through   INTEGER NOT NULL DEFAULT 0,
                    compaction_boundary TEXT NOT NULL DEFAULT '',
                    compaction_count    INTEGER NOT NULL DEFAULT 0
                );
            """)
            # Each step stamps its OWN version so the chain stays crash-safe
            # and idempotent as later steps are appended (never the moving
            # _SCHEMA_VERSION, which would mark a DB current mid-migration).
            self._conn.execute("PRAGMA user_version = 2")
            self._conn.commit()
            version = 2
        if version < 3:
            # /resume filters recent chats to the directory they happened in.
            # Added via ALTER (not _create_tables) so a fresh DB and an
            # upgraded one converge on one schema through the same path;
            # existing rows backfill to '' -- treated as unknown/any-dir.
            self._conn.execute(
                "ALTER TABLE sessions ADD COLUMN cwd TEXT NOT NULL DEFAULT ''"
            )
            self._conn.execute("PRAGMA user_version = 3")
            self._conn.commit()
            version = 3
        if version < 4:
            self._conn.executescript("""
                CREATE TABLE IF NOT EXISTS project_launches (
                    project_root TEXT PRIMARY KEY,
                    launch_count INTEGER NOT NULL DEFAULT 0,
                    updated_at   TEXT NOT NULL
                );
            """)
            self._conn.execute("PRAGMA user_version = 4")
            self._conn.commit()
            version = 4
        if version < 5:
            # A tool-calling turn is an ordered sequence of narration and tool
            # calls, not a single string. Storing only messages.content kept
            # the last round's sentence and discarded every step that produced
            # it, so a resumed session showed the user's prompts and nothing
            # the assistant actually did. Parts are additive: messages.content
            # stays the turn's prose, and the ordered detail lives here.
            self._conn.executescript("""
                CREATE TABLE IF NOT EXISTS message_parts (
                    message_id TEXT NOT NULL
                               REFERENCES messages(id) ON DELETE CASCADE,
                    seq        INTEGER NOT NULL,
                    kind       TEXT NOT NULL,
                    body       TEXT NOT NULL DEFAULT '',
                    payload    TEXT NOT NULL DEFAULT '{}',
                    PRIMARY KEY (message_id, seq)
                );
            """)
            self._conn.execute("PRAGMA user_version = 5")
            self._conn.commit()
            version = 5
        if version < 6:
            # A turn is now written as it happens, so a row can exist while its
            # turn is still running. Without a status, a process killed mid-turn
            # left a half-written row indistinguishable from a finished one --
            # and the alternative (writing only at the end) loses the turn
            # entirely. 'done' as the default backfills every existing row,
            # which is correct: they were all written on completion.
            self._conn.execute(
                "ALTER TABLE messages ADD COLUMN status TEXT NOT NULL DEFAULT 'done'"
            )
            self._conn.execute(f"PRAGMA user_version = {_SCHEMA_VERSION}")
            self._conn.commit()

    def _unique_word_id(self, max_attempts: int = 20) -> str:
        """Generate a word-based ID that doesn't collide with existing sessions."""
        for _ in range(max_attempts):
            candidate = generate_word_id()
            exists = self._conn.execute(
                "SELECT 1 FROM sessions WHERE id = ?", (candidate,)
            ).fetchone()
            if not exists:
                return candidate
        # Extremely unlikely fallback
        return f"{generate_word_id()}-{uuid.uuid4().hex[:4]}"

    # -- sessions --

    def increment_project_launch(self, project_root: str) -> int:
        """Atomically increment and return this project's launch count."""
        now = datetime.now(timezone.utc).isoformat()
        self._conn.execute(
            """
            INSERT INTO project_launches (project_root, launch_count, updated_at)
            VALUES (?, 1, ?)
            ON CONFLICT(project_root) DO UPDATE SET
                launch_count = launch_count + 1,
                updated_at = excluded.updated_at
            """,
            (str(Path(project_root).resolve()), now),
        )
        row = self._conn.execute(
            "SELECT launch_count FROM project_launches WHERE project_root = ?",
            (str(Path(project_root).resolve()),),
        ).fetchone()
        self._conn.commit()
        return int(row[0])

    def create_session(
        self,
        provider: str = "",
        model: str = "",
        title: str = "",
        metadata: Optional[dict] = None,
        session_id: Optional[str] = None,
        cwd: Optional[str] = None,
    ) -> dict:
        """Create a new conversation session. Returns the session dict.

        ``cwd`` records the directory the chat happened in so /resume can
        show only this project's recent sessions. Omitted -> the current
        process directory; explicit '' -> unknown (reachable from any dir).
        """
        now = datetime.now(timezone.utc).isoformat()
        resolved_cwd = os.getcwd() if cwd is None else cwd
        if session_id:
            exists = self._conn.execute(
                "SELECT 1 FROM sessions WHERE id = ?", (session_id,)
            ).fetchone()
            if exists:
                session_id = self._unique_word_id()
        else:
            session_id = self._unique_word_id()
        row = {
            "id": session_id,
            "title": title,
            "provider": provider,
            "model": model,
            "cwd": resolved_cwd,
            "created_at": now,
            "updated_at": now,
            "metadata": json.dumps(metadata or {}),
        }
        self._conn.execute(
            "INSERT INTO sessions (id, title, provider, model, cwd, created_at, updated_at, metadata) "
            "VALUES (:id, :title, :provider, :model, :cwd, :created_at, :updated_at, :metadata)",
            row,
        )
        self._conn.commit()
        return {**row, "metadata": metadata or {}}

    def list_sessions(self, limit: int = 20, offset: int = 0) -> list[dict]:
        """Return recent sessions ordered by updated_at descending."""
        rows = self._conn.execute(
            "SELECT * FROM sessions ORDER BY updated_at DESC LIMIT ? OFFSET ?",
            (limit, offset),
        ).fetchall()
        return [self._row_to_session(r) for r in rows]

    def list_sessions_for_cwd(
        self, cwd: str, limit: int = 20, include_unknown: bool = False
    ) -> list[dict]:
        """Recent sessions for THIS directory, newest first, with message_count.

        By default scoped strictly to *cwd*: the auto ``/resume`` picker shows
        only this directory's own sessions. Pre-migration rows (cwd '') are NOT
        folded in by default -- doing so made every legacy session a "ghost"
        that surfaced in every directory, drowning out the ones that belong
        here. They stay reachable by id (``/resume <id>``) and, with
        ``include_unknown=True``, in the explicit ``/history`` listing.
        Each returned dict carries a ``message_count`` for the picker.
        """
        where = "s.cwd = ?" + (" OR s.cwd = ''" if include_unknown else "")
        rows = self._conn.execute(
            "SELECT s.*, "
            "(SELECT COUNT(*) FROM messages m WHERE m.session_id = s.id) AS message_count "
            f"FROM sessions s WHERE {where} "
            "ORDER BY s.updated_at DESC LIMIT ?",
            (cwd, limit),
        ).fetchall()
        return [self._row_to_session(r) for r in rows]

    def get_session(self, session_id: str) -> Optional[dict]:
        """Get a single session by exact id or unique prefix match."""
        row = self._conn.execute(
            "SELECT * FROM sessions WHERE id = ?", (session_id,)
        ).fetchone()
        if row is not None:
            return self._row_to_session(row)
        # Try prefix match (e.g. "purple" matches "purple-banana")
        rows = self._conn.execute(
            "SELECT * FROM sessions WHERE id LIKE ? ORDER BY updated_at DESC LIMIT 2",
            (f"{session_id}%",),
        ).fetchall()
        if len(rows) == 1:
            return self._row_to_session(rows[0])
        return None

    def search_sessions(self, query: str, limit: int = 20) -> list[dict]:
        """Search sessions by title or message content."""
        rows = self._conn.execute(
            "SELECT DISTINCT s.* FROM sessions s "
            "LEFT JOIN messages m ON m.session_id = s.id "
            "WHERE s.title LIKE ? OR m.content LIKE ? "
            "ORDER BY s.updated_at DESC LIMIT ?",
            (f"%{query}%", f"%{query}%", limit),
        ).fetchall()
        return [self._row_to_session(r) for r in rows]

    def delete_session(self, session_id: str) -> bool:
        """Delete a session and its messages. Returns True if found."""
        cur = self._conn.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
        self._conn.commit()
        return cur.rowcount > 0

    def update_session_title(self, session_id: str, title: str) -> None:
        """Update a session's title."""
        now = datetime.now(timezone.utc).isoformat()
        self._conn.execute(
            "UPDATE sessions SET title = ?, updated_at = ? WHERE id = ?",
            (title, now, session_id),
        )
        self._conn.commit()

    def update_session_model(self, session_id: str, model: str, provider: Optional[str] = None) -> None:
        """Record the model most recently used in a session (for /resume)."""
        if not model:
            return
        now = datetime.now(timezone.utc).isoformat()
        self._conn.execute(
            "UPDATE sessions SET model = ?, provider = COALESCE(?, provider), updated_at = ? WHERE id = ?",
            (model, provider, now, session_id),
        )
        self._conn.commit()

    # -- messages --

    def add_message(
        self,
        session_id: str,
        role: str,
        content: str,
        token_count: int = 0,
        metadata: Optional[dict] = None,
        status: str = "done",
    ) -> dict:
        """Add a message to a session. Returns the message dict."""
        now = datetime.now(timezone.utc).isoformat()
        msg_id = uuid.uuid4().hex[:12]
        row = {
            "id": msg_id,
            "session_id": session_id,
            "role": role,
            "content": content,
            "timestamp": now,
            "token_count": token_count,
            "metadata": json.dumps(metadata or {}),
            "status": status,
        }
        self._conn.execute(
            "INSERT INTO messages (id, session_id, role, content, timestamp, token_count, metadata, status) "
            "VALUES (:id, :session_id, :role, :content, :timestamp, :token_count, :metadata, :status)",
            row,
        )
        # Touch the session's updated_at
        self._conn.execute(
            "UPDATE sessions SET updated_at = ? WHERE id = ?", (now, session_id)
        )
        self._conn.commit()
        return {**row, "metadata": metadata or {}}

    def get_session_messages(self, session_id: str) -> list[dict]:
        """Get all messages for a session in chronological order.

        Each message carries its ordered ``parts`` (empty for a plain turn and
        for every message recorded before the parts table existed).
        """
        rows = self._conn.execute(
            "SELECT * FROM messages WHERE session_id = ? ORDER BY timestamp ASC",
            (session_id,),
        ).fetchall()
        messages = [self._row_to_message(r) for r in rows]
        if not messages:
            return messages
        # One query for the whole session: a turn can hold hundreds of parts
        # and a session hundreds of turns, so per-message reads would make
        # resume O(turns) round-trips for no benefit.
        parts: dict[str, list[dict]] = {}
        placeholders = ",".join("?" * len(messages))
        part_rows = self._conn.execute(
            f"SELECT message_id, kind, body, payload FROM message_parts "
            f"WHERE message_id IN ({placeholders}) ORDER BY message_id, seq ASC",
            [m["id"] for m in messages],
        ).fetchall()
        for row in part_rows:
            parts.setdefault(row["message_id"], []).append(
                _part_from_row(row["kind"], row["body"], row["payload"])
            )
        for message in messages:
            message["parts"] = parts.get(message["id"], [])
        return messages

    def append_message_part(self, message_id: str, seq: int, part: dict) -> None:
        """Append ONE part, committed immediately.

        The point of a per-part write is that the work survives a kill, so this
        commits rather than batching. INSERT OR REPLACE keeps a retried seq
        idempotent instead of raising on the primary key.
        """
        if not part.get("kind"):
            return
        self._conn.execute(
            "INSERT OR REPLACE INTO message_parts "
            "(message_id, seq, kind, body, payload) VALUES (?, ?, ?, ?, ?)",
            _part_columns(message_id, seq, part),
        )
        self._conn.commit()

    def complete_message(
        self, message_id: str, content: str, token_count: int = 0,
    ) -> None:
        """Finish a running turn: store its prose and mark it done."""
        self._conn.execute(
            "UPDATE messages SET content = ?, token_count = ?, status = 'done' "
            "WHERE id = ?",
            (content, token_count, message_id),
        )
        self._conn.commit()

    def abandon_running_messages(self, session_id: str) -> int:
        """Mark any turn left 'running' by a dead process as interrupted.

        Called on resume. The row and its parts stay -- that is the work the
        incremental writes exist to save -- but the status stops claiming the
        turn finished.
        """
        cursor = self._conn.execute(
            "UPDATE messages SET status = 'interrupted' "
            "WHERE session_id = ? AND status = 'running'",
            (session_id,),
        )
        self._conn.commit()
        return cursor.rowcount

    def add_message_parts(self, message_id: str, parts: list[dict]) -> None:
        """Store a turn's ordered parts. Replaces any parts already stored."""
        self._conn.execute(
            "DELETE FROM message_parts WHERE message_id = ?", (message_id,)
        )
        self._conn.executemany(
            "INSERT INTO message_parts (message_id, seq, kind, body, payload) "
            "VALUES (?, ?, ?, ?, ?)",
            [
                _part_columns(message_id, seq, part)
                for seq, part in enumerate(parts)
                if part.get("kind")
            ],
        )
        self._conn.commit()

    def get_message_parts(self, message_id: str) -> list[dict]:
        """A single turn's ordered parts."""
        rows = self._conn.execute(
            "SELECT kind, body, payload FROM message_parts "
            "WHERE message_id = ? ORDER BY seq ASC",
            (message_id,),
        ).fetchall()
        return [
            _part_from_row(r["kind"], r["body"], r["payload"]) for r in rows
        ]

    # -- context carry-over (episodes + compaction summary) --

    def save_context(
        self,
        session_id: str,
        episodes: list[Episode],
        compaction_summary: str = "",
        compacted_through: int = 0,
        compaction_boundary: str = "",
        compaction_count: int = 0,
    ) -> None:
        """Snapshot the session's episode list, carried summary, and coverage.

        Replace-all semantics: the in-memory list is the source of truth
        (pruning must propagate), so the stored set always mirrors it.
        Coverage is stored two ways: ``compaction_boundary`` (content prefix
        of the newest compacted chat message -- stable across the DB
        round-trip) and ``compacted_through`` (count of compacted chat
        messages, the fallback when the boundary is ambiguous). Stored in
        session_context, never sessions.metadata -- the branching writer
        rewrites that wholesale.
        """
        self._conn.execute(
            "DELETE FROM episodes WHERE session_id = ?", (session_id,)
        )
        self._conn.executemany(
            "INSERT OR REPLACE INTO episodes "
            "(id, session_id, timestamp, provider, objective, actions, "
            " outcome, artifacts, tokens, turn_count, source) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (
                    ep.id, session_id, ep.timestamp, ep.provider, ep.objective,
                    json.dumps(list(ep.actions)), ep.outcome,
                    json.dumps(list(ep.artifacts)), ep.tokens_consumed,
                    ep.raw_turn_count, ep.source,
                )
                for ep in episodes
            ],
        )
        self._conn.execute(
            "INSERT INTO session_context "
            "(session_id, compaction_summary, compacted_through, "
            " compaction_boundary, compaction_count) "
            "VALUES (?, ?, ?, ?, ?) "
            "ON CONFLICT(session_id) DO UPDATE SET "
            "compaction_summary = excluded.compaction_summary, "
            "compacted_through = excluded.compacted_through, "
            "compaction_boundary = excluded.compaction_boundary, "
            "compaction_count = excluded.compaction_count",
            (
                session_id, compaction_summary, int(compacted_through),
                compaction_boundary, int(compaction_count),
            ),
        )
        self._conn.commit()

    def load_context(self, session_id: str) -> dict:
        """Load persisted context carry-over for a session.

        Returns {episodes, compaction_summary, compacted_through,
        compaction_boundary, compaction_count} with empty defaults.
        """
        rows = self._conn.execute(
            "SELECT * FROM episodes WHERE session_id = ? ORDER BY timestamp ASC",
            (session_id,),
        ).fetchall()
        episodes = [
            Episode(
                id=r["id"],
                timestamp=r["timestamp"],
                provider=r["provider"],
                objective=r["objective"],
                actions=tuple(json.loads(r["actions"])),
                outcome=r["outcome"],
                artifacts=tuple(json.loads(r["artifacts"])),
                tokens_consumed=r["tokens"],
                raw_turn_count=r["turn_count"],
                source=r["source"],
            )
            for r in rows
        ]
        row = self._conn.execute(
            "SELECT * FROM session_context WHERE session_id = ?", (session_id,)
        ).fetchone()
        out = {
            "episodes": episodes,
            "compaction_summary": "",
            "compacted_through": 0,
            "compaction_boundary": "",
            "compaction_count": 0,
        }
        if row is not None:
            out["compaction_summary"] = row["compaction_summary"] or ""
            out["compacted_through"] = int(row["compacted_through"] or 0)
            out["compaction_boundary"] = row["compaction_boundary"] or ""
            out["compaction_count"] = int(row["compaction_count"] or 0)
        return out

    # -- helpers --

    @staticmethod
    def _row_to_session(row: sqlite3.Row) -> dict:
        d = dict(row)
        d["metadata"] = json.loads(d["metadata"])
        return d

    @staticmethod
    def _row_to_message(row: sqlite3.Row) -> dict:
        d = dict(row)
        d["metadata"] = json.loads(d["metadata"])
        return d

    def close(self) -> None:
        self._conn.close()

    def __del__(self):
        try:
            self._conn.close()
        except Exception:
            pass
