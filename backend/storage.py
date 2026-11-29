"""Session persistence behind a small protocol.

The ML core is stateless: it only sees a ``history`` list and the current scene.
This module owns that state. :class:`SessionStore` is the seam — the initial
implementation is SQLite (zero extra infra), a production Postgres adapter can
implement the same methods without changing the agent or API layers.
"""
from __future__ import annotations

import json
import sqlite3
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, default=str)


@dataclass(frozen=True)
class SessionRecord:
    id: str
    prompt_profile: str
    created_at: str
    updated_at: str

    def as_dict(self) -> dict[str, str]:
        return {
            "session_id": self.id,
            "prompt_profile": self.prompt_profile,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


class SessionStore(Protocol):
    """Everything the backend needs to persist one conversation."""

    def create_session(self, prompt_profile: str) -> SessionRecord: ...
    def get_session(self, session_id: str) -> SessionRecord | None: ...
    def list_sessions(self) -> list[SessionRecord]: ...
    def delete_session(self, session_id: str) -> None: ...
    def append_messages(self, session_id: str, messages: list[dict[str, Any]]) -> None: ...
    def get_messages(self, session_id: str) -> list[dict[str, Any]]: ...
    def load_entities(self, session_id: str) -> dict[str, dict[str, Any]]: ...
    def save_entities(self, session_id: str, entities: dict[str, dict[str, Any]]) -> None: ...
    def append_events(self, session_id: str, events: list[dict[str, Any]]) -> None: ...
    def get_events(self, session_id: str) -> list[dict[str, Any]]: ...


class SQLiteSessionStore:
    """Reference implementation: one SQLite file, no external service.

    Scene mutations are read-modify-write around a single turn. For concurrent
    writes to the *same* session use a transactional Postgres adapter instead.
    """

    def __init__(self, db_path: str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connection() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    id TEXT PRIMARY KEY,
                    prompt_profile TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    extra TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS entities (
                    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
                    entity_id TEXT NOT NULL,
                    data TEXT NOT NULL,
                    PRIMARY KEY (session_id, entity_id)
                );
                CREATE TABLE IF NOT EXISTS events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
                    kind TEXT NOT NULL,
                    payload TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    @staticmethod
    def _session(row: sqlite3.Row) -> SessionRecord:
        return SessionRecord(
            id=row["id"],
            prompt_profile=row["prompt_profile"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def create_session(self, prompt_profile: str) -> SessionRecord:
        now = _now()
        session = SessionRecord(id=uuid.uuid4().hex, prompt_profile=prompt_profile, created_at=now, updated_at=now)
        with self._connection() as conn:
            conn.execute(
                "INSERT INTO sessions (id, prompt_profile, created_at, updated_at) VALUES (?, ?, ?, ?)",
                (session.id, session.prompt_profile, session.created_at, session.updated_at),
            )
        return session

    def get_session(self, session_id: str) -> SessionRecord | None:
        with self._connection() as conn:
            row = conn.execute("SELECT * FROM sessions WHERE id = ?", (session_id,)).fetchone()
        return self._session(row) if row else None

    def list_sessions(self) -> list[SessionRecord]:
        with self._connection() as conn:
            rows = conn.execute("SELECT * FROM sessions ORDER BY created_at").fetchall()
        return [self._session(row) for row in rows]

    def delete_session(self, session_id: str) -> None:
        with self._connection() as conn:
            conn.execute("DELETE FROM sessions WHERE id = ?", (session_id,))

    def append_messages(self, session_id: str, messages: list[dict[str, Any]]) -> None:
        if not messages:
            return
        now = _now()
        with self._connection() as conn:
            conn.executemany(
                "INSERT INTO messages (session_id, role, content, extra, created_at) VALUES (?, ?, ?, ?, ?)",
                [
                    (
                        session_id,
                        m["role"],
                        m["content"],
                        _dumps({k: v for k, v in m.items() if k not in {"role", "content"}}),
                        now,
                    )
                    for m in messages
                ],
            )
            conn.execute("UPDATE sessions SET updated_at = ? WHERE id = ?", (now, session_id))

    def get_messages(self, session_id: str) -> list[dict[str, Any]]:
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT role, content, extra FROM messages WHERE session_id = ? ORDER BY id", (session_id,)
            ).fetchall()
        return [{"role": row["role"], "content": row["content"], **json.loads(row["extra"])} for row in rows]

    def load_entities(self, session_id: str) -> dict[str, dict[str, Any]]:
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT entity_id, data FROM entities WHERE session_id = ? ORDER BY entity_id", (session_id,)
            ).fetchall()
        return {row["entity_id"]: json.loads(row["data"]) for row in rows}

    def save_entities(self, session_id: str, entities: dict[str, dict[str, Any]]) -> None:
        with self._connection() as conn:
            conn.execute("DELETE FROM entities WHERE session_id = ?", (session_id,))
            conn.executemany(
                "INSERT INTO entities (session_id, entity_id, data) VALUES (?, ?, ?)",
                [(session_id, eid, _dumps(data)) for eid, data in entities.items()],
            )

    def append_events(self, session_id: str, events: list[dict[str, Any]]) -> None:
        if not events:
            return
        now = _now()
        with self._connection() as conn:
            conn.executemany(
                "INSERT INTO events (session_id, kind, payload, created_at) VALUES (?, ?, ?, ?)",
                [(session_id, e["kind"], _dumps(e), now) for e in events],
            )

    def get_events(self, session_id: str) -> list[dict[str, Any]]:
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT kind, payload, created_at FROM events WHERE session_id = ? ORDER BY id", (session_id,)
            ).fetchall()
        return [
            {"kind": row["kind"], **json.loads(row["payload"]), "created_at": row["created_at"]} for row in rows
        ]
