"""SQLite state: transcripts, client profiles and proposal sections, keyed by session.

A session is one consultant in one Slack channel (session_id = "channel:user").
Every function opens its own short-lived connection, because Slack handlers run
in different threads and a sqlite3 connection should not be shared between threads.
"""
import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone

DB_PATH = "state.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS transcripts (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id  TEXT NOT NULL,
    filename    TEXT NOT NULL,
    text        TEXT NOT NULL,
    uploaded_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS profiles (
    session_id TEXT PRIMARY KEY,
    data       TEXT NOT NULL  -- ClientProfile as JSON
);

CREATE TABLE IF NOT EXISTS sections (
    session_id TEXT NOT NULL,
    key        TEXT NOT NULL,
    title      TEXT NOT NULL,
    content    TEXT NOT NULL,
    position   INTEGER NOT NULL,
    PRIMARY KEY (session_id, key)
);
"""


@contextmanager
def connect():
    """Open a connection, commit if the block succeeds (roll back if not), always close."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row  # rows behave like dicts: row["title"]
    try:
        with conn:  # transaction: commit on success, rollback on exception
            yield conn
    finally:
        conn.close()


def init_db() -> None:
    with connect() as conn:
        conn.executescript(SCHEMA)


# --- transcripts -------------------------------------------------------------

def add_transcript(session_id: str, filename: str, text: str) -> int:
    """Store an uploaded transcript and return its id (used as upload_id in Chroma)."""
    with connect() as conn:
        cursor = conn.execute(
            "INSERT INTO transcripts (session_id, filename, text, uploaded_at) VALUES (?, ?, ?, ?)",
            (session_id, filename, text, datetime.now(timezone.utc).isoformat()),
        )
        return cursor.lastrowid


def get_transcripts(session_id: str) -> list[dict]:
    with connect() as conn:
        rows = conn.execute(
            "SELECT id, filename, text, uploaded_at FROM transcripts WHERE session_id = ? ORDER BY id",
            (session_id,),
        ).fetchall()
    return [dict(row) for row in rows]


def get_combined_transcript(session_id: str) -> str:
    """All of a session's transcripts in upload order, each under its file name.

    This is what the pipeline reads, so a new upload adds to the session instead of replacing it.
    """
    return "\n\n".join(
        f"=== {t['filename']} ===\n{t['text']}" for t in get_transcripts(session_id)
    )


# --- profile -------------------------------------------------------------------

def save_profile(session_id: str, profile: dict) -> None:
    with connect() as conn:
        conn.execute(
            "INSERT INTO profiles (session_id, data) VALUES (?, ?) "
            "ON CONFLICT(session_id) DO UPDATE SET data = excluded.data",
            (session_id, json.dumps(profile)),
        )


def get_profile(session_id: str) -> dict | None:
    with connect() as conn:
        row = conn.execute("SELECT data FROM profiles WHERE session_id = ?", (session_id,)).fetchone()
    return json.loads(row["data"]) if row else None


# --- sections --------------------------------------------------------------------

def replace_sections(session_id: str, sections: list[dict]) -> None:
    """Replace the whole draft (after a new upload). Sections are [{key, title, content}] in order."""
    with connect() as conn:  # one transaction: the old draft is never half-replaced
        conn.execute("DELETE FROM sections WHERE session_id = ?", (session_id,))
        conn.executemany(
            "INSERT INTO sections (session_id, key, title, content, position) VALUES (?, ?, ?, ?, ?)",
            [(session_id, s["key"], s["title"], s["content"], i) for i, s in enumerate(sections)],
        )


def get_sections(session_id: str) -> list[dict]:
    with connect() as conn:
        rows = conn.execute(
            "SELECT key, title, content FROM sections WHERE session_id = ? ORDER BY position",
            (session_id,),
        ).fetchall()
    return [dict(row) for row in rows]


def update_section(session_id: str, key: str, content: str) -> None:
    """Rewrite one section only (a revision). Raises if the section doesn't exist."""
    with connect() as conn:
        cursor = conn.execute(
            "UPDATE sections SET content = ? WHERE session_id = ? AND key = ?",
            (content, session_id, key),
        )
        if cursor.rowcount == 0:
            raise KeyError(f"No section {key!r} for session {session_id!r}")
