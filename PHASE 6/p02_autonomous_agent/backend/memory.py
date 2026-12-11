
import sqlite3

from pathlib import Path
from datetime import datetime


DB_PATH = Path("data/sessions.db")


def get_connection():

    DB_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    connection = sqlite3.connect(
        DB_PATH,
        check_same_thread=False
    )

    connection.row_factory = sqlite3.Row

    return connection


def init_database():

    with get_connection() as connection:

        connection.execute("""
            CREATE TABLE IF NOT EXISTS conversations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)

        connection.execute("""
            CREATE TABLE IF NOT EXISTS notes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                title TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)

        connection.execute("""
            CREATE INDEX IF NOT EXISTS idx_conversation_session
            ON conversations(session_id)
        """)

        connection.execute("""
            CREATE INDEX IF NOT EXISTS idx_notes_session
            ON notes(session_id)
        """)


def save_message(
    session_id: str,
    role: str,
    content: str
):

    with get_connection() as connection:

        connection.execute(
            """
            INSERT INTO conversations
            (session_id, role, content, created_at)
            VALUES (?, ?, ?, ?)
            """,
            (
                session_id,
                role,
                content,
                datetime.now().isoformat()
            )
        )


def get_conversation(
    session_id: str,
    limit: int = 20
) -> list[dict]:

    with get_connection() as connection:

        rows = connection.execute(
            """
            SELECT role, content, created_at
            FROM conversations
            WHERE session_id = ?
            ORDER BY id DESC
            LIMIT ?
            """,
            (session_id, limit)
        ).fetchall()

    return [
        dict(row)
        for row in reversed(rows)
    ]


def save_session_note(
    session_id: str,
    title: str,
    content: str
):

    with get_connection() as connection:

        connection.execute(
            """
            INSERT INTO notes
            (session_id, title, content, created_at)
            VALUES (?, ?, ?, ?)
            """,
            (
                session_id,
                title,
                content,
                datetime.now().isoformat()
            )
        )


def get_session_notes(
    session_id: str
) -> list[dict]:

    with get_connection() as connection:

        rows = connection.execute(
            """
            SELECT title, content, created_at
            FROM notes
            WHERE session_id = ?
            ORDER BY id DESC
            """,
            (session_id,)
        ).fetchall()

    return [
        dict(row)
        for row in rows
    ]


def clear_session(session_id: str):

    with get_connection() as connection:

        connection.execute(
            "DELETE FROM conversations WHERE session_id = ?",
            (session_id,)
        )

        connection.execute(
            "DELETE FROM notes WHERE session_id = ?",
            (session_id,)
        )


# Initialize database tables when this module loads.
init_database()
