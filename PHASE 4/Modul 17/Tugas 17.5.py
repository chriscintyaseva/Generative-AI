
import sqlite3
import json
import time

from pathlib import Path
from dataclasses import dataclass
from typing import Optional


@dataclass
class PersistentSession:
    """
    Penyimpanan memory menggunakan SQLite.
    Menyimpan pesan, entitas, dan ringkasan percakapan.
    """

    db_path: str
    session_id: str
    max_window: int = 20

    def __post_init__(self):
        self._conn = sqlite3.connect(self.db_path)
        self._init_schema()

    def _init_schema(self) -> None:
        self._conn.executescript("""
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                timestamp REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS entities (
                session_id TEXT NOT NULL,
                name TEXT NOT NULL,
                type TEXT NOT NULL,
                attributes TEXT NOT NULL,
                updated_at REAL NOT NULL,
                PRIMARY KEY (session_id, name)
            );

            CREATE TABLE IF NOT EXISTS summaries (
                session_id TEXT PRIMARY KEY,
                content TEXT NOT NULL,
                updated_at REAL NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_messages_session
            ON messages (session_id, timestamp);
        """)

        self._conn.commit()

    # ======================================
    # MESSAGES
    # ======================================

    def add_message(self, role: str, content: str) -> None:
        if role not in ("user", "assistant", "system"):
            raise ValueError("Role tidak valid.")

        self._conn.execute(
            """
            INSERT INTO messages
            (session_id, role, content, timestamp)
            VALUES (?, ?, ?, ?)
            """,
            (self.session_id, role, content, time.time())
        )

        self._conn.commit()

    def get_recent_messages(
        self,
        n: Optional[int] = None
    ) -> list[dict]:

        limit = n if n is not None else self.max_window

        if limit < 1:
            return []

        rows = self._conn.execute(
            """
            SELECT role, content
            FROM messages
            WHERE session_id = ?
            ORDER BY timestamp DESC, id DESC
            LIMIT ?
            """,
            (self.session_id, limit)
        ).fetchall()

        return [
            {"role": row[0], "content": row[1]}
            for row in reversed(rows)
        ]

    def message_count(self) -> int:
        return self._conn.execute(
            """
            SELECT COUNT(*)
            FROM messages
            WHERE session_id = ?
            """,
            (self.session_id,)
        ).fetchone()[0]

    # ======================================
    # ENTITIES
    # ======================================

    def upsert_entity(
        self,
        name: str,
        entity_type: str,
        attributes: dict
    ) -> None:

        existing = self._conn.execute(
            """
            SELECT attributes
            FROM entities
            WHERE session_id = ? AND name = ?
            """,
            (self.session_id, name)
        ).fetchone()

        if existing:
            merged = json.loads(existing[0])
            merged.update(attributes)
        else:
            merged = attributes

        self._conn.execute(
            """
            INSERT OR REPLACE INTO entities
            (session_id, name, type, attributes, updated_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                self.session_id,
                name,
                entity_type,
                json.dumps(merged),
                time.time()
            )
        )

        self._conn.commit()

    def get_entities(self) -> list[dict]:
        rows = self._conn.execute(
            """
            SELECT name, type, attributes
            FROM entities
            WHERE session_id = ?
            """,
            (self.session_id,)
        ).fetchall()

        return [
            {
                "name": row[0],
                "type": row[1],
                "attributes": json.loads(row[2])
            }
            for row in rows
        ]

    # ======================================
    # SUMMARY
    # ======================================

    def save_summary(self, summary: str) -> None:
        self._conn.execute(
            """
            INSERT OR REPLACE INTO summaries
            (session_id, content, updated_at)
            VALUES (?, ?, ?)
            """,
            (self.session_id, summary, time.time())
        )

        self._conn.commit()

    def load_summary(self) -> Optional[str]:
        row = self._conn.execute(
            """
            SELECT content
            FROM summaries
            WHERE session_id = ?
            """,
            (self.session_id,)
        ).fetchone()

        return row[0] if row else None

    def close(self) -> None:
        self._conn.close()


# ==========================================
# TESTING
# ==========================================

DB = "session_memory.db"

# Session 1: Menyimpan percakapan
session1 = PersistentSession(
    DB,
    session_id="user_alice_001"
)

session1.add_message(
    "user",
    "I'm building a RAG pipeline with LangChain."
)

session1.add_message(
    "assistant",
    "What vector database are you planning to use?"
)

session1.add_message(
    "user",
    "ChromaDB for local development and Pinecone for production."
)

session1.upsert_entity(
    "Alice",
    "PERSON",
    {
        "project": "RAG pipeline",
        "stack": "LangChain"
    }
)

session1.upsert_entity(
    "ChromaDB",
    "PRODUCT",
    {
        "use_case": "local vector database"
    }
)

session1.save_summary(
    "Alice is building a RAG pipeline using LangChain, "
    "ChromaDB locally, and Pinecone for production."
)

session1.close()


# Session 2: Membaca kembali data sebelumnya
session2 = PersistentSession(
    DB,
    session_id="user_alice_001"
)

print("Messages from previous session:")
print(session2.message_count())

print("\nSummary:")
print(session2.load_summary())

print("\nEntities:")
print(session2.get_entities())

recent = session2.get_recent_messages(n=4)

print("\nRecent messages:")
print(len(recent))

for message in recent:
    print(f"[{message['role']}] {message['content']}")

session2.close()

print("\nDatabase saved at:", Path(DB).resolve())
