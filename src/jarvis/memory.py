"""SQLite WAL personal memory store and bounded conversation history.

Provides :class:`MemoryStore` for case-normalized persistent facts and
:class:`ConversationHistory` for a bounded SQLite-backed sliding window of
conversation turns.

**Usage example**::

    from pathlib import Path
    from jarvis.memory import ConversationHistory, MemoryStore

    with MemoryStore(Path("/tmp/jarvis.db")) as store:
        store.remember("workspace", "projects_dir", "/home/lane/projects")
        print(store.get_profile_summary())
"""

from __future__ import annotations

import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType


def _connect_wal(db_path: Path | str) -> sqlite3.Connection:
    """Open a SQLite connection configured with WAL mode and busy timeout.

    :param db_path: Database file path or ``":memory:"``.
    :type db_path: Path | str
    :return: Configured SQLite connection.
    :rtype: sqlite3.Connection
    :raises sqlite3.Error: If opening or configuring the database fails.

    **Usage example**::

        conn = _connect_wal(":memory:")
        conn.close()
    """
    raw_path = str(db_path)
    if raw_path != ":memory:":
        expanded = Path(raw_path).expanduser()
        expanded.parent.mkdir(parents=True, exist_ok=True)
        raw_path = str(expanded)
    conn = sqlite3.connect(raw_path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA busy_timeout=5000")
    conn.execute("PRAGMA synchronous=NORMAL")
    return conn


def _escape_like(term: str) -> str:
    """Escape SQL LIKE wildcard characters using backslash.

    :param term: Search substring to escape.
    :type term: str
    :return: Escaped substring safe for ``LIKE ... ESCAPE '\\'``.
    :rtype: str

    **Usage example**::

        assert _escape_like("a_b%c") == "a\\_b\\%c"
    """
    return term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


@dataclass(frozen=True)
class MemoryFact:
    """Immutable fact record stored in :class:`MemoryStore`.

    :param id: Primary key identifier.
    :type id: int
    :param category: Normalized fact category.
    :type category: str
    :param key: Normalized fact key within the category.
    :type key: str
    :param value: Stored fact value.
    :type value: str
    :param created_at: Creation Unix timestamp in seconds.
    :type created_at: float
    :param updated_at: Last modification Unix timestamp in seconds.
    :type updated_at: float

    **Usage example**::

        fact = MemoryFact(1, "identity", "name", "Lane", 1.0, 1.0)
        assert fact.key == "name"
    """

    id: int
    category: str
    key: str
    value: str
    created_at: float
    updated_at: float


class MemoryStore:
    """Thread-safe SQLite WAL store for persistent user facts.

    :param db_path: Path to the SQLite database file or ``":memory:"``.
    :type db_path: Path | str

    **Usage example**::

        with MemoryStore(":memory:") as store:
            store.remember("identity", "name", "Lane")
            facts = store.recall("Lane")
    """

    def __init__(self, db_path: Path | str) -> None:
        """Initialize the SQLite WAL database and schema.

        :param db_path: Path to the SQLite database file or ``":memory:"``.
        :type db_path: Path | str
        :return: None.
        :rtype: None

        **Usage example**::

            store = MemoryStore(":memory:")
            store.close()
        """
        self._lock = threading.RLock()
        self._conn = _connect_wal(db_path)
        self._closed = False
        self._version = 0
        with self._lock:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS memory_facts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    category TEXT NOT NULL,
                    key TEXT NOT NULL,
                    value TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    UNIQUE(category, key)
                )
                """
            )
            self._conn.commit()

    @property
    def version(self) -> int:
        """Return the monotonically increasing mutation version counter.

        :return: Number of committed mutations on this store instance.
        :rtype: int

        **Usage example**::

            with MemoryStore(":memory:") as store:
                assert store.version == 0
        """
        with self._lock:
            return self._version

    @staticmethod
    def _row_to_fact(row: sqlite3.Row) -> MemoryFact:
        """Convert a SQLite row into a :class:`MemoryFact`.

        :param row: SQLite result row.
        :type row: sqlite3.Row
        :return: Hydrated fact dataclass.
        :rtype: MemoryFact

        **Usage example**::

            # Internally converts SQLite rows returned by SELECT queries.
            fact = MemoryFact(1, "cat", "key", "val", 0.0, 0.0)
        """
        return MemoryFact(
            id=int(row["id"]),
            category=str(row["category"]),
            key=str(row["key"]),
            value=str(row["value"]),
            created_at=float(row["created_at"]),
            updated_at=float(row["updated_at"]),
        )

    def remember(self, category: str, key: str, value: str) -> MemoryFact:
        """Insert or update a fact using case-normalized category and key.

        :param category: Fact category name.
        :type category: str
        :param key: Fact key name.
        :type key: str
        :param value: Fact value string.
        :type value: str
        :return: Persisted fact record.
        :rtype: MemoryFact
        :raises ValueError: If category, key, or value is empty after stripping.

        **Usage example**::

            with MemoryStore(":memory:") as store:
                fact = store.remember("Workspace", "Projects_Dir", "/home/lane/code")
                assert fact.key == "projects_dir"
        """
        norm_cat = category.strip().lower()
        norm_key = key.strip().lower()
        norm_val = value.strip()
        if not norm_cat or not norm_key or not norm_val:
            raise ValueError("category, key, and value must be non-empty strings")

        now = time.time()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO memory_facts (category, key, value, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(category, key) DO UPDATE SET
                    value = excluded.value,
                    updated_at = excluded.updated_at
                """,
                (norm_cat, norm_key, norm_val, now, now),
            )
            row = self._conn.execute(
                "SELECT id, category, key, value, created_at, updated_at "
                "FROM memory_facts WHERE category = ? AND key = ?",
                (norm_cat, norm_key),
            ).fetchone()
            self._conn.commit()
            self._version += 1
        if row is None:
            raise RuntimeError(f"Failed to retrieve stored fact ({norm_cat!r}, {norm_key!r})")
        return self._row_to_fact(row)

    def recall(self, query: str = "", category: str = "", limit: int = 20) -> list[MemoryFact]:
        """Search facts by optional substring query and optional category.

        :param query: Case-insensitive substring matched across category, key, and value.
        :type query: str
        :param category: Optional category filter (case-normalized).
        :type category: str
        :param limit: Maximum number of facts returned.
        :type limit: int
        :return: Matching facts ordered by most recently updated first.
        :rtype: list[MemoryFact]
        :raises ValueError: If ``limit`` is less than 1.

        **Usage example**::

            with MemoryStore(":memory:") as store:
                store.remember("workspace", "projects_dir", "/tmp/work")
                hits = store.recall("projects", category="workspace", limit=5)
        """
        if isinstance(limit, bool) or limit < 1:
            raise ValueError(f"limit must be >= 1, got {limit!r}")

        norm_cat = category.strip().lower()
        norm_query = query.strip().lower()
        clauses: list[str] = []
        params: list[object] = []

        if norm_cat:
            clauses.append("category = ?")
            params.append(norm_cat)
        if norm_query:
            pattern = f"%{_escape_like(norm_query)}%"
            clauses.append(
                "(LOWER(category) LIKE ? ESCAPE '\\' OR LOWER(key) LIKE ? ESCAPE '\\' "
                "OR LOWER(value) LIKE ? ESCAPE '\\')"
            )
            params.extend([pattern, pattern, pattern])

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = (
            "SELECT id, category, key, value, created_at, updated_at "
            f"FROM memory_facts {where_sql} ORDER BY updated_at DESC, id DESC LIMIT ?"
        )
        params.append(limit)

        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        return [self._row_to_fact(row) for row in rows]

    def forget(self, key: str, category: str = "") -> int:
        """Delete facts matching a normalized key and optional category.

        :param key: Fact key to delete.
        :type key: str
        :param category: Optional category scope.
        :type category: str
        :return: Number of deleted rows.
        :rtype: int
        :raises ValueError: If ``key`` is empty after stripping.

        **Usage example**::

            with MemoryStore(":memory:") as store:
                store.remember("notes", "temp", "123")
                removed = store.forget("temp", category="notes")
                assert removed == 1
        """
        norm_key = key.strip().lower()
        norm_cat = category.strip().lower()
        if not norm_key:
            raise ValueError("key must be a non-empty string")

        with self._lock:
            if norm_cat:
                cursor = self._conn.execute(
                    "DELETE FROM memory_facts WHERE category = ? AND key = ?",
                    (norm_cat, norm_key),
                )
            else:
                cursor = self._conn.execute("DELETE FROM memory_facts WHERE key = ?", (norm_key,))
            self._conn.commit()
            deleted = int(cursor.rowcount)
            if deleted > 0:
                self._version += 1
        return deleted

    def list_all(self, category: str = "") -> list[MemoryFact]:
        """List all stored facts sorted by category and key.

        :param category: Optional category filter.
        :type category: str
        :return: Sorted list of stored facts.
        :rtype: list[MemoryFact]

        **Usage example**::

            with MemoryStore(":memory:") as store:
                store.remember("identity", "name", "Lane")
                assert len(store.list_all()) == 1
        """
        norm_cat = category.strip().lower()
        with self._lock:
            if norm_cat:
                rows = self._conn.execute(
                    "SELECT id, category, key, value, created_at, updated_at "
                    "FROM memory_facts WHERE category = ? ORDER BY category ASC, key ASC",
                    (norm_cat,),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT id, category, key, value, created_at, updated_at "
                    "FROM memory_facts ORDER BY category ASC, key ASC"
                ).fetchall()
        return [self._row_to_fact(row) for row in rows]

    def get_profile_summary(self, max_facts: int = 30) -> str:
        """Render a compact structured summary of the most recent facts.

        :param max_facts: Maximum number of facts to include.
        :type max_facts: int
        :return: Multiline bullet summary, or empty string when no facts exist.
        :rtype: str
        :raises ValueError: If ``max_facts`` is less than 1.

        **Usage example**::

            with MemoryStore(":memory:") as store:
                store.remember("identity", "name", "Lane")
                assert "Lane" in store.get_profile_summary()
        """
        facts = self.recall(limit=max_facts)
        if not facts:
            return ""
        ordered = sorted(facts, key=lambda item: (item.category, item.key))
        return "\n".join(f"- [{fact.category}] {fact.key}: {fact.value}" for fact in ordered)

    def close(self) -> None:
        """Close the underlying SQLite connection safely.

        :return: None.
        :rtype: None

        **Usage example**::

            store = MemoryStore(":memory:")
            store.close()
        """
        with self._lock:
            if not self._closed:
                self._conn.close()
                self._closed = True

    def __enter__(self) -> MemoryStore:
        """Enter the context manager returning this store.

        :return: Active memory store instance.
        :rtype: MemoryStore

        **Usage example**::

            with MemoryStore(":memory:") as store:
                assert store.version == 0
        """
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        """Exit the context manager and close the database connection.

        :param exc_type: Exception class if raised.
        :type exc_type: type[BaseException] | None
        :param exc_val: Exception instance if raised.
        :type exc_val: BaseException | None
        :param exc_tb: Traceback if raised.
        :type exc_tb: TracebackType | None
        :return: None.
        :rtype: None

        **Usage example**::

            with MemoryStore(":memory:") as store:
                store.remember("identity", "name", "Lane")
        """
        self.close()


class ConversationHistory:
    """Bounded SQLite-backed sliding window of user/assistant conversation turns.

    :param db_path: Path to SQLite database file or ``":memory:"``.
    :type db_path: Path | str
    :param max_messages: Maximum number of individual messages retained.
    :type max_messages: int

    **Usage example**::

        history = ConversationHistory(":memory:", max_messages=10)
        history.add_turn("Hello", "Ready.")
        print(history.get_messages())
        history.close()
    """

    def __init__(self, db_path: Path | str, max_messages: int = 30) -> None:
        """Initialize the conversation history table and sliding-window limit.

        :param db_path: Path to SQLite database file or ``":memory:"``.
        :type db_path: Path | str
        :param max_messages: Maximum number of messages kept in the window.
        :type max_messages: int
        :return: None.
        :rtype: None
        :raises ValueError: If ``max_messages`` is less than 1.

        **Usage example**::

            history = ConversationHistory(":memory:", max_messages=20)
            history.close()
        """
        if isinstance(max_messages, bool) or max_messages < 1:
            raise ValueError(f"max_messages must be >= 1, got {max_messages!r}")
        self._max_messages = max_messages
        self._lock = threading.RLock()
        self._conn = _connect_wal(db_path)
        self._closed = False
        with self._lock:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS conversation_messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at REAL NOT NULL
                )
                """
            )
            self._conn.commit()

    def add_turn(self, user: str, assistant: str) -> None:
        """Append a user/assistant turn and evict oldest entries beyond the window.

        :param user: User message text.
        :type user: str
        :param assistant: Assistant reply text.
        :type assistant: str
        :return: None.
        :rtype: None
        :raises ValueError: If either message is empty after stripping.

        **Usage example**::

            history = ConversationHistory(":memory:", max_messages=4)
            history.add_turn("Status?", "All systems nominal.")
            history.close()
        """
        user_text = user.strip()
        assistant_text = assistant.strip()
        if not user_text or not assistant_text:
            raise ValueError("Both user and assistant messages must be non-empty")

        now = time.time()
        with self._lock:
            self._conn.executemany(
                "INSERT INTO conversation_messages (role, content, created_at) VALUES (?, ?, ?)",
                [("user", user_text, now), ("assistant", assistant_text, now)],
            )
            self._conn.execute(
                """
                DELETE FROM conversation_messages
                WHERE id NOT IN (
                    SELECT id FROM conversation_messages ORDER BY id DESC LIMIT ?
                )
                """,
                (self._max_messages,),
            )
            self._conn.commit()

    def get_messages(self) -> list[dict[str, str]]:
        """Return all retained messages in chronological order.

        :return: List of ``{"role": ..., "content": ...}`` dictionaries.
        :rtype: list[dict[str, str]]

        **Usage example**::

            history = ConversationHistory(":memory:")
            history.add_turn("Ping", "Pong")
            assert history.get_messages()[-1]["content"] == "Pong"
            history.close()
        """
        with self._lock:
            rows = self._conn.execute("SELECT role, content FROM conversation_messages ORDER BY id ASC").fetchall()
        return [{"role": str(row["role"]), "content": str(row["content"])} for row in rows]

    def clear(self) -> None:
        """Remove all messages from the conversation history.

        :return: None.
        :rtype: None

        **Usage example**::

            history = ConversationHistory(":memory:")
            history.add_turn("Hi", "Hello")
            history.clear()
            assert len(history) == 0
            history.close()
        """
        with self._lock:
            self._conn.execute("DELETE FROM conversation_messages")
            self._conn.commit()

    def __len__(self) -> int:
        """Return the number of currently stored messages.

        :return: Message count.
        :rtype: int

        **Usage example**::

            history = ConversationHistory(":memory:")
            assert len(history) == 0
            history.close()
        """
        with self._lock:
            row = self._conn.execute("SELECT COUNT(*) AS cnt FROM conversation_messages").fetchone()
        return int(row["cnt"]) if row is not None else 0

    def close(self) -> None:
        """Close the underlying SQLite connection safely.

        :return: None.
        :rtype: None

        **Usage example**::

            history = ConversationHistory(":memory:")
            history.close()
        """
        with self._lock:
            if not self._closed:
                self._conn.close()
                self._closed = True

    def __enter__(self) -> ConversationHistory:
        """Enter the context manager returning this history instance.

        :return: Active conversation history instance.
        :rtype: ConversationHistory

        **Usage example**::

            with ConversationHistory(":memory:") as history:
                assert len(history) == 0
        """
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        """Exit the context manager and close the database connection.

        :param exc_type: Exception class if raised.
        :type exc_type: type[BaseException] | None
        :param exc_val: Exception instance if raised.
        :type exc_val: BaseException | None
        :param exc_tb: Traceback if raised.
        :type exc_tb: TracebackType | None
        :return: None.
        :rtype: None

        **Usage example**::

            with ConversationHistory(":memory:") as history:
                history.add_turn("Hi", "Ready")
        """
        self.close()
