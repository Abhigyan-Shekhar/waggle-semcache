from __future__ import annotations

import sqlite3
import struct
import threading
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ..models import CacheEntry
from ..serialization import dumps, loads

SCHEMA_VERSION = 1

SCHEMA = """
CREATE TABLE IF NOT EXISTS schema_metadata (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS cache_entries (
    id TEXT PRIMARY KEY,
    key TEXT NOT NULL,
    normalized_key TEXT NOT NULL,
    value_json TEXT NOT NULL,
    embedding BLOB NOT NULL,
    embedding_dim INTEGER NOT NULL,
    embedding_model TEXT NOT NULL,
    namespace TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    expires_at TEXT,
    context_hash TEXT,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    hit_count INTEGER NOT NULL DEFAULT 0,
    last_accessed_at TEXT,
    invalidated INTEGER NOT NULL DEFAULT 0,
    provider TEXT,
    model TEXT,
    entry_schema_version INTEGER NOT NULL DEFAULT 1
);
CREATE INDEX IF NOT EXISTS idx_entries_exact
    ON cache_entries(namespace, normalized_key, embedding_model, invalidated);
CREATE INDEX IF NOT EXISTS idx_entries_namespace
    ON cache_entries(namespace, embedding_model, invalidated);
CREATE INDEX IF NOT EXISTS idx_entries_expiry ON cache_entries(expires_at);
CREATE TABLE IF NOT EXISTS vector_index (
    entry_id TEXT PRIMARY KEY,
    embedding BLOB NOT NULL,
    embedding_dim INTEGER NOT NULL,
    embedding_model TEXT NOT NULL,
    namespace TEXT NOT NULL,
    FOREIGN KEY(entry_id) REFERENCES cache_entries(id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_vector_index_scope ON vector_index(namespace, embedding_model);
CREATE TABLE IF NOT EXISTS cache_metrics (
    id INTEGER PRIMARY KEY CHECK(id = 1),
    exact_hits INTEGER NOT NULL DEFAULT 0,
    semantic_hits INTEGER NOT NULL DEFAULT 0,
    misses INTEGER NOT NULL DEFAULT 0,
    lookup_count INTEGER NOT NULL DEFAULT 0,
    lookup_ms_total REAL NOT NULL DEFAULT 0
);
INSERT OR IGNORE INTO cache_metrics(id) VALUES (1);
"""


def _now() -> datetime:
    return datetime.now(UTC)


def _dt(value: str | None) -> datetime | None:
    return datetime.fromisoformat(value) if value else None


def _required_dt(value: str) -> datetime:
    return datetime.fromisoformat(value)


def _encode_vector(vector: list[float]) -> bytes:
    return struct.pack(f"<{len(vector)}f", *vector)


def _decode_vector(blob: bytes, dimension: int) -> list[float]:
    if len(blob) != dimension * 4:
        raise ValueError("Corrupt embedding blob: byte length does not match its dimension.")
    return list(struct.unpack(f"<{dimension}f", blob))


class SQLiteStorage:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path).expanduser().resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._write_lock = threading.RLock()
        with self.connect() as connection:
            connection.executescript(SCHEMA)
            row = connection.execute("SELECT value FROM schema_metadata WHERE key='schema_version'").fetchone()
            if row is not None and int(row[0]) > SCHEMA_VERSION:
                raise RuntimeError(f"Database schema {row[0]} is newer than supported schema {SCHEMA_VERSION}.")
            connection.execute(
                "INSERT OR REPLACE INTO schema_metadata(key, value) VALUES ('schema_version', ?)",
                (str(SCHEMA_VERSION),),
            )

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.path, timeout=30, isolation_level=None)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("PRAGMA synchronous=NORMAL")
        connection.execute("PRAGMA busy_timeout=30000")
        connection.execute("PRAGMA foreign_keys=ON")
        try:
            yield connection
        finally:
            connection.close()

    @staticmethod
    def _entry(row: sqlite3.Row) -> CacheEntry:
        return CacheEntry(
            id=row["id"],
            key=row["key"],
            normalized_key=row["normalized_key"],
            value=loads(row["value_json"]),
            embedding=_decode_vector(row["embedding"], row["embedding_dim"]),
            embedding_model=row["embedding_model"],
            namespace=row["namespace"],
            created_at=_required_dt(row["created_at"]),
            updated_at=_required_dt(row["updated_at"]),
            expires_at=_dt(row["expires_at"]),
            context_hash=row["context_hash"],
            metadata=loads(row["metadata_json"]),
            hit_count=row["hit_count"],
            last_accessed_at=_dt(row["last_accessed_at"]),
            invalidated=bool(row["invalidated"]),
            provider=row["provider"],
            model=row["model"],
            schema_version=row["entry_schema_version"],
        )

    def insert(self, entry: CacheEntry) -> None:
        with self._write_lock, self.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute(
                """INSERT INTO cache_entries VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    entry.id,
                    entry.key,
                    entry.normalized_key,
                    dumps(entry.value),
                    _encode_vector(entry.embedding),
                    len(entry.embedding),
                    entry.embedding_model,
                    entry.namespace,
                    entry.created_at.isoformat(),
                    entry.updated_at.isoformat(),
                    entry.expires_at.isoformat() if entry.expires_at else None,
                    entry.context_hash,
                    dumps(entry.metadata),
                    entry.hit_count,
                    entry.last_accessed_at.isoformat() if entry.last_accessed_at else None,
                    int(entry.invalidated),
                    entry.provider,
                    entry.model,
                    entry.schema_version,
                ),
            )
            connection.execute(
                "INSERT INTO vector_index(entry_id, embedding, embedding_dim, embedding_model, namespace) VALUES (?,?,?,?,?)",
                (
                    entry.id,
                    _encode_vector(entry.embedding),
                    len(entry.embedding),
                    entry.embedding_model,
                    entry.namespace,
                ),
            )
            connection.commit()

    def exact_candidates(self, normalized_key: str, namespace: str, embedding_model: str) -> list[CacheEntry]:
        with self.connect() as connection:
            rows = connection.execute(
                """SELECT * FROM cache_entries WHERE namespace=? AND normalized_key=?
                   AND embedding_model=? AND invalidated=0 ORDER BY created_at DESC""",
                (namespace, normalized_key, embedding_model),
            ).fetchall()
        return [self._entry(row) for row in rows]

    def semantic_candidates(self, namespace: str, embedding_model: str) -> list[CacheEntry]:
        with self.connect() as connection:
            rows = connection.execute(
                """SELECT e.* FROM vector_index AS v JOIN cache_entries AS e ON e.id=v.entry_id
                   WHERE v.namespace=? AND v.embedding_model=? AND e.invalidated=0""",
                (namespace, embedding_model),
            ).fetchall()
        return [self._entry(row) for row in rows]

    def record_hit(self, entry_id: str, match_type: str, latency_ms: float) -> None:
        column = "exact_hits" if match_type == "exact" else "semantic_hits"
        now = _now().isoformat()
        with self._write_lock, self.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute(
                "UPDATE cache_entries SET hit_count=hit_count+1, last_accessed_at=? WHERE id=?", (now, entry_id)
            )
            connection.execute(
                f"UPDATE cache_metrics SET {column}={column}+1, lookup_count=lookup_count+1, lookup_ms_total=lookup_ms_total+? WHERE id=1",
                (latency_ms,),
            )
            connection.commit()

    def record_miss(self, latency_ms: float) -> None:
        with self._write_lock, self.connect() as connection:
            connection.execute(
                "UPDATE cache_metrics SET misses=misses+1, lookup_count=lookup_count+1, lookup_ms_total=lookup_ms_total+? WHERE id=1",
                (latency_ms,),
            )

    def invalidate(
        self,
        *,
        entry_id: str | None = None,
        normalized_key: str | None = None,
        namespace: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> int:
        clauses = ["invalidated=0"]
        params: list[Any] = []
        if entry_id is not None:
            clauses.append("id=?")
            params.append(entry_id)
        if normalized_key is not None:
            clauses.append("normalized_key=?")
            params.append(normalized_key)
        if namespace is not None:
            clauses.append("namespace=?")
            params.append(namespace)
        with self._write_lock, self.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            rows = connection.execute(
                f"SELECT id, metadata_json FROM cache_entries WHERE {' AND '.join(clauses)}", params
            ).fetchall()
            ids = [
                row["id"]
                for row in rows
                if metadata is None or all(loads(row["metadata_json"]).get(k) == v for k, v in metadata.items())
            ]
            if ids:
                connection.executemany(
                    "UPDATE cache_entries SET invalidated=1, updated_at=? WHERE id=?",
                    [(_now().isoformat(), value) for value in ids],
                )
            connection.commit()
        return len(ids)

    def clear(self, namespace: str | None = None) -> int:
        with self._write_lock, self.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            if namespace is None:
                connection.execute("DELETE FROM vector_index")
                cursor = connection.execute("DELETE FROM cache_entries")
            else:
                connection.execute("DELETE FROM vector_index WHERE namespace=?", (namespace,))
                cursor = connection.execute("DELETE FROM cache_entries WHERE namespace=?", (namespace,))
            count = cursor.rowcount
            connection.commit()
        return count

    def clear_expired(self) -> int:
        with self._write_lock, self.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute(
                "DELETE FROM vector_index WHERE entry_id IN (SELECT id FROM cache_entries WHERE expires_at IS NOT NULL AND expires_at<=?)",
                (_now().isoformat(),),
            )
            cursor = connection.execute(
                "DELETE FROM cache_entries WHERE expires_at IS NOT NULL AND expires_at<=?", (_now().isoformat(),)
            )
            connection.commit()
            return cursor.rowcount

    def rebuild_vector_index(self, embedding_model: str | None = None) -> list[CacheEntry]:
        with self._write_lock, self.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            if embedding_model is None:
                connection.execute("DELETE FROM vector_index")
                rows = connection.execute("SELECT * FROM cache_entries").fetchall()
            else:
                connection.execute("DELETE FROM vector_index WHERE embedding_model=?", (embedding_model,))
                rows = connection.execute(
                    "SELECT * FROM cache_entries WHERE embedding_model=?", (embedding_model,)
                ).fetchall()
            connection.executemany(
                """INSERT INTO vector_index(entry_id, embedding, embedding_dim, embedding_model, namespace)
                   VALUES (?,?,?,?,?)""",
                [
                    (row["id"], row["embedding"], row["embedding_dim"], row["embedding_model"], row["namespace"])
                    for row in rows
                ],
            )
            connection.commit()
        return [self._entry(row) for row in rows]

    def index_status(self) -> dict[str, int]:
        with self.connect() as connection:
            entries = connection.execute("SELECT COUNT(*) FROM cache_entries").fetchone()[0]
            indexed = connection.execute("SELECT COUNT(*) FROM vector_index").fetchone()[0]
            missing = connection.execute(
                "SELECT COUNT(*) FROM cache_entries AS e LEFT JOIN vector_index AS v ON v.entry_id=e.id WHERE v.entry_id IS NULL"
            ).fetchone()[0]
        return {"entries": entries, "indexed": indexed, "missing": missing}

    def stats(self) -> dict[str, Any]:
        with self.connect() as connection:
            counts = connection.execute(
                """SELECT COUNT(*) entries, SUM(CASE WHEN expires_at IS NOT NULL AND expires_at<=? THEN 1 ELSE 0 END) expired_entries,
                   SUM(CASE WHEN invalidated=1 THEN 1 ELSE 0 END) invalidated_entries FROM cache_entries""",
                (_now().isoformat(),),
            ).fetchone()
            metrics = connection.execute("SELECT * FROM cache_metrics WHERE id=1").fetchone()
        lookups = metrics["lookup_count"]
        hits = metrics["exact_hits"] + metrics["semantic_hits"]
        return {
            "entries": counts["entries"],
            "exact_hits": metrics["exact_hits"],
            "semantic_hits": metrics["semantic_hits"],
            "misses": metrics["misses"],
            "hit_rate": hits / lookups if lookups else 0.0,
            "avg_lookup_ms": metrics["lookup_ms_total"] / lookups if lookups else 0.0,
            "expired_entries": counts["expired_entries"] or 0,
            "invalidated_entries": counts["invalidated_entries"] or 0,
            "estimated_calls_avoided": hits,
        }

    def namespaces(self) -> list[str]:
        with self.connect() as connection:
            return [
                row[0] for row in connection.execute("SELECT DISTINCT namespace FROM cache_entries ORDER BY namespace")
            ]

    def integrity(self) -> str:
        with self.connect() as connection:
            return str(connection.execute("PRAGMA integrity_check").fetchone()[0])
