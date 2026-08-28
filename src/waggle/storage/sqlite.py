from __future__ import annotations

import sqlite3
import struct
import threading
import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ..exceptions import CacheCapacityError
from ..models import CacheEntry
from ..serialization import dumps, loads

SCHEMA_VERSION = 5
_EXACT_ONLY_MODEL = "__waggle_exact_only__"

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
    invariant_hash TEXT,
    context_json TEXT,
    invariant_json TEXT,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    hit_count INTEGER NOT NULL DEFAULT 0,
    last_accessed_at TEXT,
    invalidated INTEGER NOT NULL DEFAULT 0,
    provider TEXT,
    model TEXT,
    entry_schema_version INTEGER NOT NULL DEFAULT 1,
    entry_size_bytes INTEGER NOT NULL DEFAULT 0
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
CREATE TABLE IF NOT EXISTS index_generations (
    namespace TEXT NOT NULL,
    embedding_model TEXT NOT NULL,
    generation INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY(namespace, embedding_model)
);
CREATE TABLE IF NOT EXISTS cache_metrics (
    id INTEGER PRIMARY KEY CHECK(id = 1),
    exact_hits INTEGER NOT NULL DEFAULT 0,
    semantic_hits INTEGER NOT NULL DEFAULT 0,
    misses INTEGER NOT NULL DEFAULT 0,
    lookup_count INTEGER NOT NULL DEFAULT 0,
    lookup_ms_total REAL NOT NULL DEFAULT 0,
    evictions INTEGER NOT NULL DEFAULT 0
);
INSERT OR IGNORE INTO cache_metrics(id) VALUES (1);
CREATE TABLE IF NOT EXISTS cache_leases (
    key_hash TEXT PRIMARY KEY,
    owner_id TEXT NOT NULL,
    expires_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_cache_leases_expiry ON cache_leases(expires_at);
CREATE TABLE IF NOT EXISTS cache_audit (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    namespace TEXT NOT NULL,
    query_key TEXT NOT NULL,
    match_type TEXT NOT NULL,
    hit INTEGER NOT NULL,
    entry_id TEXT,
    similarity REAL,
    reason TEXT,
    context_hash TEXT,
    invariant_hash TEXT,
    query_context_json TEXT,
    stored_context_json TEXT,
    stored_invariants_json TEXT,
    candidate_summary_json TEXT NOT NULL DEFAULT '[]'
);
CREATE INDEX IF NOT EXISTS idx_cache_audit_created ON cache_audit(created_at);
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
    def __init__(
        self,
        path: str | Path,
        *,
        max_entries: int | None = None,
        max_size_bytes: int | None = None,
        eviction: str = "lru",
    ) -> None:
        self.path = Path(path).expanduser().resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.max_entries = max_entries
        self.max_size_bytes = max_size_bytes
        self.eviction = eviction
        self._write_lock = threading.RLock()
        last_error: sqlite3.OperationalError | None = None
        for _attempt in range(40):
            try:
                with self.connect() as connection:
                    connection.executescript(SCHEMA)
                    row = connection.execute("SELECT value FROM schema_metadata WHERE key='schema_version'").fetchone()
                    if row is not None and int(row[0]) > SCHEMA_VERSION:
                        raise RuntimeError(
                            f"Database schema {row[0]} is newer than supported schema {SCHEMA_VERSION}."
                        )
                    columns = {column[1] for column in connection.execute("PRAGMA table_info(cache_entries)")}
                    if "invariant_hash" not in columns:
                        connection.execute("ALTER TABLE cache_entries ADD COLUMN invariant_hash TEXT")
                    if "entry_size_bytes" not in columns:
                        connection.execute(
                            "ALTER TABLE cache_entries ADD COLUMN entry_size_bytes INTEGER NOT NULL DEFAULT 0"
                        )
                        connection.execute(
                            """UPDATE cache_entries SET entry_size_bytes =
                               length(CAST(id AS BLOB)) + length(CAST(key AS BLOB)) +
                               length(CAST(normalized_key AS BLOB)) + length(CAST(value_json AS BLOB)) +
                               length(embedding) * 2 + length(CAST(embedding_model AS BLOB)) * 2 +
                               length(CAST(namespace AS BLOB)) * 2 + length(CAST(metadata_json AS BLOB)) + 64"""
                        )
                    if "context_json" not in columns:
                        connection.execute("ALTER TABLE cache_entries ADD COLUMN context_json TEXT")
                    if "invariant_json" not in columns:
                        connection.execute("ALTER TABLE cache_entries ADD COLUMN invariant_json TEXT")
                    metric_columns = {column[1] for column in connection.execute("PRAGMA table_info(cache_metrics)")}
                    if "evictions" not in metric_columns:
                        connection.execute("ALTER TABLE cache_metrics ADD COLUMN evictions INTEGER NOT NULL DEFAULT 0")
                    connection.execute(
                        "INSERT OR REPLACE INTO schema_metadata(key, value) VALUES ('schema_version', ?)",
                        (str(SCHEMA_VERSION),),
                    )
                last_error = None
                break
            except sqlite3.OperationalError as exc:
                last_error = exc
                if "locked" not in str(exc).lower():
                    raise
                time.sleep(0.05)
        if last_error is not None:
            raise last_error

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        connection: sqlite3.Connection | None = None
        last_error: sqlite3.OperationalError | None = None
        for _attempt in range(40):
            try:
                connection = sqlite3.connect(self.path, timeout=30, isolation_level=None)
                connection.row_factory = sqlite3.Row
                connection.execute("PRAGMA busy_timeout=30000")
                connection.execute("PRAGMA journal_mode=WAL")
                connection.execute("PRAGMA synchronous=NORMAL")
                connection.execute("PRAGMA foreign_keys=ON")
                last_error = None
                break
            except sqlite3.OperationalError as exc:
                last_error = exc
                if connection is not None:
                    connection.close()
                    connection = None
                if "locked" not in str(exc).lower():
                    raise
                time.sleep(0.05)
        if connection is None:
            raise last_error if last_error is not None else sqlite3.OperationalError("database is locked")
        try:
            yield connection
        finally:
            connection.close()

    @staticmethod
    def _row_loaded(row: sqlite3.Row, column: str) -> Any | None:
        try:
            raw = row[column]
        except (IndexError, KeyError):
            return None
        return loads(raw) if raw else None

    @staticmethod
    def _entry(row: sqlite3.Row) -> CacheEntry:
        embedding_dim = int(row["embedding_dim"])
        exact_only = embedding_dim == 0 and row["embedding_model"] == _EXACT_ONLY_MODEL
        return CacheEntry(
            id=row["id"],
            key=row["key"],
            normalized_key=row["normalized_key"],
            value=loads(row["value_json"]),
            embedding=None if exact_only else _decode_vector(row["embedding"], embedding_dim),
            embedding_model=None if exact_only else row["embedding_model"],
            namespace=row["namespace"],
            created_at=_required_dt(row["created_at"]),
            updated_at=_required_dt(row["updated_at"]),
            expires_at=_dt(row["expires_at"]),
            context_hash=row["context_hash"],
            invariant_hash=row["invariant_hash"],
            metadata=loads(row["metadata_json"]),
            hit_count=row["hit_count"],
            last_accessed_at=_dt(row["last_accessed_at"]),
            invalidated=bool(row["invalidated"]),
            provider=row["provider"],
            model=row["model"],
            schema_version=row["entry_schema_version"],
            stored_context=SQLiteStorage._row_loaded(row, "context_json"),
            stored_invariants=SQLiteStorage._row_loaded(row, "invariant_json"),
        )

    def insert(self, entry: CacheEntry) -> None:
        self.insert_many([entry])

    @staticmethod
    def _stored_size(value: Any) -> int:
        if value is None:
            return 0
        if isinstance(value, bytes):
            return len(value)
        if isinstance(value, str):
            return len(value.encode("utf-8"))
        return 8

    @staticmethod
    def _entry_values(entry: CacheEntry) -> tuple[Any, ...]:
        vector = entry.embedding or []
        vector_blob = _encode_vector(vector)
        values = (
            entry.id,
            entry.key,
            entry.normalized_key,
            dumps(entry.value),
            vector_blob,
            len(vector),
            entry.embedding_model or _EXACT_ONLY_MODEL,
            entry.namespace,
            entry.created_at.isoformat(),
            entry.updated_at.isoformat(),
            entry.expires_at.isoformat() if entry.expires_at else None,
            entry.context_hash,
            entry.invariant_hash,
            dumps(entry.stored_context) if entry.stored_context is not None else None,
            dumps(entry.stored_invariants) if entry.stored_invariants is not None else None,
            dumps(entry.metadata),
            entry.hit_count,
            entry.last_accessed_at.isoformat() if entry.last_accessed_at else None,
            int(entry.invalidated),
            entry.provider,
            entry.model,
            entry.schema_version,
        )
        vector_copy = (
            entry.id,
            vector_blob,
            len(vector),
            entry.embedding_model or _EXACT_ONLY_MODEL,
            entry.namespace,
        ) if vector else ()
        size = sum(SQLiteStorage._stored_size(value) for value in (*values, *vector_copy))
        return (*values, size)

    @staticmethod
    def _vector_values(entry: CacheEntry) -> tuple[Any, ...]:
        if entry.embedding is None or entry.embedding_model is None:
            raise ValueError("Exact-only cache entries cannot be added to the vector index.")
        return (
            entry.id,
            _encode_vector(entry.embedding),
            len(entry.embedding),
            entry.embedding_model,
            entry.namespace,
        )

    @staticmethod
    def _bump_generations(connection: sqlite3.Connection, scopes: set[tuple[str, str]]) -> None:
        connection.executemany(
            """INSERT INTO index_generations(namespace, embedding_model, generation) VALUES (?, ?, 1)
               ON CONFLICT(namespace, embedding_model)
               DO UPDATE SET generation=generation+1""",
            sorted(scopes),
        )

    @staticmethod
    def _delete_ids(connection: sqlite3.Connection, rows: list[sqlite3.Row]) -> int:
        if not rows:
            return 0
        connection.executemany("DELETE FROM cache_entries WHERE id=?", [(row["id"],) for row in rows])
        scopes = {
            (row["namespace"], row["embedding_model"])
            for row in rows
            if int(row["embedding_dim"]) > 0
        }
        SQLiteStorage._bump_generations(connection, scopes)
        return len(rows)

    def _enforce_capacity(
        self,
        connection: sqlite3.Connection,
        *,
        protected_ids: set[str],
    ) -> int:
        totals = connection.execute(
            "SELECT COUNT(*) AS entries, COALESCE(SUM(entry_size_bytes), 0) AS size FROM cache_entries"
        ).fetchone()
        over_entries = max(0, int(totals["entries"]) - self.max_entries) if self.max_entries is not None else 0
        over_size = max(0, int(totals["size"]) - self.max_size_bytes) if self.max_size_bytes is not None else 0
        if not over_entries and not over_size:
            return 0
        order = "created_at ASC, id ASC" if self.eviction == "fifo" else (
            "COALESCE(last_accessed_at, created_at) ASC, created_at ASC, id ASC"
        )
        candidates = connection.execute(
            f"""SELECT id, namespace, embedding_model, embedding_dim, entry_size_bytes
                FROM cache_entries ORDER BY {order}"""
        ).fetchall()
        selected: list[sqlite3.Row] = []
        reclaimed = 0
        for row in candidates:
            if row["id"] in protected_ids:
                continue
            selected.append(row)
            reclaimed += int(row["entry_size_bytes"])
            if len(selected) >= over_entries and reclaimed >= over_size:
                break
        if len(selected) < over_entries or reclaimed < over_size:
            raise CacheCapacityError("The atomic cache batch cannot fit within the configured storage budget.")
        return self._delete_ids(connection, selected)

    def insert_many(self, entries: list[CacheEntry]) -> None:
        if not entries:
            return
        entry_values = [self._entry_values(entry) for entry in entries]
        batch_size = sum(int(values[-1]) for values in entry_values)
        if self.max_entries is not None and len(entries) > self.max_entries:
            raise CacheCapacityError(
                f"The batch has {len(entries)} entries but max_entries is {self.max_entries}."
            )
        if self.max_size_bytes is not None and batch_size > self.max_size_bytes:
            raise CacheCapacityError(
                f"The batch needs {batch_size} logical bytes but the cache budget is {self.max_size_bytes}."
            )
        semantic_entries = [
            entry for entry in entries if entry.embedding is not None and entry.embedding_model is not None
        ]
        vector_values = [self._vector_values(entry) for entry in semantic_entries]
        scopes = {
            (entry.namespace, entry.embedding_model)
            for entry in semantic_entries
            if entry.embedding_model is not None
        }
        with self._write_lock, self.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            now = _now().isoformat()
            obsolete = connection.execute(
                """SELECT id, namespace, embedding_model, embedding_dim FROM cache_entries
                   WHERE invalidated=1 OR (expires_at IS NOT NULL AND expires_at<=?)""",
                (now,),
            ).fetchall()
            self._delete_ids(connection, obsolete)
            connection.executemany(
                """INSERT INTO cache_entries (
                       id, key, normalized_key, value_json, embedding, embedding_dim,
                       embedding_model, namespace, created_at, updated_at, expires_at,
                       context_hash, invariant_hash, context_json, invariant_json, metadata_json, hit_count,
                       last_accessed_at, invalidated, provider, model, entry_schema_version,
                       entry_size_bytes
                   ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                entry_values,
            )
            if vector_values:
                connection.executemany(
                    "INSERT INTO vector_index(entry_id, embedding, embedding_dim, embedding_model, namespace) VALUES (?,?,?,?,?)",
                    vector_values,
                )
                self._bump_generations(connection, scopes)
            evicted = self._enforce_capacity(connection, protected_ids={entry.id for entry in entries})
            if evicted:
                connection.execute("UPDATE cache_metrics SET evictions=evictions+? WHERE id=1", (evicted,))
            connection.commit()

    def try_acquire_lease(self, key_hash: str, owner_id: str, ttl_seconds: float) -> bool:
        with self._write_lock, self.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            now = time.time()
            expires_at = now + ttl_seconds
            connection.execute("DELETE FROM cache_leases WHERE expires_at<=? AND key_hash<>?", (now, key_hash))
            cursor = connection.execute(
                """INSERT INTO cache_leases(key_hash, owner_id, expires_at) VALUES (?, ?, ?)
                   ON CONFLICT(key_hash) DO UPDATE SET owner_id=excluded.owner_id, expires_at=excluded.expires_at
                   WHERE cache_leases.expires_at<=? OR cache_leases.owner_id=excluded.owner_id""",
                (key_hash, owner_id, expires_at, now),
            )
            connection.commit()
            return cursor.rowcount == 1

    def renew_lease(self, key_hash: str, owner_id: str, ttl_seconds: float) -> bool:
        with self._write_lock, self.connect() as connection:
            cursor = connection.execute(
                "UPDATE cache_leases SET expires_at=? WHERE key_hash=? AND owner_id=?",
                (time.time() + ttl_seconds, key_hash, owner_id),
            )
            return cursor.rowcount == 1

    def release_lease(self, key_hash: str, owner_id: str) -> None:
        with self._write_lock, self.connect() as connection:
            connection.execute("DELETE FROM cache_leases WHERE key_hash=? AND owner_id=?", (key_hash, owner_id))

    def clear_expired_leases(self) -> int:
        with self._write_lock, self.connect() as connection:
            cursor = connection.execute("DELETE FROM cache_leases WHERE expires_at<=?", (time.time(),))
            return cursor.rowcount

    def exact_candidates(self, normalized_key: str, namespace: str) -> list[CacheEntry]:
        with self.connect() as connection:
            rows = connection.execute(
                """SELECT * FROM cache_entries WHERE namespace=? AND normalized_key=?
                   AND invalidated=0 ORDER BY created_at DESC""",
                (namespace, normalized_key),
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

    def semantic_candidate_count(self, namespace: str, embedding_model: str) -> int:
        with self.connect() as connection:
            row = connection.execute(
                "SELECT COUNT(*) FROM vector_index WHERE namespace=? AND embedding_model=?",
                (namespace, embedding_model),
            ).fetchone()
        return int(row[0])

    def entries_by_ids(self, entry_ids: list[str]) -> list[CacheEntry]:
        if not entry_ids:
            return []
        placeholders = ",".join("?" for _ in entry_ids)
        with self.connect() as connection:
            rows = connection.execute(
                f"SELECT * FROM cache_entries WHERE id IN ({placeholders}) AND invalidated=0", entry_ids
            ).fetchall()
        by_id = {row["id"]: self._entry(row) for row in rows}
        return [by_id[entry_id] for entry_id in entry_ids if entry_id in by_id]

    def index_generation(self, namespace: str, embedding_model: str) -> int:
        with self.connect() as connection:
            row = connection.execute(
                "SELECT generation FROM index_generations WHERE namespace=? AND embedding_model=?",
                (namespace, embedding_model),
            ).fetchone()
        return int(row[0]) if row else 0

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
                f"SELECT id, namespace, embedding_model, metadata_json FROM cache_entries WHERE {' AND '.join(clauses)}",
                params,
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
                selected = set(ids)
                self._bump_generations(
                    connection,
                    {(row["namespace"], row["embedding_model"]) for row in rows if row["id"] in selected},
                )
            connection.commit()
        return len(ids)

    def clear(self, namespace: str | None = None) -> int:
        with self._write_lock, self.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            if namespace is None:
                scope_rows = connection.execute(
                    "SELECT DISTINCT namespace, embedding_model FROM cache_entries"
                ).fetchall()
            else:
                scope_rows = connection.execute(
                    "SELECT DISTINCT namespace, embedding_model FROM cache_entries WHERE namespace=?", (namespace,)
                ).fetchall()
            scopes = {(row["namespace"], row["embedding_model"]) for row in scope_rows}
            if namespace is None:
                connection.execute("DELETE FROM vector_index")
                cursor = connection.execute("DELETE FROM cache_entries")
            else:
                connection.execute("DELETE FROM vector_index WHERE namespace=?", (namespace,))
                cursor = connection.execute("DELETE FROM cache_entries WHERE namespace=?", (namespace,))
            count = cursor.rowcount
            self._bump_generations(connection, scopes)
            connection.commit()
        return count

    def clear_expired(self) -> int:
        with self._write_lock, self.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            now = _now().isoformat()
            scope_rows = connection.execute(
                """SELECT DISTINCT namespace, embedding_model FROM cache_entries
                   WHERE expires_at IS NOT NULL AND expires_at<=?""",
                (now,),
            ).fetchall()
            connection.execute(
                "DELETE FROM vector_index WHERE entry_id IN (SELECT id FROM cache_entries WHERE expires_at IS NOT NULL AND expires_at<=?)",
                (now,),
            )
            cursor = connection.execute(
                "DELETE FROM cache_entries WHERE expires_at IS NOT NULL AND expires_at<=?", (now,)
            )
            self._bump_generations(connection, {(row["namespace"], row["embedding_model"]) for row in scope_rows})
            connection.commit()
            return cursor.rowcount

    def rebuild_vector_index(self, embedding_model: str | None = None) -> list[CacheEntry]:
        with self._write_lock, self.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            if embedding_model is None:
                connection.execute("DELETE FROM vector_index")
                rows = connection.execute("SELECT * FROM cache_entries WHERE embedding_dim>0").fetchall()
            else:
                connection.execute("DELETE FROM vector_index WHERE embedding_model=?", (embedding_model,))
                rows = connection.execute(
                    "SELECT * FROM cache_entries WHERE embedding_model=? AND embedding_dim>0", (embedding_model,)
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
                """SELECT COUNT(*) FROM cache_entries AS e LEFT JOIN vector_index AS v ON v.entry_id=e.id
                   WHERE e.embedding_dim>0 AND v.entry_id IS NULL"""
            ).fetchone()[0]
        return {"entries": entries, "indexed": indexed, "missing": missing}

    def stats(self) -> dict[str, Any]:
        with self.connect() as connection:
            counts = connection.execute(
                """SELECT COUNT(*) entries, SUM(CASE WHEN expires_at IS NOT NULL AND expires_at<=? THEN 1 ELSE 0 END) expired_entries,
                   SUM(CASE WHEN invalidated=1 THEN 1 ELSE 0 END) invalidated_entries,
                   COALESCE(SUM(entry_size_bytes), 0) storage_bytes FROM cache_entries""",
                (_now().isoformat(),),
            ).fetchone()
            metrics = connection.execute("SELECT * FROM cache_metrics WHERE id=1").fetchone()
            audit_entries = connection.execute("SELECT COUNT(*) FROM cache_audit").fetchone()[0]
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
            "storage_bytes": counts["storage_bytes"],
            "max_entries": self.max_entries,
            "max_size_bytes": self.max_size_bytes,
            "eviction": self.eviction if self.max_entries is not None or self.max_size_bytes is not None else None,
            "evictions": metrics["evictions"],
            "estimated_calls_avoided": hits,
            "audit_entries": audit_entries,
        }

    def get_entry(self, entry_id: str) -> CacheEntry | None:
        with self.connect() as connection:
            row = connection.execute("SELECT * FROM cache_entries WHERE id=?", (entry_id,)).fetchone()
        return self._entry(row) if row is not None else None

    def record_audit(
        self,
        *,
        namespace: str,
        query_key: str,
        match_type: str,
        hit: bool,
        entry_id: str | None,
        similarity: float | None,
        reason: str | None,
        context_hash: str | None,
        invariant_hash: str | None,
        query_context: Mapping[str, Any] | None,
        stored_context: Mapping[str, Any] | None,
        stored_invariants: Mapping[str, Any] | None,
        candidates: list[dict[str, Any]],
        max_rows: int | None,
    ) -> None:
        with self._write_lock, self.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute(
                """INSERT INTO cache_audit (
                       created_at, namespace, query_key, match_type, hit, entry_id, similarity, reason,
                       context_hash, invariant_hash, query_context_json, stored_context_json,
                       stored_invariants_json, candidate_summary_json
                   ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    _now().isoformat(),
                    namespace,
                    query_key,
                    match_type,
                    int(hit),
                    entry_id,
                    similarity,
                    reason,
                    context_hash,
                    invariant_hash,
                    dumps(dict(query_context)) if query_context is not None else None,
                    dumps(dict(stored_context)) if stored_context is not None else None,
                    dumps(dict(stored_invariants)) if stored_invariants is not None else None,
                    dumps(candidates),
                ),
            )
            if max_rows is not None:
                if max_rows < 1:
                    raise ValueError("audit_max_rows must be at least 1 or None.")
                overflow = connection.execute("SELECT COUNT(*) FROM cache_audit").fetchone()[0] - max_rows
                if overflow > 0:
                    connection.execute(
                        "DELETE FROM cache_audit WHERE id IN (SELECT id FROM cache_audit ORDER BY id ASC LIMIT ?)",
                        (overflow,),
                    )
            connection.commit()

    def list_audit(self, *, limit: int = 100) -> list[dict[str, Any]]:
        if limit < 1:
            raise ValueError("limit must be at least 1.")
        with self.connect() as connection:
            rows = connection.execute(
                """SELECT created_at, namespace, query_key, match_type, hit, entry_id, similarity, reason,
                          context_hash, invariant_hash, query_context_json, stored_context_json,
                          stored_invariants_json, candidate_summary_json
                   FROM cache_audit ORDER BY id DESC LIMIT ?""",
                (limit,),
            ).fetchall()
        return [
            {
                "created_at": row["created_at"],
                "namespace": row["namespace"],
                "query_key": row["query_key"],
                "match_type": row["match_type"],
                "hit": bool(row["hit"]),
                "entry_id": row["entry_id"],
                "similarity": row["similarity"],
                "reason": row["reason"],
                "context_hash": row["context_hash"],
                "invariant_hash": row["invariant_hash"],
                "query_context": loads(row["query_context_json"]) if row["query_context_json"] else None,
                "stored_context": loads(row["stored_context_json"]) if row["stored_context_json"] else None,
                "stored_invariants": loads(row["stored_invariants_json"]) if row["stored_invariants_json"] else None,
                "candidates": loads(row["candidate_summary_json"]),
            }
            for row in rows
        ]

    def clear_audit(self) -> int:
        with self._write_lock, self.connect() as connection:
            cursor = connection.execute("DELETE FROM cache_audit")
            return cursor.rowcount

    def vacuum(self) -> int:
        """Reclaim free SQLite pages and return the resulting database file size."""
        with self._write_lock, self.connect() as connection:
            connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            connection.execute("VACUUM")
        return self.path.stat().st_size

    def namespaces(self) -> list[str]:
        with self.connect() as connection:
            return [
                row[0] for row in connection.execute("SELECT DISTINCT namespace FROM cache_entries ORDER BY namespace")
            ]

    def integrity(self) -> str:
        with self.connect() as connection:
            return str(connection.execute("PRAGMA integrity_check").fetchone()[0])
