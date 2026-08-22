import sqlite3

import pytest

from semcache import CacheCapacityError, SemanticCache


def test_lru_eviction_respects_recent_hits(tmp_path):
    cache = SemanticCache(tmp_path / "lru.db", max_entries=2, eviction="lru")
    cache.set("first", 1)
    cache.set("second", 2)
    assert cache.get("first").hit

    cache.set("third", 3)

    assert cache.get("first").hit
    assert not cache.get("second").hit
    assert cache.get("third").hit
    assert cache.stats()["entries"] == 2
    assert cache.stats()["evictions"] == 1


def test_fifo_eviction_ignores_recent_hits(tmp_path):
    cache = SemanticCache(tmp_path / "fifo.db", max_entries=2, eviction="fifo")
    cache.set("first", 1)
    cache.set("second", 2)
    assert cache.get("first").hit

    cache.set("third", 3)

    assert not cache.get("first").hit
    assert cache.get("second").hit


def test_expired_and_invalidated_entries_are_purged_before_live_eviction(tmp_path):
    cache = SemanticCache(tmp_path / "purge.db", max_entries=2)
    expired = cache.set("expired", 1, ttl=0)
    invalidated = cache.set("invalidated", 2)
    cache.invalidate(entry_id=invalidated.id)

    cache.set_many([("first", 3), ("second", 4)])

    assert cache.stats()["entries"] == 2
    assert cache.stats()["evictions"] == 0
    assert cache.storage.entries_by_ids([expired.id, invalidated.id]) == []


def test_oversized_atomic_batch_is_rejected_without_mutation(tmp_path):
    cache = SemanticCache(tmp_path / "capacity.db", max_entries=2)
    cache.set("existing", 1)

    with pytest.raises(CacheCapacityError, match="max_entries"):
        cache.set_many([("one", 1), ("two", 2), ("three", 3)])

    assert cache.get("existing").hit
    assert cache.stats()["entries"] == 1


def test_size_budget_is_logical_and_vacuum_is_explicit(tmp_path):
    cache = SemanticCache(tmp_path / "size.db", max_size_mb=0.001)
    cache.set("small", "x" * 100)
    cache.set("newer", "y" * 600)

    stats = cache.stats()
    assert stats["storage_bytes"] <= stats["max_size_bytes"]
    assert stats["evictions"] >= 1
    assert cache.vacuum() == cache.storage.path.stat().st_size


def test_schema_v3_migrates_entry_sizes_and_eviction_metrics(tmp_path):
    path = tmp_path / "migration.db"
    cache = SemanticCache(path)
    cache.set("existing", "value")
    with sqlite3.connect(path) as connection:
        connection.execute("UPDATE schema_metadata SET value='3' WHERE key='schema_version'")
        connection.execute("UPDATE cache_entries SET entry_size_bytes=0")

    reopened = SemanticCache(path, max_entries=1)
    reopened.set("new", "value")

    assert reopened.stats()["entries"] == 1
