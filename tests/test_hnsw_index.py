from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("hnswlib")

from conftest import DeterministicEmbeddings

from semcache import SemanticCache


def make_cache(path: Path) -> SemanticCache:
    return SemanticCache(
        path,
        embedding_provider=DeterministicEmbeddings(),
        similarity_threshold=0.65,
        index_backend="hnsw",
    )


def test_hnsw_semantic_hit_persists_across_reopen(tmp_path):
    path = tmp_path / "cache.db"
    cache = make_cache(path)
    cache.set_many([("Explain binary search", "answer"), ("unrelated request", "other")], namespace="docs")
    result = cache.get("How binary search works", namespace="docs")
    assert result.hit and result.match_type == "semantic" and result.value == "answer"

    reopened = make_cache(path)
    persisted = reopened.get("How binary search works", namespace="docs")
    assert persisted.hit and persisted.value == "answer"
    assert list(Path(f"{path}.hnsw").glob("*.bin"))


def test_hnsw_corruption_rebuilds_from_sqlite(tmp_path):
    path = tmp_path / "cache.db"
    cache = make_cache(path)
    cache.set("Explain binary search", "answer", namespace="docs")
    assert cache.get("How binary search works", namespace="docs").hit
    binary = next(Path(f"{path}.hnsw").glob("*.bin"))
    binary.write_bytes(b"corrupt")

    reopened = make_cache(path)
    result = reopened.get("How binary search works", namespace="docs")
    assert result.hit and result.value == "answer"
    assert binary.stat().st_size > len(b"corrupt")


def test_hnsw_generation_rebuilds_after_invalidation(tmp_path):
    path = tmp_path / "cache.db"
    cache = make_cache(path)
    entry = cache.set("Explain binary search", "answer", namespace="docs")
    assert cache.get("How binary search works", namespace="docs").hit
    assert cache.invalidate(entry_id=entry.id) == 1
    assert not cache.get("How binary search works", namespace="docs").hit


def test_hnsw_namespaces_remain_isolated(tmp_path):
    cache = make_cache(tmp_path / "cache.db")
    cache.set("Explain binary search", "private", namespace="private")
    assert not cache.get("How binary search works", namespace="public").hit


def test_hnsw_empty_scope_rebuild_removes_sidecars(tmp_path):
    path = tmp_path / "cache.db"
    cache = make_cache(path)
    cache.set("Explain binary search", "answer", namespace="docs")
    assert list(Path(f"{path}.hnsw").glob("*.bin"))
    cache.clear(namespace="docs")
    assert cache.rebuild_index(namespace="docs")["entries"] == 0
    assert not list(Path(f"{path}.hnsw").glob("*.bin"))


def test_hnsw_status_reports_stale_generation(tmp_path):
    cache = make_cache(tmp_path / "cache.db")
    entry = cache.set("Explain binary search", "answer", namespace="docs")
    assert cache.index.status() == {"scopes": 1, "stale": 0, "corrupt": 0}
    cache.invalidate(entry_id=entry.id)
    assert cache.index.status()["stale"] == 1


def test_hnsw_detects_another_cache_instances_write(tmp_path):
    path = tmp_path / "cache.db"
    first = make_cache(path)
    first.set("Explain binary search", "old", namespace="docs")
    assert first.get("How binary search works", namespace="docs").hit

    second = make_cache(path)
    second.set("Explain gradient descent", "new", namespace="docs")

    result = first.get("How gradient descent works", namespace="docs")
    assert result.hit and result.value == "new"


def test_hnsw_sidecar_failure_does_not_undo_durable_write(tmp_path, monkeypatch):
    cache = make_cache(tmp_path / "cache.db")

    def fail(_entries):
        raise OSError("sidecar unavailable")

    monkeypatch.setattr(cache.index, "add", fail)
    with pytest.warns(RuntimeWarning, match="committed to SQLite"):
        entry = cache.set("durable", {"ok": True})
    assert cache.storage.entries_by_ids([entry.id])[0].value == {"ok": True}
