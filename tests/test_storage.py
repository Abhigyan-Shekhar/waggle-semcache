def test_persistence(tmp_path):
    from conftest import DeterministicEmbeddings

    from semcache import SemanticCache

    path = tmp_path / "persistent.db"
    SemanticCache(path, embedding_provider=DeterministicEmbeddings()).set("x", {"ok": True})
    reopened = SemanticCache(path, embedding_provider=DeterministicEmbeddings())
    assert reopened.get("x").value == {"ok": True}
    assert reopened.storage.integrity() == "ok"


def test_stats(cache):
    cache.set("x", 1)
    cache.get("x")
    cache.get("y", semantic=False)
    stats = cache.stats()
    assert stats["exact_hits"] == 1 and stats["misses"] == 1
    assert stats["estimated_calls_avoided"] == 1
