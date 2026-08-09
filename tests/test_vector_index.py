def test_rebuild_index(cache):
    cache.set("a", 1)
    cache.set("b", 2)
    result = cache.rebuild_index()
    assert result == {"entries": 2, "dimensions": 128}
    assert cache.storage.index_status() == {"entries": 2, "indexed": 2, "missing": 0}


def test_missing_index_is_rebuildable(cache):
    cache.set("a", 1)
    with cache.storage.connect() as connection:
        connection.execute("DELETE FROM vector_index")
    assert cache.storage.index_status()["missing"] == 1
    cache.rebuild_index()
    assert cache.storage.index_status()["missing"] == 0
