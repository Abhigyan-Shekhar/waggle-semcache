def test_invalidate_by_id_and_key(cache):
    entry = cache.set("one", 1)
    assert cache.invalidate(entry_id=entry.id) == 1
    assert not cache.get("one").hit
    cache.set("two", 2, namespace="n")
    assert cache.invalidate(key="two", namespace="n") == 1
    assert not cache.get("two", namespace="n").hit


def test_invalidate_where(cache):
    cache.set("a", 1, metadata={"version": "old"})
    cache.set("b", 2, metadata={"version": "new"})
    assert cache.invalidate_where({"version": "old"}) == 1
    assert cache.get("b").hit
