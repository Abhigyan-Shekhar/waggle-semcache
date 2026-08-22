def test_expired_values_never_hit(cache):
    cache.set("stock price", 100, ttl=0)
    result = cache.explain("stock price")
    assert not result.hit
    assert result.candidates[0].reason == "expired"


def test_clear_expired(cache):
    cache.set("old", 1, ttl=0)
    cache.set("fresh", 2)
    # Inserts purge expired rows before enforcing storage capacity.
    assert cache.clear_expired() == 0
    assert cache.stats()["entries"] == 1
