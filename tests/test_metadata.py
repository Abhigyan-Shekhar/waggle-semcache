def test_metadata_subset_filter(cache):
    cache.set("hello", "bonjour", metadata={"tenant": "acme", "language": "fr"})
    assert cache.get("hello", metadata_filter={"tenant": "acme"}).hit
    result = cache.explain("hello", metadata_filter={"tenant": "other"})
    assert not result.hit and result.candidates[0].reason == "metadata mismatch"
