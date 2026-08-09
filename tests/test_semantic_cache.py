def test_semantic_paraphrase(cache):
    cache.set("Explain binary search", "answer", namespace="algorithms")
    result = cache.get("How binary search works", namespace="algorithms")
    assert result.hit and result.match_type == "semantic"
    assert result.similarity >= 0.65


def test_threshold_can_reject(cache):
    cache.set("Explain binary search", "answer")
    assert not cache.get("How binary search works", threshold=1.0).hit
