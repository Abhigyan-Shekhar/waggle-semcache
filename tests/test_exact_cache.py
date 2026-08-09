def test_exact_match_is_normalized(cache):
    cache.set("  What is Gradient Descent? ", "answer", namespace="qa")
    result = cache.get("what   is gradient descent?", namespace="qa")
    assert result.hit and result.match_type == "exact" and result.value == "answer"


def test_miss_result_is_inspectable(cache):
    result = cache.get("unknown", semantic=False)
    assert not result.hit and result.match_type == "miss" and result.latency_ms >= 0
