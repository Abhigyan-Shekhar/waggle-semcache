def test_related_but_different_operation_is_rejected_by_context(cache):
    cache.set("How do I reset my password?", "self-service", context={"actor": "self"})
    result = cache.get("How do I reset another user's password?", context={"actor": "admin"})
    assert not result.hit


def test_dynamic_data_can_be_bounded_with_ttl(cache):
    cache.set("What is Apple's stock price?", "$100", ttl=0)
    assert not cache.get("Apple stock price").hit


def test_default_verifier_rejects_operational_contradictions(cache):
    cases = [
        ("Enable production logging", "Disable production logging"),
        ("Grant Alice repository access", "Revoke Alice repository access"),
        ("Summarize document version 12", "Summarize document version 13"),
        ("Translate hello to Spanish", "Translate hello to French"),
        ("Show invoices from January", "Show invoices from February"),
    ]
    for index, (stored, query) in enumerate(cases):
        namespace = f"case-{index}"
        cache.set(stored, "unsafe", namespace=namespace)
        assert not cache.get(query, namespace=namespace, threshold=0.0).hit
