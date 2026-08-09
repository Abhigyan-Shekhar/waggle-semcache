def test_namespaces_never_mix(cache):
    cache.set("same request", "a", namespace="a")
    assert not cache.get("same request", namespace="b").hit
    assert cache.get("same request", namespace="a").value == "a"


def test_clear_namespace(cache):
    cache.set("x", 1, namespace="a")
    cache.set("x", 2, namespace="b")
    assert cache.clear(namespace="a") == 1
    assert cache.get("x", namespace="b").hit
