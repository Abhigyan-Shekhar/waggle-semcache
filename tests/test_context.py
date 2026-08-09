def test_context_change_forces_miss(cache):
    cache.set("Summarize this document", "v1", context={"document_version": "v1", "noise": 1})
    assert cache.get("Summarize this document", context={"document_version": "v1", "noise": 1}).hit
    result = cache.explain("Summarize this document", context={"document_version": "v2", "noise": 1})
    assert not result.hit and result.candidates[0].reason == "context mismatch"


def test_selected_context_fields(tmp_path):
    from conftest import DeterministicEmbeddings

    from semcache import SemanticCache

    cache = SemanticCache(tmp_path / "c.db", embedding_provider=DeterministicEmbeddings(), context_fields=["version"])
    cache.set("x", 1, context={"version": 1, "request_id": "a"})
    assert cache.get("x", context={"version": 1, "request_id": "b"}).hit
