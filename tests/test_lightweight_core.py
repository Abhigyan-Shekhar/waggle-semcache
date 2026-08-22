import pytest

from semcache import MissingEmbeddingProviderError, SemanticCache


def test_core_package_supports_exact_cache_without_embeddings(tmp_path):
    cache = SemanticCache(tmp_path / "exact-only.db")

    entry = cache.set("What is SQLite?", {"answer": "a database"})
    result = cache.get("  what is sqlite?  ")

    assert not cache.semantic_enabled
    assert entry.embedding is None
    assert entry.embedding_model is None
    assert result.hit and result.match_type == "exact"
    assert result.value == {"answer": "a database"}
    assert cache.storage.index_status() == {"entries": 1, "indexed": 0, "missing": 0}


def test_core_package_defaults_to_exact_only_on_a_miss(tmp_path):
    cache = SemanticCache(tmp_path / "exact-only.db")
    assert not cache.get("not cached").hit


def test_explicit_semantic_lookup_requires_provider(tmp_path):
    cache = SemanticCache(tmp_path / "exact-only.db")
    with pytest.raises(MissingEmbeddingProviderError, match="embedding provider"):
        cache.get("not cached", semantic=True)
