import pytest

from semcache import SemanticCache


class ChangedEmbeddings:
    model_id = "test-embeddings-v2"

    def embed(self, texts):
        return [[1.0, 0.0] for _ in texts]


class BadEmbeddings:
    model_id = "bad"

    def embed(self, texts):
        return []


def test_exact_lookup_is_independent_of_embedding_model(cache, tmp_path):
    cache.set("x", 1)
    changed = SemanticCache(cache.storage.path, embedding_provider=ChangedEmbeddings())
    result = changed.get("x")
    assert result.hit and result.match_type == "exact"


def test_embedding_models_never_mix_for_semantic_lookup(cache, tmp_path):
    cache.set("describe sqlite", 1)
    changed = SemanticCache(cache.storage.path, embedding_provider=ChangedEmbeddings())
    assert not changed.get("explain sqlite").hit


def test_bad_embedding_contract_is_rejected(tmp_path):
    cache = SemanticCache(tmp_path / "bad.db", embedding_provider=BadEmbeddings())
    with pytest.raises(ValueError):
        cache.set("x", 1)
