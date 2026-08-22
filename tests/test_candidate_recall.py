from pathlib import Path

import pytest

from semcache import SemanticCache


class CrowdedEmbeddings:
    model_id = "crowded-v1"

    def embed(self, texts):
        vectors = []
        for text in texts:
            if text == "valid candidate":
                vectors.append([0.995, 0.1])
            else:
                vectors.append([1.0, 0.0])
        return vectors


def populate(cache):
    cache.set_many(
        [(f"invalid candidate {index}", f"wrong-{index}") for index in range(40)],
        namespace="mixed",
        context={"tenant": "a"},
    )
    cache.set(
        "valid candidate",
        "correct",
        namespace="mixed",
        context={"tenant": "b"},
    )


def test_exact_index_filters_compatibility_before_candidate_cutoff(tmp_path):
    cache = SemanticCache(
        tmp_path / "exact.db",
        embedding_provider=CrowdedEmbeddings(),
        similarity_threshold=0.9,
        top_k=1,
    )
    populate(cache)

    result = cache.get("query", namespace="mixed", context={"tenant": "b"})

    assert result.hit and result.value == "correct"


def make_hnsw_cache(path: Path):
    return SemanticCache(
        path,
        embedding_provider=CrowdedEmbeddings(),
        similarity_threshold=0.9,
        top_k=1,
        index_backend="hnsw",
        max_semantic_candidates=128,
    )


def test_hnsw_widens_until_compatible_candidate_is_found(tmp_path):
    pytest.importorskip("hnswlib")
    cache = make_hnsw_cache(tmp_path / "hnsw.db")
    populate(cache)

    result = cache.get("query", namespace="mixed", context={"tenant": "b"}, debug=True)

    assert result.hit and result.value == "correct"
    assert any(candidate.reason == "context mismatch" for candidate in result.candidates)
