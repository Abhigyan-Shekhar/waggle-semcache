from __future__ import annotations

import os

import pytest

from waggle import Waggle
from waggle.embeddings import DEFAULT_MODEL_REVISION, LocalEmbeddingProvider

pytestmark = pytest.mark.skipif(
    os.environ.get("WAGGLE_RUN_MODEL_TESTS") != "1",
    reason="Set WAGGLE_RUN_MODEL_TESTS=1 to run the downloaded MiniLM integration test.",
)


def test_real_minilm_semantic_hit_and_model_identity(tmp_path):
    provider = LocalEmbeddingProvider()
    cache = Waggle(tmp_path / "minilm.db", embedding_provider=provider)
    cache.set("What is gradient descent?", "answer", namespace="integration")
    result = cache.get("Can you explain gradient descent?", namespace="integration")
    assert result.hit and result.match_type == "semantic"
    assert result.similarity is not None and result.similarity >= cache.similarity_threshold
    assert provider.model_id.endswith(f"@{DEFAULT_MODEL_REVISION}")
