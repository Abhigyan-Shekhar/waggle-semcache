from __future__ import annotations

import hashlib
import re

import pytest

from semcache import SemanticCache


class DeterministicEmbeddings:
    model_id = "test-embeddings-v1"

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors = []
        synonyms = {"explain": "describe", "how": "describe", "works": "work", "does": ""}
        for text in texts:
            vector = [0.0] * 128
            for token in re.findall(r"[a-z0-9]+", text.casefold()):
                token = synonyms.get(token, token)
                if not token:
                    continue
                digest = hashlib.sha256(token.encode()).digest()
                vector[int.from_bytes(digest[:2], "little") % len(vector)] += 1.0
            norm = sum(value * value for value in vector) ** 0.5
            vectors.append([value / norm for value in vector] if norm else vector)
        return vectors


@pytest.fixture
def cache(tmp_path):
    return SemanticCache(tmp_path / "cache.db", embedding_provider=DeterministicEmbeddings(), similarity_threshold=0.65)
