from __future__ import annotations

import asyncio

import pytest
from conftest import DeterministicEmbeddings

from semcache import SemanticCache
from semcache.serialization import SerializationError


class CountingEmbeddings(DeterministicEmbeddings):
    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        return super().embed(texts)


def test_set_many_batches_embeddings_and_commits_all_rows(tmp_path):
    provider = CountingEmbeddings()
    cache = SemanticCache(tmp_path / "batch.db", embedding_provider=provider)
    entries = cache.set_many([("first", {"value": 1}), ("second", [2])], namespace="batch")
    assert len(entries) == 2
    assert provider.calls == [["first", "second"]]
    assert cache.get("first", namespace="batch").value == {"value": 1}
    assert cache.get("second", namespace="batch").value == [2]
    assert cache.storage.index_generation("batch", provider.model_id) == 1


def test_set_many_is_all_or_nothing_before_embedding(tmp_path):
    provider = CountingEmbeddings()
    cache = SemanticCache(tmp_path / "atomic.db", embedding_provider=provider)
    with pytest.raises(SerializationError):
        cache.set_many([("valid", 1), ("invalid", object())])
    assert cache.stats()["entries"] == 0
    assert provider.calls == []


def test_empty_set_many_is_noop(cache):
    assert cache.set_many([]) == []
    assert cache.stats()["entries"] == 0


def test_aset_many(cache):
    async def scenario():
        entries = await cache.aset_many([("one", 1), ("two", 2)])
        assert len(entries) == 2
        assert (await cache.aget("two")).value == 2

    asyncio.run(scenario())
