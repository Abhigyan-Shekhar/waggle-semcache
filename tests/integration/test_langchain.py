from __future__ import annotations

import hashlib
import re
import sqlite3

import pytest
from langchain_core.caches import BaseCache
from langchain_core.globals import get_llm_cache, set_llm_cache
from langchain_core.language_models.fake import FakeListLLM
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, Generation

from semcache import CachePolicyDecision, SemanticCache
from semcache.integrations.langchain import SemCacheLangChainCache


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


def make_adapter(tmp_path, **kwargs) -> SemCacheLangChainCache:
    cache = SemanticCache(
        tmp_path / "langchain.db",
        embedding_provider=DeterministicEmbeddings(),
        similarity_threshold=0.65,
    )
    return SemCacheLangChainCache(cache, **kwargs)


def test_implements_base_cache_and_round_trips_generation_types(tmp_path) -> None:
    adapter = make_adapter(tmp_path)
    values = [
        Generation(text="plain", generation_info={"finish_reason": "stop"}),
        ChatGeneration(message=AIMessage(content="chat", response_metadata={"model": "test"})),
    ]

    assert isinstance(adapter, BaseCache)
    adapter.update("Explain caching", "model=test,temp=0", values)

    restored = adapter.lookup("Explain caching", "model=test,temp=0")
    assert restored is not None
    assert type(restored[0]) is Generation
    assert restored[0].text == "plain"
    assert isinstance(restored[1], ChatGeneration)
    assert restored[1].message == values[1].message


def test_semantic_hit_respects_llm_configuration_boundary(tmp_path) -> None:
    adapter = make_adapter(tmp_path)
    adapter.update("Explain how caching works", "model=a,temp=0", [Generation(text="cached")])

    hit = adapter.lookup("Describe how caching works", "model=a,temp=0")
    mismatch = adapter.lookup("Describe how caching works", "model=b,temp=0")

    assert hit is not None and hit[0].text == "cached"
    assert mismatch is None
    explanation = adapter.explain("Describe how caching works", "model=b,temp=0")
    assert any(candidate.reason == "context mismatch" for candidate in explanation.candidates)


def test_configuration_boundary_survives_custom_context_field_selection(tmp_path) -> None:
    cache = SemanticCache(
        tmp_path / "custom-context.db",
        embedding_provider=DeterministicEmbeddings(),
        context_fields=(),
    )
    adapter = SemCacheLangChainCache(cache)
    adapter.update("same", "model=a", [Generation(text="cached")])

    assert adapter.lookup("same", "model=b") is None
    result = adapter.explain("same", "model=b")
    assert any(candidate.reason == "metadata mismatch" for candidate in result.candidates)


def test_global_cache_hook_requires_no_model_call_changes(tmp_path) -> None:
    adapter = make_adapter(tmp_path, semantic=False)
    previous = get_llm_cache()
    try:
        set_llm_cache(adapter)
        llm = FakeListLLM(responses=["first", "second"])

        assert llm.invoke("same prompt") == "first"
        assert llm.invoke("same prompt") == "first"
        assert get_llm_cache() is adapter
    finally:
        set_llm_cache(previous)


@pytest.mark.asyncio
async def test_async_contract(tmp_path) -> None:
    adapter = make_adapter(tmp_path)
    values = [Generation(text="async")]

    await adapter.aupdate("Explain async caching", "model=test", values)
    restored = await adapter.alookup("Describe async caching", "model=test")

    assert restored is not None and restored[0].text == "async"

    llm = FakeListLLM(responses=["first async", "second async"], cache=adapter)
    assert await llm.ainvoke("unchanged async call") == "first async"
    assert await llm.ainvoke("unchanged async call") == "first async"

    await adapter.aclear()
    assert await adapter.alookup("Explain async caching", "model=test") is None


def test_clear_is_namespace_scoped(tmp_path) -> None:
    adapter = make_adapter(tmp_path)
    adapter.cache.set("keep", "value", namespace="application")
    adapter.update("remove", "model=test", [Generation(text="cached")])

    adapter.clear(namespace="ignored-by-design")

    assert adapter.lookup("remove", "model=test") is None
    assert adapter.cache.get("keep", namespace="application").hit


def test_policy_bypass_skips_read_and_write(tmp_path) -> None:
    adapter = make_adapter(
        tmp_path,
        policy=lambda request: CachePolicyDecision.bypass("personalized request"),
    )

    assert adapter.lookup("private", "model=test") is None
    adapter.update("private", "model=test", [Generation(text="secret")])

    result = adapter.explain("private", "model=test")
    assert result.match_type == "bypass"
    assert result.reason == "personalized request"
    assert adapter.cache.stats()["entries"] == 0


def test_llm_string_is_fingerprinted_not_stored(tmp_path) -> None:
    adapter = make_adapter(tmp_path)
    llm_string = "model=test,api_key=never-store-this"
    adapter.update("prompt", llm_string, [Generation(text="result")])

    connection = sqlite3.connect(adapter.cache.storage.path)
    try:
        stored = " ".join(str(value) for row in connection.execute("SELECT * FROM cache_entries") for value in row)
    finally:
        connection.close()

    assert llm_string not in stored
    assert "never-store-this" not in stored


def test_malformed_payload_fails_closed_and_is_invalidated(tmp_path) -> None:
    adapter = make_adapter(tmp_path)
    entry = adapter.cache.set(
        "prompt",
        {"not": "generations"},
        namespace=adapter.namespace,
        context={"llm_string": "model=test"},
        metadata={"llm_fingerprint": adapter._configuration_fingerprint("model=test")},
    )

    assert adapter.lookup("prompt", "model=test") is None
    assert entry.id not in {candidate.id for candidate in adapter.cache.storage.entries_by_ids([entry.id])}
    assert adapter.cache.stats()["invalidated_entries"] == 1
