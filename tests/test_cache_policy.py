from __future__ import annotations

import asyncio
import sqlite3

import pytest
from conftest import DeterministicEmbeddings

from semcache import CachePolicyDecision, CacheRequest, SemanticCache


def tenant_policy(request: CacheRequest) -> CachePolicyDecision:
    context = request.context or {}
    if context.get("personalized"):
        return CachePolicyDecision.bypass("personalized request")
    return CachePolicyDecision(
        invariants={"tenant": context.get("tenant")},
        policy_version="support-v1",
    )


def test_policy_bypass_skips_lookup_and_storage(tmp_path) -> None:
    cache = SemanticCache(tmp_path / "policy.db", embedding_provider=DeterministicEmbeddings(), policy=tenant_policy)
    calls = 0

    def compute() -> str:
        nonlocal calls
        calls += 1
        return f"answer-{calls}"

    first = cache.get_or_compute(
        "Give me career advice",
        compute,
        context={"personalized": True},
        return_result=True,
    )
    second = cache.get_or_compute("Give me career advice", compute, context={"personalized": True})

    assert first.match_type == "bypass"
    assert first.reason == "personalized request"
    assert first.entry_id is None
    assert second == "answer-2"
    assert calls == 2
    assert cache.stats()["entries"] == 0
    assert cache.stats()["misses"] == 0


def test_explicit_set_rejects_policy_bypass(tmp_path) -> None:
    cache = SemanticCache(tmp_path / "policy.db", embedding_provider=DeterministicEmbeddings(), policy=tenant_policy)

    with pytest.raises(ValueError, match="personalized request"):
        cache.set("private", "answer", context={"personalized": True})


def test_policy_invariants_are_hashed_and_explained_separately(tmp_path) -> None:
    path = tmp_path / "policy.db"
    cache = SemanticCache(
        path,
        embedding_provider=DeterministicEmbeddings(),
        ignore_context_fields=["tenant"],
        policy=tenant_policy,
    )
    entry = cache.set("Summarize the report", "acme answer", context={"tenant": "acme"})

    assert entry.invariant_hash is not None
    assert cache.get("Summarize the report", context={"tenant": "acme"}).hit
    result = cache.explain("Summarize the report", context={"tenant": "globex"}, semantic=False)
    assert not result.hit
    assert result.candidates[0].reason == "invariant mismatch"

    with sqlite3.connect(path) as connection:
        invariant_hash, metadata_json = connection.execute(
            "SELECT invariant_hash, metadata_json FROM cache_entries WHERE id=?", (entry.id,)
        ).fetchone()
    assert invariant_hash == entry.invariant_hash
    assert "acme" not in metadata_json


def test_policy_version_invalidates_previous_decisions(tmp_path) -> None:
    cache = SemanticCache(tmp_path / "policy.db", embedding_provider=DeterministicEmbeddings())

    def version_one(request: CacheRequest) -> CachePolicyDecision:
        return CachePolicyDecision(invariants={"task": "qa"}, policy_version="v1")

    def version_two(request: CacheRequest) -> CachePolicyDecision:
        return CachePolicyDecision(invariants={"task": "qa"}, policy_version="v2")

    cache.set("What is SQLite?", "answer", policy=version_one)

    result = cache.explain("What is SQLite?", policy=version_two, semantic=False)

    assert not result.hit
    assert result.candidates[0].reason == "invariant mismatch"


def test_set_many_rejects_mixed_policy_batch_atomically(tmp_path) -> None:
    cache = SemanticCache(tmp_path / "policy.db", embedding_provider=DeterministicEmbeddings())

    def reject_private(request: CacheRequest) -> CachePolicyDecision:
        return (
            CachePolicyDecision.bypass("private key")
            if request.key == "private"
            else CachePolicyDecision(invariants={"kind": "public"})
        )

    with pytest.raises(ValueError, match="private key"):
        cache.set_many([("public", 1), ("private", 2)], policy=reject_private)

    assert cache.stats()["entries"] == 0


def test_policy_must_return_a_decision(tmp_path) -> None:
    cache = SemanticCache(tmp_path / "policy.db", embedding_provider=DeterministicEmbeddings())

    with pytest.raises(TypeError, match="CachePolicyDecision"):
        cache.get("question", policy=lambda request: True)  # type: ignore[return-value]


def test_async_policy_bypass_does_not_cache(tmp_path) -> None:
    cache = SemanticCache(tmp_path / "policy.db", embedding_provider=DeterministicEmbeddings(), policy=tenant_policy)

    async def scenario() -> None:
        calls = 0

        async def compute() -> str:
            nonlocal calls
            calls += 1
            return f"answer-{calls}"

        context = {"personalized": True}
        assert await cache.aget_or_compute("private", compute, context=context) == "answer-1"
        assert await cache.aget_or_compute("private", compute, context=context) == "answer-2"
        assert cache.stats()["entries"] == 0

    asyncio.run(scenario())


def test_decorator_accepts_a_per_function_policy(tmp_path) -> None:
    cache = SemanticCache(
        tmp_path / "policy.db",
        embedding_provider=DeterministicEmbeddings(),
        ignore_context_fields=["tenant"],
    )
    calls = 0

    @cache.semantic(
        key=lambda question, tenant: question,
        context=lambda question, tenant: {"tenant": tenant},
        policy=tenant_policy,
    )
    def answer(question: str, tenant: str) -> str:
        nonlocal calls
        calls += 1
        return f"{tenant}-{calls}"

    assert answer("Explain binary search", "acme") == "acme-1"
    assert answer("How binary search works", "acme") == "acme-1"
    assert answer("How binary search works", "globex") == "globex-2"
    assert calls == 2
