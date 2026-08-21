from __future__ import annotations

import asyncio
import hashlib
import os
import re
import sqlite3
from typing import Any

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

import litellm
import pytest
from litellm.caching import Cache
from litellm.caching.base_cache import BaseCache
from litellm.caching.caching import CacheMode
from litellm.types.utils import ModelResponse

from semcache import CachePolicyDecision, SemanticCache
from semcache.integrations.litellm import SemCacheLiteLLMBackend, enable_litellm, make_litellm_cache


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


@pytest.fixture(autouse=True)
def restore_litellm_globals():
    previous_cache = litellm.cache
    previous_input = list(litellm.input_callback)
    previous_success = list(litellm.success_callback)
    previous_async_success = list(litellm._async_success_callback)
    yield
    litellm.cache = previous_cache
    litellm.input_callback[:] = previous_input
    litellm.success_callback[:] = previous_success
    litellm._async_success_callback[:] = previous_async_success


def make_semcache(tmp_path, **kwargs: Any) -> SemanticCache:
    return SemanticCache(
        tmp_path / "litellm.db",
        embedding_provider=DeterministicEmbeddings(),
        similarity_threshold=0.65,
        **kwargs,
    )


def request(prompt: str, *, model: str = "openai/gpt-4o-mini", **kwargs: Any) -> dict[str, Any]:
    return {
        "model": model,
        "messages": [{"role": "system", "content": "Be concise."}, {"role": "user", "content": prompt}],
        "temperature": 0,
        **kwargs,
    }


def test_native_backend_contract_and_json_round_trip(tmp_path) -> None:
    backend = SemCacheLiteLLMBackend(make_semcache(tmp_path))
    value = {"timestamp": 1.0, "response": {"choices": [{"message": {"content": "cached"}}]}}

    assert isinstance(backend, BaseCache)
    backend.set_cache("model-scope", value, **request("Explain caching"))

    assert backend.get_cache("model-scope", **request("Describe caching")) == value


def test_existing_sync_completion_call_is_semantically_cached(tmp_path) -> None:
    configured = enable_litellm(make_semcache(tmp_path))

    first = litellm.completion(**request("Explain how caching works"), mock_response="first answer")
    second = litellm.completion(**request("Describe how caching works"), mock_response="second answer")

    assert isinstance(configured, Cache)
    assert isinstance(configured.cache, SemCacheLiteLLMBackend)
    assert isinstance(first, ModelResponse) and isinstance(second, ModelResponse)
    assert first.choices[0].message.content == "first answer"
    assert second.choices[0].message.content == "first answer"


@pytest.mark.asyncio
async def test_existing_async_completion_call_is_semantically_cached(tmp_path) -> None:
    configured = enable_litellm(make_semcache(tmp_path))

    first = await litellm.acompletion(**request("Explain async caching"), mock_response="first async")
    for _ in range(100):
        if configured.cache.cache.stats()["entries"] == 1:
            break
        await asyncio.sleep(0.01)
    second = await litellm.acompletion(**request("Describe async caching"), mock_response="second async")

    assert isinstance(first, ModelResponse) and isinstance(second, ModelResponse)
    assert first.choices[0].message.content == "first async"
    assert second.choices[0].message.content == "first async"
    await asyncio.sleep(0.05)


def test_model_parameters_and_history_are_strict_boundaries(tmp_path) -> None:
    configured = make_litellm_cache(make_semcache(tmp_path))
    backend = configured.cache
    assert isinstance(backend, SemCacheLiteLLMBackend)

    first_request = request("Explain caching", model="openai/gpt-4o-mini")
    scope = configured.get_cache_key(**first_request)
    assert scope == configured.get_cache_key(**request("Describe caching", model="openai/gpt-4o-mini"))
    backend.set_cache(scope, {"timestamp": 1.0, "response": "cached"}, **first_request)

    other_model = request("Describe caching", model="anthropic/claude-3-haiku-20240307")
    other_scope = configured.get_cache_key(**other_model)
    assert backend.get_cache(other_scope, **other_model) is None

    other_history = request("Describe caching")
    other_history["messages"][0]["content"] = "Answer as a pirate."
    history_scope = configured.get_cache_key(**other_history)
    assert backend.get_cache(history_scope, **other_history) is None


def test_tenant_scope_isolated_without_storing_tenant_value(tmp_path) -> None:
    configured = make_litellm_cache(make_semcache(tmp_path))
    backend = configured.cache
    assert isinstance(backend, SemCacheLiteLLMBackend)
    first = request("Explain caching", metadata={"user_api_key_team_id": "private-team-a"})
    second = request("Describe caching", metadata={"user_api_key_team_id": "private-team-b"})
    first_scope = configured.get_cache_key(**first)
    second_scope = configured.get_cache_key(**second)

    assert first_scope != second_scope
    backend.set_cache(first_scope, {"timestamp": 1.0, "response": "cached"}, **first)
    assert backend.get_cache(second_scope, **second) is None


def test_history_boundary_survives_custom_context_field_selection(tmp_path) -> None:
    configured = make_litellm_cache(make_semcache(tmp_path, context_fields=()))
    backend = configured.cache
    assert isinstance(backend, SemCacheLiteLLMBackend)
    first = request("Explain caching")
    second = request("Describe caching")
    second["messages"][0]["content"] = "Answer as a pirate."
    scope = configured.get_cache_key(**first)

    backend.set_cache(scope, {"timestamp": 1.0, "response": "cached"}, **first)

    assert backend.get_cache(scope, **second) is None
    explanation = backend.explain(scope, **second)
    assert any(candidate.reason == "metadata mismatch" for candidate in explanation.candidates)


def test_multimodal_prompt_falls_back_to_exact_matching(tmp_path) -> None:
    backend = SemCacheLiteLLMBackend(make_semcache(tmp_path))
    multimodal = {
        "model": "openai/gpt-4o-mini",
        "messages": [{"role": "user", "content": [{"type": "text", "text": "inspect"}]}],
    }
    value = {"timestamp": 1.0, "response": "cached"}

    backend.set_cache("scope", value, **multimodal)

    assert backend.get_cache("scope", **multimodal) == value
    changed = {**multimodal, "messages": [{"role": "user", "content": [{"type": "text", "text": "changed"}]}]}
    assert backend.get_cache("scope", **changed) is None


def test_exact_only_mode_disables_paraphrase_reuse(tmp_path) -> None:
    backend = SemCacheLiteLLMBackend(make_semcache(tmp_path), semantic=False)
    value = {"timestamp": 1.0, "response": "cached"}

    backend.set_cache("scope", value, **request("Explain caching"))

    assert backend.get_cache("scope", **request("Explain caching")) == value
    assert backend.get_cache("scope", **request("Describe caching")) is None


def test_streaming_passes_through_without_cache_storage(tmp_path) -> None:
    configured = enable_litellm(make_semcache(tmp_path))
    stream = litellm.completion(**request("stream this"), stream=True, mock_response="streamed answer")

    assert "".join(chunk.choices[0].delta.content or "" for chunk in stream) == "streamed answer"
    assert configured.cache.cache.stats()["entries"] == 0

    response = litellm.completion(**request("stream this"), mock_response="fresh answer")
    assert response.choices[0].message.content == "fresh answer"


def test_policy_bypass_skips_reads_and_writes(tmp_path) -> None:
    backend = SemCacheLiteLLMBackend(
        make_semcache(tmp_path),
        policy=lambda cache_request: CachePolicyDecision.bypass("personalized request"),
    )
    kwargs = request("private")

    assert backend.get_cache("scope", **kwargs) is None
    backend.set_cache("scope", {"timestamp": 1.0, "response": "secret"}, **kwargs)

    assert backend.cache.stats()["entries"] == 0
    result = backend.explain("scope", **kwargs)
    assert result.match_type == "bypass" and result.reason == "personalized request"


def test_scope_and_request_context_are_not_stored_raw(tmp_path) -> None:
    backend = SemCacheLiteLLMBackend(make_semcache(tmp_path))
    scope = "model=openai/test,api_key=never-store-this"
    kwargs = request("private prompt that should be stored as the semantic key")
    backend.set_cache(scope, {"timestamp": 1.0, "response": "result"}, **kwargs)

    connection = sqlite3.connect(backend.cache.storage.path)
    try:
        rows = connection.execute(
            "SELECT key, context_hash, metadata_json, provider, model FROM cache_entries"
        ).fetchall()
        stored = " ".join(str(value) for row in rows for value in row)
    finally:
        connection.close()

    assert scope not in stored
    assert "never-store-this" not in stored
    assert "Be concise" not in stored


def test_flush_and_connection_health_are_namespace_scoped(tmp_path) -> None:
    backend = SemCacheLiteLLMBackend(make_semcache(tmp_path))
    backend.cache.set("keep", "value", namespace="application")
    backend.set_cache("scope", {"timestamp": 1.0, "response": "cached"}, **request("remove"))

    assert asyncio.run(backend.ping()) is True
    assert asyncio.run(backend.test_connection())["status"] == "success"
    backend.flush_cache()

    assert backend.get_cache("scope", **request("remove")) is None
    assert backend.cache.get("keep", namespace="application").hit


def test_default_off_uses_litellm_cache_controls(tmp_path) -> None:
    configured = enable_litellm(make_semcache(tmp_path), default_on=False)

    first = litellm.completion(**request("same"), mock_response="uncached one")
    second = litellm.completion(**request("same"), mock_response="uncached two")
    opted_in = litellm.completion(
        **request("opt in"), cache={"use-cache": True}, mock_response="cached one"
    )
    opted_in_again = litellm.completion(
        **request("opt in"), cache={"use-cache": True}, mock_response="cached two"
    )

    assert configured.mode == CacheMode.default_off
    assert first.choices[0].message.content == "uncached one"
    assert second.choices[0].message.content == "uncached two"
    assert opted_in.choices[0].message.content == "cached one"
    assert opted_in_again.choices[0].message.content == "cached one"
