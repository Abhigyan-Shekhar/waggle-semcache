from __future__ import annotations

import asyncio
import sqlite3
from dataclasses import dataclass
from typing import Any

import pytest
from conftest import DeterministicEmbeddings

from semcache import CachePolicyDecision, CacheRequest, SemanticCache
from semcache.integrations.openai import OpenAIChatCache
from semcache.serialization import SerializationError


@dataclass
class FakeCompletion:
    id: str
    choices: list[dict[str, Any]]
    model: str


class FakeCompletions:
    def __init__(self) -> None:
        self.calls = 0
        self.requests: list[dict[str, Any]] = []

    def create(self, **request: Any) -> Any:
        self.calls += 1
        self.requests.append(request)
        if request.get("stream"):
            return iter([{"delta": f"chunk-{self.calls}"}])
        return FakeCompletion(
            id=f"completion-{self.calls}",
            choices=[{"message": {"role": "assistant", "content": f"answer-{self.calls}"}}],
            model=str(request["model"]),
        )


class AsyncFakeCompletions:
    def __init__(self) -> None:
        self.calls = 0

    async def create(self, **request: Any) -> FakeCompletion:
        self.calls += 1
        await asyncio.sleep(0)
        return FakeCompletion(
            id=f"completion-{self.calls}",
            choices=[{"message": {"role": "assistant", "content": f"answer-{self.calls}"}}],
            model=str(request["model"]),
        )


def adapter(tmp_path, resource: Any | None = None, **kwargs: Any) -> tuple[SemanticCache, Any, OpenAIChatCache]:
    cache = SemanticCache(tmp_path / "openai.db", embedding_provider=DeterministicEmbeddings())
    completions = resource or FakeCompletions()
    return cache, completions, OpenAIChatCache(cache, completions, **kwargs)


def test_semantic_chat_hit_returns_stable_json_and_provenance(tmp_path) -> None:
    cache, completions, chat = adapter(tmp_path)
    first = chat.create_result(
        model="test-model",
        messages=[{"role": "system", "content": "Be concise"}, {"role": "user", "content": "Explain binary search"}],
        temperature=0,
    )
    second = chat.create_result(
        model="test-model",
        messages=[{"role": "system", "content": "Be concise"}, {"role": "user", "content": "How binary search works"}],
        temperature=0,
    )

    assert not first.hit and first.value["id"] == "completion-1"
    assert second.hit and second.match_type == "semantic"
    assert second.value == first.value
    assert completions.calls == 1
    stored = cache.storage.entries_by_ids([first.entry_id])[0]
    assert stored.provider == "openai" and stored.model == "test-model"


@pytest.mark.parametrize(
    "changed",
    [
        {"model": "other-model"},
        {"system": "Be detailed"},
        {"temperature": 0.7},
        {"tools": [{"type": "function", "function": {"name": "search", "parameters": {}}}]},
    ],
)
def test_response_affecting_context_changes_force_misses(tmp_path, changed) -> None:
    _, completions, chat = adapter(tmp_path)
    base = {
        "model": "test-model",
        "messages": [{"role": "system", "content": "Be concise"}, {"role": "user", "content": "Question"}],
        "temperature": 0,
    }
    chat.create(**base)
    altered = dict(base)
    if "system" in changed:
        altered["messages"] = [
            {"role": "system", "content": changed["system"]},
            {"role": "user", "content": "Question"},
        ]
    else:
        altered.update(changed)

    chat.create(**altered)

    assert completions.calls == 2


def test_transport_timeout_does_not_change_cache_identity(tmp_path) -> None:
    _, completions, chat = adapter(tmp_path)
    request = {"model": "test-model", "messages": [{"role": "user", "content": "Question"}]}

    chat.create(**request, timeout=1)
    chat.create(**request, timeout=30)

    assert completions.calls == 1


def test_provider_identity_prevents_cross_provider_hits(tmp_path) -> None:
    cache = SemanticCache(tmp_path / "openai.db", embedding_provider=DeterministicEmbeddings())
    openai_resource = FakeCompletions()
    azure_resource = FakeCompletions()
    openai_chat = OpenAIChatCache(cache, openai_resource, provider_id="openai")
    azure_chat = OpenAIChatCache(cache, azure_resource, provider_id="azure:deployment-a")
    request = {"model": "shared-name", "messages": [{"role": "user", "content": "Question"}]}

    openai_chat.create(**request)
    azure_chat.create(**request)

    assert openai_resource.calls == 1
    assert azure_resource.calls == 1


def test_streaming_is_passed_through_without_cache_write(tmp_path) -> None:
    cache, completions, chat = adapter(tmp_path)

    stream = chat.create(
        model="test-model",
        messages=[{"role": "user", "content": "Stream this"}],
        stream=True,
        extra_body={"provider_extension": object()},
    )

    assert list(stream) == [{"delta": "chunk-1"}]
    assert completions.calls == 1
    assert cache.stats()["entries"] == 0
    with pytest.raises(ValueError, match="Streaming"):
        chat.create_result(model="test-model", messages=[{"role": "user", "content": "Stream"}], stream=True)


def test_request_context_and_headers_are_only_persisted_as_a_hash(tmp_path) -> None:
    cache, _, chat = adapter(tmp_path)
    chat.create(
        model="test-model",
        messages=[
            {"role": "system", "content": "private system instruction"},
            {"role": "user", "content": "Public question"},
        ],
        extra_headers={"Authorization": "secret credential"},
    )

    with sqlite3.connect(cache.storage.path) as connection:
        key, context_hash, metadata_json = connection.execute(
            "SELECT key, context_hash, metadata_json FROM cache_entries"
        ).fetchone()

    assert key == "Public question"
    assert context_hash is not None
    assert "private system instruction" not in metadata_json
    assert "secret credential" not in metadata_json


def test_multimodal_messages_use_exact_hashed_keys(tmp_path) -> None:
    _, completions, chat = adapter(tmp_path)
    request = {
        "model": "vision-model",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Describe this"},
                    {"type": "image_url", "image_url": {"url": "https://example.test/image.png"}},
                ],
            }
        ],
    }

    first = chat.create_result(**request)
    second = chat.create_result(**request)

    assert not first.hit
    assert second.hit and second.match_type == "exact"
    assert completions.calls == 1


def test_application_policy_can_bypass_the_provider_adapter(tmp_path) -> None:
    def no_personalization(request: CacheRequest) -> CachePolicyDecision:
        return CachePolicyDecision.bypass("personalized workload")

    cache, completions, chat = adapter(tmp_path, policy=no_personalization)
    request = {"model": "test-model", "messages": [{"role": "user", "content": "Career advice"}]}

    first = chat.create_result(**request)
    second = chat.create_result(**request)

    assert first.match_type == "bypass" and first.reason == "personalized workload"
    assert second.match_type == "bypass"
    assert completions.calls == 2
    assert cache.stats()["entries"] == 0


def test_unsupported_provider_response_is_not_cached(tmp_path) -> None:
    class InvalidCompletions:
        def create(self, **request: Any) -> object:
            return object()

    cache, _, chat = adapter(tmp_path, resource=InvalidCompletions())

    with pytest.raises(SerializationError, match="not JSON-serializable"):
        chat.create(model="test-model", messages=[{"role": "user", "content": "Question"}])
    assert cache.stats()["entries"] == 0


def test_async_openai_compatible_resource(tmp_path) -> None:
    async def scenario() -> None:
        resource = AsyncFakeCompletions()
        _, _, chat = adapter(tmp_path, resource=resource)
        request = {"model": "test-model", "messages": [{"role": "user", "content": "Question"}]}

        first = await chat.acreate_result(**request)
        second = await chat.acreate_result(**request)

        assert not first.hit
        assert second.hit and second.value == first.value
        assert resource.calls == 1

    asyncio.run(scenario())
