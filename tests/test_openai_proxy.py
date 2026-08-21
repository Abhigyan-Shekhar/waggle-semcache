from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any

import pytest
from conftest import DeterministicEmbeddings

from semcache import SemanticCache
from semcache.integrations.openai import OpenAIClientProxy, unwrap_openai, wrap_openai


@dataclass
class NativeCompletion:
    id: str
    choices: list[dict[str, Any]]
    model: str


class SyncCompletions:
    def __init__(self) -> None:
        self.calls = 0
        self.parse_calls = 0
        self.with_raw_response = object()

    def create(self, **request: Any) -> Any:
        self.calls += 1
        if request.get("stream"):
            return iter([{"delta": "native stream"}])
        return NativeCompletion(
            id=f"native-{self.calls}",
            choices=[{"message": {"role": "assistant", "content": "native answer"}}],
            model=str(request["model"]),
        )

    def parse(self, **request: Any) -> str:
        self.parse_calls += 1
        return "native parse"


class AsyncCompletions:
    def __init__(self) -> None:
        self.calls = 0

    async def create(self, **request: Any) -> NativeCompletion:
        self.calls += 1
        await asyncio.sleep(0)
        return NativeCompletion(
            id=f"native-{self.calls}",
            choices=[{"message": {"role": "assistant", "content": "native answer"}}],
            model=str(request["model"]),
        )


class ChatResource:
    def __init__(self, completions: Any) -> None:
        self.completions = completions
        self.marker = "chat marker"


class SyncClient:
    def __init__(self, completions: SyncCompletions | None = None) -> None:
        self.chat = ChatResource(completions or SyncCompletions())
        self.responses = object()
        self.api_key = "initial"
        self.closed = False

    def with_options(self, **options: Any) -> SyncClient:
        clone = SyncClient(self.chat.completions)
        clone.api_key = str(options.get("api_key", self.api_key))
        return clone

    def __enter__(self) -> SyncClient:
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        self.closed = True


class AsyncClient:
    def __init__(self) -> None:
        self.chat = ChatResource(AsyncCompletions())
        self.closed = False

    async def __aenter__(self) -> AsyncClient:
        return self

    async def __aexit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        self.closed = True


def make_cache(tmp_path) -> SemanticCache:
    return SemanticCache(tmp_path / "proxy.db", embedding_provider=DeterministicEmbeddings())


def test_drop_in_path_preserves_native_response_type_on_hits(tmp_path) -> None:
    client = SyncClient()
    cached = wrap_openai(client, make_cache(tmp_path), response_type=NativeCompletion)

    assert isinstance(cached, SyncClient)
    first = cached.chat.completions.create(
        model="test-model",
        messages=[{"role": "user", "content": "Explain binary search"}],
    )
    second = cached.chat.completions.create(
        model="test-model",
        messages=[{"role": "user", "content": "How binary search works"}],
    )

    assert isinstance(first, NativeCompletion)
    assert isinstance(second, NativeCompletion)
    assert second == first
    assert client.chat.completions.calls == 1


def test_cold_cache_hit_reconstructs_without_calling_new_client(tmp_path) -> None:
    cache = make_cache(tmp_path)
    first_client = SyncClient()
    wrap_openai(first_client, cache, response_type=NativeCompletion).chat.completions.create(
        model="test-model", messages=[{"role": "user", "content": "Question"}]
    )
    second_client = SyncClient()

    response = wrap_openai(second_client, cache, response_type=NativeCompletion).chat.completions.create(
        model="test-model", messages=[{"role": "user", "content": "Question"}]
    )

    assert isinstance(response, NativeCompletion)
    assert response.id == "native-1"
    assert second_client.chat.completions.calls == 0


def test_generic_client_learns_native_type_after_its_first_miss(tmp_path) -> None:
    client = SyncClient()
    cached = wrap_openai(client, make_cache(tmp_path))
    request = {"model": "test-model", "messages": [{"role": "user", "content": "Question"}]}

    first = cached.chat.completions.create(**request)
    second = cached.chat.completions.create(**request)

    assert isinstance(first, NativeCompletion)
    assert isinstance(second, NativeCompletion)


def test_generic_cold_hit_requires_a_reconstruction_contract(tmp_path) -> None:
    cache = make_cache(tmp_path)
    wrap_openai(SyncClient(), cache, response_type=NativeCompletion).chat.completions.create(
        model="test-model", messages=[{"role": "user", "content": "Question"}]
    )
    client = SyncClient()
    cached = wrap_openai(client, cache)

    with pytest.raises(TypeError, match="cold cached response"):
        cached.chat.completions.create(
            model="test-model", messages=[{"role": "user", "content": "Question"}]
        )
    assert client.chat.completions.calls == 0


def test_non_intercepted_client_and_chat_apis_delegate_unchanged(tmp_path) -> None:
    client = SyncClient()
    cached = wrap_openai(client, make_cache(tmp_path), response_type=NativeCompletion)

    assert cached.original_client is client
    assert cached.responses is client.responses
    assert cached.chat.marker == "chat marker"
    assert cached.chat.completions.with_raw_response is client.chat.completions.with_raw_response
    assert cached.chat.completions.parse(model="test", messages=[]) == "native parse"
    assert client.chat.completions.parse_calls == 1
    cached.api_key = "changed"
    assert client.api_key == "changed"


def test_streaming_create_passes_through_with_native_iterator(tmp_path) -> None:
    client = SyncClient()
    cache = make_cache(tmp_path)
    cached = wrap_openai(client, cache, response_type=NativeCompletion)

    stream = cached.chat.completions.create(
        model="test-model",
        messages=[{"role": "user", "content": "stream"}],
        stream=True,
        extra_body={"opaque": object()},
    )

    assert list(stream) == [{"delta": "native stream"}]
    assert client.chat.completions.calls == 1
    assert cache.stats()["entries"] == 0


def test_with_options_returns_another_wrapped_client(tmp_path) -> None:
    client = SyncClient()
    cached = wrap_openai(client, make_cache(tmp_path), response_type=NativeCompletion)

    configured = cached.with_options(api_key="replacement")

    assert isinstance(configured, OpenAIClientProxy)
    assert configured.api_key == "replacement"
    response = configured.chat.completions.create(
        model="test-model", messages=[{"role": "user", "content": "Question"}]
    )
    assert isinstance(response, NativeCompletion)


def test_unwrap_and_rewrap_do_not_stack_proxies(tmp_path) -> None:
    client = SyncClient()
    cache = make_cache(tmp_path)
    first = wrap_openai(client, cache, response_type=NativeCompletion)
    second = wrap_openai(first, cache, response_type=NativeCompletion)

    assert isinstance(second, OpenAIClientProxy)
    assert unwrap_openai(second) is client


def test_sync_context_manager_delegates_lifecycle(tmp_path) -> None:
    client = SyncClient()
    cached = wrap_openai(client, make_cache(tmp_path), response_type=NativeCompletion)

    with cached as entered:
        assert entered is cached

    assert client.closed


def test_custom_decoder_supports_nonstandard_response_types(tmp_path) -> None:
    client = SyncClient()
    cached = wrap_openai(
        client,
        make_cache(tmp_path),
        response_decoder=lambda payload: NativeCompletion(**payload),
    )
    request = {"model": "test-model", "messages": [{"role": "user", "content": "Question"}]}

    first = cached.chat.completions.create(**request)
    second = cached.chat.completions.create(**request)

    assert isinstance(first, NativeCompletion)
    assert isinstance(second, NativeCompletion)
    assert second == first


def test_async_client_keeps_awaitable_create_and_native_type(tmp_path) -> None:
    async def scenario() -> None:
        client = AsyncClient()
        cached = wrap_openai(client, make_cache(tmp_path), response_type=NativeCompletion)
        request = {"model": "test-model", "messages": [{"role": "user", "content": "Question"}]}

        assert asyncio.iscoroutinefunction(cached.chat.completions.create)
        first = await cached.chat.completions.create(**request)
        second = await cached.chat.completions.create(**request)

        assert isinstance(first, NativeCompletion)
        assert isinstance(second, NativeCompletion)
        assert second == first
        assert client.chat.completions.calls == 1

        async with cached as entered:
            assert entered is cached
        assert client.closed

    asyncio.run(scenario())
