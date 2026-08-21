from __future__ import annotations

import asyncio
from typing import Any

import pytest
from conftest import DeterministicEmbeddings

from semcache import SemanticCache
from semcache.integrations.openai import wrap_openai

openai = pytest.importorskip("openai")
from openai import AsyncOpenAI, OpenAI  # noqa: E402
from openai.types.chat import ChatCompletion  # noqa: E402
from openai.types.responses import Response  # noqa: E402


def completion(identifier: str) -> ChatCompletion:
    return ChatCompletion.model_validate(
        {
            "id": identifier,
            "choices": [
                {
                    "finish_reason": "stop",
                    "index": 0,
                    "message": {"content": "cached answer", "role": "assistant"},
                }
            ],
            "created": 1,
            "model": "test-model",
            "object": "chat.completion",
        }
    )


def response(identifier: str) -> Response:
    return Response.model_validate(
        {
            "id": identifier,
            "created_at": 1,
            "model": "test-model",
            "object": "response",
            "output": [],
            "parallel_tool_calls": True,
            "tool_choice": "auto",
            "tools": [],
        }
    )


def test_official_sync_client_preserves_chat_completion(tmp_path, monkeypatch) -> None:
    client = OpenAI(api_key="test", base_url="http://127.0.0.1:9")
    calls = 0
    response_calls = 0

    def create(**request: Any) -> ChatCompletion:
        nonlocal calls
        calls += 1
        return completion(f"completion-{calls}")

    def create_response(**request: Any) -> Response:
        nonlocal response_calls
        response_calls += 1
        return response(f"response-{response_calls}")

    monkeypatch.setattr(client.chat.completions, "create", create)
    monkeypatch.setattr(client.responses, "create", create_response)
    cache = SemanticCache(tmp_path / "openai-sdk.db", embedding_provider=DeterministicEmbeddings())
    cached = wrap_openai(client, cache)
    request = {"model": "test-model", "messages": [{"role": "user", "content": "Question"}]}

    assert isinstance(cached, OpenAI)
    first = cached.chat.completions.create(**request)
    second = cached.chat.completions.create(**request)

    assert isinstance(first, ChatCompletion)
    assert isinstance(second, ChatCompletion)
    assert second.id == first.id == "completion-1"
    assert calls == 1

    first_response = cached.responses.create(model="test-model", input="Explain binary search")
    second_response = cached.responses.create(model="test-model", input="How binary search works")
    assert isinstance(first_response, Response)
    assert isinstance(second_response, Response)
    assert second_response.id == first_response.id == "response-1"
    assert response_calls == 1

    cold_client = OpenAI(api_key="test", base_url="http://127.0.0.1:9")
    cold_calls = 0
    cold_response_calls = 0

    def cold_create(**request: Any) -> ChatCompletion:
        nonlocal cold_calls
        cold_calls += 1
        return completion("unexpected-provider-call")

    def cold_create_response(**request: Any) -> Response:
        nonlocal cold_response_calls
        cold_response_calls += 1
        return response("unexpected-provider-call")

    monkeypatch.setattr(cold_client.chat.completions, "create", cold_create)
    monkeypatch.setattr(cold_client.responses, "create", cold_create_response)
    cold_cached = wrap_openai(cold_client, cache)
    cold_response = cold_cached.chat.completions.create(**request)
    assert isinstance(cold_response, ChatCompletion)
    assert cold_response.id == "completion-1"
    assert cold_calls == 0
    cold_responses_response = cold_cached.responses.create(model="test-model", input="Explain binary search")
    assert isinstance(cold_responses_response, Response)
    assert cold_responses_response.id == "response-1"
    assert cold_response_calls == 0

    cold_client.close()
    client.close()


def test_official_async_client_preserves_chat_completion(tmp_path, monkeypatch) -> None:
    async def scenario() -> None:
        client = AsyncOpenAI(api_key="test", base_url="http://127.0.0.1:9")
        calls = 0
        response_calls = 0

        async def create(**request: Any) -> ChatCompletion:
            nonlocal calls
            calls += 1
            return completion(f"completion-{calls}")

        async def create_response(**request: Any) -> Response:
            nonlocal response_calls
            response_calls += 1
            return response(f"response-{response_calls}")

        monkeypatch.setattr(client.chat.completions, "create", create)
        monkeypatch.setattr(client.responses, "create", create_response)
        cache = SemanticCache(tmp_path / "openai-async-sdk.db", embedding_provider=DeterministicEmbeddings())
        cached = wrap_openai(client, cache)
        request = {"model": "test-model", "messages": [{"role": "user", "content": "Question"}]}

        first = await cached.chat.completions.create(**request)
        second = await cached.chat.completions.create(**request)

        assert isinstance(first, ChatCompletion)
        assert isinstance(second, ChatCompletion)
        assert second.id == first.id == "completion-1"
        assert calls == 1

        first_response = await cached.responses.create(model="test-model", input="Question")
        second_response = await cached.responses.create(model="test-model", input="Question")
        assert isinstance(first_response, Response)
        assert isinstance(second_response, Response)
        assert second_response.id == first_response.id == "response-1"
        assert response_calls == 1
        await client.close()

    asyncio.run(scenario())
