from __future__ import annotations

import asyncio
import dataclasses
import hashlib
import inspect
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Any, Protocol, cast

from ..cache import SemanticCache
from ..models import CacheResult
from ..policy import CachePolicy
from ..serialization import SerializationError, dumps, loads

_INTEGRATION_VERSION = "openai-chat-v1"
_TRANSPORT_PARAMETERS = frozenset({"timeout"})


class ChatCompletionsResource(Protocol):
    """The part of an OpenAI-compatible client used by this integration."""

    def create(self, **kwargs: Any) -> Any: ...


@dataclass(frozen=True, slots=True)
class _PreparedRequest:
    provider_request: dict[str, Any]
    key: str
    context: dict[str, Any]
    semantic: bool
    stream: bool


def _json_compatible(value: Any) -> Any:
    if value is None or isinstance(value, str | int | float | bool):
        return value
    if isinstance(value, Enum):
        return _json_compatible(value.value)
    if isinstance(value, Mapping):
        if not all(isinstance(key, str) for key in value):
            raise SerializationError("OpenAI-compatible JSON object keys must be strings.")
        return {key: _json_compatible(child) for key, child in value.items()}
    if isinstance(value, list | tuple):
        return [_json_compatible(child) for child in value]
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return _json_compatible(dataclasses.asdict(value))
    model_dump = getattr(value, "model_dump", None)
    if callable(model_dump):
        try:
            return _json_compatible(model_dump(mode="json"))
        except TypeError:
            return _json_compatible(model_dump())
    to_dict = getattr(value, "to_dict", None)
    if callable(to_dict):
        return _json_compatible(to_dict())
    model_json_schema = getattr(value, "model_json_schema", None)
    if isinstance(value, type) and callable(model_json_schema):
        return {
            "type": f"{value.__module__}.{value.__qualname__}",
            "schema": _json_compatible(model_json_schema()),
        }
    raise SerializationError(
        f"OpenAI-compatible request or response value {type(value).__name__!r} is not JSON-serializable."
    )


def _response_dict(response: Any) -> dict[str, Any]:
    normalized = _json_compatible(response)
    if not isinstance(normalized, dict):
        raise SerializationError("OpenAI-compatible non-streaming responses must serialize to a JSON object.")
    return cast(dict[str, Any], loads(dumps(normalized)))


class OpenAIChatCache:
    """Cache an OpenAI-compatible ``chat.completions.create`` resource.

    The adapter has no OpenAI SDK dependency. Pass ``client.chat.completions``
    from the provider client configured by the application. Non-streaming calls
    consistently return plain JSON-compatible dictionaries.
    """

    def __init__(
        self,
        cache: SemanticCache,
        completions: ChatCompletionsResource,
        *,
        namespace: str = "openai.chat.completions",
        provider_id: str = "openai",
        ttl: float | None = None,
        threshold: float | None = None,
        top_k: int | None = None,
        policy: CachePolicy | None = None,
    ) -> None:
        if not namespace:
            raise ValueError("namespace cannot be empty.")
        if not provider_id:
            raise ValueError("provider_id cannot be empty.")
        self.cache = cache
        self.completions = completions
        self.namespace = namespace
        self.provider_id = provider_id
        self.ttl = ttl
        self.threshold = threshold
        self.top_k = top_k
        self.policy = policy

    def _prepare(self, request: Mapping[str, Any]) -> _PreparedRequest:
        if "messages" not in request:
            raise ValueError("OpenAI-compatible chat requests require messages.")
        try:
            messages = list(request["messages"])
        except TypeError as exc:
            raise TypeError("messages must be an iterable of message objects.") from exc
        if not messages:
            raise ValueError("messages cannot be empty.")

        provider_request = dict(request)
        provider_request["messages"] = messages
        stream = bool(provider_request.get("stream", False))
        if stream:
            return _PreparedRequest(provider_request, "", {}, False, True)
        normalized_messages = _json_compatible(messages)
        normalized_parameters = {
            key: _json_compatible(value)
            for key, value in provider_request.items()
            if key not in {"messages", "stream", *_TRANSPORT_PARAMETERS}
        }
        context: dict[str, Any] = {
            "integration": _INTEGRATION_VERSION,
            "provider": self.provider_id,
            "parameters": normalized_parameters,
        }

        semantic_index: int | None = None
        semantic_key: str | None = None
        if isinstance(normalized_messages, list):
            for index in range(len(normalized_messages) - 1, -1, -1):
                message = normalized_messages[index]
                if isinstance(message, dict) and message.get("role") == "user" and isinstance(
                    message.get("content"), str
                ):
                    semantic_index = index
                    semantic_key = message["content"]
                    break

        if semantic_index is not None and semantic_key is not None:
            context_messages = list(normalized_messages)
            selected = dict(context_messages[semantic_index])
            selected["content"] = {"semcache": "semantic-key"}
            context_messages[semantic_index] = selected
            context["messages"] = context_messages
            key = semantic_key
            semantic = True
        else:
            exact_payload = {"messages": normalized_messages, "parameters": normalized_parameters}
            key = f"{_INTEGRATION_VERSION}:{hashlib.sha256(dumps(exact_payload).encode('utf-8')).hexdigest()}"
            context["messages"] = normalized_messages
            semantic = False

        return _PreparedRequest(provider_request, key, context, semantic, stream)

    def _cache_options(self, prepared: _PreparedRequest) -> dict[str, Any]:
        options: dict[str, Any] = {
            "namespace": self.namespace,
            "context": prepared.context,
            "semantic": prepared.semantic,
            "metadata": {"integration": _INTEGRATION_VERSION, "provider": self.provider_id},
            "provider": self.provider_id,
            "model": str(prepared.provider_request.get("model"))
            if prepared.provider_request.get("model") is not None
            else None,
        }
        if self.ttl is not None:
            options["ttl"] = self.ttl
        if self.threshold is not None:
            options["threshold"] = self.threshold
        if self.top_k is not None:
            options["top_k"] = self.top_k
        if self.policy is not None:
            options["policy"] = self.policy
        return options

    def _call_sync(self, request: dict[str, Any]) -> dict[str, Any]:
        response = self.completions.create(**request)
        if inspect.isawaitable(response):
            close = getattr(response, "close", None)
            if callable(close):
                close()
            raise TypeError("The supplied completions resource is async; use acreate().")
        return _response_dict(response)

    async def _call_async(self, request: dict[str, Any]) -> dict[str, Any]:
        response = await asyncio.to_thread(self.completions.create, **request)
        if inspect.isawaitable(response):
            response = await response
        return _response_dict(response)

    def create(self, **request: Any) -> Any:
        """Return a cached JSON dictionary, or pass a streaming call through."""

        prepared = self._prepare(request)
        if prepared.stream:
            return self.completions.create(**prepared.provider_request)
        return self.cache.get_or_compute(
            prepared.key,
            lambda: self._call_sync(prepared.provider_request),
            **self._cache_options(prepared),
        )

    def create_result(self, **request: Any) -> CacheResult:
        """Return the full SemCache decision and JSON response value."""

        prepared = self._prepare(request)
        if prepared.stream:
            raise ValueError("Streaming chat completions are passed through and cannot return a CacheResult.")
        result = self.cache.get_or_compute(
            prepared.key,
            lambda: self._call_sync(prepared.provider_request),
            return_result=True,
            **self._cache_options(prepared),
        )
        if not isinstance(result, CacheResult):
            raise RuntimeError("SemCache did not return cache provenance.")
        return result

    async def acreate(self, **request: Any) -> Any:
        """Async equivalent of :meth:`create`, for an async provider resource."""

        prepared = self._prepare(request)
        if prepared.stream:
            response = await asyncio.to_thread(self.completions.create, **prepared.provider_request)
            return await response if inspect.isawaitable(response) else response
        return await self.cache.aget_or_compute(
            prepared.key,
            lambda: self._call_async(prepared.provider_request),
            **self._cache_options(prepared),
        )

    async def acreate_result(self, **request: Any) -> CacheResult:
        """Async equivalent of :meth:`create_result`."""

        prepared = self._prepare(request)
        if prepared.stream:
            raise ValueError("Streaming chat completions are passed through and cannot return a CacheResult.")

        async def compute_response() -> dict[str, Any]:
            return await self._call_async(prepared.provider_request)

        result: Any = await self.cache.aget_or_compute(
            prepared.key,
            compute_response,
            return_result=True,
            **self._cache_options(prepared),
        )
        if not isinstance(result, CacheResult):
            raise RuntimeError("SemCache did not return cache provenance.")
        return result
