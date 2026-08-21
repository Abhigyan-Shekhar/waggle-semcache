from __future__ import annotations

import asyncio
import dataclasses
import hashlib
import importlib
import inspect
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Any, Protocol, TypeVar, cast

from ..cache import SemanticCache
from ..models import CacheResult
from ..policy import CachePolicy
from ..serialization import SerializationError, dumps, loads

_INTEGRATION_VERSION = "openai-chat-v1"
_RESPONSES_INTEGRATION_VERSION = "openai-responses-v1"
_TRANSPORT_PARAMETERS = frozenset({"timeout"})
ClientT = TypeVar("ClientT")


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
            raise ValueError("Streaming requests are passed through and cannot return a CacheResult.")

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


class OpenAIResponsesCache(OpenAIChatCache):
    """JSON adapter for an OpenAI-compatible ``responses.create`` resource."""

    def __init__(
        self,
        cache: SemanticCache,
        responses: ChatCompletionsResource,
        *,
        namespace: str = "openai.responses",
        provider_id: str = "openai",
        ttl: float | None = None,
        threshold: float | None = None,
        top_k: int | None = None,
        policy: CachePolicy | None = None,
    ) -> None:
        super().__init__(
            cache,
            responses,
            namespace=namespace,
            provider_id=provider_id,
            ttl=ttl,
            threshold=threshold,
            top_k=top_k,
            policy=policy,
        )

    def _prepare(self, request: Mapping[str, Any]) -> _PreparedRequest:
        provider_request = dict(request)
        stream = bool(provider_request.get("stream", False))
        if stream:
            return _PreparedRequest(provider_request, "", {}, False, True)

        normalized_input = _json_compatible(provider_request.get("input"))
        normalized_parameters = {
            key: _json_compatible(value)
            for key, value in provider_request.items()
            if key not in {"input", "stream", *_TRANSPORT_PARAMETERS}
        }
        context: dict[str, Any] = {
            "integration": _RESPONSES_INTEGRATION_VERSION,
            "provider": self.provider_id,
            "parameters": normalized_parameters,
        }

        semantic_key: str | None = normalized_input if isinstance(normalized_input, str) else None
        semantic_index: int | None = None
        if isinstance(normalized_input, list):
            for index in range(len(normalized_input) - 1, -1, -1):
                item = normalized_input[index]
                if isinstance(item, dict) and item.get("role") == "user" and isinstance(item.get("content"), str):
                    semantic_index = index
                    semantic_key = item["content"]
                    break

        if semantic_key:
            if semantic_index is None:
                context["input"] = {"semcache": "semantic-key"}
            else:
                context_input = list(cast(list[Any], normalized_input))
                selected = dict(context_input[semantic_index])
                selected["content"] = {"semcache": "semantic-key"}
                context_input[semantic_index] = selected
                context["input"] = context_input
            return _PreparedRequest(provider_request, semantic_key, context, True, False)

        exact_payload = {"input": normalized_input, "parameters": normalized_parameters}
        key = f"{_RESPONSES_INTEGRATION_VERSION}:{hashlib.sha256(dumps(exact_payload).encode('utf-8')).hexdigest()}"
        context["input"] = normalized_input
        return _PreparedRequest(provider_request, key, context, False, False)

    def _cache_options(self, prepared: _PreparedRequest) -> dict[str, Any]:
        options = super()._cache_options(prepared)
        options["metadata"] = {"integration": _RESPONSES_INTEGRATION_VERSION, "provider": self.provider_id}
        return options


ResponseDecoder = Callable[[dict[str, Any]], Any]


class _NativeResponseCodec:
    def __init__(self, response_type: type[Any] | None, response_decoder: ResponseDecoder | None) -> None:
        if response_type is not None and response_decoder is not None:
            raise ValueError("Provide response_type or response_decoder, not both.")
        self.response_type = response_type
        self.response_decoder = response_decoder
        self.observed_type: type[Any] | None = None

    def observe(self, response: Any) -> None:
        if self.response_type is None and self.response_decoder is None:
            self.observed_type = type(response)

    def decode(self, payload: Any) -> Any:
        if not isinstance(payload, dict):
            raise SerializationError("A cached OpenAI-compatible response must be a JSON object.")
        value = cast(dict[str, Any], loads(dumps(payload)))
        if self.response_decoder is not None:
            return self.response_decoder(value)
        response_type = self.response_type or self.observed_type
        if response_type is None:
            raise TypeError(
                "Cannot reconstruct a cold cached response for this provider. "
                "Pass response_type= or response_decoder= to wrap_openai()."
            )
        if response_type is dict:
            return value
        model_validate = getattr(response_type, "model_validate", None)
        if callable(model_validate):
            return model_validate(value)
        parse_obj = getattr(response_type, "parse_obj", None)
        if callable(parse_obj):
            return parse_obj(value)
        from_dict = getattr(response_type, "from_dict", None)
        if callable(from_dict):
            return from_dict(value)
        try:
            return response_type(**value)
        except TypeError as exc:
            raise TypeError(
                "Cannot reconstruct the provider's cached response type. "
                "Pass response_type= or response_decoder= to wrap_openai()."
            ) from exc


def _official_response_type(client: Any, module_name: str, type_name: str) -> type[Any] | None:
    if not type(client).__module__.startswith("openai"):
        return None
    try:
        module = importlib.import_module(module_name)
    except ImportError:
        return None
    response_type = getattr(module, type_name, None)
    return response_type if isinstance(response_type, type) else None


class _NativeCompletionsBase:
    def __init__(self, adapter: OpenAIChatCache, codec: _NativeResponseCodec) -> None:
        object.__setattr__(self, "_adapter", adapter)
        object.__setattr__(self, "_codec", codec)

    @property
    def original(self) -> ChatCompletionsResource:
        return cast(ChatCompletionsResource, self._adapter.completions)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.original, name)

    def __setattr__(self, name: str, value: Any) -> None:
        if name.startswith("_"):
            object.__setattr__(self, name, value)
        else:
            setattr(self.original, name, value)

    def __dir__(self) -> list[str]:
        return sorted(set(object.__dir__(self)) | set(dir(self.original)))

    def _native_sync(self, prepared: _PreparedRequest) -> Any:
        native: list[Any] = []

        def compute() -> dict[str, Any]:
            response = self.original.create(**prepared.provider_request)
            if inspect.isawaitable(response):
                close = getattr(response, "close", None)
                if callable(close):
                    close()
                raise TypeError("The supplied client is async and must be awaited.")
            self._codec.observe(response)
            native.append(response)
            return _response_dict(response)

        result = self._adapter.cache.get_or_compute(
            prepared.key,
            compute,
            return_result=True,
            **self._adapter._cache_options(prepared),
        )
        if native:
            return native[0]
        if not isinstance(result, CacheResult):
            raise RuntimeError("SemCache did not return cache provenance.")
        return self._codec.decode(result.value)

    async def _native_async(self, prepared: _PreparedRequest) -> Any:
        native: list[Any] = []

        async def compute() -> dict[str, Any]:
            response = await asyncio.to_thread(self.original.create, **prepared.provider_request)
            if inspect.isawaitable(response):
                response = await response
            self._codec.observe(response)
            native.append(response)
            return _response_dict(response)

        result: Any = await self._adapter.cache.aget_or_compute(
            prepared.key,
            compute,
            return_result=True,
            **self._adapter._cache_options(prepared),
        )
        if native:
            return native[0]
        if not isinstance(result, CacheResult):
            raise RuntimeError("SemCache did not return cache provenance.")
        return self._codec.decode(result.value)


class _SyncCompletionsProxy(_NativeCompletionsBase):
    def create(self, **request: Any) -> Any:
        prepared = self._adapter._prepare(request)
        if prepared.stream:
            return self.original.create(**prepared.provider_request)
        return self._native_sync(prepared)


class _AsyncCompletionsProxy(_NativeCompletionsBase):
    async def create(self, **request: Any) -> Any:
        prepared = self._adapter._prepare(request)
        if prepared.stream:
            response = await asyncio.to_thread(self.original.create, **prepared.provider_request)
            return await response if inspect.isawaitable(response) else response
        return await self._native_async(prepared)


class _ChatProxy:
    def __init__(self, original: Any, completions: _NativeCompletionsBase) -> None:
        object.__setattr__(self, "_original", original)
        object.__setattr__(self, "completions", completions)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._original, name)

    def __setattr__(self, name: str, value: Any) -> None:
        if name in {"_original", "completions"}:
            object.__setattr__(self, name, value)
        else:
            setattr(self._original, name, value)

    def __dir__(self) -> list[str]:
        return sorted(set(object.__dir__(self)) | set(dir(self._original)))


class OpenAIClientProxy:
    """A delegating client proxy returned by :func:`wrap_openai`."""

    def __init__(
        self,
        client: Any,
        adapter_options: Mapping[str, Any],
        response_type: type[Any] | None,
        response_decoder: ResponseDecoder | None,
        responses_response_type: type[Any] | None,
        responses_response_decoder: ResponseDecoder | None,
    ) -> None:
        try:
            original_chat = client.chat
            original_completions = original_chat.completions
        except AttributeError as exc:
            raise TypeError("The supplied client must expose client.chat.completions.create().") from exc
        adapter = OpenAIChatCache(adapter_options["cache"], original_completions, **adapter_options["chat_options"])
        codec = _NativeResponseCodec(response_type, response_decoder)
        proxy_type = _AsyncCompletionsProxy if inspect.iscoroutinefunction(original_completions.create) else _SyncCompletionsProxy
        object.__setattr__(self, "_client", client)
        object.__setattr__(self, "_adapter_options", dict(adapter_options))
        object.__setattr__(self, "_response_type", response_type)
        object.__setattr__(self, "_response_decoder", response_decoder)
        object.__setattr__(self, "_responses_response_type", responses_response_type)
        object.__setattr__(self, "_responses_response_decoder", responses_response_decoder)
        object.__setattr__(self, "chat", _ChatProxy(original_chat, proxy_type(adapter, codec)))
        original_responses = getattr(client, "responses", None)
        if original_responses is not None and callable(getattr(original_responses, "create", None)):
            responses_adapter = OpenAIResponsesCache(
                adapter_options["cache"], original_responses, **adapter_options["responses_options"]
            )
            responses_codec = _NativeResponseCodec(responses_response_type, responses_response_decoder)
            responses_proxy_type = (
                _AsyncCompletionsProxy
                if inspect.iscoroutinefunction(original_responses.create)
                else _SyncCompletionsProxy
            )
            object.__setattr__(self, "responses", responses_proxy_type(responses_adapter, responses_codec))

    @property
    def original_client(self) -> Any:
        return self._client

    @property
    def __class__(self) -> type[Any]:
        return type(self._client)

    @__class__.setter
    def __class__(self, value: type[Any]) -> None:
        self._client.__class__ = value

    def _rewrap(self, client: Any) -> OpenAIClientProxy:
        return OpenAIClientProxy(
            client,
            self._adapter_options,
            self._response_type,
            self._response_decoder,
            self._responses_response_type,
            self._responses_response_decoder,
        )

    def __getattr__(self, name: str) -> Any:
        attribute = getattr(self._client, name)
        if name in {"with_options", "copy"} and callable(attribute):
            return lambda *args, **kwargs: self._rewrap(attribute(*args, **kwargs))
        return attribute

    def __setattr__(self, name: str, value: Any) -> None:
        if name in {
            "_client",
            "_adapter_options",
            "_response_type",
            "_response_decoder",
            "_responses_response_type",
            "_responses_response_decoder",
            "chat",
            "responses",
        }:
            object.__setattr__(self, name, value)
        else:
            setattr(self._client, name, value)

    def __dir__(self) -> list[str]:
        return sorted(set(object.__dir__(self)) | set(dir(self._client)))

    def __repr__(self) -> str:
        return repr(self._client)

    def __str__(self) -> str:
        return str(self._client)

    def __enter__(self) -> OpenAIClientProxy:
        entered = self._client.__enter__()
        return self if entered is self._client else self._rewrap(entered)

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> Any:
        return self._client.__exit__(exc_type, exc_value, traceback)

    async def __aenter__(self) -> OpenAIClientProxy:
        entered = await self._client.__aenter__()
        return self if entered is self._client else self._rewrap(entered)

    async def __aexit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> Any:
        return await self._client.__aexit__(exc_type, exc_value, traceback)


def wrap_openai(
    client: ClientT,
    cache: SemanticCache,
    *,
    namespace: str = "openai.chat.completions",
    responses_namespace: str = "openai.responses",
    provider_id: str = "openai",
    ttl: float | None = None,
    threshold: float | None = None,
    top_k: int | None = None,
    policy: CachePolicy | None = None,
    response_type: type[Any] | None = None,
    response_decoder: ResponseDecoder | None = None,
    responses_response_type: type[Any] | None = None,
    responses_response_decoder: ResponseDecoder | None = None,
) -> ClientT:
    """Wrap a client while preserving its original static type for callers."""

    original = client.original_client if isinstance(client, OpenAIClientProxy) else client
    detected_type = response_type or (
        _official_response_type(original, "openai.types.chat", "ChatCompletion")
        if response_decoder is None
        else None
    )
    detected_responses_type = responses_response_type or (
        _official_response_type(original, "openai.types.responses", "Response")
        if responses_response_decoder is None
        else None
    )
    proxy = OpenAIClientProxy(
        original,
        {
            "cache": cache,
            "chat_options": {
                "namespace": namespace,
                "provider_id": provider_id,
                "ttl": ttl,
                "threshold": threshold,
                "top_k": top_k,
                "policy": policy,
            },
            "responses_options": {
                "namespace": responses_namespace,
                "provider_id": provider_id,
                "ttl": ttl,
                "threshold": threshold,
                "top_k": top_k,
                "policy": policy,
            },
        },
        detected_type,
        response_decoder,
        detected_responses_type,
        responses_response_decoder,
    )
    return cast(ClientT, proxy)


def unwrap_openai(client: ClientT) -> ClientT:
    """Return the provider client underneath a SemCache proxy."""

    if isinstance(client, OpenAIClientProxy):
        return cast(ClientT, client.original_client)
    return client
