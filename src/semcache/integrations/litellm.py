from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import litellm
from litellm.caching.base_cache import BaseCache
from litellm.caching.caching import Cache, CacheMode
from litellm.types.caching import LiteLLMCacheType

from ..cache import SemanticCache
from ..models import CacheResult
from ..policy import CachePolicy
from ..serialization import dumps, loads
from .openai import _json_compatible

_INTEGRATION_VERSION = "litellm-v1"
_SUPPORTED_CALL_TYPES: list[Any] = ["completion", "acompletion"]
_TENANT_SCOPE_FIELDS = ("user_api_key", "user_api_key_team_id", "user_api_key_org_id")


@dataclass(frozen=True, slots=True)
class _PreparedLookup:
    key: str
    context: dict[str, Any]
    semantic: bool
    scope_fingerprint: str


class SemCacheLiteLLMBackend(BaseCache):
    """A native LiteLLM cache backend backed by :class:`SemanticCache`."""

    def __init__(
        self,
        cache: SemanticCache,
        *,
        namespace: str = "litellm",
        ttl: float | None = None,
        threshold: float | None = None,
        top_k: int | None = None,
        semantic: bool = True,
        policy: CachePolicy | None = None,
    ) -> None:
        super().__init__(default_ttl=60)
        if not namespace:
            raise ValueError("namespace cannot be empty.")
        self.cache = cache
        self.namespace = namespace
        self.ttl = ttl
        self.threshold = threshold
        self.top_k = top_k
        self.semantic = semantic
        self.policy = policy

    @staticmethod
    def _scope_fingerprint(key: str) -> str:
        return hashlib.sha256(key.encode("utf-8")).hexdigest()

    @staticmethod
    def _context_fingerprint(prepared: _PreparedLookup) -> str:
        return hashlib.sha256(dumps(prepared.context).encode("utf-8")).hexdigest()

    @staticmethod
    def _prompt_data(kwargs: Mapping[str, Any]) -> Any:
        if "messages" in kwargs:
            return kwargs["messages"]
        if "input" in kwargs:
            return kwargs["input"]
        return None

    def _prepare(self, key: str, kwargs: Mapping[str, Any]) -> _PreparedLookup:
        scope_fingerprint = self._scope_fingerprint(key)
        context: dict[str, Any] = {
            "integration": _INTEGRATION_VERSION,
            "litellm_scope": key,
        }
        prompt_data = _json_compatible(self._prompt_data(kwargs))

        semantic_key: str | None = prompt_data if isinstance(prompt_data, str) and prompt_data else None
        semantic_index: int | None = None
        if isinstance(prompt_data, list):
            for index in range(len(prompt_data) - 1, -1, -1):
                message = prompt_data[index]
                if (
                    isinstance(message, dict)
                    and message.get("role") == "user"
                    and isinstance(message.get("content"), str)
                    and message["content"]
                ):
                    semantic_index = index
                    semantic_key = message["content"]
                    break

        if self.semantic and semantic_key is not None:
            if semantic_index is None:
                context["input"] = {"semcache": "semantic-key"}
            else:
                context_messages = list(prompt_data)
                selected = dict(context_messages[semantic_index])
                selected["content"] = {"semcache": "semantic-key"}
                context_messages[semantic_index] = selected
                context["messages"] = context_messages
            return _PreparedLookup(semantic_key, context, True, scope_fingerprint)

        exact_material = {"prompt": prompt_data, "scope": key}
        exact_key = f"{_INTEGRATION_VERSION}:{hashlib.sha256(dumps(exact_material).encode('utf-8')).hexdigest()}"
        context["prompt"] = prompt_data
        return _PreparedLookup(exact_key, context, False, scope_fingerprint)

    def _lookup_options(self, prepared: _PreparedLookup) -> dict[str, Any]:
        options: dict[str, Any] = {
            "namespace": self.namespace,
            "context": prepared.context,
            "metadata_filter": {
                "litellm_scope": prepared.scope_fingerprint,
                "request_context": self._context_fingerprint(prepared),
            },
            "semantic": prepared.semantic,
            "policy": self.policy,
        }
        if self.threshold is not None:
            options["threshold"] = self.threshold
        if self.top_k is not None:
            options["top_k"] = self.top_k
        return options

    def _ttl(self, kwargs: Mapping[str, Any]) -> float | None:
        value = kwargs.get("ttl", self.ttl)
        if value is None:
            return None
        try:
            ttl = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError("LiteLLM cache ttl must be a number or None.") from exc
        if ttl < 0:
            raise ValueError("LiteLLM cache ttl must be non-negative or None.")
        return ttl

    def _metadata(self, prepared: _PreparedLookup) -> dict[str, str]:
        return {
            "integration": "litellm",
            "integration_version": _INTEGRATION_VERSION,
            "litellm_scope": prepared.scope_fingerprint,
            "request_context": self._context_fingerprint(prepared),
        }

    def _policy_allows_update(self, prepared: _PreparedLookup) -> bool:
        decision = self.cache._policy_decision(
            prepared.key,
            self.namespace,
            prepared.context,
            self.policy,
        )
        return decision.cacheable

    @staticmethod
    def _payload(value: Any) -> Any:
        return loads(dumps(_json_compatible(value)))

    def get_cache(self, key: str, **kwargs: Any) -> Any | None:
        """Return LiteLLM's cached response envelope or ``None`` on a miss."""
        if kwargs.get("stream"):
            return None
        prepared = self._prepare(key, kwargs)
        result = self.cache.get(prepared.key, **self._lookup_options(prepared))
        return result.value if result.hit else None

    def set_cache(self, key: str, value: Any, **kwargs: Any) -> None:
        """Store a LiteLLM response envelope as JSON."""
        if kwargs.get("stream"):
            return
        prepared = self._prepare(key, kwargs)
        if not self._policy_allows_update(prepared):
            return
        self.cache.set(
            prepared.key,
            self._payload(value),
            namespace=self.namespace,
            context=prepared.context,
            metadata=self._metadata(prepared),
            provider="litellm",
            ttl=self._ttl(kwargs),
            policy=self.policy,
        )

    async def async_get_cache(self, key: str, **kwargs: Any) -> Any | None:
        """Async cache lookup using SemCache's non-blocking adapter."""
        if kwargs.get("stream"):
            return None
        prepared = self._prepare(key, kwargs)
        result = await self.cache.aget(prepared.key, **self._lookup_options(prepared))
        return result.value if result.hit else None

    async def async_set_cache(self, key: str, value: Any, **kwargs: Any) -> None:
        """Async cache update using SemCache's non-blocking adapter."""
        if kwargs.get("stream"):
            return
        prepared = self._prepare(key, kwargs)
        if not self._policy_allows_update(prepared):
            return
        await self.cache.aset(
            prepared.key,
            self._payload(value),
            namespace=self.namespace,
            context=prepared.context,
            metadata=self._metadata(prepared),
            provider="litellm",
            ttl=self._ttl(kwargs),
            policy=self.policy,
        )

    async def async_set_cache_pipeline(
        self,
        cache_list: Sequence[tuple[str, Any]],
        **kwargs: Any,
    ) -> None:
        for key, value in cache_list:
            await self.async_set_cache(key, value, **kwargs)

    async def batch_cache_write(self, key: str, value: Any, **kwargs: Any) -> None:
        await self.async_set_cache(key, value, **kwargs)

    def flush_cache(self) -> None:
        """Clear only this LiteLLM backend's namespace."""
        self.cache.clear(namespace=self.namespace)

    async def disconnect(self) -> None:
        """SemCache owns no network connection to close."""

    async def ping(self) -> bool:
        return self.cache.storage.integrity() == "ok"

    async def test_connection(self) -> dict[str, str]:
        integrity = self.cache.storage.integrity()
        if integrity == "ok":
            return {"status": "success", "message": "SemCache SQLite integrity check passed."}
        return {"status": "failed", "message": integrity, "error": integrity}

    def explain(self, key: str, **kwargs: Any) -> CacheResult:
        """Inspect SemCache's decision for a LiteLLM-generated cache key."""
        prepared = self._prepare(key, kwargs)
        return self.cache.explain(prepared.key, **self._lookup_options(prepared))


def make_litellm_cache(
    cache: SemanticCache,
    *,
    namespace: str = "litellm",
    ttl: float | None = None,
    threshold: float | None = None,
    top_k: int | None = None,
    semantic: bool = True,
    policy: CachePolicy | None = None,
    default_on: bool = True,
) -> Cache:
    """Build a LiteLLM ``Cache`` using SemCache as its semantic backend."""
    mode = CacheMode.default_on if default_on else CacheMode.default_off
    configured = Cache(type=LiteLLMCacheType.LOCAL, mode=mode, supported_call_types=list(_SUPPORTED_CALL_TYPES))
    original_get_cache_key = configured.get_cache_key

    def semantic_scope_key(**request: Any) -> str:
        scope_request = dict(request)
        for prompt_field in ("messages", "prompt", "input"):
            scope_request.pop(prompt_field, None)
        scope = original_get_cache_key(**scope_request)
        metadata_value = request.get("metadata")
        metadata: Mapping[str, Any] = metadata_value if isinstance(metadata_value, Mapping) else {}
        litellm_params = request.get("litellm_params")
        nested_metadata: Mapping[str, Any] = {}
        if isinstance(litellm_params, Mapping) and isinstance(litellm_params.get("metadata"), Mapping):
            nested_metadata = litellm_params["metadata"]
        tenant_scope = {
            field: metadata.get(field, nested_metadata.get(field))
            for field in _TENANT_SCOPE_FIELDS
            if metadata.get(field, nested_metadata.get(field)) is not None
        }
        if tenant_scope:
            material = {"scope": scope, "tenant": _json_compatible(tenant_scope)}
            return hashlib.sha256(dumps(material).encode("utf-8")).hexdigest()
        return scope

    configured.get_cache_key = semantic_scope_key  # type: ignore[method-assign]
    configured.cache = SemCacheLiteLLMBackend(
        cache,
        namespace=namespace,
        ttl=ttl,
        threshold=threshold,
        top_k=top_k,
        semantic=semantic,
        policy=policy,
    )
    configured.type = LiteLLMCacheType.REDIS_SEMANTIC
    configured.ttl = ttl
    return configured


def enable_litellm(cache: SemanticCache, **kwargs: Any) -> Cache:
    """Enable SemCache globally for existing LiteLLM completion calls."""
    configured = make_litellm_cache(cache, **kwargs)
    litellm.cache = configured
    return configured


__all__ = ["SemCacheLiteLLMBackend", "enable_litellm", "make_litellm_cache"]
