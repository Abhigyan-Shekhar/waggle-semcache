from __future__ import annotations

import asyncio
import hashlib
import inspect
import logging
import warnings
from typing import Any

from langchain_core._api import LangChainBetaWarning
from langchain_core.caches import RETURN_VAL_TYPE, BaseCache
from langchain_core.load import dumps as langchain_dumps
from langchain_core.load import loads as langchain_loads
from langchain_core.outputs import Generation

from ..cache import SemanticCache
from ..models import CacheResult
from ..policy import CachePolicy

_INTEGRATION_VERSION = "langchain-v1"
logger = logging.getLogger(__name__)


def _deserialize_generation(payload: str) -> Generation:
    options: dict[str, Any] = {"secrets_from_env": False}
    if "allowed_objects" in inspect.signature(langchain_loads).parameters:
        options["allowed_objects"] = "core"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", LangChainBetaWarning)
        value = langchain_loads(payload, **options)
    if not isinstance(value, Generation):
        raise TypeError("The cached LangChain value is not a Generation.")
    return value


class SemCacheLangChainCache(BaseCache):
    """A native LangChain cache backed by :class:`SemanticCache`.

    LangChain supplies the serialized prompt as the semantic key and its complete
    LLM configuration string as context. The context is fingerprinted by SemCache,
    so different models or invocation settings cannot share a cached generation.
    """

    def __init__(
        self,
        cache: SemanticCache,
        *,
        namespace: str = "langchain",
        ttl: float | None = None,
        threshold: float | None = None,
        top_k: int | None = None,
        semantic: bool = True,
        policy: CachePolicy | None = None,
    ) -> None:
        self.cache = cache
        self.namespace = namespace
        self.ttl = ttl
        self.threshold = threshold
        self.top_k = top_k
        self.semantic = semantic
        self.policy = policy

    @staticmethod
    def _context(llm_string: str) -> dict[str, str]:
        return {"llm_string": llm_string}

    @staticmethod
    def _configuration_fingerprint(llm_string: str) -> str:
        return hashlib.sha256(llm_string.encode("utf-8")).hexdigest()

    def _lookup_options(self, llm_string: str) -> dict[str, Any]:
        return {
            "namespace": self.namespace,
            "context": self._context(llm_string),
            "metadata_filter": {"llm_fingerprint": self._configuration_fingerprint(llm_string)},
            "threshold": self.threshold,
            "top_k": self.top_k,
            "semantic": self.semantic,
            "policy": self.policy,
        }

    def _decode(self, result: CacheResult) -> RETURN_VAL_TYPE | None:
        if not result.hit:
            return None
        try:
            if not isinstance(result.value, list) or not all(isinstance(item, str) for item in result.value):
                raise TypeError("The cached LangChain payload is malformed.")
            return [_deserialize_generation(item) for item in result.value]
        except (ImportError, TypeError, ValueError) as exc:
            logger.warning("Ignoring an unreadable LangChain cache entry: %s", exc)
            if result.entry_id is not None:
                self.cache.invalidate(entry_id=result.entry_id)
            return None

    def lookup(self, prompt: str, llm_string: str) -> RETURN_VAL_TYPE | None:
        """Return cached generations for a compatible prompt and LLM configuration."""
        return self._decode(self.cache.get(prompt, **self._lookup_options(llm_string)))

    def _policy_allows_update(self, prompt: str, llm_string: str) -> bool:
        context = self._context(llm_string)
        decision = self.cache._policy_decision(prompt, self.namespace, context, self.policy)
        return decision.cacheable

    def update(self, prompt: str, llm_string: str, return_val: RETURN_VAL_TYPE) -> None:
        """Store LangChain generations without using pickle."""
        if not self._policy_allows_update(prompt, llm_string):
            return
        payload = [langchain_dumps(generation) for generation in return_val]
        self.cache.set(
            prompt,
            payload,
            namespace=self.namespace,
            context=self._context(llm_string),
            ttl=self.ttl,
            metadata={
                "integration": "langchain",
                "integration_version": _INTEGRATION_VERSION,
                "llm_fingerprint": self._configuration_fingerprint(llm_string),
            },
            provider="langchain",
            policy=self.policy,
        )

    def clear(self, **kwargs: Any) -> None:
        """Clear only this adapter's namespace."""
        del kwargs
        self.cache.clear(namespace=self.namespace)

    async def alookup(self, prompt: str, llm_string: str) -> RETURN_VAL_TYPE | None:
        """Async cache lookup that keeps embedding and SQLite work off the event loop."""
        result = await self.cache.aget(prompt, **self._lookup_options(llm_string))
        return self._decode(result)

    async def aupdate(self, prompt: str, llm_string: str, return_val: RETURN_VAL_TYPE) -> None:
        """Async cache update that keeps embedding and SQLite work off the event loop."""
        if not self._policy_allows_update(prompt, llm_string):
            return
        payload = [langchain_dumps(generation) for generation in return_val]
        await self.cache.aset(
            prompt,
            payload,
            namespace=self.namespace,
            context=self._context(llm_string),
            ttl=self.ttl,
            metadata={
                "integration": "langchain",
                "integration_version": _INTEGRATION_VERSION,
                "llm_fingerprint": self._configuration_fingerprint(llm_string),
            },
            provider="langchain",
            policy=self.policy,
        )

    async def aclear(self, **kwargs: Any) -> None:
        """Clear only this adapter's namespace without blocking the event loop."""
        del kwargs
        await asyncio.to_thread(self.cache.clear, namespace=self.namespace)

    def explain(self, prompt: str, llm_string: str) -> CacheResult:
        """Expose SemCache's match decision for a LangChain request."""
        return self.cache.explain(prompt, **self._lookup_options(llm_string))


__all__ = ["SemCacheLangChainCache"]
