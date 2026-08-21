from __future__ import annotations

import asyncio
import inspect
import threading
import time
import uuid
import warnings
from collections.abc import Awaitable, Callable, Iterable, Mapping
from datetime import UTC, datetime, timedelta
from functools import wraps
from pathlib import Path
from typing import Any, Literal, TypeVar, cast

from .embeddings import DEFAULT_MODEL_NAME, DEFAULT_MODEL_REVISION, EmbeddingProvider, LocalEmbeddingProvider
from .fingerprint import context_fingerprint, invariant_fingerprint, normalize_key
from .index import HNSWVectorIndex, LocalVectorIndex
from .models import CacheEntry, CacheResult, CandidateExplanation
from .policy import CachePolicy, CachePolicyDecision, CacheRequest
from .storage import SCHEMA_VERSION, SQLiteStorage
from .verifier import CacheVerifier, DeterministicVerifier

T = TypeVar("T")


class SemanticCache:
    def __init__(
        self,
        path: str | Path,
        *,
        similarity_threshold: float = 0.85,
        top_k: int = 5,
        embedding_provider: EmbeddingProvider | None = None,
        embedding_model: str = DEFAULT_MODEL_NAME,
        embedding_revision: str | None = DEFAULT_MODEL_REVISION,
        default_ttl: float | None = None,
        context_fields: Iterable[str] | None = None,
        ignore_context_fields: Iterable[str] = (),
        verifier: CacheVerifier | None = None,
        policy: CachePolicy | None = None,
        index_backend: Literal["exact", "hnsw"] = "exact",
        index_path: str | Path | None = None,
    ) -> None:
        if not 0.0 <= similarity_threshold <= 1.0:
            raise ValueError("similarity_threshold must be between 0 and 1.")
        if top_k < 1:
            raise ValueError("top_k must be at least 1.")
        if default_ttl is not None and default_ttl < 0:
            raise ValueError("default_ttl must be non-negative or None.")
        if index_backend not in {"exact", "hnsw"}:
            raise ValueError("index_backend must be 'exact' or 'hnsw'.")
        self.storage = SQLiteStorage(path)
        self.embedding_provider = embedding_provider or LocalEmbeddingProvider(
            embedding_model, revision=embedding_revision
        )
        self.index_backend = index_backend
        self._exact_index = LocalVectorIndex()
        self.index = (
            HNSWVectorIndex(self.storage, directory=index_path) if index_backend == "hnsw" else self._exact_index
        )
        self.similarity_threshold = similarity_threshold
        self.top_k = top_k
        self.default_ttl = default_ttl
        self.context_fields = tuple(context_fields) if context_fields is not None else None
        self.ignore_context_fields = tuple(ignore_context_fields)
        self.verifier = verifier or DeterministicVerifier()
        self.policy = policy
        self._locks_guard = threading.Lock()
        self._key_locks: dict[str, threading.Lock] = {}
        self._async_locks_guard = asyncio.Lock()
        self._async_key_locks: dict[str, asyncio.Lock] = {}

    def _context_hash(self, context: Mapping[str, Any] | None) -> str | None:
        return context_fingerprint(context, fields=self.context_fields, ignore_fields=self.ignore_context_fields)

    def _policy_decision(
        self,
        key: str,
        namespace: str,
        context: Mapping[str, Any] | None,
        policy: CachePolicy | None,
    ) -> CachePolicyDecision:
        evaluator = policy if policy is not None else self.policy
        if evaluator is None:
            return CachePolicyDecision()
        decision = evaluator(CacheRequest(key=key, namespace=namespace, context=context))
        if not isinstance(decision, CachePolicyDecision):
            raise TypeError("Cache policies must return CachePolicyDecision.")
        return decision

    @staticmethod
    def _metadata_matches(entry: CacheEntry, metadata_filter: Mapping[str, Any] | None) -> bool:
        return metadata_filter is None or all(
            entry.metadata.get(key) == value for key, value in metadata_filter.items()
        )

    def _validate(
        self,
        entry: CacheEntry,
        *,
        context_hash: str | None,
        invariant_hash: str | None,
        metadata_filter: Mapping[str, Any] | None,
        query: str,
        similarity: float,
        context: dict[str, Any] | None,
    ) -> str | None:
        if entry.invalidated:
            return "invalidated"
        if entry.expired:
            return "expired"
        if entry.context_hash != context_hash:
            return "context mismatch"
        if entry.invariant_hash != invariant_hash:
            return "invariant mismatch"
        if not self._metadata_matches(entry, metadata_filter):
            return "metadata mismatch"
        if not self.verifier.verify(query, entry, similarity, context):
            return "verifier rejected"
        return None

    def get(
        self,
        key: str,
        *,
        namespace: str = "default",
        threshold: float | None = None,
        top_k: int | None = None,
        context: Mapping[str, Any] | None = None,
        metadata_filter: Mapping[str, Any] | None = None,
        policy: CachePolicy | None = None,
        semantic: bool = True,
        debug: bool = False,
    ) -> CacheResult:
        started = time.perf_counter()
        if threshold is not None and not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be between 0 and 1.")
        if top_k is not None and top_k < 1:
            raise ValueError("top_k must be at least 1.")
        normalized = normalize_key(key)
        context_dict = dict(context) if context is not None else None
        decision = self._policy_decision(key, namespace, context_dict, policy)
        if not decision.cacheable:
            latency = (time.perf_counter() - started) * 1000
            return CacheResult(False, None, None, "bypass", None, latency, reason=decision.reason)
        fingerprint = self._context_hash(context)
        invariant_hash = invariant_fingerprint(decision.invariants, policy_version=decision.policy_version)
        explanations: list[CandidateExplanation] = []

        for entry in self.storage.exact_candidates(normalized, namespace, self.embedding_provider.model_id):
            reason = self._validate(
                entry,
                context_hash=fingerprint,
                invariant_hash=invariant_hash,
                metadata_filter=metadata_filter,
                query=key,
                similarity=1.0,
                context=context_dict,
            )
            explanations.append(CandidateExplanation(entry.id, entry.key, 1.0, reason is None, reason or "accepted"))
            if reason is None:
                latency = (time.perf_counter() - started) * 1000
                self.storage.record_hit(entry.id, "exact", latency)
                return CacheResult(
                    True,
                    entry.value,
                    entry.id,
                    "exact",
                    1.0,
                    latency,
                    entry.created_at,
                    entry.metadata,
                    tuple(explanations) if debug else (),
                )

        if semantic:
            vectors = self.embedding_provider.embed([key])
            if len(vectors) != 1:
                raise ValueError("Embedding provider must return exactly one vector for one input.")
            if isinstance(self.index, HNSWVectorIndex):
                approximate = self.index.search(
                    vectors[0], namespace, self.embedding_provider.model_id, max((top_k or self.top_k) * 4, 32)
                )
                candidates = self.storage.entries_by_ids([entry_id for entry_id, _ in approximate])
                candidates = [entry for entry in candidates if entry.normalized_key != normalized]
                ranked = self._exact_index.search(vectors[0], candidates, top_k or self.top_k)
            else:
                candidates = self.storage.semantic_candidates(namespace, self.embedding_provider.model_id)
                candidates = [entry for entry in candidates if entry.normalized_key != normalized]
                ranked = self.index.search(vectors[0], candidates, top_k or self.top_k)
            active_threshold = self.similarity_threshold if threshold is None else threshold
            for entry, similarity in ranked:
                reason = (
                    "below threshold"
                    if similarity < active_threshold
                    else self._validate(
                        entry,
                        context_hash=fingerprint,
                        invariant_hash=invariant_hash,
                        metadata_filter=metadata_filter,
                        query=key,
                        similarity=similarity,
                        context=context_dict,
                    )
                )
                explanations.append(
                    CandidateExplanation(entry.id, entry.key, similarity, reason is None, reason or "accepted")
                )
                if reason is None:
                    latency = (time.perf_counter() - started) * 1000
                    self.storage.record_hit(entry.id, "semantic", latency)
                    return CacheResult(
                        True,
                        entry.value,
                        entry.id,
                        "semantic",
                        similarity,
                        latency,
                        entry.created_at,
                        entry.metadata,
                        tuple(explanations) if debug else (),
                    )

        latency = (time.perf_counter() - started) * 1000
        self.storage.record_miss(latency)
        return CacheResult(False, None, None, "miss", None, latency, candidates=tuple(explanations) if debug else ())

    def set(
        self,
        key: str,
        value: Any,
        *,
        namespace: str = "default",
        ttl: float | None = None,
        context: Mapping[str, Any] | None = None,
        metadata: Mapping[str, Any] | None = None,
        provider: str | None = None,
        model: str | None = None,
        policy: CachePolicy | None = None,
    ) -> CacheEntry:
        return self.set_many(
            [(key, value)],
            namespace=namespace,
            ttl=ttl,
            context=context,
            metadata=metadata,
            provider=provider,
            model=model,
            policy=policy,
        )[0]

    def set_many(
        self,
        items: Iterable[tuple[str, Any]],
        *,
        namespace: str = "default",
        ttl: float | None = None,
        context: Mapping[str, Any] | None = None,
        metadata: Mapping[str, Any] | None = None,
        provider: str | None = None,
        model: str | None = None,
        policy: CachePolicy | None = None,
    ) -> list[CacheEntry]:
        values = list(items)
        if not values:
            return []
        normalized_keys = [normalize_key(key) for key, _ in values]
        context_dict = dict(context) if context is not None else None
        decisions = [self._policy_decision(key, namespace, context_dict, policy) for key, _ in values]
        for (key, _), decision in zip(values, decisions, strict=True):
            if not decision.cacheable:
                raise ValueError(f"Cache policy bypassed {key!r}: {decision.reason}")
        invariant_hashes = [
            invariant_fingerprint(decision.invariants, policy_version=decision.policy_version)
            for decision in decisions
        ]
        effective_ttl = self.default_ttl if ttl is None else ttl
        if effective_ttl is not None and effective_ttl < 0:
            raise ValueError("ttl must be non-negative or None.")
        from .serialization import dumps

        metadata_dict = dict(metadata or {})
        dumps(metadata_dict)
        for _, value in values:
            dumps(value)
        vectors = self.embedding_provider.embed([key for key, _ in values])
        if len(vectors) != len(values) or any(not vector for vector in vectors):
            raise ValueError("Embedding provider returned an invalid number of vectors or an empty vector.")
        dimensions = {len(vector) for vector in vectors}
        if len(dimensions) != 1:
            raise ValueError("Embedding provider returned vectors with inconsistent dimensions.")
        now = datetime.now(UTC)
        expires_at = now + timedelta(seconds=effective_ttl) if effective_ttl is not None else None
        fingerprint = self._context_hash(context)
        entries = [
            CacheEntry(
                id=str(uuid.uuid4()),
                key=key,
                normalized_key=normalized,
                value=value,
                embedding=vector,
                embedding_model=self.embedding_provider.model_id,
                namespace=namespace,
                created_at=now,
                updated_at=now,
                expires_at=expires_at,
                context_hash=fingerprint,
                invariant_hash=invariant_hash,
                metadata=dict(metadata_dict),
                provider=provider,
                model=model,
                schema_version=SCHEMA_VERSION,
            )
            for (key, value), normalized, vector, invariant_hash in zip(
                values, normalized_keys, vectors, invariant_hashes, strict=True
            )
        ]
        self.storage.insert_many(entries)
        if isinstance(self.index, HNSWVectorIndex):
            try:
                self.index.add(entries)
            except (OSError, RuntimeError, ValueError):
                warnings.warn(
                    "Entries were committed to SQLite, but the HNSW sidecar update failed; "
                    "semantic lookup will rebuild it from SQLite.",
                    RuntimeWarning,
                    stacklevel=2,
                )
        return entries

    def explain(self, key: str, **kwargs: Any) -> CacheResult:
        kwargs["debug"] = True
        return self.get(key, **kwargs)

    def _lock_for(self, lock_key: str) -> threading.Lock:
        with self._locks_guard:
            return self._key_locks.setdefault(lock_key, threading.Lock())

    def get_or_compute(
        self, key: str, compute: Callable[[], T], *, return_result: bool = False, **kwargs: Any
    ) -> T | CacheResult:
        lookup_keys = {
            name: kwargs[name]
            for name in ("namespace", "threshold", "top_k", "context", "metadata_filter", "policy", "semantic")
            if name in kwargs
        }
        result = self.get(key, **lookup_keys)
        if result.match_type == "bypass":
            value = compute()
            if return_result:
                return CacheResult(False, value, None, "bypass", None, result.latency_ms, reason=result.reason)
            return value
        if result.hit:
            return result if return_result else cast(T, result.value)
        lock_key = f"{lookup_keys.get('namespace', 'default')}:{normalize_key(key)}:{self._context_hash(kwargs.get('context'))}"
        with self._lock_for(lock_key):
            result = self.get(key, **lookup_keys)
            if result.match_type == "bypass":
                value = compute()
                if return_result:
                    return CacheResult(False, value, None, "bypass", None, result.latency_ms, reason=result.reason)
                return value
            if result.hit:
                return result if return_result else cast(T, result.value)
            value = compute()
            set_keys = {
                name: kwargs[name]
                for name in ("namespace", "ttl", "context", "metadata", "provider", "model", "policy")
                if name in kwargs
            }
            entry = self.set(key, value, **set_keys)
            if return_result:
                return CacheResult(
                    False, value, entry.id, "miss", None, result.latency_ms, entry.created_at, entry.metadata
                )
            return value

    async def aget(self, key: str, **kwargs: Any) -> CacheResult:
        return await asyncio.to_thread(self.get, key, **kwargs)

    async def aset(self, key: str, value: Any, **kwargs: Any) -> CacheEntry:
        return await asyncio.to_thread(self.set, key, value, **kwargs)

    async def aset_many(self, items: Iterable[tuple[str, Any]], **kwargs: Any) -> list[CacheEntry]:
        values = list(items)
        return await asyncio.to_thread(self.set_many, values, **kwargs)

    async def aget_or_compute(
        self, key: str, compute: Callable[[], Awaitable[T] | T], *, return_result: bool = False, **kwargs: Any
    ) -> T | CacheResult:
        lookup_keys = {
            name: kwargs[name]
            for name in ("namespace", "threshold", "top_k", "context", "metadata_filter", "policy", "semantic")
            if name in kwargs
        }
        result = await self.aget(key, **lookup_keys)
        if result.match_type == "bypass":
            computed = compute()
            value = await computed if inspect.isawaitable(computed) else computed
            if return_result:
                return CacheResult(False, value, None, "bypass", None, result.latency_ms, reason=result.reason)
            return value
        if result.hit:
            return result if return_result else cast(T, result.value)
        lock_key = f"{lookup_keys.get('namespace', 'default')}:{normalize_key(key)}:{self._context_hash(kwargs.get('context'))}"
        async with self._async_locks_guard:
            lock = self._async_key_locks.setdefault(lock_key, asyncio.Lock())
        async with lock:
            result = await self.aget(key, **lookup_keys)
            if result.match_type == "bypass":
                computed = compute()
                value = await computed if inspect.isawaitable(computed) else computed
                if return_result:
                    return CacheResult(False, value, None, "bypass", None, result.latency_ms, reason=result.reason)
                return value
            if result.hit:
                return result if return_result else cast(T, result.value)
            computed = compute()
            value = await computed if inspect.isawaitable(computed) else computed
            set_keys = {
                name: kwargs[name]
                for name in ("namespace", "ttl", "context", "metadata", "provider", "model", "policy")
                if name in kwargs
            }
            entry = await self.aset(key, value, **set_keys)
            if return_result:
                return CacheResult(
                    False, value, entry.id, "miss", None, result.latency_ms, entry.created_at, entry.metadata
                )
            return value

    def invalidate(self, *, entry_id: str | None = None, key: str | None = None, namespace: str = "default") -> int:
        if entry_id is None and key is None:
            raise ValueError("Provide entry_id or key.")
        return self.storage.invalidate(
            entry_id=entry_id,
            normalized_key=normalize_key(key) if key is not None else None,
            namespace=None if entry_id is not None else namespace,
        )

    def invalidate_where(self, metadata: Mapping[str, Any], *, namespace: str | None = None) -> int:
        return self.storage.invalidate(namespace=namespace, metadata=metadata)

    def clear(self, *, namespace: str | None = None) -> int:
        return self.storage.clear(namespace)

    def clear_expired(self) -> int:
        return self.storage.clear_expired()

    def stats(self) -> dict[str, Any]:
        return self.storage.stats()

    def rebuild_index(self, *, namespace: str | None = None) -> dict[str, int]:
        entries = self.storage.rebuild_vector_index(self.embedding_provider.model_id)
        entries = [entry for entry in entries if not entry.invalidated]
        if namespace is not None:
            entries = [entry for entry in entries if entry.namespace == namespace]
            if isinstance(self.index, HNSWVectorIndex) and not entries:
                self.index.remove_scope(namespace, self.embedding_provider.model_id)
        elif isinstance(self.index, HNSWVectorIndex):
            self.index.prune_model(self.embedding_provider.model_id, {entry.namespace for entry in entries})
        return self.index.rebuild(entries)

    def semantic(
        self,
        *,
        key: Callable[..., str] | None = None,
        context: Callable[..., Mapping[str, Any]] | None = None,
        **options: Any,
    ) -> Callable[[Callable[..., T]], Callable[..., T]]:
        return self._decorator(key=key, context=context, semantic=True, options=options)

    def exact(
        self,
        *,
        key: Callable[..., str] | None = None,
        context: Callable[..., Mapping[str, Any]] | None = None,
        **options: Any,
    ) -> Callable[[Callable[..., T]], Callable[..., T]]:
        return self._decorator(key=key, context=context, semantic=False, options=options)

    def _decorator(
        self,
        *,
        key: Callable[..., str] | None,
        context: Callable[..., Mapping[str, Any]] | None,
        semantic: bool,
        options: dict[str, Any],
    ) -> Callable[[Callable[..., T]], Callable[..., T]]:
        def decorate(function: Callable[..., T]) -> Callable[..., T]:
            def cache_key(args: tuple[Any, ...], kwargs: dict[str, Any]) -> str:
                if key is not None:
                    return key(*args, **kwargs)
                bound = inspect.signature(function).bind(*args, **kwargs)
                bound.apply_defaults()
                from .serialization import dumps

                return f"{function.__module__}.{function.__qualname__}:{dumps(bound.arguments)}"

            if inspect.iscoroutinefunction(function):

                @wraps(function)
                async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
                    call_options = dict(options)
                    call_options["semantic"] = semantic
                    if context is not None:
                        call_options["context"] = context(*args, **kwargs)
                    return await self.aget_or_compute(
                        cache_key(args, kwargs), lambda: function(*args, **kwargs), **call_options
                    )

                return cast(Callable[..., T], async_wrapper)

            @wraps(function)
            def wrapper(*args: Any, **kwargs: Any) -> Any:
                call_options = dict(options)
                call_options["semantic"] = semantic
                if context is not None:
                    call_options["context"] = context(*args, **kwargs)
                return self.get_or_compute(cache_key(args, kwargs), lambda: function(*args, **kwargs), **call_options)

            return cast(Callable[..., T], wrapper)

        return decorate
