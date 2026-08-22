from __future__ import annotations

import asyncio
import hashlib
import inspect
import os
import threading
import time
import uuid
import warnings
from collections.abc import Awaitable, Callable, Iterable, Mapping
from datetime import UTC, datetime, timedelta
from functools import wraps
from pathlib import Path
from typing import Any, Literal, TypeVar, cast

from .embeddings import DEFAULT_MODEL_NAME, DEFAULT_MODEL_REVISION, EmbeddingProvider
from .exceptions import MissingEmbeddingProviderError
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
        max_entries: int | None = None,
        max_size_mb: float | None = None,
        eviction: Literal["lru", "fifo"] = "lru",
        max_semantic_candidates: int = 1024,
        cross_process_singleflight: bool = False,
        lease_ttl: float = 60.0,
        lease_poll_interval: float = 0.05,
    ) -> None:
        if not 0.0 <= similarity_threshold <= 1.0:
            raise ValueError("similarity_threshold must be between 0 and 1.")
        if top_k < 1:
            raise ValueError("top_k must be at least 1.")
        if default_ttl is not None and default_ttl < 0:
            raise ValueError("default_ttl must be non-negative or None.")
        if index_backend not in {"exact", "hnsw"}:
            raise ValueError("index_backend must be 'exact' or 'hnsw'.")
        if max_entries is not None and max_entries < 1:
            raise ValueError("max_entries must be at least 1 or None.")
        if max_size_mb is not None and max_size_mb <= 0:
            raise ValueError("max_size_mb must be greater than 0 or None.")
        if eviction not in {"lru", "fifo"}:
            raise ValueError("eviction must be 'lru' or 'fifo'.")
        if max_semantic_candidates < 1:
            raise ValueError("max_semantic_candidates must be at least 1.")
        if lease_ttl <= 0:
            raise ValueError("lease_ttl must be greater than 0.")
        if lease_poll_interval <= 0:
            raise ValueError("lease_poll_interval must be greater than 0.")
        max_size_bytes = int(max_size_mb * 1024 * 1024) if max_size_mb is not None else None
        if max_size_bytes is not None and max_size_bytes < 1:
            raise ValueError("max_size_mb must represent at least one byte.")
        self.storage = SQLiteStorage(
            path,
            max_entries=max_entries,
            max_size_bytes=max_size_bytes,
            eviction=eviction,
        )
        self.embedding_provider = embedding_provider
        # Retained for source compatibility. Local embeddings are now enabled
        # explicitly by passing LocalEmbeddingProvider(...).
        self.embedding_model = embedding_model
        self.embedding_revision = embedding_revision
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
        self.max_semantic_candidates = max_semantic_candidates
        self.cross_process_singleflight = cross_process_singleflight
        self.lease_ttl = lease_ttl
        self.lease_poll_interval = lease_poll_interval
        self._lease_owner_id = str(uuid.uuid4())
        self._locks_guard = threading.Lock()
        self._key_locks: dict[str, threading.Lock] = {}
        self._async_locks_guard = asyncio.Lock()
        self._async_key_locks: dict[str, asyncio.Lock] = {}

    def _context_hash(self, context: Mapping[str, Any] | None) -> str | None:
        return context_fingerprint(context, fields=self.context_fields, ignore_fields=self.ignore_context_fields)

    @property
    def semantic_enabled(self) -> bool:
        """Whether this cache has an embedding provider for semantic matching."""
        return self.embedding_provider is not None

    def _use_semantic(self, semantic: bool | None) -> bool:
        if semantic is None:
            return self.semantic_enabled
        if semantic and self.embedding_provider is None:
            raise MissingEmbeddingProviderError(
                "Semantic matching requires an embedding provider. Pass embedding_provider=..., "
                "or install local embeddings with `pip install 'waggle-semcache[local]'` and pass "
                "LocalEmbeddingProvider()."
            )
        return semantic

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
        reason = self._compatibility_reason(
            entry,
            context_hash=context_hash,
            invariant_hash=invariant_hash,
            metadata_filter=metadata_filter,
        )
        if reason is not None:
            return reason
        if not self.verifier.verify(query, entry, similarity, context):
            return "verifier rejected"
        return None

    def _compatibility_reason(
        self,
        entry: CacheEntry,
        *,
        context_hash: str | None,
        invariant_hash: str | None,
        metadata_filter: Mapping[str, Any] | None,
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
        semantic: bool | None = None,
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

        for entry in self.storage.exact_candidates(normalized, namespace):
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

        if self._use_semantic(semantic):
            embedding_provider = cast(EmbeddingProvider, self.embedding_provider)
            vectors = embedding_provider.embed([key])
            if len(vectors) != 1:
                raise ValueError("Embedding provider must return exactly one vector for one input.")
            active_threshold = self.similarity_threshold if threshold is None else threshold
            requested_top_k = top_k or self.top_k
            total = self.storage.semantic_candidate_count(namespace, embedding_provider.model_id)
            limit = min(total, self.max_semantic_candidates)
            width = min(limit, max(requested_top_k * 4, 32))
            seen: set[str] = set()
            while width > 0:
                if isinstance(self.index, HNSWVectorIndex):
                    approximate = self.index.search(vectors[0], namespace, embedding_provider.model_id, width)
                    candidate_ids = [entry_id for entry_id, _ in approximate if entry_id not in seen]
                    candidates = self.storage.entries_by_ids(candidate_ids)
                else:
                    candidates = self.storage.semantic_candidates(namespace, embedding_provider.model_id)
                compatible: list[CacheEntry] = []
                for entry in candidates:
                    if entry.id in seen or entry.normalized_key == normalized:
                        seen.add(entry.id)
                        continue
                    seen.add(entry.id)
                    reason = self._compatibility_reason(
                        entry,
                        context_hash=fingerprint,
                        invariant_hash=invariant_hash,
                        metadata_filter=metadata_filter,
                    )
                    if reason is None:
                        compatible.append(entry)
                    elif debug:
                        explanations.append(CandidateExplanation(entry.id, entry.key, None, False, reason))
                ranked = self._exact_index.search(
                    vectors[0],
                    compatible,
                    min(len(compatible), self.max_semantic_candidates),
                )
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
                if not isinstance(self.index, HNSWVectorIndex) or width >= limit:
                    break
                width = min(limit, width * 2)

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
        if self.embedding_provider is None:
            vectors: list[list[float] | None] = [None] * len(values)
            embedding_model = None
        else:
            embedded = self.embedding_provider.embed([key for key, _ in values])
            if len(embedded) != len(values) or any(not vector for vector in embedded):
                raise ValueError("Embedding provider returned an invalid number of vectors or an empty vector.")
            dimensions = {len(vector) for vector in embedded}
            if len(dimensions) != 1:
                raise ValueError("Embedding provider returned vectors with inconsistent dimensions.")
            vectors = [vector for vector in embedded]
            embedding_model = self.embedding_provider.model_id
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
                embedding_model=embedding_model,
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
        if isinstance(self.index, HNSWVectorIndex) and embedding_model is not None:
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

    def _lease_key(self, key: str, kwargs: Mapping[str, Any]) -> str:
        from .serialization import dumps

        namespace = str(kwargs.get("namespace", "default"))
        context = kwargs.get("context")
        context_dict = dict(context) if context is not None else None
        decision = self._policy_decision(key, namespace, context_dict, kwargs.get("policy"))
        payload = {
            "namespace": namespace,
            "key": normalize_key(key),
            "context_hash": self._context_hash(context),
            "invariant_hash": invariant_fingerprint(
                decision.invariants,
                policy_version=decision.policy_version,
            ),
            "provider": kwargs.get("provider"),
            "model": kwargs.get("model"),
        }
        return hashlib.sha256(dumps(payload).encode("utf-8")).hexdigest()

    def _start_lease_heartbeat(
        self,
        lease_key: str,
        owner_id: str,
    ) -> tuple[threading.Event, threading.Thread]:
        stop = threading.Event()

        def renew() -> None:
            interval = max(0.01, self.lease_ttl / 3)
            while not stop.wait(interval):
                if not self.storage.renew_lease(lease_key, owner_id, self.lease_ttl):
                    return

        thread = threading.Thread(target=renew, name="semcache-lease-heartbeat", daemon=True)
        thread.start()
        return stop, thread

    def _release_process_lease(
        self,
        lease_key: str,
        owner_id: str,
        heartbeat: tuple[threading.Event, threading.Thread],
    ) -> None:
        stop, thread = heartbeat
        stop.set()
        thread.join(timeout=max(0.1, self.lease_poll_interval * 2))
        self.storage.release_lease(lease_key, owner_id)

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
        lock_key = self._lease_key(key, kwargs)
        with self._lock_for(lock_key):
            result = self.get(key, **lookup_keys)
            if result.match_type == "bypass":
                value = compute()
                if return_result:
                    return CacheResult(False, value, None, "bypass", None, result.latency_ms, reason=result.reason)
                return value
            if result.hit:
                return result if return_result else cast(T, result.value)
            lease_key: str | None = None
            owner_id = f"{self._lease_owner_id}:{os.getpid()}:{uuid.uuid4()}"
            heartbeat: tuple[threading.Event, threading.Thread] | None = None
            if self.cross_process_singleflight:
                lease_key = self._lease_key(key, kwargs)
                while not self.storage.try_acquire_lease(lease_key, owner_id, self.lease_ttl):
                    time.sleep(self.lease_poll_interval)
                    result = self.get(key, **lookup_keys)
                    if result.hit:
                        return result if return_result else cast(T, result.value)
                heartbeat = self._start_lease_heartbeat(lease_key, owner_id)
            try:
                if lease_key is not None:
                    result = self.get(key, **lookup_keys)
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
            finally:
                if lease_key is not None and heartbeat is not None:
                    self._release_process_lease(lease_key, owner_id, heartbeat)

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
        lock_key = self._lease_key(key, kwargs)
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
            lease_key: str | None = None
            owner_id = f"{self._lease_owner_id}:{os.getpid()}:{uuid.uuid4()}"
            heartbeat: tuple[threading.Event, threading.Thread] | None = None
            if self.cross_process_singleflight:
                lease_key = self._lease_key(key, kwargs)
                while not await asyncio.to_thread(
                    self.storage.try_acquire_lease,
                    lease_key,
                    owner_id,
                    self.lease_ttl,
                ):
                    await asyncio.sleep(self.lease_poll_interval)
                    result = await self.aget(key, **lookup_keys)
                    if result.hit:
                        return result if return_result else cast(T, result.value)
                heartbeat = self._start_lease_heartbeat(lease_key, owner_id)
            try:
                if lease_key is not None:
                    result = await self.aget(key, **lookup_keys)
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
            finally:
                if lease_key is not None and heartbeat is not None:
                    await asyncio.to_thread(self._release_process_lease, lease_key, owner_id, heartbeat)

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

    def vacuum(self) -> int:
        return self.storage.vacuum()

    def rebuild_index(self, *, namespace: str | None = None) -> dict[str, int]:
        embedding_model = self.embedding_provider.model_id if self.embedding_provider is not None else None
        entries = self.storage.rebuild_vector_index(embedding_model)
        entries = [entry for entry in entries if not entry.invalidated]
        if namespace is not None:
            entries = [entry for entry in entries if entry.namespace == namespace]
            if isinstance(self.index, HNSWVectorIndex) and not entries and embedding_model is not None:
                self.index.remove_scope(namespace, embedding_model)
        elif isinstance(self.index, HNSWVectorIndex) and embedding_model is not None:
            self.index.prune_model(embedding_model, {entry.namespace for entry in entries})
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
