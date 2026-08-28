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
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from functools import wraps
from pathlib import Path
from typing import Any, Literal, TypeVar, cast

from .embeddings import DEFAULT_MODEL_NAME, DEFAULT_MODEL_REVISION, EmbeddingProvider
from .exceptions import IncompleteContextError, MissingEmbeddingProviderError
from .fingerprint import (
    context_fingerprint,
    invariant_fingerprint,
    missing_context_fields,
    normalize_key,
    redact_mapping,
    selected_context,
)
from .index import HNSWVectorIndex, LocalVectorIndex
from .models import CacheEntry, CacheResult, CandidateExplanation, MatchType
from .policy import CachePolicy, CachePolicyDecision, CacheRequest
from .storage import SCHEMA_VERSION, SQLiteStorage
from .verifier import CacheVerifier, DeterministicVerifier

T = TypeVar("T")


class Waggle:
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
        required_context_fields: Iterable[str] = (),
        strict_context: bool = False,
        min_similarity_gap: float = 0.0,
        store_context: bool = False,
        audit_lookups: bool = False,
        audit_redact_fields: Iterable[str] = (),
        audit_max_rows: int | None = 10_000,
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
        if not 0.0 <= min_similarity_gap <= 1.0:
            raise ValueError("min_similarity_gap must be between 0 and 1.")
        if audit_max_rows is not None and audit_max_rows < 1:
            raise ValueError("audit_max_rows must be at least 1 or None.")
        if strict_context and context_fields is None:
            raise ValueError("strict_context requires context_fields to declare the reuse schema.")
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
        required = tuple(required_context_fields)
        if strict_context:
            declared = self.context_fields or ()
            required = tuple(dict.fromkeys((*required, *declared)))
        self.required_context_fields = required
        self.strict_context = strict_context
        self.min_similarity_gap = min_similarity_gap
        self.store_context = store_context
        self.audit_lookups = audit_lookups
        self.audit_redact_fields = tuple(audit_redact_fields)
        self.audit_max_rows = audit_max_rows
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
                "or install local embeddings with `pip install 'waggle-cache[local]'` and pass "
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

    def _incomplete_context_reason(self, context: Mapping[str, Any] | None) -> str | None:
        missing = missing_context_fields(context, self.required_context_fields)
        if missing:
            return "incomplete context: missing " + ", ".join(missing)
        return None

    def _stored_payloads(
        self,
        context: Mapping[str, Any] | None,
        decision: CachePolicyDecision,
    ) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
        if not self.store_context:
            return None, None
        stored_context = redact_mapping(
            selected_context(context, fields=self.context_fields, ignore_fields=self.ignore_context_fields),
            self.audit_redact_fields,
        )
        invariant_payload: dict[str, Any] | None = None
        if decision.invariants or decision.policy_version is not None:
            invariant_payload = dict(decision.invariants)
            if decision.policy_version is not None:
                invariant_payload["policy_version"] = decision.policy_version
            invariant_payload = redact_mapping(invariant_payload, self.audit_redact_fields)
        return stored_context, invariant_payload

    def _query_audit_context(self, context: Mapping[str, Any] | None) -> dict[str, Any] | None:
        payload = selected_context(context, fields=self.context_fields, ignore_fields=self.ignore_context_fields)
        return redact_mapping(payload, self.audit_redact_fields)

    @staticmethod
    def _value_conflict(
        passing: list[tuple[CacheEntry, float]],
        *,
        min_similarity_gap: float,
    ) -> str | None:
        if len(passing) < 2:
            return None
        from .serialization import dumps

        ordered = sorted(passing, key=lambda item: item[1], reverse=True)
        best_similarity = ordered[0][1]
        cluster = (
            ordered
            if min_similarity_gap <= 0
            else [item for item in ordered if item[1] >= best_similarity - min_similarity_gap]
        )
        values = {dumps(entry.value) for entry, _ in cluster}
        if len(values) > 1:
            return "ambiguous candidates"
        return None

    def _finish_get(
        self,
        *,
        started: float,
        key: str,
        namespace: str,
        hit: bool,
        value: Any,
        entry: CacheEntry | None,
        match_type: MatchType,
        similarity: float | None,
        reason: str | None,
        explanations: list[CandidateExplanation],
        debug: bool,
        context: Mapping[str, Any] | None,
        context_hash: str | None,
        invariant_hash: str | None,
        threshold: float | None,
        record_lookup: bool = True,
    ) -> CacheResult:
        latency = (time.perf_counter() - started) * 1000
        if record_lookup:
            if hit and entry is not None and match_type in {"exact", "semantic"}:
                self.storage.record_hit(entry.id, match_type, latency)
            elif match_type == "miss":
                self.storage.record_miss(latency)
        query_context = self._query_audit_context(context)
        stored_context = entry.stored_context if entry is not None else None
        stored_invariants = entry.stored_invariants if entry is not None else None
        result = CacheResult(
            hit,
            value,
            entry.id if entry is not None else None,
            match_type,
            similarity,
            latency,
            entry.created_at if entry is not None else None,
            entry.metadata if entry is not None else {},
            tuple(explanations) if debug else (),
            reason,
            query_context if debug or self.audit_lookups else None,
            stored_context if debug or self.store_context else None,
            stored_invariants if debug or self.store_context else None,
            threshold,
            self.min_similarity_gap if match_type == "semantic" else None,
        )
        if self.audit_lookups:
            self.storage.record_audit(
                namespace=namespace,
                query_key=key,
                match_type=match_type,
                hit=hit,
                entry_id=result.entry_id,
                similarity=similarity,
                reason=reason,
                context_hash=context_hash,
                invariant_hash=invariant_hash,
                query_context=query_context,
                stored_context=stored_context,
                stored_invariants=stored_invariants,
                candidates=[
                    {
                        "entry_id": item.entry_id,
                        "key": item.key,
                        "similarity": item.similarity,
                        "accepted": item.accepted,
                        "reason": item.reason,
                    }
                    for item in explanations
                ],
                max_rows=self.audit_max_rows,
            )
        return result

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
        incomplete = self._incomplete_context_reason(context_dict)
        if incomplete is not None:
            return self._finish_get(
                started=started,
                key=key,
                namespace=namespace,
                hit=False,
                value=None,
                entry=None,
                match_type="bypass",
                similarity=None,
                reason=incomplete,
                explanations=[],
                debug=debug,
                context=context_dict,
                context_hash=None,
                invariant_hash=None,
                threshold=threshold,
                record_lookup=False,
            )
        decision = self._policy_decision(key, namespace, context_dict, policy)
        if not decision.cacheable:
            return self._finish_get(
                started=started,
                key=key,
                namespace=namespace,
                hit=False,
                value=None,
                entry=None,
                match_type="bypass",
                similarity=None,
                reason=decision.reason,
                explanations=[],
                debug=debug,
                context=context_dict,
                context_hash=None,
                invariant_hash=None,
                threshold=threshold,
                record_lookup=False,
            )
        fingerprint = self._context_hash(context)
        invariant_hash = invariant_fingerprint(decision.invariants, policy_version=decision.policy_version)
        explanations: list[CandidateExplanation] = []
        active_threshold = self.similarity_threshold if threshold is None else threshold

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
                return self._finish_get(
                    started=started,
                    key=key,
                    namespace=namespace,
                    hit=True,
                    value=entry.value,
                    entry=entry,
                    match_type="exact",
                    similarity=1.0,
                    reason=None,
                    explanations=explanations,
                    debug=debug,
                    context=context_dict,
                    context_hash=fingerprint,
                    invariant_hash=invariant_hash,
                    threshold=active_threshold,
                )

        if self._use_semantic(semantic):
            embedding_provider = cast(EmbeddingProvider, self.embedding_provider)
            vectors = embedding_provider.embed([key])
            if len(vectors) != 1:
                raise ValueError("Embedding provider must return exactly one vector for one input.")
            requested_top_k = top_k or self.top_k
            total = self.storage.semantic_candidate_count(namespace, embedding_provider.model_id)
            limit = min(total, self.max_semantic_candidates)
            width = min(limit, max(requested_top_k * 4, 32))
            seen: set[str] = set()
            passing: list[tuple[CacheEntry, float]] = []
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
                        passing.append((entry, similarity))
                conflicted = self._value_conflict(passing, min_similarity_gap=self.min_similarity_gap) is not None
                if not isinstance(self.index, HNSWVectorIndex) or width >= limit or conflicted:
                    break
                width = min(limit, width * 2)

            if passing:
                passing.sort(key=lambda item: item[1], reverse=True)
                conflict = self._value_conflict(passing, min_similarity_gap=self.min_similarity_gap)
                if conflict is None:
                    winner, similarity = passing[0]
                    return self._finish_get(
                        started=started,
                        key=key,
                        namespace=namespace,
                        hit=True,
                        value=winner.value,
                        entry=winner,
                        match_type="semantic",
                        similarity=similarity,
                        reason=None,
                        explanations=explanations,
                        debug=debug,
                        context=context_dict,
                        context_hash=fingerprint,
                        invariant_hash=invariant_hash,
                        threshold=active_threshold,
                    )
                explanations = [
                    replace(item, accepted=False, reason=conflict) if item.accepted else item for item in explanations
                ]
                return self._finish_get(
                    started=started,
                    key=key,
                    namespace=namespace,
                    hit=False,
                    value=None,
                    entry=None,
                    match_type="miss",
                    similarity=passing[0][1],
                    reason=conflict,
                    explanations=explanations,
                    debug=debug,
                    context=context_dict,
                    context_hash=fingerprint,
                    invariant_hash=invariant_hash,
                    threshold=active_threshold,
                )

        return self._finish_get(
            started=started,
            key=key,
            namespace=namespace,
            hit=False,
            value=None,
            entry=None,
            match_type="miss",
            similarity=None,
            reason=None,
            explanations=explanations,
            debug=debug,
            context=context_dict,
            context_hash=fingerprint,
            invariant_hash=invariant_hash,
            threshold=active_threshold,
        )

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
        incomplete = self._incomplete_context_reason(context_dict)
        if incomplete is not None:
            raise IncompleteContextError(incomplete)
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
        stored_context, _ = self._stored_payloads(context_dict, decisions[0])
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
                stored_context=stored_context,
                stored_invariants=self._stored_payloads(context_dict, decision)[1],
            )
            for (key, value), normalized, vector, invariant_hash, decision in zip(
                values, normalized_keys, vectors, invariant_hashes, decisions, strict=True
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

        thread = threading.Thread(target=renew, name="waggle-lease-heartbeat", daemon=True)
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
                return replace(result, value=value)
            return value
        if result.hit:
            return result if return_result else cast(T, result.value)
        lock_key = self._lease_key(key, kwargs)
        with self._lock_for(lock_key):
            result = self.get(key, **lookup_keys)
            if result.match_type == "bypass":
                value = compute()
                if return_result:
                    return replace(result, value=value)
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
                return replace(result, value=value)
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
                    return replace(result, value=value)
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

    def entry(self, entry_id: str) -> CacheEntry | None:
        return self.storage.get_entry(entry_id)

    def audit(self, *, limit: int = 100) -> list[dict[str, Any]]:
        return self.storage.list_audit(limit=limit)

    def clear_audit(self) -> int:
        return self.storage.clear_audit()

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
