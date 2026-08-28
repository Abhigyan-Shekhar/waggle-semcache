from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal

MatchType = Literal["exact", "semantic", "miss", "bypass"]


@dataclass(frozen=True, slots=True)
class CacheEntry:
    id: str
    key: str
    normalized_key: str
    value: Any
    embedding: list[float] | None
    embedding_model: str | None
    namespace: str
    created_at: datetime
    updated_at: datetime
    expires_at: datetime | None
    context_hash: str | None
    metadata: dict[str, Any]
    hit_count: int = 0
    last_accessed_at: datetime | None = None
    invalidated: bool = False
    provider: str | None = None
    model: str | None = None
    schema_version: int = 1
    invariant_hash: str | None = None
    stored_context: dict[str, Any] | None = None
    stored_invariants: dict[str, Any] | None = None

    @property
    def expired(self) -> bool:
        return self.expires_at is not None and self.expires_at <= datetime.now(self.expires_at.tzinfo)


@dataclass(frozen=True, slots=True)
class CandidateExplanation:
    entry_id: str
    key: str
    similarity: float | None
    accepted: bool
    reason: str


@dataclass(frozen=True, slots=True)
class CacheResult:
    hit: bool
    value: Any | None
    entry_id: str | None
    match_type: MatchType
    similarity: float | None
    latency_ms: float
    created_at: datetime | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    candidates: tuple[CandidateExplanation, ...] = ()
    reason: str | None = None
    query_context: dict[str, Any] | None = None
    stored_context: dict[str, Any] | None = None
    stored_invariants: dict[str, Any] | None = None
    threshold: float | None = None
    min_similarity_gap: float | None = None
