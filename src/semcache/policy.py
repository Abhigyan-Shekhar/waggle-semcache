from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, TypeAlias


@dataclass(frozen=True, slots=True)
class CacheRequest:
    """The stable request information available to a cache policy."""

    key: str
    namespace: str
    context: Mapping[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class CachePolicyDecision:
    """Whether a request may be cached and which invariants define reuse."""

    cacheable: bool = True
    invariants: Mapping[str, Any] = field(default_factory=dict)
    reason: str | None = None
    policy_version: str | None = None

    def __post_init__(self) -> None:
        if not self.cacheable and not self.reason:
            raise ValueError("A cache-policy bypass must include a reason.")
        if self.policy_version == "":
            raise ValueError("policy_version cannot be empty.")

    @classmethod
    def bypass(cls, reason: str) -> CachePolicyDecision:
        return cls(cacheable=False, reason=reason)


CachePolicy: TypeAlias = Callable[[CacheRequest], CachePolicyDecision]
