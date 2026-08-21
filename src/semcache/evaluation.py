from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Literal

from .embeddings import EmbeddingProvider
from .fingerprint import normalize_key
from .index import cosine_similarity

CandidateFilter = Callable[[str, str], bool]
PolicyKind = Literal["exact", "semantic"]
ErrorKind = Literal["false_hit", "false_miss"]
MetricValue = float | int


@dataclass(frozen=True, slots=True)
class LabeledPair:
    """A pair whose cached output is either safe or unsafe to reuse."""

    left: str
    right: str
    reusable: bool
    domain: str = "default"
    risk_weight: float = 1.0

    def __post_init__(self) -> None:
        if not self.domain:
            raise ValueError("Evaluation domains cannot be empty.")
        if self.risk_weight < 0.0:
            raise ValueError("risk_weight cannot be negative.")


@dataclass(frozen=True, slots=True)
class EvaluationPolicy:
    """A reproducible rule for accepting or rejecting a cache candidate."""

    name: str
    kind: PolicyKind = "semantic"
    threshold: float = 0.85
    candidate_filter: CandidateFilter | None = None

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("Evaluation policy names cannot be empty.")
        if not 0.0 <= self.threshold <= 1.0:
            raise ValueError("Policy thresholds must be between 0 and 1.")

    def accepts(self, pair: LabeledPair, similarity: float) -> bool:
        if self.kind == "exact":
            return normalize_key(pair.left) == normalize_key(pair.right)
        if similarity < self.threshold:
            return False
        return self.candidate_filter is None or self.candidate_filter(pair.left, pair.right)


@dataclass(frozen=True, slots=True)
class DecisionError:
    """One incorrect cache decision, retained for policy debugging."""

    error: ErrorKind
    left: str
    right: str
    domain: str
    risk_weight: float
    similarity: float

    def as_dict(self) -> dict[str, object]:
        return {
            "error": self.error,
            "left": self.left,
            "right": self.right,
            "domain": self.domain,
            "risk_weight": self.risk_weight,
            "similarity": self.similarity,
        }


@dataclass(frozen=True, slots=True)
class PolicyReport:
    """Quality and risk metrics for one policy over a labeled workload."""

    policy: str
    kind: PolicyKind
    threshold: float
    examples: int
    true_hits: int
    false_hits: int
    true_misses: int
    false_misses: int
    hit_rate: float
    precision: float
    recall: float
    f1: float
    false_hit_rate: float
    false_miss_rate: float
    weighted_false_hit_cost: float
    weighted_false_miss_cost: float
    domains: dict[str, dict[str, MetricValue]]
    errors: tuple[DecisionError, ...]

    def as_dict(self) -> dict[str, object]:
        return {
            "policy": self.policy,
            "kind": self.kind,
            "threshold": self.threshold,
            "examples": self.examples,
            "true_hits": self.true_hits,
            "false_hits": self.false_hits,
            "true_misses": self.true_misses,
            "false_misses": self.false_misses,
            "hit_rate": self.hit_rate,
            "precision": self.precision,
            "recall": self.recall,
            "f1": self.f1,
            "false_hit_rate": self.false_hit_rate,
            "false_miss_rate": self.false_miss_rate,
            "weighted_false_hit_cost": self.weighted_false_hit_cost,
            "weighted_false_miss_cost": self.weighted_false_miss_cost,
            "domains": self.domains,
            "errors": [error.as_dict() for error in self.errors],
        }


def _safe_divide(numerator: int, denominator: int, *, empty: float) -> float:
    return numerator / denominator if denominator else empty


def _metrics(pairs: Sequence[LabeledPair], decisions: Sequence[bool]) -> dict[str, MetricValue]:
    true_hits = sum(decision and pair.reusable for pair, decision in zip(pairs, decisions, strict=True))
    false_hits = sum(decision and not pair.reusable for pair, decision in zip(pairs, decisions, strict=True))
    true_misses = sum(not decision and not pair.reusable for pair, decision in zip(pairs, decisions, strict=True))
    false_misses = sum(not decision and pair.reusable for pair, decision in zip(pairs, decisions, strict=True))
    precision = _safe_divide(true_hits, true_hits + false_hits, empty=1.0)
    recall = _safe_divide(true_hits, true_hits + false_misses, empty=1.0)
    return {
        "examples": len(pairs),
        "true_hits": true_hits,
        "false_hits": false_hits,
        "true_misses": true_misses,
        "false_misses": false_misses,
        "hit_rate": _safe_divide(true_hits + false_hits, len(pairs), empty=0.0),
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "false_hit_rate": _safe_divide(false_hits, false_hits + true_misses, empty=0.0),
        "false_miss_rate": _safe_divide(false_misses, false_misses + true_hits, empty=0.0),
        "weighted_false_hit_cost": sum(
            pair.risk_weight
            for pair, decision in zip(pairs, decisions, strict=True)
            if decision and not pair.reusable
        ),
        "weighted_false_miss_cost": sum(
            pair.risk_weight
            for pair, decision in zip(pairs, decisions, strict=True)
            if not decision and pair.reusable
        ),
    }


def evaluate_policies(
    pairs: Sequence[LabeledPair],
    policies: Sequence[EvaluationPolicy],
    provider: EmbeddingProvider,
) -> list[PolicyReport]:
    """Compare cache-decision policies over one embedded, labeled workload."""

    if not pairs:
        raise ValueError("At least one labeled pair is required.")
    if not policies:
        raise ValueError("At least one evaluation policy is required.")

    vectors = provider.embed([text for pair in pairs for text in (pair.left, pair.right)])
    if len(vectors) != len(pairs) * 2:
        raise ValueError("Embedding provider returned the wrong number of vectors.")
    similarities = [
        cosine_similarity(vectors[index * 2], vectors[index * 2 + 1]) for index in range(len(pairs))
    ]

    reports: list[PolicyReport] = []
    for policy in policies:
        decisions = [policy.accepts(pair, similarity) for pair, similarity in zip(pairs, similarities, strict=True)]
        overall = _metrics(pairs, decisions)
        domains: dict[str, dict[str, MetricValue]] = {}
        for domain in sorted({pair.domain for pair in pairs}):
            domain_pairs = [pair for pair in pairs if pair.domain == domain]
            domain_decisions = [
                decision for pair, decision in zip(pairs, decisions, strict=True) if pair.domain == domain
            ]
            domains[domain] = _metrics(domain_pairs, domain_decisions)
        errors = tuple(
            DecisionError(
                error="false_hit" if decision else "false_miss",
                left=pair.left,
                right=pair.right,
                domain=pair.domain,
                risk_weight=pair.risk_weight,
                similarity=similarity,
            )
            for pair, similarity, decision in zip(pairs, similarities, decisions, strict=True)
            if decision != pair.reusable
        )
        reports.append(
            PolicyReport(
                policy=policy.name,
                kind=policy.kind,
                threshold=policy.threshold,
                examples=int(overall["examples"]),
                true_hits=int(overall["true_hits"]),
                false_hits=int(overall["false_hits"]),
                true_misses=int(overall["true_misses"]),
                false_misses=int(overall["false_misses"]),
                hit_rate=float(overall["hit_rate"]),
                precision=float(overall["precision"]),
                recall=float(overall["recall"]),
                f1=float(overall["f1"]),
                false_hit_rate=float(overall["false_hit_rate"]),
                false_miss_rate=float(overall["false_miss_rate"]),
                weighted_false_hit_cost=float(overall["weighted_false_hit_cost"]),
                weighted_false_miss_cost=float(overall["weighted_false_miss_cost"]),
                domains=domains,
                errors=errors,
            )
        )
    return reports


def standard_policies(
    thresholds: Iterable[float],
    candidate_filter: CandidateFilter | None = None,
) -> list[EvaluationPolicy]:
    """Build exact, raw semantic, and optionally verified semantic baselines."""

    policies = [EvaluationPolicy("exact", kind="exact")]
    for threshold in thresholds:
        policies.append(EvaluationPolicy(f"semantic@{threshold:.2f}", threshold=threshold))
        if candidate_filter is not None:
            policies.append(
                EvaluationPolicy(
                    f"verified@{threshold:.2f}",
                    threshold=threshold,
                    candidate_filter=candidate_filter,
                )
            )
    return policies


def evaluate_thresholds(
    pairs: Sequence[LabeledPair],
    thresholds: Iterable[float],
    provider: EmbeddingProvider,
    candidate_filter: CandidateFilter | None = None,
) -> list[dict[str, float | int]]:
    """Backward-compatible threshold sweep used by the original CLI command."""

    policies = [
        EvaluationPolicy(f"threshold@{threshold:.2f}", threshold=threshold, candidate_filter=candidate_filter)
        for threshold in thresholds
    ]
    return [
        {
            "threshold": report.threshold,
            "precision": report.precision,
            "recall": report.recall,
            "false_hits": report.false_hits,
        }
        for report in evaluate_policies(pairs, policies, provider)
    ]
