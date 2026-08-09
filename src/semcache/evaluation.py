from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass

from .embeddings import EmbeddingProvider
from .index import cosine_similarity


@dataclass(frozen=True, slots=True)
class LabeledPair:
    left: str
    right: str
    reusable: bool


def evaluate_thresholds(
    pairs: Sequence[LabeledPair],
    thresholds: Iterable[float],
    provider: EmbeddingProvider,
    candidate_filter: Callable[[str, str], bool] | None = None,
) -> list[dict[str, float | int]]:
    vectors = provider.embed([text for pair in pairs for text in (pair.left, pair.right)])
    if len(vectors) != len(pairs) * 2:
        raise ValueError("Embedding provider returned the wrong number of vectors.")
    scored = [
        (
            cosine_similarity(vectors[index * 2], vectors[index * 2 + 1])
            if candidate_filter is None or candidate_filter(pair.left, pair.right)
            else -1.0,
            pair.reusable,
        )
        for index, pair in enumerate(pairs)
    ]
    rows: list[dict[str, float | int]] = []
    for threshold in thresholds:
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("Thresholds must be between 0 and 1.")
        true_positive = sum(score >= threshold and reusable for score, reusable in scored)
        false_positive = sum(score >= threshold and not reusable for score, reusable in scored)
        false_negative = sum(score < threshold and reusable for score, reusable in scored)
        rows.append(
            {
                "threshold": threshold,
                "precision": true_positive / (true_positive + false_positive)
                if true_positive + false_positive
                else 1.0,
                "recall": true_positive / (true_positive + false_negative) if true_positive + false_negative else 1.0,
                "false_hits": false_positive,
            }
        )
    return rows
