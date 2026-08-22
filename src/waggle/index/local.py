from __future__ import annotations

import math

from ..models import CacheEntry


def cosine_similarity(left: list[float], right: list[float]) -> float:
    if not left or len(left) != len(right):
        return 0.0
    dot = sum(a * b for a, b in zip(left, right, strict=True))
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    return dot / (left_norm * right_norm) if left_norm and right_norm else 0.0


class LocalVectorIndex:
    """Exact cosine index over SQLite-persisted vectors.

    The database is the persistent index. This in-process representation is
    intentionally rebuildable and dependency-free; an ANN backend can implement
    the same boundary later without changing cache semantics.
    """

    def search(self, vector: list[float], entries: list[CacheEntry], top_k: int) -> list[tuple[CacheEntry, float]]:
        ranked = [
            (entry, cosine_similarity(vector, entry.embedding))
            for entry in entries
            if entry.embedding is not None
        ]
        ranked.sort(key=lambda item: item[1], reverse=True)
        return ranked[:top_k]

    def rebuild(self, entries: list[CacheEntry]) -> dict[str, int]:
        dimensions = {len(entry.embedding) for entry in entries if entry.embedding is not None}
        if len(dimensions) > 1:
            raise ValueError("Cannot rebuild index: stored embeddings have inconsistent dimensions.")
        return {"entries": len(entries), "dimensions": next(iter(dimensions), 0)}
