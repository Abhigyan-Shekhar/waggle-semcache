from __future__ import annotations

import argparse
import json
import tempfile
import time
from pathlib import Path

from semcache import SemanticCache


class CrowdedEmbeddings:
    model_id = "benchmark-crowded-v1"

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [[0.995, 0.1] if text == "valid candidate" else [1.0, 0.0] for text in texts]


def mixed_scope_recall(directory: Path, backend: str, incompatible_ratio: float) -> dict[str, object]:
    invalid_count = round(incompatible_ratio / (1 - incompatible_ratio))
    cache = SemanticCache(
        directory / f"recall-{backend}-{invalid_count}.db",
        embedding_provider=CrowdedEmbeddings(),
        index_backend=backend,
        similarity_threshold=0.9,
        top_k=1,
        max_semantic_candidates=max(128, invalid_count + 1),
    )
    cache.set_many(
        [(f"invalid candidate {index}", index) for index in range(invalid_count)],
        context={"tenant": "other"},
    )
    cache.set("valid candidate", "correct", context={"tenant": "target"})
    started = time.perf_counter()
    result = cache.get("query", context={"tenant": "target"})
    elapsed_ms = (time.perf_counter() - started) * 1000
    return {
        "backend": backend,
        "incompatible_ratio": invalid_count / (invalid_count + 1),
        "candidates": invalid_count + 1,
        "hit": result.hit and result.value == "correct",
        "lookup_ms": elapsed_ms,
    }


def eviction_throughput(directory: Path, budget: int, inserts: int) -> dict[str, object]:
    cache = SemanticCache(directory / "eviction.db", max_entries=budget)
    started = time.perf_counter()
    for index in range(inserts):
        cache.set(f"entry {index}", index)
    elapsed = time.perf_counter() - started
    stats = cache.stats()
    return {
        "budget": budget,
        "inserts": inserts,
        "entries": stats["entries"],
        "evictions": stats["evictions"],
        "inserts_per_second": inserts / elapsed,
        "budget_respected": stats["entries"] <= budget,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--index-backend", choices=("exact", "hnsw"), default="exact")
    parser.add_argument("--eviction-budget", type=int, default=100)
    parser.add_argument("--eviction-inserts", type=int, default=1000)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as temporary:
        directory = Path(temporary)
        report = {
            "mixed_scope_recall": [
                mixed_scope_recall(directory, args.index_backend, ratio) for ratio in (0.90, 0.95, 0.99)
            ],
            "eviction": eviction_throughput(
                directory,
                args.eviction_budget,
                args.eviction_inserts,
            ),
        }
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
