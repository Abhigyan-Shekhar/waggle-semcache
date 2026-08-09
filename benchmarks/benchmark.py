from __future__ import annotations

import argparse
import hashlib
import resource
import statistics
import sys
import tempfile
import time
from pathlib import Path

from semcache import SemanticCache


class BenchmarkEmbeddings:
    model_id = "benchmark-hash-v1"

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [[byte / 255 for byte in hashlib.sha256(text.encode()).digest()] for text in texts]


def timed(call):
    started = time.perf_counter()
    call()
    return (time.perf_counter() - started) * 1000


def repeated(call, count: int) -> dict[str, float]:
    values = [timed(call) for _ in range(count)]
    return {"mean_ms": statistics.mean(values), "median_ms": statistics.median(values)}


def peak_rss_mib() -> float:
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    bytes_used = raw if sys.platform == "darwin" else raw * 1024
    return bytes_used / (1024 * 1024)


def insert_entries(cache: SemanticCache, count: int) -> None:
    for index in range(count):
        cache.set(f"benchmark query {index}", index)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--entries", type=int, default=1000)
    parser.add_argument("--lookups", type=int, default=5)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as directory:
        cache = SemanticCache(Path(directory) / "bench.db", embedding_provider=BenchmarkEmbeddings())
        insertion_ms = timed(lambda: insert_entries(cache, args.entries))
        exact = repeated(lambda: cache.get(f"benchmark query {args.entries // 2}"), args.lookups)
        semantic = repeated(lambda: cache.get("unseen benchmark query"), args.lookups)
        rebuild_ms = timed(cache.rebuild_index)
        database_bytes = sum(
            path.stat().st_size
            for path in (cache.storage.path, Path(f"{cache.storage.path}-wal"), Path(f"{cache.storage.path}-shm"))
            if path.exists()
        )
        print(
            {
                "entries": args.entries,
                "total_insert_ms": insertion_ms,
                "avg_insert_ms": insertion_ms / args.entries,
                "exact_lookup": exact,
                "semantic_lookup": semantic,
                "rebuild_ms": rebuild_ms,
                "database_mib": database_bytes / (1024 * 1024),
                "peak_rss_mib": peak_rss_mib(),
            }
        )


if __name__ == "__main__":
    main()
