# SemCache batch and ANN evaluation — 2026-08-21

These are local development measurements, not universal performance claims.

## Environment

- Apple M4, 16 GiB RAM, arm64 macOS
- CPython 3.12
- Deterministic 32-dimensional benchmark embeddings
- `hnswlib` 0.8.0 and NumPy 2.5.2
- Ten measured exact and semantic lookups per configuration
- Inserts in transactional batches of 1,000

## Results

| Entries | Backend | Total insert | Insert/entry | Exact mean | Semantic mean | Rebuild | SQLite size | Peak RSS |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 10,000 | exact cosine | 0.176 s | 0.0176 ms | 0.927 ms | 95.078 ms | 98.896 ms | 7.613 MiB | 58.0 MiB |
| 10,000 | HNSW | 0.403 s | 0.0403 ms | 1.122 ms | 2.693 ms | 275.415 ms | 7.605 MiB | 86.5 MiB |
| 100,000 | exact cosine | 4.608 s | 0.0461 ms | 1.024 ms | 1,079.993 ms | 1,397.079 ms | 76.203 MiB | 296.3 MiB |
| 100,000 | HNSW | 11.125 s | 0.1113 ms | 2.213 ms | 1.842 ms | 4,122.883 ms | 76.164 MiB | 494.7 MiB |

At 100K, HNSW reduced mean semantic lookup latency from 1.080 seconds to 1.842 milliseconds, approximately 586×, while increasing peak process RSS by roughly 198 MiB. Candidate similarities are recalculated exactly from SQLite vectors before the normal threshold and safety checks.

Transactional `set_many` reduced the exact-backend 100K load from the prior single-row measurement of 204.023 seconds to 4.608 seconds, approximately 44×. This comparison includes both transaction amortization and batched embedding-provider invocation.

## Interpretation

- Exact cosine remains the simplest default for small caches and environments that cannot install native extensions.
- Persistent HNSW is strongly preferred for latency-sensitive namespaces approaching 10K–100K entries.
- HNSW is a candidate generator only. Namespace/model isolation, exact reranking, TTL, context, metadata, invalidation, and deterministic verification remain authoritative.
- SQLite generations make sidecar staleness observable after writes from another process. Missing, stale, corrupt, or incompatible sidecars rebuild from SQLite.
- HNSW memory overhead is material at 100K and should be included in deployment sizing.
