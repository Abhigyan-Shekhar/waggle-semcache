# Architecture

## Boundaries

`Waggle` owns cache semantics. `SQLiteStorage` owns transactions and durable rows. An optional `EmbeddingProvider` identifies and creates compatible vectors. `LocalVectorIndex` ranks candidates but never decides whether reuse is safe. An application `CachePolicy` decides whether a request is eligible and extracts structured invariants before lookup. `CacheVerifier` is the final candidate-level extension point.

```text
get(key)
  -> required-context completeness (fail closed when configured)
  -> application cacheability decision + invariant fingerprint
  -> bypass without lookup when ineligible
  -> normalized exact candidates
  -> safety validation
  -> embed only on miss when an embedding provider is configured
  -> namespace/model candidate scan
  -> TTL + context + invariants + metadata compatibility filter
  -> exact cosine ranking with adaptive ANN widening
  -> threshold + polar/numeric verifier
  -> reject when above-threshold neighbors have different values
  -> CacheResult, optional audit row, and metrics
```

The dependency-free core stores exact-only entries without a usable vector. Provider-backed entries store their source vector on the cache row as little-endian float32 plus its dimension and model ID. A dedicated `vector_index` table is maintained in the same insertion transaction only for provider-backed entries and scopes semantic retrieval by namespace and model. It can be deleted and rebuilt entirely from vector-bearing cache rows.

The default in-process ranker performs an exact cosine scan over those indexed candidates. The optional HNSW backend persists one index per namespace/model scope beside the database. SQLite generations detect stale sidecars after inserts, invalidation, clearing, or another process's writes. Missing, stale, corrupt, and incompatible HNSW files rebuild from SQLite. HNSW only generates candidates; Waggle reloads their durable rows, recalculates exact cosine similarity, then applies the normal threshold and safety pipeline.

## Schema

`cache_entries` stores immutable identity and creation data plus mutable access/invalidation state and logical entry size. Context and policy-derived invariants are always hashed. When `store_context` is enabled, the selected context and invariant payloads are also stored as JSON (redacted fields become `***`) so a later inspect can explain a decision. Composite indexes accelerate exact lookup and namespace/model selection. `cache_metrics` maintains aggregate counters. `cache_leases` contains short-lived cross-process single-flight ownership. `cache_audit` optionally records lookup decisions. `schema_metadata` records the database schema version. Schema v5 adds `context_json`, `invariant_json`, and `cache_audit`.

SQLite uses WAL, `synchronous=NORMAL`, a 30-second busy timeout, parameterized statements, and `BEGIN IMMEDIATE` for multi-statement writes. Per-process write locking avoids overlapping use of the same storage object; SQLite handles cross-process serialization.

## Relationship to Waggle MCP

The cache library and Waggle MCP share local-first design principles: explicit model identity, float32 vector blobs, WAL-mode SQLite, deterministic test embeddings, JSON metadata, inspectable results, and rebuildability. The cache library does not reuse Waggle MCP graph nodes, edges, temporal knowledge logic, MCP surface, or memory orchestration. Computation reuse has a deliberately smaller schema and a stricter accept/reject pipeline.

## Failure behavior

- JSON serialization fails before the row is committed.
- A corrupt vector length raises explicitly during read or doctor/rebuild.
- A newer database schema refuses to open.
- Exact matching is independent of embedding model identity; semantic candidates with different embedding model IDs are never compared.
- Policy-ineligible requests bypass lookup, miss metrics, coalescing, and storage.
- A policy-version or structured-invariant change cannot reuse an older incompatible entry.
- Expired or invalidated rows cannot be normal hits.
- Application policy and structured invariants own domain correctness. Required context fields fail closed when missing. Semantic reuse is also rejected when two above-threshold neighbors stored different values. The default verifier rejects numbers, identifiers, negation, and opposite polar tokens; it is still not a full domain rules engine.
- A failed compute is not cached.
- SQLite transactions recover atomically after interruption.

Request coalescing is process-local by default. Optional cross-process single-flight acquires and renews expiring leases in short SQLite transactions, releases the transaction before computation, and lets another worker take over after owner failure.
