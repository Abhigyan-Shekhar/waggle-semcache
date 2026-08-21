# Architecture

## Boundaries

`SemanticCache` owns cache semantics. `SQLiteStorage` owns transactions and durable rows. `EmbeddingProvider` identifies and creates compatible vectors. `LocalVectorIndex` ranks candidates but never decides whether reuse is safe. An application `CachePolicy` decides whether a request is eligible and extracts structured invariants before lookup. `CacheVerifier` is the final candidate-level extension point.

```text
get(key)
  -> application cacheability decision + invariant fingerprint
  -> bypass without lookup when ineligible
  -> normalized exact candidates
  -> safety validation
  -> embed only on miss
  -> namespace/model candidate scan
  -> cosine top-k
  -> threshold + TTL + context + invariants + metadata + verifier
  -> CacheResult and metrics
```

SQLite stores every source vector on its cache row as little-endian float32 plus its dimension and model ID. A dedicated `vector_index` table is maintained in the same insertion transaction and scopes semantic retrieval by namespace and model. It can be deleted and rebuilt entirely from cache rows.

The default in-process ranker performs an exact cosine scan over those indexed candidates. The optional HNSW backend persists one index per namespace/model scope beside the database. SQLite generations detect stale sidecars after inserts, invalidation, clearing, or another process's writes. Missing, stale, corrupt, and incompatible HNSW files rebuild from SQLite. HNSW only generates candidates; SemCache reloads their durable rows, recalculates exact cosine similarity, then applies the normal threshold and safety pipeline.

## Schema

`cache_entries` stores immutable identity and creation data plus mutable access/invalidation state. Context and policy-derived invariants have separate hashes so rejection reasons stay inspectable; their raw values are not stored by those mechanisms. Composite indexes accelerate exact lookup and namespace/model selection. `cache_metrics` maintains aggregate counters. `schema_metadata` records the database schema version.

SQLite uses WAL, `synchronous=NORMAL`, a 30-second busy timeout, parameterized statements, and `BEGIN IMMEDIATE` for multi-statement writes. Per-process write locking avoids overlapping use of the same storage object; SQLite handles cross-process serialization.

## Decisions borrowed from Waggle

The useful patterns were local persistence, explicit model identity, float32 vector blobs, WAL-mode SQLite, deterministic test embeddings, JSON metadata, inspectable results, and rebuildability. SemCache does not reuse Waggle graph nodes, edges, temporal knowledge logic, MCP surface, or memory orchestration. Computation reuse has a deliberately smaller schema and a stricter accept/reject pipeline.

## Failure behavior

- JSON serialization fails before the row is committed.
- A corrupt vector length raises explicitly during read or doctor/rebuild.
- A newer database schema refuses to open.
- Different embedding model IDs are never compared.
- Policy-ineligible requests bypass lookup, miss metrics, coalescing, and storage.
- A policy-version or structured-invariant change cannot reuse an older incompatible entry.
- Expired or invalidated rows cannot be normal hits.
- The default verifier rejects common high-impact contradictions in numbers, versions, identifiers, actors, dates, entities, languages, and opposing operations.
- A failed compute is not cached.
- SQLite transactions recover atomically after interruption.

Request coalescing is process-local. Cross-process single-flight is intentionally deferred; holding a SQLite writer lock over an LLM call would harm availability and crash recovery.
