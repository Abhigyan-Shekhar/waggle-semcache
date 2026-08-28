# Changelog

## Unreleased

- Fail closed on incomplete context when `required_context_fields` or `strict_context` is configured.
- Reject semantic hits when multiple above-threshold neighbors disagree, with optional `min_similarity_gap`.
- Extend the default verifier with opposite polar tokens such as realized/unrealized and debit/credit.
- Add `evaluate-context-schema` so labeled unsafe pairs can prove a context schema is incomplete, including suggested distinguishing fields.
- Add `calibrate-threshold` to pick the lowest threshold whose labeled false-hit rate stays within a budget.
- Optionally persist selected context/invariants and a lookup audit log for regulated debugging, with field redaction.

## 0.4.1 — 2026-08-22

- Fix the Waggle logo on PyPI by using a commit-pinned public asset URL with explicit display dimensions.

## 0.4.0 — 2026-08-22

- Make `pip install waggle-cache` a dependency-free core package that no longer installs Sentence Transformers, Torch, or Transformers.
- Add the `waggle-cache[local]` extra and make embedding providers explicit.
- Support exact-only entries without vectors and automatically use exact-only lookup when no provider is configured.
- Keep normalized exact reuse independent from the embedding model while continuing to isolate semantic candidates by model ID.
- Add `MissingEmbeddingProviderError` for explicit semantic operations without a configured provider.
- Add atomic `max_entries` and `max_size_mb` budgets with LRU/FIFO eviction and explicit oversized-batch rejection.
- Purge expired and invalidated entries before live eviction, track logical storage bytes and eviction counts, and add explicit `vacuum()` reclamation.
- Filter hard compatibility boundaries before ranking and adaptively widen HNSW retrieval through incompatible neighbors.
- Add optional crash-safe cross-process single-flight leases with expiry, takeover, and heartbeat renewal.
- Reduce the generic verifier to deterministic number, identifier, and explicit-negation conflicts; application policy and invariants own domain rules.
- Brand the project as **Waggle**, add the official Waggle logo, and credit builder Abhigyan Shekhar.
- Add a native LiteLLM semantic-cache backend and one-call global setup for unchanged `completion`/`acompletion` usage.
- Preserve LiteLLM `ModelResponse` values while isolating provider/model settings and conversation history.
- Add an optional `waggle-cache[litellm]` extra, real no-network LiteLLM tests, documentation, and dedicated CI coverage.
- Add a native sync/async LangChain `BaseCache` adapter for unchanged global or per-model integration.
- Preserve LangChain generation types with JSON serialization and fingerprint LLM configuration instead of storing it raw.
- Add an optional `waggle-cache[langchain]` extra and real `langchain-core` compatibility tests.
- Add `wrap_openai` as a drop-in sync/async client proxy that preserves native completion response types.
- Cache both Chat Completions and Responses API calls through their unchanged SDK paths.
- Preserve the original client type for static analysis and delegate non-cached resources, helpers, configuration, and lifecycle APIs.
- Add an optional `waggle-cache[openai]` extra and compatibility tests against the official SDK without network calls.
- Add a dependency-free sync/async OpenAI-compatible chat-completions adapter.
- Isolate provider, model, history, tools, response format, and generation settings in chat cache identity.
- Pass streaming through uncached and use exact hashed keys for non-text and multimodal messages.
- Add application-defined cacheability policies and hashed structured reuse invariants.
- Add inspectable policy bypass and invariant-mismatch results across sync, async, batch, and decorator APIs.
- Migrate SQLite databases to schema v3 with a separate invariant fingerprint.
- Add exact-versus-semantic-versus-verified policy evaluation with per-domain and risk-weighted error metrics.
- Add a 63-case adversarial semantic-cache fixture and a measured policy report.
- Harden the deterministic verifier against numeric word changes and conflicting operational or transformation modifiers.

## 0.2.0 — 2026-08-21

- Add transactional, batch-embedding `set_many` and `aset_many` APIs.
- Add an optional persistent HNSW backend through `waggle-cache[ann]`.
- Isolate HNSW files by namespace and embedding model.
- Detect stale sidecars with SQLite-backed index generations.
- Rebuild missing, stale, corrupt, and incompatible HNSW indexes from SQLite.
- Recalculate exact cosine similarity before the existing safety pipeline.
- Add ANN doctor output, recovery tests, CI coverage, and 10K/100K benchmarks.

## 0.1.0 — 2026-08-09

- Initial local-first semantic cache with SQLite persistence.
- Add exact and semantic matching, TTLs, namespaces, context fingerprints, metadata filters, invalidation, decorators, async APIs, metrics, explainability, CLI tools, and threshold evaluation.
