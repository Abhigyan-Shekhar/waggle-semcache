# Changelog

## Unreleased

- Brand the project as **SemCache by Waggle**, add the official Waggle logo, and credit builder Abhigyan Shekhar.
- Add a native LiteLLM semantic-cache backend and one-call global setup for unchanged `completion`/`acompletion` usage.
- Preserve LiteLLM `ModelResponse` values while isolating provider/model settings and conversation history.
- Add an optional `semcache[litellm]` extra, real no-network LiteLLM tests, documentation, and dedicated CI coverage.
- Add a native sync/async LangChain `BaseCache` adapter for unchanged global or per-model integration.
- Preserve LangChain generation types with JSON serialization and fingerprint LLM configuration instead of storing it raw.
- Add an optional `semcache[langchain]` extra and real `langchain-core` compatibility tests.
- Add `wrap_openai` as a drop-in sync/async client proxy that preserves native completion response types.
- Cache both Chat Completions and Responses API calls through their unchanged SDK paths.
- Preserve the original client type for static analysis and delegate non-cached resources, helpers, configuration, and lifecycle APIs.
- Add an optional `semcache[openai]` extra and compatibility tests against the official SDK without network calls.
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
- Add an optional persistent HNSW backend through `semcache[ann]`.
- Isolate HNSW files by namespace and embedding model.
- Detect stale sidecars with SQLite-backed index generations.
- Rebuild missing, stale, corrupt, and incompatible HNSW indexes from SQLite.
- Recalculate exact cosine similarity before the existing safety pipeline.
- Add ANN doctor output, recovery tests, CI coverage, and 10K/100K benchmarks.

## 0.1.0 — 2026-08-09

- Initial local-first semantic cache with SQLite persistence.
- Add exact and semantic matching, TTLs, namespaces, context fingerprints, metadata filters, invalidation, decorators, async APIs, metrics, explainability, CLI tools, and threshold evaluation.
