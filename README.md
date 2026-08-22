<p align="center">
  <a href="https://github.com/Abhigyan-Shekhar/Waggle-mcp">
    <img src="https://raw.githubusercontent.com/Abhigyan-Shekhar/semcache/main/assets/waggle-logo.png" alt="Waggle" width="260" />
  </a>
</p>

<h1 align="center">SemCache by Waggle</h1>

<p align="center">
  <strong>Built by <a href="https://github.com/Abhigyan-Shekhar">Abhigyan Shekhar</a></strong>
</p>

Local semantic caching for LLMs, RAG pipelines, and AI agents.

Reuse expensive AI computations when requests are semantically equivalent—without Redis, a vector database, an API key, or a cloud service.

- Local-first and SQLite-backed
- Exact and semantic matching
- Context-aware validation, TTLs, metadata, and invalidation
- Sync and async APIs with duplicate-work coalescing
- Inspectable match decisions
- No telemetry

## Quick start

```bash
pip install semcache
```

```python
from semcache import SemanticCache

cache = SemanticCache("./cache.db")
answer = cache.get_or_compute(
    key="Explain gradient descent",
    compute=lambda: expensive_llm_call(),
    namespace="education",
)
```

The first semantic operation lazily downloads the default `all-MiniLM-L6-v2` model. It then runs locally on CPU. Pass any object implementing `model_id` and `embed(list[str])` as `embedding_provider` to use another local model.

The bundled default is pinned to MiniLM revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` so persisted vectors have reproducible identity. Custom unpinned models are explicitly stored with an `@unversioned` identity.

## Safe semantic reuse

Nearest does not mean reusable. SemCache first tries a normalized exact lookup, then embeds on an exact miss. Semantic candidates must pass every configured gate:

1. same namespace and embedding model;
2. similarity threshold;
3. unexpired and not invalidated;
4. matching context fingerprint;
5. matching metadata filter; and
6. the optional verifier.

```python
result = cache.get(
    "Summarize this document",
    namespace="docs",
    context={"document_version": "v13", "model": "my-model"},
    metadata_filter={"tenant": "acme", "language": "en"},
    debug=True,
)

print(result.hit, result.match_type, result.similarity)
for candidate in result.candidates:
    print(candidate.similarity, candidate.accepted, candidate.reason)
```

Context is canonicalized and SHA-256 fingerprinted; raw context is not stored. Configure `context_fields` or `ignore_context_fields` on `SemanticCache` to define compatibility. A missing context and a supplied context are intentionally different.

### Application cache policies

Similarity cannot determine whether a workload is cacheable or which business fields must remain identical. Supply a policy to bypass unsafe requests and extract structured reuse invariants before any cache lookup:

```python
from semcache import CachePolicyDecision, CacheRequest, SemanticCache


def support_policy(request: CacheRequest) -> CachePolicyDecision:
    context = request.context or {}
    if context.get("personalized"):
        return CachePolicyDecision.bypass("personalized request")
    return CachePolicyDecision(
        invariants={
            "tenant": context.get("tenant"),
            "knowledge_base_version": context.get("knowledge_base_version"),
            "operation": context.get("operation"),
        },
        policy_version="support-v1",
    )


cache = SemanticCache(
    "./cache.db",
    policy=support_policy,
    context_fields=("model",),
)
```

A bypassed `get_or_compute` runs the function without reading or writing the cache and returns `match_type="bypass"` when `return_result=True`. Invariants and the policy version are canonicalized into a separate SHA-256 fingerprint; raw invariant values are not persisted. A changed invariant is reported as `invariant mismatch`. Increment `policy_version` whenever a policy's compatibility meaning changes.

Policies may also be supplied per call or decorator with `policy=...`. An explicit `set` or `set_many` rejected by policy raises before embedding or writing; a mixed rejected batch remains atomic.

## OpenAI-compatible integration

Bring the provider client configured by your application; the base SemCache installation adds no OpenAI SDK dependency:

```python
from openai import OpenAI

from semcache import SemanticCache
from semcache.integrations.openai import wrap_openai

client = OpenAI()
client = wrap_openai(client, SemanticCache("./cache.db"))

response = client.chat.completions.create(
    model="gpt-4.1-mini",
    messages=[{"role": "user", "content": "Explain gradient descent"}],
    temperature=0,
)
```

Existing call sites keep the same `client.chat.completions.create(...)` and `client.responses.create(...)` paths and receive native SDK objects on misses and hits. The wrapper fingerprints the model, conversation history, tools, response format, and generation parameters while using the final text user input for semantic matching. Multimodal requests fall back to exact hashed keys and streaming passes through uncached. See the [OpenAI-compatible integration guide](docs/openai-compatible.md).

## LangChain integration

Register SemCache through LangChain's native global cache hook; existing model calls do not change:

```bash
pip install 'semcache[langchain]'
```

```python
from langchain_core.globals import set_llm_cache

from semcache import SemanticCache
from semcache.integrations.langchain import SemCacheLangChainCache

set_llm_cache(SemCacheLangChainCache(SemanticCache("./cache.db")))
answer = model.invoke("Explain gradient descent")
```

The adapter implements `BaseCache` sync and async methods, preserves native `Generation` and `ChatGeneration` values, and fingerprints the complete LangChain model configuration as a strict reuse boundary. It also accepts per-integration namespaces, TTLs, thresholds, exact-only mode, and cache policies. See the [LangChain integration guide](docs/langchain.md).

## LiteLLM integration

Enable SemCache once, then keep existing LiteLLM completion calls unchanged:

```bash
pip install 'semcache[litellm]'
```

```python
import litellm

from semcache import SemanticCache
from semcache.integrations.litellm import enable_litellm

enable_litellm(SemanticCache("./cache.db"))
response = litellm.completion(model="openai/gpt-4.1-mini", messages=[...])
```

The native backend supports `completion()` and `acompletion()`, preserves LiteLLM `ModelResponse` objects, and isolates provider/model parameters and conversation history while matching the final text user message semantically. See the [LiteLLM integration guide](docs/litellm.md).

## API

```python
cache.set(key, value, namespace="support", ttl=3600, context={...}, metadata={...})
cache.set_many([("first request", value1), ("second request", value2)], namespace="support")
result = cache.get(key, namespace="support", threshold=0.94)
value = cache.get_or_compute(key, compute=callable, namespace="support")

cache.invalidate(entry_id=result.entry_id)
cache.invalidate(key=key, namespace="support")
cache.invalidate_where({"document_version": "v1"}, namespace="support")
cache.clear(namespace="support")
cache.clear_expired()
cache.stats()
```

`get()` always returns a `CacheResult`. `get_or_compute()` returns the cached/computed value by default; use `return_result=True` for provenance. Values and metadata must be JSON serializable. SemCache never uses pickle.

### Decorators

```python
@cache.semantic(
    namespace="support",
    ttl=3600,
    threshold=0.85,
    key=lambda question, user_id: question,
    context=lambda question, user_id: {"user_id": user_id},
)
def answer(question: str, user_id: str) -> str:
    return call_llm(question)
```

Use `@cache.exact(...)` when only identical normalized inputs may share results. Both decorators support async functions.

### Async

```python
answer = await cache.aget_or_compute(
    key=query,
    compute=lambda: ask_llm(query),
    namespace="support",
)
```

Blocking SQLite and embedding work runs off the event loop. The awaited computation itself stays async. Concurrent identical misses are coalesced per process without holding a global lock during the slow call.

### Large local indexes

The default exact cosine backend is dependency-free and deterministic. For large namespaces, install the optional persistent HNSW backend:

```bash
pip install 'semcache[ann]'
```

```python
cache = SemanticCache("./cache.db", index_backend="hnsw")
```

HNSW files are stored beside the SQLite database, separately for each namespace and embedding model. SQLite remains the source of truth. Every HNSW file carries the corresponding SQLite generation and is rebuilt automatically when missing, stale, corrupt, or incompatible. Candidate similarities are recalculated exactly before safety validation.

## Exact embedding cache vs semantic response cache

An embedding computation cache maps an exact text to its previous vector. A semantic response cache maps a sufficiently equivalent request to a previous computation. For an embedding cache, use `semantic=False` or `@cache.exact`; never semantically reuse an embedding for different text.

## CLI

```bash
semcache -d ./cache.db stats
semcache -d ./cache.db namespaces
semcache -d ./cache.db inspect "How does binary search work?" --namespace docs
semcache -d ./cache.db clear --namespace support
semcache -d ./cache.db clear-expired
semcache -d ./cache.db rebuild-index
semcache -d ./cache.db doctor
semcache -d ./cache.db --index-backend hnsw rebuild-index
semcache -d ./cache.db benchmark-thresholds benchmarks/paraphrases.json
semcache -d ./cache.db evaluate-policies benchmarks/policy_cases.json --thresholds 0.80 0.85 0.90
```

## Storage, privacy, and recovery

The configured SQLite file contains keys, JSON values, metadata, fingerprints, timestamps, and float32 vectors. WAL mode supports concurrent readers and safe transactions. No data or telemetry leaves the machine, and secrets should be represented by fingerprints or version identifiers—not stored as metadata.

SQLite is the source of truth. The dependency-free cosine index is rebuilt from stored vectors and can later be replaced behind the same boundary by an approximate index. `doctor` runs database integrity and vector compatibility checks.

## Benchmarks

```bash
python benchmarks/benchmark.py --entries 1000
python benchmarks/thresholds.py benchmarks/paraphrases.json
```

The scripts report measurements from the current machine. This README intentionally contains no invented performance numbers. See [benchmark methodology](docs/benchmarks.md), [threshold and exact-index calibration](benchmarks/results-2026-08-09.md), [transactional batching with persistent HNSW](benchmarks/results-2026-08-21-ann.md), and the [multi-domain cache-policy evaluation](benchmarks/results-2026-08-21-policy.md).

The default threshold is `0.85`. It is a conservative baseline selected from the repository's labeled MiniLM evaluation, not a universal optimum. On the repository's 63-case adversarial fixture, raw semantic matching at that threshold produced 13 unsafe hits; verifier-gated matching produced zero, while recall fell to 40.9%. This result is a regression target, not a production guarantee. Run `evaluate-policies` on your own workload; context fingerprints and metadata remain mandatory for dynamic or operationally sensitive results.

## Development

```bash
python -m pip install -e '.[dev]'
pytest
ruff check .
```

See [architecture](docs/architecture.md) and [migrations](docs/migrations.md). SemCache by Waggle is built by [Abhigyan Shekhar](https://github.com/Abhigyan-Shekhar) and inspired by lessons learned while building [Waggle](https://github.com/Abhigyan-Shekhar/Waggle-mcp), a local-first persistent memory system for AI agents. SemCache is standalone, has no Waggle runtime dependency, and contains no copied knowledge-graph architecture or source code.

## License

Apache-2.0.
