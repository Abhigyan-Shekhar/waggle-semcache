# LiteLLM integration

SemCache implements LiteLLM's native cache-backend interface. Enable it once and
existing synchronous and asynchronous completion call sites remain unchanged.

```bash
pip install 'waggle-semcache[litellm,local]'
```

```python
import litellm

from semcache import SemanticCache
from semcache.embeddings import LocalEmbeddingProvider
from semcache.integrations.litellm import enable_litellm

cache = SemanticCache("./cache.db", embedding_provider=LocalEmbeddingProvider())
enable_litellm(cache)

response = litellm.completion(
    model="openai/gpt-4.1-mini",
    messages=[{"role": "user", "content": "Explain gradient descent"}],
)
```

`litellm.acompletion(...)` uses the same backend. LiteLLM continues to return its
native `ModelResponse` type on misses and cache hits.

For applications that prefer explicit global assignment:

```python
from semcache.integrations.litellm import make_litellm_cache

litellm.cache = make_litellm_cache(cache)
```

## Identity and safety

LiteLLM generates a cache scope from provider, model, generation parameters, and
tenant scope while excluding the prompt for semantic backends. SemCache uses that
scope as a strict fingerprinted boundary. For chat completions, the final text user
message becomes the semantic key and the preceding conversation remains part of the
fingerprinted context. The adapter also enforces hashed scope and context metadata,
so those boundaries remain strict when the underlying cache uses custom
`context_fields`.

Changing provider, model, temperature, tools, response format, tenant scope, or
conversation history therefore causes a miss. Multimodal and other non-text prompts
fall back to exact matching. Raw LiteLLM scope and conversation context are not
persisted; SQLite contains their SHA-256 fingerprints.

```python
enable_litellm(
    cache,
    namespace="support-agent",
    ttl=3600,
    threshold=0.90,
    top_k=5,
    semantic=True,
    policy=my_cache_policy,
    default_on=True,
)
```

Use `semantic=False` for exact-only matching. Set `default_on=False` to require
LiteLLM's per-request `cache={"use-cache": True}` opt-in. SemCache policies can
bypass unsafe requests, and TTL, verifier, HNSW, and inspectable match decisions
continue to apply.

This first integration intentionally supports LiteLLM `completion` and
`acompletion`. Streaming responses, embeddings, transcription, reranking, and the
Responses API are not cached by this adapter.
