# LangChain integration

SemCache implements LangChain's native `BaseCache` interface. Register it once as
the global LLM cache and existing `invoke` and `ainvoke` call sites can remain
unchanged.

```bash
pip install 'waggle-semcache[langchain,local]'
```

```python
from langchain_core.globals import set_llm_cache

from semcache import SemanticCache
from semcache.embeddings import LocalEmbeddingProvider
from semcache.integrations.langchain import SemCacheLangChainCache

cache = SemanticCache("./cache.db", embedding_provider=LocalEmbeddingProvider())
set_llm_cache(SemCacheLangChainCache(cache))

# Existing LangChain model code needs no cache-specific wrapper.
answer = model.invoke("Explain gradient descent")
```

The adapter also works as a per-model cache anywhere LangChain accepts a
`BaseCache` instance:

```python
model = SomeLangChainModel(cache=SemCacheLangChainCache(cache), ...)
```

## Cache identity and safety

LangChain supplies two values to every cache implementation:

- `prompt`, the serialized text or chat prompt, is SemCache's semantic key.
- `llm_string`, the full model and invocation configuration, is a strict context
  boundary.

SemCache fingerprints `llm_string` with SHA-256 and does not persist the raw
configuration. The adapter enforces that fingerprint as both context and a metadata
filter, so the boundary remains strict even when the underlying cache uses custom
`context_fields`. A different model, temperature, stop sequence, or other invocation
setting therefore misses even if the prompts are semantically similar.

LangChain generations are encoded with LangChain's JSON serializer and stored as
JSON; the adapter never uses pickle. Unreadable or incompatible entries fail closed,
are invalidated, and become cache misses. `clear()` removes only the adapter's
configured namespace.

```python
langchain_cache = SemCacheLangChainCache(
    cache,
    namespace="support-agent",
    ttl=3600,
    threshold=0.90,
    top_k=5,
    semantic=True,
    policy=my_cache_policy,
)
```

Set `semantic=False` for exact-only reuse. Application policies, TTLs, verifier
checks, inspectable decisions, local embeddings, custom embedding providers, and
the optional HNSW index continue to work through the same adapter.

For a specific request, inspect the decision without changing LangChain code:

```python
result = langchain_cache.explain(serialized_prompt, llm_string)
print(result.match_type, result.similarity, result.candidates)
```

Streaming is not cached because LangChain's model cache interface does not support
streaming responses.
