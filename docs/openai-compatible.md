# OpenAI-compatible chat integration

`wrap_openai` adds caching to an application's existing client without changing the normal call path. SemCache does not configure or own the provider client, so the same integration can be used with OpenAI, Azure OpenAI, OpenRouter, or another compatible SDK endpoint.

Install the OpenAI SDK with SemCache when the application does not already provide it:

```bash
pip install 'waggle-semcache[openai,local]'
```

```python
from openai import OpenAI

from semcache import SemanticCache
from semcache.embeddings import LocalEmbeddingProvider
from semcache.integrations.openai import wrap_openai

cache = SemanticCache("./cache.db", embedding_provider=LocalEmbeddingProvider())
provider_client = OpenAI()
client = wrap_openai(provider_client, cache, provider_id="openai")

response = client.chat.completions.create(
    model="gpt-4.1-mini",
    messages=[
        {"role": "system", "content": "Answer concisely."},
        {"role": "user", "content": "How does binary search work?"},
    ],
    temperature=0,
)
print(response.choices[0].message.content)
```

The wrapper preserves the client's static type for type checkers and IDE completion. At runtime it delegates the client surface while intercepting non-streaming `chat.completions.create` and `responses.create`. Official OpenAI `ChatCompletion` and `Response` objects are serialized for storage and reconstructed on cache hits, including after process restarts. Async clients retain async `create` methods.

These APIs pass through to the original client without caching:

- top-level resources other than `responses.create`;
- `chat.completions.parse` and `.stream`;
- `with_raw_response` and `with_streaming_response`;
- streaming `create(stream=True)` calls; and
- client configuration, `with_options`, `copy`, `close`, and context-manager lifecycle.

Use `unwrap_openai(client)` when a library boundary explicitly needs the underlying provider instance.

The modern Responses API uses the same unchanged call path:

```python
response = client.responses.create(
    model="gpt-5.5",
    input="Explain gradient descent",
)
print(response.output_text)
```

## Explicit JSON adapter

`OpenAIChatCache` remains available when an application wants provider-independent JSON dictionaries and SemCache provenance instead of transparent native responses. Use `create_result()` to inspect the decision:

```python
from semcache.integrations.openai import OpenAIChatCache

chat_cache = OpenAIChatCache(cache, provider_client.chat.completions)
result = chat_cache.create_result(model="gpt-4.1-mini", messages=messages)
print(result.hit, result.match_type, result.similarity, result.reason)
response = result.value
```

The explicit adapter converts provider responses with `model_dump(mode="json")`, `to_dict()`, dataclass conversion, or mapping conversion. An unsupported response fails without creating a cache entry.

For an async provider client:

```python
from openai import AsyncOpenAI

provider_client = AsyncOpenAI()
client = wrap_openai(provider_client, cache)
response = await client.chat.completions.create(model="gpt-4.1-mini", messages=messages)
```

## Cache identity and safety

For ordinary text chat, the final user message is the semantic key. The following data is included in the context fingerprint and must remain compatible:

- provider identity and integration version;
- model and generation parameters;
- system, developer, assistant, and earlier user messages;
- tool definitions and tool choice;
- response format, metadata, and other response-affecting request fields; and
- the non-content fields of the selected user message.

Only the context fingerprint is persisted, not the raw request context. The final user text is stored as the normal SemCache key and the provider response is stored as the cache value.

Multimodal requests and requests without a string user message use a SHA-256 exact key instead of semantic matching. `timeout` is treated as a transport setting and does not alter cache identity. Streaming requests are passed directly to the provider and are never cached. `create_result()` and `acreate_result()` reject streaming because no single cache result exists.

Use a distinct `provider_id` when two endpoints might expose the same model name:

```python
client = wrap_openai(
    provider_client,
    cache,
    provider_id="azure:customer-support-production",
    namespace="support.chat",
    ttl=3600,
    threshold=0.88,
    policy=support_policy,
)
```

The optional policy uses the same application cacheability and structured-invariant mechanism as the core API. Policy bypasses call the provider normally without reading or writing the cache.

For the official OpenAI and Azure OpenAI clients, SemCache discovers the SDK `ChatCompletion` and `Response` types automatically. For another compatible SDK, use `response_type` / `response_decoder` for Chat Completions and `responses_response_type` / `responses_response_decoder` for Responses. Without a reconstruction contract, the wrapper learns the response type after its first provider call; a cold cache hit raises an actionable error rather than silently returning the wrong type.
