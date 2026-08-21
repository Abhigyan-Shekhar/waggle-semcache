# OpenAI-compatible chat integration

`OpenAIChatCache` adapts an application's existing `chat.completions` resource. SemCache does not install, configure, or own the provider client, so the same adapter can be used with OpenAI, Azure OpenAI, OpenRouter, or another compatible SDK endpoint.

```python
from openai import OpenAI

from semcache import SemanticCache
from semcache.integrations.openai import OpenAIChatCache

client = OpenAI()  # Configured by the application.
cache = SemanticCache("./cache.db")
chat = OpenAIChatCache(cache, client.chat.completions, provider_id="openai")

response = chat.create(
    model="gpt-4.1-mini",
    messages=[
        {"role": "system", "content": "Answer concisely."},
        {"role": "user", "content": "How does binary search work?"},
    ],
    temperature=0,
)
print(response["choices"][0]["message"]["content"])
```

Non-streaming calls always return plain JSON-compatible dictionaries. Provider response objects are converted with `model_dump(mode="json")`, `to_dict()`, dataclass conversion, or mapping conversion before storage. An unsupported response fails without creating a cache entry.

Use `create_result()` to inspect cache provenance:

```python
result = chat.create_result(model="gpt-4.1-mini", messages=messages)
print(result.hit, result.match_type, result.similarity, result.reason)
response = result.value
```

For an async provider client:

```python
from openai import AsyncOpenAI

client = AsyncOpenAI()
chat = OpenAIChatCache(cache, client.chat.completions)
response = await chat.acreate(model="gpt-4.1-mini", messages=messages)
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
chat = OpenAIChatCache(
    cache,
    client.chat.completions,
    provider_id="azure:customer-support-production",
    namespace="support.chat",
    ttl=3600,
    threshold=0.88,
    policy=support_policy,
)
```

The optional policy uses the same application cacheability and structured-invariant mechanism as the core API. Policy bypasses call the provider normally without reading or writing the cache.

