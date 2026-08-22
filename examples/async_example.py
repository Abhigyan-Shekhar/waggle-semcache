from semcache import SemanticCache
from semcache.embeddings import LocalEmbeddingProvider

cache = SemanticCache("./cache.db", embedding_provider=LocalEmbeddingProvider())


async def ask_llm(query: str) -> str:
    return f"LLM answer for: {query}"


async def answer(query: str) -> str:
    return await cache.aget_or_compute(
        key=query,
        namespace="support",
        compute=lambda: ask_llm(query),
    )
