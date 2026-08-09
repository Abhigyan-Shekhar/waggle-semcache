from semcache import SemanticCache

cache = SemanticCache("./cache.db")


async def ask_llm(query: str) -> str:
    return f"LLM answer for: {query}"


async def answer(query: str) -> str:
    return await cache.aget_or_compute(
        key=query,
        namespace="support",
        compute=lambda: ask_llm(query),
    )
