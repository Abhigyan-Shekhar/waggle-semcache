from semcache import SemanticCache
from semcache.embeddings import LocalEmbeddingProvider

cache = SemanticCache("./cache.db", embedding_provider=LocalEmbeddingProvider())


def expensive_translation_call(text: str) -> str:
    return f"translated: {text}"


@cache.semantic(namespace="translation", ttl=86400, threshold=0.94, key=lambda text: text)
def translate(text: str) -> str:
    return expensive_translation_call(text)
