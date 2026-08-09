from semcache import SemanticCache

cache = SemanticCache("./cache.db")


def expensive_translation_call(text: str) -> str:
    return f"translated: {text}"


@cache.semantic(namespace="translation", ttl=86400, threshold=0.94, key=lambda text: text)
def translate(text: str) -> str:
    return expensive_translation_call(text)
