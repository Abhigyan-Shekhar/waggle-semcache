from semcache import SemanticCache
from semcache.embeddings import LocalEmbeddingProvider

cache = SemanticCache(
    "./cache.db",
    embedding_provider=LocalEmbeddingProvider(),
    context_fields=["docs_version", "model"],
)
docs_version = "v13"
model_name = "local-rag-v2"
user_question = "How do I reset my password?"


def rag_pipeline(question: str) -> str:
    return f"RAG answer for: {question}"


answer = cache.get_or_compute(
    key=user_question,
    namespace="product-docs",
    context={"docs_version": docs_version, "model": model_name},
    compute=lambda: rag_pipeline(user_question),
)
# Changing docs_version changes the fingerprint and forces a miss.
