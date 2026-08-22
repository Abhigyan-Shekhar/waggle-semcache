from semcache import SemanticCache
from semcache.embeddings import LocalEmbeddingProvider

cache = SemanticCache(
    "./cache.db",
    embedding_provider=LocalEmbeddingProvider(),
    context_fields=["repo_commit"],
)
task = "find database write paths"
commit_hash = "abc123"


def analyze_repository(analysis_task: str) -> dict[str, str]:
    return {"summary": f"Analysis for: {analysis_task}"}


result = cache.get_or_compute(
    key=f"analyze_repository:{task}",
    namespace="repo-analysis",
    context={"repo_commit": commit_hash},
    compute=lambda: analyze_repository(task),
)
