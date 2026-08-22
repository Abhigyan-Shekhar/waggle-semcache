class SemCacheError(Exception):
    """Base exception for SemCache errors."""


class EmbeddingCompatibilityError(SemCacheError):
    """Stored and active embeddings cannot safely be compared."""


class CacheCapacityError(SemCacheError):
    """Raised when an entry or atomic batch cannot fit within the cache budget."""


class MissingEmbeddingProviderError(SemCacheError, RuntimeError):
    """Raised when semantic matching is requested without an embedding provider."""
