class WaggleError(Exception):
    """Base exception for Waggle errors."""


class EmbeddingCompatibilityError(WaggleError):
    """Stored and active embeddings cannot safely be compared."""


class CacheCapacityError(WaggleError):
    """Raised when an entry or atomic batch cannot fit within the cache budget."""


class MissingEmbeddingProviderError(WaggleError, RuntimeError):
    """Raised when semantic matching is requested without an embedding provider."""


class IncompleteContextError(WaggleError, ValueError):
    """Raised when a write is missing required context fields."""
