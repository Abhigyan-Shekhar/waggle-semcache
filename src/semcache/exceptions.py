class SemCacheError(Exception):
    """Base exception for SemCache."""


class EmbeddingCompatibilityError(SemCacheError):
    """Stored and active embeddings cannot safely be compared."""
