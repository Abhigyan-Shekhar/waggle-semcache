from .cache import SemanticCache
from .exceptions import CacheCapacityError, EmbeddingCompatibilityError, MissingEmbeddingProviderError, SemCacheError
from .models import CacheEntry, CacheResult, CandidateExplanation
from .policy import CachePolicy, CachePolicyDecision, CacheRequest
from .verifier import CacheVerifier

__all__ = [
    "CacheCapacityError",
    "CacheEntry",
    "CachePolicy",
    "CachePolicyDecision",
    "CacheRequest",
    "CacheResult",
    "CacheVerifier",
    "CandidateExplanation",
    "EmbeddingCompatibilityError",
    "MissingEmbeddingProviderError",
    "SemCacheError",
    "SemanticCache",
]
__version__ = "0.4.0"
