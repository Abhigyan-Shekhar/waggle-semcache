from __future__ import annotations

import threading
from typing import Any

DEFAULT_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"


class LocalEmbeddingProvider:
    """Lazy, CPU-compatible Sentence Transformers provider."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        *,
        device: str = "cpu",
        revision: str | None = DEFAULT_MODEL_REVISION,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.revision = revision
        self._model: Any | None = None
        self._lock = threading.Lock()

    @property
    def model_id(self) -> str:
        return f"{self.model_name}@{self.revision or 'unversioned'}"

    def _load(self) -> Any:
        if self._model is None:
            with self._lock:
                if self._model is None:
                    try:
                        from sentence_transformers import SentenceTransformer
                    except ImportError as exc:
                        raise RuntimeError(
                            "Local semantic matching requires sentence-transformers. "
                            "Install SemCache by Waggle with `pip install waggle-semcache[local]`, or pass a custom embedding_provider."
                        ) from exc
                    self._model = SentenceTransformer(self.model_name, device=self.device, revision=self.revision)
        return self._model

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors = self._load().encode(
            texts,
            batch_size=min(64, len(texts)),
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return [[float(value) for value in vector] for vector in vectors]
