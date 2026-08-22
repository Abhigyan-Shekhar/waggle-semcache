from __future__ import annotations

import hashlib
import importlib
import json
import os
import threading
import uuid
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from ..models import CacheEntry

if TYPE_CHECKING:
    from ..storage import SQLiteStorage


@dataclass(slots=True)
class _IndexState:
    index: Any
    entry_ids: list[str]
    dimension: int
    generation: int


class HNSWVectorIndex:
    """Optional persistent HNSW candidate index backed by SQLite truth."""

    FORMAT_VERSION = 1

    def __init__(
        self,
        storage: SQLiteStorage,
        *,
        directory: str | Path | None = None,
        ef_construction: int = 200,
        ef_search: int = 64,
        m: int = 16,
    ) -> None:
        try:
            hnswlib = importlib.import_module("hnswlib")
            numpy = importlib.import_module("numpy")
        except ImportError as exc:
            raise RuntimeError(
                "The HNSW backend requires optional dependencies. Install it with `pip install waggle-semcache[ann]`."
            ) from exc
        self._hnswlib = hnswlib
        self._numpy = numpy
        self.storage = storage
        self.directory = Path(directory) if directory is not None else Path(f"{storage.path}.hnsw")
        self.directory.mkdir(parents=True, exist_ok=True)
        self.ef_construction = ef_construction
        self.ef_search = ef_search
        self.m = m
        self._lock = threading.RLock()
        self._states: dict[tuple[str, str], _IndexState] = {}

    @staticmethod
    def _scope_key(namespace: str, embedding_model: str) -> str:
        return hashlib.sha256(f"{namespace}\0{embedding_model}".encode()).hexdigest()

    def _paths(self, namespace: str, embedding_model: str) -> tuple[Path, Path]:
        key = self._scope_key(namespace, embedding_model)
        return self.directory / f"{key}.bin", self.directory / f"{key}.json"

    def _new_index(self, dimension: int, capacity: int) -> Any:
        index = self._hnswlib.Index(space="cosine", dim=dimension)
        index.init_index(max_elements=max(1, capacity), ef_construction=self.ef_construction, M=self.m)
        index.set_ef(max(self.ef_search, 1))
        return index

    def _load(self, namespace: str, embedding_model: str) -> _IndexState | None:
        binary_path, metadata_path = self._paths(namespace, embedding_model)
        if not binary_path.exists() or not metadata_path.exists():
            return None
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            if metadata.get("format_version") != self.FORMAT_VERSION:
                return None
            if metadata.get("namespace") != namespace or metadata.get("embedding_model") != embedding_model:
                return None
            entry_ids = metadata["entry_ids"]
            dimension = int(metadata["dimension"])
            generation = int(metadata["generation"])
            if not entry_ids or dimension < 1:
                return None
            index = self._hnswlib.Index(space="cosine", dim=dimension)
            index.load_index(str(binary_path), max_elements=max(1, len(entry_ids)))
            index.set_ef(max(self.ef_search, 1))
            if index.get_current_count() != len(entry_ids):
                return None
            return _IndexState(index, list(entry_ids), dimension, generation)
        except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError, RuntimeError):
            return None

    def _persist(self, namespace: str, embedding_model: str, state: _IndexState) -> None:
        binary_path, metadata_path = self._paths(namespace, embedding_model)
        suffix = uuid.uuid4().hex
        binary_temp = binary_path.with_name(f"{binary_path.name}.{suffix}.tmp")
        metadata_temp = metadata_path.with_name(f"{metadata_path.name}.{suffix}.tmp")
        try:
            state.index.save_index(str(binary_temp))
            metadata_temp.write_text(
                json.dumps(
                    {
                        "format_version": self.FORMAT_VERSION,
                        "namespace": namespace,
                        "embedding_model": embedding_model,
                        "dimension": state.dimension,
                        "generation": state.generation,
                        "entry_ids": state.entry_ids,
                    },
                    ensure_ascii=False,
                    separators=(",", ":"),
                    sort_keys=True,
                ),
                encoding="utf-8",
            )
            os.replace(binary_temp, binary_path)
            os.replace(metadata_temp, metadata_path)
        finally:
            binary_temp.unlink(missing_ok=True)
            metadata_temp.unlink(missing_ok=True)

    def _build_scope(
        self, namespace: str, embedding_model: str, entries: list[CacheEntry] | None = None
    ) -> _IndexState | None:
        candidates = entries if entries is not None else self.storage.semantic_candidates(namespace, embedding_model)
        values = [
            entry for entry in candidates if entry.embedding is not None and entry.embedding_model is not None
        ]
        generation = self.storage.index_generation(namespace, embedding_model)
        if not values:
            self._states.pop((namespace, embedding_model), None)
            binary_path, metadata_path = self._paths(namespace, embedding_model)
            binary_path.unlink(missing_ok=True)
            metadata_path.unlink(missing_ok=True)
            return None
        dimensions = {len(cast(list[float], entry.embedding)) for entry in values}
        if len(dimensions) != 1:
            raise ValueError("Cannot build HNSW index: stored embeddings have inconsistent dimensions.")
        dimension = next(iter(dimensions))
        index = self._new_index(dimension, len(values))
        vectors = self._numpy.asarray([entry.embedding for entry in values], dtype=self._numpy.float32)
        labels = self._numpy.arange(len(values), dtype=self._numpy.int64)
        index.add_items(vectors, labels)
        state = _IndexState(index, [entry.id for entry in values], dimension, generation)
        self._persist(namespace, embedding_model, state)
        self._states[(namespace, embedding_model)] = state
        return state

    def _current_state(self, namespace: str, embedding_model: str) -> _IndexState | None:
        generation = self.storage.index_generation(namespace, embedding_model)
        scope = (namespace, embedding_model)
        state = self._states.get(scope)
        if state is None:
            state = self._load(namespace, embedding_model)
        if state is None or state.generation != generation:
            return self._build_scope(namespace, embedding_model)
        self._states[scope] = state
        return state

    def add(self, entries: list[CacheEntry]) -> None:
        grouped: dict[tuple[str, str], list[CacheEntry]] = defaultdict(list)
        for entry in entries:
            if entry.embedding is not None and entry.embedding_model is not None:
                grouped[(entry.namespace, entry.embedding_model)].append(entry)
        with self._lock:
            for (namespace, embedding_model), values in grouped.items():
                generation = self.storage.index_generation(namespace, embedding_model)
                scope = (namespace, embedding_model)
                state = self._states.get(scope) or self._load(namespace, embedding_model)
                if (
                    state is None
                    or state.generation != generation - 1
                    or any(len(cast(list[float], entry.embedding)) != state.dimension for entry in values)
                ):
                    self._build_scope(namespace, embedding_model)
                    continue
                required = len(state.entry_ids) + len(values)
                if state.index.get_max_elements() < required:
                    state.index.resize_index(max(required, state.index.get_max_elements() * 2))
                labels = self._numpy.arange(len(state.entry_ids), required, dtype=self._numpy.int64)
                vectors = self._numpy.asarray([entry.embedding for entry in values], dtype=self._numpy.float32)
                state.index.add_items(vectors, labels)
                state.entry_ids.extend(entry.id for entry in values)
                state.generation = generation
                self._persist(namespace, embedding_model, state)
                self._states[scope] = state

    def search(self, vector: list[float], namespace: str, embedding_model: str, top_k: int) -> list[tuple[str, float]]:
        with self._lock:
            state = self._current_state(namespace, embedding_model)
            if state is None:
                return []
            if len(vector) != state.dimension:
                return []
            count = min(top_k, len(state.entry_ids))
            state.index.set_ef(max(self.ef_search, count))
            labels, distances = state.index.knn_query(self._numpy.asarray([vector], dtype=self._numpy.float32), k=count)
            return [
                (state.entry_ids[int(label)], 1.0 - float(distance))
                for label, distance in zip(labels[0], distances[0], strict=True)
            ]

    def rebuild(self, entries: list[CacheEntry]) -> dict[str, int]:
        grouped: dict[tuple[str, str], list[CacheEntry]] = defaultdict(list)
        for entry in entries:
            if entry.embedding is not None and entry.embedding_model is not None:
                grouped[(entry.namespace, entry.embedding_model)].append(entry)
        with self._lock:
            for (namespace, embedding_model), values in grouped.items():
                self._build_scope(namespace, embedding_model, values)
        dimensions = {len(entry.embedding) for entry in entries if entry.embedding is not None}
        if len(dimensions) > 1:
            raise ValueError("Cannot rebuild HNSW index: stored embeddings have inconsistent dimensions.")
        return {
            "entries": len(entries),
            "dimensions": next(iter(dimensions), 0),
            "scopes": len(grouped),
        }

    def remove_scope(self, namespace: str, embedding_model: str) -> None:
        with self._lock:
            self._states.pop((namespace, embedding_model), None)
            binary_path, metadata_path = self._paths(namespace, embedding_model)
            binary_path.unlink(missing_ok=True)
            metadata_path.unlink(missing_ok=True)

    def prune_model(self, embedding_model: str, keep_namespaces: set[str]) -> None:
        for metadata_path in self.directory.glob("*.json"):
            try:
                metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                if metadata.get("embedding_model") != embedding_model:
                    continue
                namespace = str(metadata["namespace"])
                if namespace not in keep_namespaces:
                    self.remove_scope(namespace, embedding_model)
            except (OSError, KeyError, TypeError, json.JSONDecodeError):
                continue

    def status(self) -> dict[str, int]:
        scopes = 0
        stale = 0
        corrupt = 0
        for metadata_path in self.directory.glob("*.json"):
            try:
                metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                namespace = str(metadata["namespace"])
                embedding_model = str(metadata["embedding_model"])
                scopes += 1
                if int(metadata["generation"]) != self.storage.index_generation(namespace, embedding_model):
                    stale += 1
                if self._load(namespace, embedding_model) is None:
                    corrupt += 1
            except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
                corrupt += 1
        metadata_binaries = {path.with_suffix(".bin") for path in self.directory.glob("*.json")}
        corrupt += sum(1 for path in self.directory.glob("*.bin") if path not in metadata_binaries)
        return {"scopes": scopes, "stale": stale, "corrupt": corrupt}
