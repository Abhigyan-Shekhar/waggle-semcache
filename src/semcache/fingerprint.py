from __future__ import annotations

import hashlib
import re
import unicodedata
from collections.abc import Iterable, Mapping
from typing import Any

from .serialization import dumps


def normalize_key(key: str) -> str:
    if not isinstance(key, str):
        raise TypeError("Cache keys must be strings.")
    normalized = re.sub(r"\s+", " ", unicodedata.normalize("NFKC", key).strip()).casefold()
    if not normalized:
        raise ValueError("Cache keys cannot be empty.")
    return normalized


def context_fingerprint(
    context: Mapping[str, Any] | None,
    *,
    fields: Iterable[str] | None = None,
    ignore_fields: Iterable[str] = (),
) -> str | None:
    if context is None:
        return None
    ignored = set(ignore_fields)
    selected = set(fields) if fields is not None else set(context)
    payload = {key: context[key] for key in sorted(selected - ignored) if key in context}
    return hashlib.sha256(dumps(payload).encode("utf-8")).hexdigest()


def invariant_fingerprint(invariants: Mapping[str, Any], *, policy_version: str | None = None) -> str | None:
    """Hash policy-derived compatibility fields without persisting their values."""

    if not invariants and policy_version is None:
        return None
    payload = {"invariants": dict(invariants), "policy_version": policy_version}
    return hashlib.sha256(dumps(payload).encode("utf-8")).hexdigest()
