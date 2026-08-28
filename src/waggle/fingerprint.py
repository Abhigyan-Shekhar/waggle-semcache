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


def selected_context(
    context: Mapping[str, Any] | None,
    *,
    fields: Iterable[str] | None = None,
    ignore_fields: Iterable[str] = (),
) -> dict[str, Any] | None:
    """Return the canonical context payload that is hashed for reuse."""

    if context is None:
        return None
    ignored = set(ignore_fields)
    selected = set(fields) if fields is not None else set(context)
    return {key: context[key] for key in sorted(selected - ignored) if key in context}


def missing_context_fields(context: Mapping[str, Any] | None, required: Iterable[str]) -> tuple[str, ...]:
    required_fields = tuple(required)
    if not required_fields:
        return ()
    present = context or {}
    return tuple(field for field in required_fields if field not in present)


def redact_mapping(
    payload: Mapping[str, Any] | None,
    redact_fields: Iterable[str] = (),
) -> dict[str, Any] | None:
    if payload is None:
        return None
    blocked = set(redact_fields)
    return {key: "***" if key in blocked else value for key, value in payload.items()}


def context_fingerprint(
    context: Mapping[str, Any] | None,
    *,
    fields: Iterable[str] | None = None,
    ignore_fields: Iterable[str] = (),
) -> str | None:
    payload = selected_context(context, fields=fields, ignore_fields=ignore_fields)
    if payload is None:
        return None
    return hashlib.sha256(dumps(payload).encode("utf-8")).hexdigest()


def invariant_fingerprint(invariants: Mapping[str, Any], *, policy_version: str | None = None) -> str | None:
    """Hash policy-derived compatibility fields without persisting their values."""

    if not invariants and policy_version is None:
        return None
    payload = {"invariants": dict(invariants), "policy_version": policy_version}
    return hashlib.sha256(dumps(payload).encode("utf-8")).hexdigest()
