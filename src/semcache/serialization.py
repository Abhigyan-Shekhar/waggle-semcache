from __future__ import annotations

import json
import math
from typing import Any


class SerializationError(ValueError):
    pass


def _reject_non_finite(value: Any) -> None:
    if isinstance(value, float) and not math.isfinite(value):
        raise SerializationError("NaN and infinite floats are not supported.")
    if isinstance(value, dict):
        if not all(isinstance(key, str) for key in value):
            raise SerializationError("JSON object keys must be strings.")
        for child in value.values():
            _reject_non_finite(child)
    elif isinstance(value, (list, tuple)):
        for child in value:
            _reject_non_finite(child)


def dumps(value: Any) -> str:
    _reject_non_finite(value)
    try:
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise SerializationError("Cache values and metadata must be JSON-serializable.") from exc


def loads(payload: str) -> Any:
    try:
        return json.loads(payload)
    except json.JSONDecodeError as exc:
        raise SerializationError("Stored JSON is invalid.") from exc
