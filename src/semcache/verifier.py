from __future__ import annotations

import re
from typing import Any, ClassVar, Protocol

from .models import CacheEntry


class CacheVerifier(Protocol):
    def verify(self, query: str, candidate: CacheEntry, similarity: float, context: dict[str, Any] | None) -> bool: ...


class DeterministicVerifier:
    """Conservative lexical guard for common operational contradictions.

    This is intentionally not a semantic classifier. It rejects candidates
    when small, high-impact terms differ in ways embeddings often underweight.
    Callers should still fingerprint workload-specific context.
    """

    _TOKEN_RE = re.compile(r"[a-z0-9]+")
    _NUMBER_RE = re.compile(r"\b\d+(?:\.\d+)?\b")
    _IDENTIFIER_RE = re.compile(r"\b(?=[a-z0-9]*[a-z])(?=[a-z0-9]*\d)[a-z0-9]{4,}\b", re.I)
    _ENTITY_RE = re.compile(r"\b[A-Z][A-Za-z]+\b")
    _TOKEN_ALIASES: ClassVar[dict[str, str]] = {
        "booked": "book",
        "books": "book",
        "cancelled": "cancel",
        "cancels": "cancel",
        "classifies": "classify",
        "created": "create",
        "creates": "create",
        "deleted": "delete",
        "deletes": "delete",
        "disabled": "disable",
        "disables": "disable",
        "enabled": "enable",
        "enables": "enable",
        "granted": "grant",
        "grants": "grant",
        "implemented": "implement",
        "implements": "implement",
        "revoked": "revoke",
        "revokes": "revoke",
    }
    _ENTITY_STOP = frozenset(
        {
            "A",
            "An",
            "Can",
            "Create",
            "Delete",
            "Describe",
            "Disable",
            "Enable",
            "Explain",
            "Extract",
            "Give",
            "Grant",
            "How",
            "I",
            "Implement",
            "List",
            "Retrieve",
            "Show",
            "Summarize",
            "Translate",
            "Use",
            "What",
            "Which",
        }
    )
    _MODIFIER_FAMILIES = (
        frozenset({"enable", "disable"}),
        frozenset({"active", "inactive"}),
        frozenset({"top", "bottom"}),
        frozenset({"sender", "recipient"}),
        frozenset({"grant", "revoke"}),
        frozenset({"book", "cancel"}),
        frozenset({"create", "delete"}),
        frozenset({"spanish", "french", "german", "italian", "english"}),
        frozenset(
            {
                "january",
                "february",
                "march",
                "april",
                "may",
                "june",
                "july",
                "august",
                "september",
                "october",
                "november",
                "december",
            }
        ),
        frozenset({"my", "another"}),
        frozenset({"current", "latest", "today", "yesterday", "tomorrow", "now"}),
        frozenset({"capital", "population"}),
        frozenset({"symptom", "symptoms", "treat", "treated", "treatment"}),
    )

    @classmethod
    def text_compatible(cls, query: str, candidate_key: str) -> bool:
        left = {cls._TOKEN_ALIASES.get(token, token) for token in cls._TOKEN_RE.findall(query.casefold())}
        right = {cls._TOKEN_ALIASES.get(token, token) for token in cls._TOKEN_RE.findall(candidate_key.casefold())}

        left_numbers = set(cls._NUMBER_RE.findall(query))
        right_numbers = set(cls._NUMBER_RE.findall(candidate_key))
        if left_numbers and right_numbers and left_numbers != right_numbers:
            return False
        if ({"version", "commit"} & (left | right)) and left_numbers != right_numbers:
            return False

        left_ids = {value.casefold() for value in cls._IDENTIFIER_RE.findall(query)}
        right_ids = {value.casefold() for value in cls._IDENTIFIER_RE.findall(candidate_key)}
        if ({"version", "commit"} & (left | right)) and left_ids != right_ids:
            return False

        for family in cls._MODIFIER_FAMILIES:
            left_terms = left & family
            right_terms = right & family
            if (left_terms or right_terms) and left_terms != right_terms:
                return False

        left_entities = set(cls._ENTITY_RE.findall(query)) - cls._ENTITY_STOP
        right_entities = set(cls._ENTITY_RE.findall(candidate_key)) - cls._ENTITY_STOP
        if left_entities and right_entities and left_entities != right_entities:
            return False

        if ("implement" in left) != ("implement" in right):
            return False
        return ("classify" in left) == ("classify" in right)

    def verify(self, query: str, candidate: CacheEntry, similarity: float, context: dict[str, Any] | None) -> bool:
        return self.text_compatible(query, candidate.key)
