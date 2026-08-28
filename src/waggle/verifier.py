from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Any, ClassVar, Protocol

from .models import CacheEntry


class CacheVerifier(Protocol):
    def verify(self, query: str, candidate: CacheEntry, similarity: float, context: dict[str, Any] | None) -> bool: ...


class DeterministicVerifier:
    """Small, domain-independent guard for deterministic lexical conflicts.

    Application policy and structured invariants remain the primary correctness
    boundary. This verifier rejects numbers, machine-like identifiers, explicit
    negation, and opposite polar tokens (realized/unrealized, debit/credit).
    It is still not a domain rules engine.
    """

    DEFAULT_POLAR_PAIRS: ClassVar[frozenset[frozenset[str]]] = frozenset(
        {
            frozenset({"realized", "unrealized"}),
            frozenset({"debit", "credit"}),
            frozenset({"gain", "loss"}),
            frozenset({"profit", "loss"}),
            frozenset({"gross", "net"}),
            frozenset({"asset", "liability"}),
            frozenset({"assets", "liabilities"}),
            frozenset({"payable", "receivable"}),
            frozenset({"include", "exclude"}),
            frozenset({"including", "excluding"}),
            frozenset({"enable", "disable"}),
            frozenset({"enabled", "disabled"}),
            frozenset({"active", "inactive"}),
            frozenset({"increase", "decrease"}),
            frozenset({"increased", "decreased"}),
            frozenset({"overstated", "understated"}),
            frozenset({"before", "after"}),
            frozenset({"pre", "post"}),
            frozenset({"create", "delete"}),
            frozenset({"grant", "revoke"}),
            frozenset({"book", "cancel"}),
            frozenset({"top", "bottom"}),
            frozenset({"sender", "recipient"}),
        }
    )
    _TOKEN_RE = re.compile(r"[a-z0-9]+")
    _NUMBER_RE = re.compile(r"\b\d+(?:\.\d+)?\b")
    _IDENTIFIER_RE = re.compile(r"\b(?=[a-z0-9]*[a-z])(?=[a-z0-9]*\d)[a-z0-9]{4,}\b", re.I)
    _NUMBER_WORDS: ClassVar[dict[str, str]] = {
        "zero": "0",
        "one": "1",
        "two": "2",
        "three": "3",
        "four": "4",
        "five": "5",
        "six": "6",
        "seven": "7",
        "eight": "8",
        "nine": "9",
        "ten": "10",
        "eleven": "11",
        "twelve": "12",
        "thirteen": "13",
        "fourteen": "14",
        "fifteen": "15",
        "sixteen": "16",
        "seventeen": "17",
        "eighteen": "18",
        "nineteen": "19",
        "twenty": "20",
        "hundred": "100",
        "thousand": "1000",
    }
    _NEGATIONS = frozenset({"no", "not", "never", "without"})

    def __init__(self, polar_pairs: Iterable[frozenset[str]] | None = None) -> None:
        self.polar_pairs = frozenset(polar_pairs) if polar_pairs is not None else self.DEFAULT_POLAR_PAIRS

    @classmethod
    def text_compatible(
        cls,
        query: str,
        candidate_key: str,
        polar_pairs: Iterable[frozenset[str]] | None = None,
    ) -> bool:
        left = set(cls._TOKEN_RE.findall(query.casefold()))
        right = set(cls._TOKEN_RE.findall(candidate_key.casefold()))

        left_numbers = set(cls._NUMBER_RE.findall(query)) | {
            cls._NUMBER_WORDS[token] for token in left if token in cls._NUMBER_WORDS
        }
        right_numbers = set(cls._NUMBER_RE.findall(candidate_key)) | {
            cls._NUMBER_WORDS[token] for token in right if token in cls._NUMBER_WORDS
        }
        if left_numbers != right_numbers:
            return False

        left_ids = {value.casefold() for value in cls._IDENTIFIER_RE.findall(query)}
        right_ids = {value.casefold() for value in cls._IDENTIFIER_RE.findall(candidate_key)}
        if (left_ids or right_ids) and left_ids != right_ids:
            return False

        if (left & cls._NEGATIONS) != (right & cls._NEGATIONS):
            return False

        pairs = frozenset(polar_pairs) if polar_pairs is not None else cls.DEFAULT_POLAR_PAIRS
        for pair in pairs:
            left_poles = left & pair
            right_poles = right & pair
            if left_poles and right_poles and left_poles != right_poles:
                return False
        return True

    def verify(self, query: str, candidate: CacheEntry, similarity: float, context: dict[str, Any] | None) -> bool:
        return self.text_compatible(query, candidate.key, polar_pairs=self.polar_pairs)
