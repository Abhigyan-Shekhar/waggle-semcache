from __future__ import annotations

import json

import pytest
from conftest import DeterministicEmbeddings

from waggle import IncompleteContextError, Waggle
from waggle.cli import main
from waggle.evaluation import LabeledPair, evaluate_context_schema
from waggle.verifier import DeterministicVerifier


def test_required_context_fields_bypass_lookup_and_reject_writes(tmp_path):
    cache = Waggle(
        tmp_path / "ctx.db",
        embedding_provider=DeterministicEmbeddings(),
        required_context_fields=("book", "as_of_date"),
    )
    with pytest.raises(IncompleteContextError, match="missing book, as_of_date"):
        cache.set("What is unrealized gain?", "answer")
    result = cache.explain("What is unrealized gain?", context={"book": "GAAP"})
    assert result.match_type == "bypass"
    assert result.reason == "incomplete context: missing as_of_date"
    assert cache.stats()["entries"] == 0
    assert cache.stats()["misses"] == 0


def test_strict_context_requires_declared_fields(tmp_path):
    cache = Waggle(
        tmp_path / "ctx.db",
        embedding_provider=DeterministicEmbeddings(),
        context_fields=("ledger", "period"),
        strict_context=True,
    )
    cache.set("Close the books", "ok", context={"ledger": "us-gaap", "period": "2026-Q1"})
    assert cache.get("Close the books", context={"ledger": "us-gaap", "period": "2026-Q1"}).hit
    assert cache.get("Close the books", context={"ledger": "us-gaap"}).match_type == "bypass"


def test_polar_tokens_are_not_semantically_reused(tmp_path):
    cache = Waggle(tmp_path / "polar.db", embedding_provider=DeterministicEmbeddings(), similarity_threshold=0.0)
    cache.set("What is the unrealized gain on the bond?", "unrealized")
    result = cache.explain("What is the realized gain on the bond?", threshold=0.0)
    assert not result.hit
    assert result.candidates[0].reason == "verifier rejected"
    assert not DeterministicVerifier.text_compatible(
        "Report the unrealized gain",
        "Report the realized gain",
    )


def test_ambiguous_neighbors_with_different_values_are_rejected(tmp_path):
    cache = Waggle(tmp_path / "amb.db", embedding_provider=DeterministicEmbeddings(), similarity_threshold=0.0)
    cache.set("Explain realized versus unrealized treatment for bonds", "answer-a")
    cache.set("Describe realized versus unrealized treatment for bonds", "answer-b")
    result = cache.explain("Explain realized versus unrealized treatment of bonds", threshold=0.0)
    assert not result.hit
    assert result.reason == "ambiguous candidates"
    assert {candidate.reason for candidate in result.candidates} >= {"ambiguous candidates"}


def test_similarity_gap_rejects_a_close_runner_up(tmp_path):
    class NearNeighbors:
        model_id = "near-v1"

        def embed(self, texts: list[str]) -> list[list[float]]:
            mapping = {
                "query": [1.0, 0.0],
                "winner": [0.97, 0.24],
                "runner": [0.96, 0.28],
            }
            return [mapping[text] for text in texts]

    cache = Waggle(
        tmp_path / "gap.db",
        embedding_provider=NearNeighbors(),
        similarity_threshold=0.80,
        min_similarity_gap=0.05,
    )
    cache.set("winner", "keep")
    cache.set("runner", "other")
    result = cache.explain("query")
    assert not result.hit
    assert result.reason == "ambiguous candidates"


def test_store_context_and_audit_trail_are_inspectable(tmp_path):
    cache = Waggle(
        tmp_path / "audit.db",
        embedding_provider=DeterministicEmbeddings(),
        store_context=True,
        audit_lookups=True,
        audit_redact_fields=("secret",),
        context_fields=("book", "period", "secret"),
    )
    entry = cache.set(
        "Fair value of the swap",
        "42",
        context={"book": "trading", "period": "2026-Q1", "secret": "token-123"},
    )
    result = cache.explain("Fair value of the swap", context={"book": "trading", "period": "2026-Q1", "secret": "token-123"})
    stored = cache.entry(entry.id)
    assert stored is not None
    assert stored.stored_context == {"book": "trading", "period": "2026-Q1", "secret": "***"}
    assert result.query_context == {"book": "trading", "period": "2026-Q1", "secret": "***"}
    assert "token-123" not in json.dumps(stored.stored_context)
    rows = cache.audit(limit=10)
    assert rows[0]["hit"] is True
    assert rows[0]["query_context"]["book"] == "trading"
    assert rows[0]["query_context"]["secret"] == "***"


def test_context_schema_evaluation_finds_indistinguishable_unsafe_pairs():
    pairs = [
        LabeledPair(
            "Unrealized gain on AAPL",
            "Realized gain on AAPL",
            False,
            domain="accounting",
            left_context={"book": "trading"},
            right_context={"book": "trading"},
        ),
        LabeledPair(
            "Unrealized gain on AAPL",
            "Realized gain on AAPL",
            False,
            domain="accounting",
            left_context={"book": "trading", "recognition": "unrealized"},
            right_context={"book": "trading", "recognition": "realized"},
        ),
    ]
    incomplete = evaluate_context_schema(pairs, fields=("book",))
    complete = evaluate_context_schema(pairs, fields=("book", "recognition"))
    assert incomplete["indistinguishable"] == 2
    assert incomplete["suggested_fields"][0]["field"] == "recognition"
    assert incomplete["unseparable_by_context"] == 1
    assert complete["indistinguishable"] == 1
    assert complete["completeness"] == 0.5
    assert complete["gaps"][0]["reason"] == "identical labeled context"


def test_evaluate_context_schema_cli(tmp_path, capsys, monkeypatch):
    dataset = tmp_path / "schema.json"
    dataset.write_text(
        json.dumps(
            [
                {
                    "left": "unrealized gain",
                    "right": "realized gain",
                    "reusable": False,
                    "left_context": {"desk": "rates"},
                    "right_context": {"desk": "rates"},
                }
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "waggle.cli._cache",
        lambda args: Waggle(tmp_path / "cli.db", embedding_provider=DeterministicEmbeddings()),
    )
    assert main(["evaluate-context-schema", str(dataset), "--context-fields", "desk"]) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["indistinguishable"] == 1
    assert output["completeness"] == 0.0
    assert output["unseparable_by_context"] == 1


def test_get_or_compute_bypasses_incomplete_context_without_writing(tmp_path):
    cache = Waggle(
        tmp_path / "ctx.db",
        embedding_provider=DeterministicEmbeddings(),
        required_context_fields=("book",),
        audit_lookups=True,
    )
    result = cache.get_or_compute(
        "What is unrealized gain?",
        lambda: "fresh",
        context={"desk": "rates"},
        return_result=True,
    )
    assert result.match_type == "bypass"
    assert result.value == "fresh"
    assert result.reason == "incomplete context: missing book"
    assert cache.stats()["entries"] == 0
    assert cache.audit()[0]["reason"] == "incomplete context: missing book"


def test_calibrate_threshold_cli(tmp_path, capsys, monkeypatch):
    dataset = tmp_path / "pairs.json"
    dataset.write_text(
        json.dumps(
            [
                {"left": "Explain binary search", "right": "How binary search works", "reusable": True},
                {"left": "binary search", "right": "binary tree", "reusable": False},
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "waggle.cli._cache",
        lambda args: Waggle(tmp_path / "cli.db", embedding_provider=DeterministicEmbeddings()),
    )
    assert main(["calibrate-threshold", str(dataset), "--thresholds", "0.50", "1.00", "--max-false-hit-rate", "0"]) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["recommended"] in {0.5, 1.0}
    assert output["false_hit_rate"] <= 0.0
