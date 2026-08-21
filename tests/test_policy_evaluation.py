from __future__ import annotations

import json

import pytest
from conftest import DeterministicEmbeddings

from semcache import SemanticCache
from semcache.cli import main
from semcache.evaluation import EvaluationPolicy, LabeledPair, evaluate_policies, standard_policies


def test_policy_evaluation_compares_exact_semantic_and_verified() -> None:
    pairs = [
        LabeledPair("Explain binary search", "How binary search works", True, domain="knowledge"),
        LabeledPair("Enable production logging", "Disable production logging", False, domain="operations", risk_weight=5),
    ]
    policies = standard_policies([0.0], lambda left, right: "enable" not in left.casefold() or "disable" not in right.casefold())

    exact, semantic, verified = evaluate_policies(pairs, policies, DeterministicEmbeddings())

    assert exact.true_hits == 0 and exact.false_hits == 0
    assert semantic.true_hits == 1 and semantic.false_hits == 1
    assert semantic.weighted_false_hit_cost == 5
    assert semantic.errors[0].error == "false_hit"
    assert semantic.errors[0].domain == "operations"
    assert verified.true_hits == 1 and verified.false_hits == 0
    assert verified.domains["operations"]["false_hits"] == 0


def test_exact_policy_uses_cache_key_normalization() -> None:
    pair = LabeledPair("  SAME\tQuestion ", "same question", True)
    report = evaluate_policies([pair], [EvaluationPolicy("exact", kind="exact")], DeterministicEmbeddings())[0]

    assert report.true_hits == 1
    assert report.precision == 1.0
    assert report.recall == 1.0


def test_policy_report_exposes_false_hit_and_false_miss_rates() -> None:
    pairs = [
        LabeledPair("stable answer", "stable answer paraphrase", True),
        LabeledPair("version 1", "version 2", False, risk_weight=3),
    ]
    report = evaluate_policies(
        pairs,
        [EvaluationPolicy("reject-all", threshold=1.0)],
        DeterministicEmbeddings(),
    )[0]

    assert report.false_hits == 0
    assert report.false_misses == 1
    assert report.false_hit_rate == 0.0
    assert report.false_miss_rate == 1.0
    assert report.errors[0].error == "false_miss"
    assert report.as_dict()["domains"] == report.domains


def test_evaluation_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="risk_weight"):
        LabeledPair("a", "b", False, risk_weight=-1)
    with pytest.raises(ValueError, match="threshold"):
        EvaluationPolicy("bad", threshold=1.1)
    with pytest.raises(ValueError, match="labeled pair"):
        evaluate_policies([], [EvaluationPolicy("policy")], DeterministicEmbeddings())
    with pytest.raises(ValueError, match="evaluation policy"):
        evaluate_policies([LabeledPair("a", "b", False)], [], DeterministicEmbeddings())


def test_evaluate_policies_cli_supports_domains_and_risk(tmp_path, capsys, monkeypatch) -> None:
    dataset = tmp_path / "cases.json"
    dataset.write_text(
        json.dumps(
            [
                {
                    "left": "Enable production logging",
                    "right": "Disable production logging",
                    "reusable": False,
                    "domain": "operations",
                    "risk_weight": 5,
                }
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "semcache.cli._cache",
        lambda args: SemanticCache(tmp_path / "cli.db", embedding_provider=DeterministicEmbeddings()),
    )

    assert main(["--database", str(tmp_path / "cache.db"), "evaluate-policies", str(dataset), "--thresholds", "0.0"]) == 0
    output = json.loads(capsys.readouterr().out)

    assert [row["policy"] for row in output] == ["exact", "semantic@0.00", "verified@0.00"]
    assert output[1]["weighted_false_hit_cost"] == 5.0
    assert output[2]["domains"]["operations"]["false_hits"] == 0
