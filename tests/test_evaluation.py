from conftest import DeterministicEmbeddings

from semcache.evaluation import LabeledPair, evaluate_thresholds


def test_threshold_evaluation_reports_false_hits():
    pairs = [
        LabeledPair("Explain binary search", "How binary search works", True),
        LabeledPair("binary search", "binary tree", False),
    ]
    rows = evaluate_thresholds(pairs, [0.5, 1.0], DeterministicEmbeddings())
    assert [row["threshold"] for row in rows] == [0.5, 1.0]
    assert all("precision" in row and "recall" in row and "false_hits" in row for row in rows)
