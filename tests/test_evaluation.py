from conftest import DeterministicEmbeddings

from waggle.evaluation import LabeledPair, evaluate_thresholds, recommend_threshold


def test_threshold_evaluation_reports_false_hits():
    pairs = [
        LabeledPair("Explain binary search", "How binary search works", True),
        LabeledPair("binary search", "binary tree", False),
    ]
    rows = evaluate_thresholds(pairs, [0.5, 1.0], DeterministicEmbeddings())
    assert [row["threshold"] for row in rows] == [0.5, 1.0]
    assert all("precision" in row and "recall" in row and "false_hits" in row for row in rows)


def test_recommend_threshold_picks_lowest_safe_value():
    pairs = [
        LabeledPair("Explain binary search", "How binary search works", True),
        LabeledPair("binary search", "binary tree", False),
    ]
    recommendation = recommend_threshold(pairs, DeterministicEmbeddings(), [0.5, 1.0], max_false_hit_rate=0.0)
    assert recommendation.recommended is not None
    assert recommendation.false_hits == 0
    assert recommendation.false_hit_rate == 0.0
