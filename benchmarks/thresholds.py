from __future__ import annotations

import argparse
import json
from pathlib import Path

from semcache.embeddings import LocalEmbeddingProvider
from semcache.evaluation import LabeledPair, evaluate_thresholds
from semcache.verifier import DeterministicVerifier


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--thresholds", nargs="+", type=float, default=[0.80, 0.85, 0.90, 0.92, 0.95])
    args = parser.parse_args()
    rows = json.loads(args.dataset.read_text())
    provider = LocalEmbeddingProvider()
    pairs = [LabeledPair(row["left"], row["right"], bool(row["reusable"])) for row in rows]
    print("Threshold  Precision  Recall  False hits")
    for result in evaluate_thresholds(pairs, args.thresholds, provider, DeterministicVerifier.text_compatible):
        print(
            f"{result['threshold']:>9.2f}  {result['precision']:>9.3f}  "
            f"{result['recall']:>6.3f}  {result['false_hits']:>10}"
        )


if __name__ == "__main__":
    main()
