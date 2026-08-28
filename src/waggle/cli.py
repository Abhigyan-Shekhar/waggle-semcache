from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path
from typing import Any

from .cache import Waggle
from .embeddings import LocalEmbeddingProvider
from .evaluation import (
    LabeledPair,
    evaluate_context_schema,
    evaluate_policies,
    evaluate_thresholds,
    recommend_threshold,
    standard_policies,
)
from .index import HNSWVectorIndex
from .storage import SCHEMA_VERSION
from .verifier import DeterministicVerifier


def _cache(args: argparse.Namespace) -> Waggle:
    return Waggle(Path(args.database), index_backend=args.index_backend)


def _print(value: Any) -> None:
    print(json.dumps(value, indent=2, default=str, sort_keys=True))


def _evaluation_provider(cache: Waggle) -> Any:
    return cache.embedding_provider or LocalEmbeddingProvider()


def _load_pairs(path: Path) -> list[LabeledPair]:
    raw_pairs = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw_pairs, list):
        raise ValueError("Evaluation datasets must contain a JSON array.")
    return [
        LabeledPair(
            left=str(row["left"]),
            right=str(row["right"]),
            reusable=bool(row["reusable"]),
            domain=str(row.get("domain", "default")),
            risk_weight=float(row.get("risk_weight", 1.0)),
            left_context=row["left_context"] if isinstance(row.get("left_context"), dict) else None,
            right_context=row["right_context"] if isinstance(row.get("right_context"), dict) else None,
        )
        for row in raw_pairs
    ]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="waggle", description="Inspect and maintain a local Waggle database."
    )
    parser.add_argument("--database", "-d", default="./cache.db", help="SQLite database path")
    parser.add_argument(
        "--index-backend", choices=("exact", "hnsw"), default="exact", help="Semantic candidate index backend"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("stats")
    subparsers.add_parser("namespaces")
    inspect_parser = subparsers.add_parser("inspect")
    inspect_parser.add_argument("query")
    inspect_parser.add_argument("--namespace", default="default")
    inspect_parser.add_argument("--context", help="JSON object used as lookup context")
    entry_parser = subparsers.add_parser("entry", help="Show a stored cache entry, including persisted context")
    entry_parser.add_argument("entry_id")
    audit_parser = subparsers.add_parser("audit", help="Show recent lookup decisions when audit_lookups is enabled")
    audit_parser.add_argument("--limit", type=int, default=50)
    subparsers.add_parser("clear-audit")
    clear_parser = subparsers.add_parser("clear")
    clear_parser.add_argument("--namespace")
    subparsers.add_parser("clear-expired")
    subparsers.add_parser("vacuum")
    subparsers.add_parser("rebuild-index")
    subparsers.add_parser("doctor")
    threshold_parser = subparsers.add_parser("benchmark-thresholds")
    threshold_parser.add_argument("dataset", type=Path)
    threshold_parser.add_argument("--thresholds", nargs="+", type=float, default=[0.80, 0.85, 0.90, 0.92, 0.95])
    threshold_parser.add_argument(
        "--raw", action="store_true", help="Evaluate vector similarity without safety verifier"
    )
    policy_parser = subparsers.add_parser(
        "evaluate-policies", help="Compare exact, semantic, and verified cache-decision policies"
    )
    policy_parser.add_argument("dataset", type=Path)
    policy_parser.add_argument("--thresholds", nargs="+", type=float, default=[0.80, 0.85, 0.90, 0.92, 0.95])
    schema_parser = subparsers.add_parser(
        "evaluate-context-schema",
        help="Find labeled unsafe pairs that a context schema cannot distinguish",
    )
    schema_parser.add_argument("dataset", type=Path)
    schema_parser.add_argument("--context-fields", nargs="*", default=None)
    calibrate_parser = subparsers.add_parser(
        "calibrate-threshold",
        help="Recommend the lowest threshold whose labeled false-hit rate stays within budget",
    )
    calibrate_parser.add_argument("dataset", type=Path)
    calibrate_parser.add_argument("--thresholds", nargs="+", type=float, default=[0.80, 0.85, 0.90, 0.92, 0.95, 0.98])
    calibrate_parser.add_argument("--max-false-hit-rate", type=float, default=0.0)
    calibrate_parser.add_argument(
        "--raw", action="store_true", help="Calibrate vector similarity without the safety verifier"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cache = _cache(args)
    if args.command == "stats":
        _print(cache.stats())
    elif args.command == "namespaces":
        _print(cache.storage.namespaces())
    elif args.command == "inspect":
        context = json.loads(args.context) if args.context else None
        result = cache.explain(args.query, namespace=args.namespace, context=context)
        payload = {
            "hit": result.hit,
            "match_type": result.match_type,
            "similarity": result.similarity,
            "entry_id": result.entry_id,
            "reason": result.reason,
            "threshold": result.threshold,
            "min_similarity_gap": result.min_similarity_gap,
            "query_context": result.query_context,
            "stored_context": result.stored_context,
            "stored_invariants": result.stored_invariants,
            "candidates": [dataclasses.asdict(candidate) for candidate in result.candidates],
        }
        if result.entry_id:
            entry = cache.entry(result.entry_id)
            if entry is not None:
                payload["entry"] = {
                    "key": entry.key,
                    "context_hash": entry.context_hash,
                    "stored_context": entry.stored_context,
                    "stored_invariants": entry.stored_invariants,
                    "created_at": entry.created_at,
                }
        _print(payload)
    elif args.command == "entry":
        entry = cache.entry(args.entry_id)
        if entry is None:
            _print({"entry_id": args.entry_id, "found": False})
        else:
            _print(
                {
                    "found": True,
                    "id": entry.id,
                    "key": entry.key,
                    "namespace": entry.namespace,
                    "value": entry.value,
                    "context_hash": entry.context_hash,
                    "invariant_hash": entry.invariant_hash,
                    "stored_context": entry.stored_context,
                    "stored_invariants": entry.stored_invariants,
                    "metadata": entry.metadata,
                    "created_at": entry.created_at,
                    "invalidated": entry.invalidated,
                }
            )
    elif args.command == "audit":
        _print(cache.audit(limit=args.limit))
    elif args.command == "clear-audit":
        _print({"deleted": cache.clear_audit()})
    elif args.command == "clear":
        _print({"deleted": cache.clear(namespace=args.namespace)})
    elif args.command == "clear-expired":
        _print({"deleted": cache.clear_expired()})
    elif args.command == "vacuum":
        _print({"database_size_bytes": cache.vacuum()})
    elif args.command == "rebuild-index":
        _print(cache.rebuild_index())
    elif args.command == "doctor":
        report = {
            "database": str(cache.storage.path),
            "integrity": cache.storage.integrity(),
            "schema_version": SCHEMA_VERSION,
            "embedding_model": cache.embedding_provider.model_id if cache.embedding_provider is not None else None,
            "semantic_enabled": cache.semantic_enabled,
            "index_backend": cache.index_backend,
            "index": cache.storage.index_status(),
        }
        if isinstance(cache.index, HNSWVectorIndex):
            report["ann_index"] = cache.index.status()
        _print(report)
    elif args.command == "benchmark-thresholds":
        pairs = _load_pairs(args.dataset)
        embedding_provider = _evaluation_provider(cache)
        candidate_filter = None if args.raw else DeterministicVerifier.text_compatible
        _print(evaluate_thresholds(pairs, args.thresholds, embedding_provider, candidate_filter))
    elif args.command == "evaluate-policies":
        pairs = _load_pairs(args.dataset)
        embedding_provider = _evaluation_provider(cache)
        policies = standard_policies(args.thresholds, DeterministicVerifier.text_compatible)
        _print([report.as_dict() for report in evaluate_policies(pairs, policies, embedding_provider)])
    elif args.command == "evaluate-context-schema":
        pairs = _load_pairs(args.dataset)
        _print(evaluate_context_schema(pairs, fields=args.context_fields))
    elif args.command == "calibrate-threshold":
        pairs = _load_pairs(args.dataset)
        embedding_provider = _evaluation_provider(cache)
        candidate_filter = None if args.raw else DeterministicVerifier.text_compatible
        recommendation = recommend_threshold(
            pairs,
            embedding_provider,
            args.thresholds,
            max_false_hit_rate=args.max_false_hit_rate,
            candidate_filter=candidate_filter,
        )
        _print(recommendation.as_dict())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
