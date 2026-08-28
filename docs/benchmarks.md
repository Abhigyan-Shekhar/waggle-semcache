# Benchmark methodology

`benchmark.py` measures insertion, exact lookup, semantic lookup, and rebuild times at a selected entry count. Run 1K, 10K, and 100K separately where hardware permits. Report Python version, CPU, memory, embedding provider, vector dimension, database location, warm/cold state, and repetition count alongside results.

`thresholds.py` reads labeled query/candidate pairs and reports precision, recall, and false hits for each threshold. The included dataset is deliberately small and serves as a smoke fixture, not a universal calibration set. Tune thresholds on examples from the actual application, especially hard negatives where wording is close but reusable output differs.

`waggle evaluate-policies` compares normalized exact matching, raw semantic thresholds, and verifier-gated semantic matching over one dataset. Policy datasets may include a `domain` and non-negative `risk_weight` per pair. Reports include hit rate, precision, recall, F1, false-hit and false-miss rates, weighted error costs, per-domain metrics, and the individual erroneous decisions. Use false hits as the primary safety signal; a high cache hit rate is not evidence of correct reuse.

`waggle evaluate-context-schema` checks whether declared context fields separate labeled *unsafe* pairs. `suggested_fields` names omitted distinguishers; `unseparable_by_context` counts pairs whose labeled context is identical, so a richer schema cannot help.

`waggle calibrate-threshold --max-false-hit-rate 0` returns the lowest swept threshold that stays within that labeled false-hit budget. The number is a constraint on the fixture, not a guarantee for unseen accounting language.

`production_safety.py` measures mixed-scope recall with 90%, 95%, and 99% incompatible neighbors and checks entry-budget enforcement under sustained eviction. Run it against both `exact` and `hnsw`; every mixed-scope case must find the compatible candidate and every eviction run must finish at or below its budget. Cross-process lease crash recovery and four-worker compute coalescing are deterministic regression tests in `tests/test_cross_process.py` rather than timing benchmarks.

Do not compare end-to-end MiniLM timings against deterministic test-embedding timings. Do not publish measurements without identifying whether model loading and embedding generation are included.

The first measured local report is [results-2026-08-09.md](../benchmarks/results-2026-08-09.md). It records both raw-vector and verifier-aware threshold results, plus 1K/10K/100K scale measurements.

The [batch and ANN report](../benchmarks/results-2026-08-21-ann.md) measures transactional `set_many` and the optional persistent HNSW backend at 10K and 100K entries.

The [cache-policy report](../benchmarks/results-2026-08-21-policy.md) compares exact, raw semantic, and verified policies on a 63-case, multi-domain adversarial fixture. It records the safety/recall tradeoff and the remaining policy gaps rather than claiming a universal threshold.
