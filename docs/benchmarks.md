# Benchmark methodology

`benchmark.py` measures insertion, exact lookup, semantic lookup, and rebuild times at a selected entry count. Run 1K, 10K, and 100K separately where hardware permits. Report Python version, CPU, memory, embedding provider, vector dimension, database location, warm/cold state, and repetition count alongside results.

`thresholds.py` reads labeled query/candidate pairs and reports precision, recall, and false hits for each threshold. The included dataset is deliberately small and serves as a smoke fixture, not a universal calibration set. Tune thresholds on examples from the actual application, especially hard negatives where wording is close but reusable output differs.

Do not compare end-to-end MiniLM timings against deterministic test-embedding timings. Do not publish measurements without identifying whether model loading and embedding generation are included.

The first measured local report is [results-2026-08-09.md](../benchmarks/results-2026-08-09.md). It records both raw-vector and verifier-aware threshold results, plus 1K/10K/100K scale measurements.

The [batch and ANN report](../benchmarks/results-2026-08-21-ann.md) measures transactional `set_many` and the optional persistent HNSW backend at 10K and 100K entries.
