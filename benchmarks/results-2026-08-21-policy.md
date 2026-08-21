# Cache-policy evaluation — 2026-08-21

This report compares cache-decision policies, not vector-search speed. Its purpose is to expose unsafe semantic hits that aggregate latency and hit-rate benchmarks hide.

The evaluation follows the distinction made in [MeanCache](https://arxiv.org/abs/2403.02694) between false cache hits and misses, and its emphasis on precision, F-score, and contextual compatibility. [GPTCache](https://aclanthology.org/2023.nlposs-1.24/) provides the raw semantic-cache baseline. SemCache adds exact and verifier-gated policies to make the safety/recall tradeoff directly inspectable.

## Setup

- Hardware: Apple M4
- Python: 3.14.3
- Embeddings: `sentence-transformers/all-MiniLM-L6-v2`
- Model revision: `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`
- Dataset: [`policy_cases.json`](policy_cases.json)
- Cases: 63 independently authored pairs: 22 reusable and 41 non-reusable
- Domains: stable knowledge, code, operations, freshness, identity, numeric/version sensitivity, transformation, and explicitly non-cacheable work

The dataset is a regression and design fixture, not an estimate of production traffic. Its risk weights are ordinal test labels, not monetary costs. Production thresholds must be calibrated against application-specific queries and outputs.

## Method

Each pair is embedded once. The same cosine similarity is then evaluated under three policies:

1. `exact`: normalized keys must be identical;
2. `semantic`: cosine similarity must meet the threshold; and
3. `verified`: the semantic threshold plus SemCache's deterministic lexical safety verifier.

A false hit is an unsafe reuse and a false miss is a missed reusable response. Precision therefore measures how often an accepted reuse was actually safe; recall measures how much reusable work the policy recovered.

Run:

```bash
semcache --database /tmp/semcache-policy-eval.db \
  evaluate-policies benchmarks/policy_cases.json \
  --thresholds 0.75 0.80 0.85 0.90
```

## Results

| Policy | Hit rate | Precision | Recall | F1 | False hits | Weighted false-hit cost | False misses |
|---|---:|---:|---:|---:|---:|---:|---:|
| exact | 0.0% | 100.0% | 0.0% | 0.0% | 0 | 0 | 22 |
| semantic@0.75 | 71.4% | 42.2% | 86.4% | 56.7% | 26 | 105 | 3 |
| verified@0.75 | 22.2% | 78.6% | 50.0% | 61.1% | 3 | 9 | 11 |
| semantic@0.80 | 58.7% | 48.6% | 81.8% | 61.0% | 19 | 72 | 4 |
| verified@0.80 | 19.0% | 83.3% | 45.5% | 58.8% | 2 | 5 | 12 |
| semantic@0.85 | 42.9% | 51.9% | 63.6% | 57.1% | 13 | 49 | 8 |
| verified@0.85 | 14.3% | 100.0% | 40.9% | 58.1% | 0 | 0 | 13 |
| semantic@0.90 | 25.4% | 50.0% | 36.4% | 42.1% | 8 | 32 | 14 |
| verified@0.90 | 7.9% | 100.0% | 22.7% | 37.0% | 0 | 0 | 17 |

## Interpretation

Raw similarity is not a safe reuse policy on this fixture. Raising its threshold reduces recall without eliminating false hits: even at `0.90`, it accepts eight non-reusable pairs.

The verifier materially changes the error profile. At `0.85`, it removes all 13 raw false hits, including numeric quantity and requested-style changes, but it also rejects 13 reusable pairs. This is the conservative operating point currently supported by the evidence in this repository—not proof that it will have perfect precision elsewhere.

At `0.75`, the remaining verified false hits identify the next policy boundaries:

- task intent: “Who wrote Hamlet?” versus “Who directed Hamlet?”;
- requested operation: “Fix the authentication bug” versus “Explain the authentication bug”; and
- personalized work that should bypass semantic caching entirely.

Those cases should not be solved by endlessly adding global word lists. The next implementation layer should let applications declare cacheability, extract structured invariants, and supply domain-specific verification. A larger benchmark should then measure those policies on real workload traces and response equivalence labels.
