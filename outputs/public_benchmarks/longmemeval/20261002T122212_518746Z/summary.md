# LongMemEval-S Evidence Retrieval Benchmark
- Evidence gate: `insufficient_for_strong_claims`; seeds=1, queries=470, independent clusters=n/a.
- Dataset: `LongMemEval-S-cleaned`; official questions: `500`
- Evaluated answerable questions: `470`; abstention questions skipped per official retrieval protocol: `30`
- Candidate unit: `all user and assistant turns concatenated per official history session, with session date`; seed values: `[0]`
- Repeated session-ID entries preserved as separate timestamped candidates: `13`
- Source: [official LongMemEval repository](https://github.com/xiaowu0162/LongMemEval); [ICLR 2025 paper](https://arxiv.org/abs/2410.10813)
- Data SHA-256: `d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442`
- Evaluation source SHA-256: `429e124b6cf34193e57cda5a1e41bfd175963b4e254a1687ed0a63b3437872bd`

This is evidence-session retrieval only. Gold answers are not passed to retrievers; no answer generation or abstention classifier is evaluated. Recall@K, Precision@K, and MRR are computed on the answerable questions, matching the benchmark retrieval protocol.

## Retrieval quality

Values are means with 95% question-level bootstrap intervals; latency is mean per query.

| Method | R@1 | R@5 | R@10 | P@1 | P@5 | P@10 | MRR | Retrieval accuracy | Query ms | Fit sec |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bm25` | 0.558 [0.527, 0.587] | 0.913 [0.893, 0.932] | 0.953 [0.937, 0.967] | 0.870 [0.840, 0.900] | 0.333 [0.320, 0.348] | 0.177 [0.169, 0.185] | 0.914 [0.893, 0.935] | 0.870 [0.838, 0.900] | 0.60 | 29.57 |
| `dense_vector_rag` | 0.169 [0.142, 0.198] | 0.403 [0.365, 0.444] | 0.540 [0.501, 0.581] | 0.264 [0.226, 0.304] | 0.133 [0.120, 0.146] | 0.094 [0.087, 0.101] | 0.392 [0.358, 0.428] | 0.264 [0.226, 0.304] | 3.05 | 26.00 |

## Paired comparisons

Reference: `bm25`. two-sided paired sign-flip permutation over independent clusters. P-values use Benjamini-Hochberg across methods and metrics.
Question IDs are the independent clusters for resampling and paired sign flips.

| Method | Metric | Mean delta vs reference | 95% paired CI | p | BH-adjusted p | Questions |
| --- | --- | ---: | --- | ---: | ---: | ---: |
| `dense_vector_rag` | `recall_at_1` | -0.389 | [-0.424, -0.355] | 5e-05 | 5e-05 | 470 |
| `dense_vector_rag` | `recall_at_5` | -0.510 | [-0.548, -0.471] | 5e-05 | 5e-05 | 470 |
| `dense_vector_rag` | `recall_at_10` | -0.412 | [-0.451, -0.374] | 5e-05 | 5e-05 | 470 |
| `dense_vector_rag` | `precision_at_1` | -0.606 | [-0.651, -0.562] | 5e-05 | 5e-05 | 470 |
| `dense_vector_rag` | `precision_at_5` | -0.200 | [-0.217, -0.184] | 5e-05 | 5e-05 | 470 |
| `dense_vector_rag` | `precision_at_10` | -0.083 | [-0.092, -0.075] | 5e-05 | 5e-05 | 470 |
| `dense_vector_rag` | `mrr` | -0.522 | [-0.558, -0.487] | 5e-05 | 5e-05 | 470 |
| `dense_vector_rag` | `retrieval_accuracy` | -0.606 | [-0.649, -0.562] | 5e-05 | 5e-05 | 470 |
