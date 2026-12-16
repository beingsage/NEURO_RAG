# LongMemEval-S Evidence Retrieval Benchmark
- Evidence gate: `insufficient_for_strong_claims`; seeds=1, queries=470, independent clusters=n/a.
- Dataset: `LongMemEval-S-cleaned`; official questions: `500`
- Evaluated answerable questions: `470`; abstention questions skipped per official retrieval protocol: `30`
- Candidate unit: `all user and assistant turns concatenated per official history session, with session date`; seed values: `[0]`
- Repeated session-ID entries preserved as separate timestamped candidates: `13`
- Source: [official LongMemEval repository](https://github.com/xiaowu0162/LongMemEval); [ICLR 2025 paper](https://arxiv.org/abs/2410.10813)
- Data SHA-256: `d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442`
- Evaluation source SHA-256: `a046cc6b4126a1b33f33bb49b24b35160ae681d848cc5a4d06f4c19547cfd90b`

This is evidence-session retrieval only. Gold answers are not passed to retrievers; no answer generation or abstention classifier is evaluated. Recall@K, Precision@K, and MRR are computed on the answerable questions, matching the benchmark retrieval protocol.

## Retrieval quality

Values are means with 95% question-level bootstrap intervals; latency is mean per query.

| Method | R@1 | R@5 | R@10 | P@1 | P@5 | P@10 | MRR | Retrieval accuracy | Query ms | Fit sec |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bm25` | 0.533 [0.501, 0.564] | 0.877 [0.853, 0.902] | 0.940 [0.924, 0.956] | 0.830 [0.796, 0.862] | 0.317 [0.303, 0.331] | 0.174 [0.167, 0.182] | 0.883 [0.859, 0.907] | 0.830 [0.794, 0.864] | 0.87 | 34.09 |
| `dense_vector_rag` | 0.156 [0.129, 0.184] | 0.376 [0.338, 0.416] | 0.520 [0.480, 0.560] | 0.234 [0.198, 0.272] | 0.123 [0.110, 0.137] | 0.090 [0.083, 0.097] | 0.362 [0.329, 0.397] | 0.234 [0.196, 0.272] | 3.39 | 28.53 |
| `semantic_vector_rag` | 0.422 [0.388, 0.455] | 0.810 [0.780, 0.839] | 0.893 [0.868, 0.916] | 0.672 [0.630, 0.715] | 0.298 [0.283, 0.314] | 0.169 [0.160, 0.177] | 0.770 [0.738, 0.801] | 0.672 [0.630, 0.715] | 23.65 | 1507.60 |

## Paired comparisons

Reference: `bm25`. two-sided paired sign-flip permutation over independent clusters. P-values use Benjamini-Hochberg across methods and metrics.
Question IDs are the independent clusters for resampling and paired sign flips.

| Method | Metric | Mean delta vs reference | 95% paired CI | p | BH-adjusted p | Questions |
| --- | --- | ---: | --- | ---: | ---: | ---: |
| `dense_vector_rag` | `recall_at_1` | -0.377 | [-0.412, -0.345] | 5e-05 | 6.666e-05 | 470 |
| `dense_vector_rag` | `recall_at_5` | -0.501 | [-0.541, -0.462] | 5e-05 | 6.666e-05 | 470 |
| `dense_vector_rag` | `recall_at_10` | -0.420 | [-0.459, -0.382] | 5e-05 | 6.666e-05 | 470 |
| `dense_vector_rag` | `precision_at_1` | -0.596 | [-0.640, -0.551] | 5e-05 | 6.666e-05 | 470 |
| `dense_vector_rag` | `precision_at_5` | -0.194 | [-0.211, -0.178] | 5e-05 | 6.666e-05 | 470 |
| `dense_vector_rag` | `precision_at_10` | -0.084 | [-0.093, -0.076] | 5e-05 | 6.666e-05 | 470 |
| `dense_vector_rag` | `mrr` | -0.521 | [-0.557, -0.486] | 5e-05 | 6.666e-05 | 470 |
| `dense_vector_rag` | `retrieval_accuracy` | -0.596 | [-0.638, -0.549] | 5e-05 | 6.666e-05 | 470 |
| `semantic_vector_rag` | `recall_at_1` | -0.111 | [-0.143, -0.081] | 5e-05 | 6.666e-05 | 470 |
| `semantic_vector_rag` | `recall_at_5` | -0.067 | [-0.100, -0.035] | 0.00015 | 0.0001846 | 470 |
| `semantic_vector_rag` | `recall_at_10` | -0.048 | [-0.074, -0.023] | 0.0004 | 0.0004571 | 470 |
| `semantic_vector_rag` | `precision_at_1` | -0.157 | [-0.200, -0.113] | 5e-05 | 6.666e-05 | 470 |
| `semantic_vector_rag` | `precision_at_5` | -0.019 | [-0.031, -0.007] | 0.0019 | 0.002027 | 470 |
| `semantic_vector_rag` | `precision_at_10` | -0.005 | [-0.010, -0.000] | 0.04815 | 0.04815 | 470 |
| `semantic_vector_rag` | `mrr` | -0.113 | [-0.144, -0.082] | 5e-05 | 6.666e-05 | 470 |
| `semantic_vector_rag` | `retrieval_accuracy` | -0.157 | [-0.202, -0.113] | 5e-05 | 6.666e-05 | 470 |
