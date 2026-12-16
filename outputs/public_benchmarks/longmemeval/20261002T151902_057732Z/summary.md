# LongMemEval-S Evidence Retrieval Benchmark
- Evidence gate: `insufficient_for_strong_claims`; seeds=1, queries=470, independent clusters=n/a.
- Dataset: `LongMemEval-S-cleaned`; official questions: `500`
- Evaluated answerable questions: `470`; abstention questions skipped per official retrieval protocol: `30`
- Candidate unit: `all user and assistant turns concatenated per official history session, with session date`; seed values: `[0]`
- Repeated session-ID entries preserved as separate timestamped candidates: `13`
- Source: [official LongMemEval repository](https://github.com/xiaowu0162/LongMemEval); [ICLR 2025 paper](https://arxiv.org/abs/2410.10813)
- Data SHA-256: `d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442`
- Evaluation source SHA-256: `8878ba77f40e9f5fb5b3c1a94cead6890cbb739aefe259b878de5c3d6f3aa82b`

This is evidence-session retrieval only. Gold answers are not passed to retrievers; no answer generation or abstention classifier is evaluated. Recall@K, Precision@K, and MRR are computed on the answerable questions, matching the benchmark retrieval protocol.

## Method implementation notes

| Method | Status | Protocol | Reference |
| --- | --- | --- | --- |
| `bm25` | `local_method` |  | n/a |
| `dense_vector_rag` | `local_method` |  | n/a |
| `modern_hopfield` | `algorithmic_reproduction_fixed_representation` | one-step modern Hopfield update; L2-normalized TF feature patterns; beta=8.0 fixed before evaluation | [paper](https://openreview.net/forum?id=tL89RnzIiCD) |
| `neural_associative_memory` | `algorithmic_reproduction_fixed_representation` | dense associative memory with p=3 polynomial similarity energy over L2-normalized TF feature patterns | [paper](https://arxiv.org/abs/1606.01164) |

## Retrieval quality

Values are means with 95% question-level bootstrap intervals; latency is mean per query.

| Method | R@1 | R@5 | R@10 | P@1 | P@5 | P@10 | MRR | Retrieval accuracy | Query ms | Fit sec |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bm25` | 0.533 [0.501, 0.564] | 0.877 [0.853, 0.902] | 0.940 [0.924, 0.956] | 0.830 [0.796, 0.862] | 0.317 [0.303, 0.331] | 0.174 [0.167, 0.182] | 0.883 [0.859, 0.907] | 0.830 [0.794, 0.864] | 1.12 | 43.94 |
| `dense_vector_rag` | 0.156 [0.129, 0.184] | 0.376 [0.338, 0.416] | 0.520 [0.480, 0.560] | 0.234 [0.198, 0.272] | 0.123 [0.110, 0.137] | 0.090 [0.083, 0.097] | 0.362 [0.329, 0.397] | 0.234 [0.196, 0.272] | 4.38 | 38.51 |
| `modern_hopfield` | 0.156 [0.129, 0.184] | 0.376 [0.338, 0.416] | 0.520 [0.480, 0.560] | 0.234 [0.198, 0.272] | 0.123 [0.110, 0.137] | 0.090 [0.083, 0.097] | 0.362 [0.329, 0.397] | 0.234 [0.196, 0.272] | 0.60 | 41.11 |
| `neural_associative_memory` | 0.156 [0.129, 0.184] | 0.376 [0.338, 0.416] | 0.520 [0.480, 0.560] | 0.234 [0.198, 0.272] | 0.123 [0.110, 0.137] | 0.090 [0.083, 0.097] | 0.362 [0.329, 0.397] | 0.234 [0.196, 0.272] | 4.68 | 41.70 |

## Paired comparisons

Reference: `bm25`. two-sided paired sign-flip permutation over independent clusters. P-values use Benjamini-Hochberg across methods and metrics.
Question IDs are the independent clusters for resampling and paired sign flips.

| Method | Metric | Mean delta vs reference | 95% paired CI | p | BH-adjusted p | Questions |
| --- | --- | ---: | --- | ---: | ---: | ---: |
| `dense_vector_rag` | `recall_at_1` | -0.377 | [-0.412, -0.345] | 5e-05 | 5e-05 | 470 |
| `dense_vector_rag` | `recall_at_5` | -0.501 | [-0.541, -0.462] | 5e-05 | 5e-05 | 470 |
| `dense_vector_rag` | `recall_at_10` | -0.420 | [-0.459, -0.382] | 5e-05 | 5e-05 | 470 |
| `dense_vector_rag` | `precision_at_1` | -0.596 | [-0.640, -0.551] | 5e-05 | 5e-05 | 470 |
| `dense_vector_rag` | `precision_at_5` | -0.194 | [-0.211, -0.178] | 5e-05 | 5e-05 | 470 |
| `dense_vector_rag` | `precision_at_10` | -0.084 | [-0.093, -0.076] | 5e-05 | 5e-05 | 470 |
| `dense_vector_rag` | `mrr` | -0.521 | [-0.557, -0.486] | 5e-05 | 5e-05 | 470 |
| `dense_vector_rag` | `retrieval_accuracy` | -0.596 | [-0.638, -0.549] | 5e-05 | 5e-05 | 470 |
| `modern_hopfield` | `recall_at_1` | -0.377 | [-0.412, -0.343] | 5e-05 | 5e-05 | 470 |
| `modern_hopfield` | `recall_at_5` | -0.501 | [-0.540, -0.463] | 5e-05 | 5e-05 | 470 |
| `modern_hopfield` | `recall_at_10` | -0.420 | [-0.460, -0.381] | 5e-05 | 5e-05 | 470 |
| `modern_hopfield` | `precision_at_1` | -0.596 | [-0.643, -0.551] | 5e-05 | 5e-05 | 470 |
| `modern_hopfield` | `precision_at_5` | -0.194 | [-0.211, -0.177] | 5e-05 | 5e-05 | 470 |
| `modern_hopfield` | `precision_at_10` | -0.084 | [-0.093, -0.076] | 5e-05 | 5e-05 | 470 |
| `modern_hopfield` | `mrr` | -0.521 | [-0.555, -0.485] | 5e-05 | 5e-05 | 470 |
| `modern_hopfield` | `retrieval_accuracy` | -0.596 | [-0.640, -0.551] | 5e-05 | 5e-05 | 470 |
| `neural_associative_memory` | `recall_at_1` | -0.377 | [-0.412, -0.343] | 5e-05 | 5e-05 | 470 |
| `neural_associative_memory` | `recall_at_5` | -0.501 | [-0.542, -0.463] | 5e-05 | 5e-05 | 470 |
| `neural_associative_memory` | `recall_at_10` | -0.420 | [-0.460, -0.380] | 5e-05 | 5e-05 | 470 |
| `neural_associative_memory` | `precision_at_1` | -0.596 | [-0.640, -0.551] | 5e-05 | 5e-05 | 470 |
| `neural_associative_memory` | `precision_at_5` | -0.194 | [-0.211, -0.177] | 5e-05 | 5e-05 | 470 |
| `neural_associative_memory` | `precision_at_10` | -0.084 | [-0.093, -0.076] | 5e-05 | 5e-05 | 470 |
| `neural_associative_memory` | `mrr` | -0.521 | [-0.557, -0.487] | 5e-05 | 5e-05 | 470 |
| `neural_associative_memory` | `retrieval_accuracy` | -0.596 | [-0.640, -0.549] | 5e-05 | 5e-05 | 470 |
