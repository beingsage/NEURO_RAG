# Retrieval Baseline Comparison

- Task: `synthetic episodic retrieval`
- Seeds: `[0]`
- Candidate count: `8`
- Query count per seed: `8`
- Cue protocol: `partial SQL only; graph and exact text withheld`

## Retrieval quality

Metrics are macro-averaged over answerable queries. Precision@K is relevant retrieved candidates divided by K; retrieval accuracy is top-1 correctness. No-answer query counts and per-query ranks are in the JSON output.

| Method | R@1 | R@5 | R@10 | P@1 | P@5 | P@10 | MRR | Retrieval accuracy | Queries | Fit sec | Query ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `spiking_multimodal_memory` | 0.125 | 0.625 | 1.000 | 0.125 | 0.125 | 0.125 | 0.340 | 0.125 | 8 | 24.81 | 194.14 |
| `bm25` | 1.000 | 1.000 | 1.000 | 1.000 | 0.200 | 0.125 | 1.000 | 1.000 | 8 | 0.00 | 0.09 |
| `dense_vector_rag` | 1.000 | 1.000 | 1.000 | 1.000 | 0.200 | 0.125 | 1.000 | 1.000 | 8 | 0.00 | 0.60 |
| `graph_rag` | 1.000 | 1.000 | 1.000 | 1.000 | 0.200 | 0.125 | 1.000 | 1.000 | 8 | 0.00 | 0.13 |
| `modern_hopfield` | 1.000 | 1.000 | 1.000 | 1.000 | 0.200 | 0.125 | 1.000 | 1.000 | 8 | 0.00 | 0.17 |
| `neural_associative_memory` | 1.000 | 1.000 | 1.000 | 1.000 | 0.200 | 0.125 | 1.000 | 1.000 | 8 | 0.00 | 0.61 |
| `snn_memory` | 1.000 | 1.000 | 1.000 | 1.000 | 0.200 | 0.125 | 1.000 | 1.000 | 8 | 0.00 | 0.80 |

## Paired significance versus the spiking system

Reference: `spiking_multimodal_memory`. Test: two-sided paired query sign-flip permutation; confidence intervals use paired-query bootstrap; p-values are adjusted with Benjamini-Hochberg across methods and metrics.

| Method | Metric | Mean delta | 95% CI | p | BH-adjusted p | Paired queries |
| --- | --- | ---: | --- | ---: | ---: | ---: |
| `bm25` | `recall_at_1` | 0.875 | [0.625, 1.000] | 0.01562 | 0.03125 | 8 |
| `bm25` | `recall_at_5` | 0.375 | [0.125, 0.750] | 0.25 | 0.3333 | 8 |
| `bm25` | `recall_at_10` | 0.000 | [0.000, 0.000] | 1 | 1 | 8 |
| `bm25` | `precision_at_1` | 0.875 | [0.625, 1.000] | 0.01562 | 0.03125 | 8 |
| `bm25` | `precision_at_5` | 0.075 | [0.025, 0.150] | 0.25 | 0.3333 | 8 |
| `bm25` | `precision_at_10` | 0.000 | [0.000, 0.000] | 1 | 1 | 8 |
| `bm25` | `mrr` | 0.660 | [0.438, 0.817] | 0.01562 | 0.03125 | 8 |
| `bm25` | `retrieval_accuracy` | 0.875 | [0.625, 1.000] | 0.01562 | 0.03125 | 8 |
| `dense_vector_rag` | `recall_at_1` | 0.875 | [0.625, 1.000] | 0.01562 | 0.03125 | 8 |
| `dense_vector_rag` | `recall_at_5` | 0.375 | [0.125, 0.750] | 0.25 | 0.3333 | 8 |
| `dense_vector_rag` | `recall_at_10` | 0.000 | [0.000, 0.000] | 1 | 1 | 8 |
| `dense_vector_rag` | `precision_at_1` | 0.875 | [0.625, 1.000] | 0.01562 | 0.03125 | 8 |
| `dense_vector_rag` | `precision_at_5` | 0.075 | [0.000, 0.150] | 0.25 | 0.3333 | 8 |
| `dense_vector_rag` | `precision_at_10` | 0.000 | [0.000, 0.000] | 1 | 1 | 8 |
| `dense_vector_rag` | `mrr` | 0.660 | [0.448, 0.815] | 0.01562 | 0.03125 | 8 |
| `dense_vector_rag` | `retrieval_accuracy` | 0.875 | [0.625, 1.000] | 0.01562 | 0.03125 | 8 |
| `graph_rag` | `recall_at_1` | 0.875 | [0.625, 1.000] | 0.01562 | 0.03125 | 8 |
| `graph_rag` | `recall_at_5` | 0.375 | [0.125, 0.750] | 0.25 | 0.3333 | 8 |
| `graph_rag` | `recall_at_10` | 0.000 | [0.000, 0.000] | 1 | 1 | 8 |
| `graph_rag` | `precision_at_1` | 0.875 | [0.625, 1.000] | 0.01562 | 0.03125 | 8 |
| `graph_rag` | `precision_at_5` | 0.075 | [0.025, 0.150] | 0.25 | 0.3333 | 8 |
| `graph_rag` | `precision_at_10` | 0.000 | [0.000, 0.000] | 1 | 1 | 8 |
| `graph_rag` | `mrr` | 0.660 | [0.448, 0.810] | 0.01562 | 0.03125 | 8 |
| `graph_rag` | `retrieval_accuracy` | 0.875 | [0.625, 1.000] | 0.01562 | 0.03125 | 8 |
| `modern_hopfield` | `recall_at_1` | 0.875 | [0.625, 1.000] | 0.01562 | 0.03125 | 8 |
| `modern_hopfield` | `recall_at_5` | 0.375 | [0.000, 0.750] | 0.25 | 0.3333 | 8 |
| `modern_hopfield` | `recall_at_10` | 0.000 | [0.000, 0.000] | 1 | 1 | 8 |
| `modern_hopfield` | `precision_at_1` | 0.875 | [0.625, 1.000] | 0.01562 | 0.03125 | 8 |
| `modern_hopfield` | `precision_at_5` | 0.075 | [0.025, 0.150] | 0.25 | 0.3333 | 8 |
| `modern_hopfield` | `precision_at_10` | 0.000 | [0.000, 0.000] | 1 | 1 | 8 |
| `modern_hopfield` | `mrr` | 0.660 | [0.453, 0.814] | 0.01562 | 0.03125 | 8 |
| `modern_hopfield` | `retrieval_accuracy` | 0.875 | [0.625, 1.000] | 0.01562 | 0.03125 | 8 |
| `neural_associative_memory` | `recall_at_1` | 0.875 | [0.625, 1.000] | 0.01562 | 0.03125 | 8 |
| `neural_associative_memory` | `recall_at_5` | 0.375 | [0.125, 0.750] | 0.25 | 0.3333 | 8 |
| `neural_associative_memory` | `recall_at_10` | 0.000 | [0.000, 0.000] | 1 | 1 | 8 |
| `neural_associative_memory` | `precision_at_1` | 0.875 | [0.625, 1.000] | 0.01562 | 0.03125 | 8 |
| `neural_associative_memory` | `precision_at_5` | 0.075 | [0.025, 0.150] | 0.25 | 0.3333 | 8 |
| `neural_associative_memory` | `precision_at_10` | 0.000 | [0.000, 0.000] | 1 | 1 | 8 |
| `neural_associative_memory` | `mrr` | 0.660 | [0.454, 0.816] | 0.01562 | 0.03125 | 8 |
| `neural_associative_memory` | `retrieval_accuracy` | 0.875 | [0.625, 1.000] | 0.01562 | 0.03125 | 8 |
| `snn_memory` | `recall_at_1` | 0.875 | [0.625, 1.000] | 0.01562 | 0.03125 | 8 |
| `snn_memory` | `recall_at_5` | 0.375 | [0.125, 0.750] | 0.25 | 0.3333 | 8 |
| `snn_memory` | `recall_at_10` | 0.000 | [0.000, 0.000] | 1 | 1 | 8 |
| `snn_memory` | `precision_at_1` | 0.875 | [0.625, 1.000] | 0.01562 | 0.03125 | 8 |
| `snn_memory` | `precision_at_5` | 0.075 | [0.024, 0.150] | 0.25 | 0.3333 | 8 |
| `snn_memory` | `precision_at_10` | 0.000 | [0.000, 0.000] | 1 | 1 | 8 |
| `snn_memory` | `mrr` | 0.660 | [0.453, 0.817] | 0.01562 | 0.03125 | 8 |
| `snn_memory` | `retrieval_accuracy` | 0.875 | [0.625, 1.000] | 0.01562 | 0.03125 | 8 |
