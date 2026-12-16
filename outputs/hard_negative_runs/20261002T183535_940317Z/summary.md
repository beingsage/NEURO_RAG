# Synthetic Hard-Negative Retrieval Diagnostic

- Candidates: `1152` from `192` source episodes; queries: `1143`; seeds: `[0, 1, 2]`
- Counterfactuals: reversed edges, changed relations, changed entities, event-time shifts, and changed SQL fields.
- This is a synthetic diagnostic, not evidence of public-benchmark performance or a published-method reproduction.

Values show means and 95% query-source-cluster bootstrap intervals.

| Method | R@1 | R@5 | P@5 | MRR | Retrieval accuracy |
| --- | ---: | ---: | ---: | ---: | ---: |
| `bm25` | 0.700 [0.675, 0.726] | 0.912 [0.896, 0.928] | 0.222 [0.214, 0.231] | 0.819 [0.800, 0.837] | 0.754 [0.729, 0.779] |
| `dense_vector_rag` | 0.685 [0.659, 0.711] | 0.904 [0.887, 0.920] | 0.213 [0.206, 0.220] | 0.826 [0.808, 0.843] | 0.739 [0.713, 0.765] |

Reference: `bm25`; paired cluster test: two-sided paired sign-flip permutation over independent clusters; p-values use Benjamini-Hochberg across methods and metrics.

| Method | Metric | Delta | 95% paired CI | p | BH-adjusted p | Clusters |
| --- | --- | ---: | --- | ---: | ---: | ---: |
| `dense_vector_rag` | `recall_at_1` | -0.015 | [-0.023, -0.008] | 0.00019998000199980003 | 0.00026664000266640004 | 1143 |
| `dense_vector_rag` | `recall_at_5` | -0.009 | [-0.012, -0.006] | 9.999000099990002e-05 | 0.00019998000199980003 | 1143 |
| `dense_vector_rag` | `recall_at_10` | -0.015 | [-0.019, -0.011] | 9.999000099990002e-05 | 0.00019998000199980003 | 1143 |
| `dense_vector_rag` | `precision_at_1` | -0.015 | [-0.024, -0.008] | 0.00039996000399960006 | 0.00045709714742811437 | 1143 |
| `dense_vector_rag` | `precision_at_5` | -0.009 | [-0.013, -0.006] | 9.999000099990002e-05 | 0.00019998000199980003 | 1143 |
| `dense_vector_rag` | `precision_at_10` | -0.009 | [-0.013, -0.006] | 9.999000099990002e-05 | 0.00019998000199980003 | 1143 |
| `dense_vector_rag` | `mrr` | 0.007 | [0.003, 0.012] | 0.001999800019998 | 0.001999800019998 | 1143 |
| `dense_vector_rag` | `retrieval_accuracy` | -0.015 | [-0.023, -0.007] | 0.00019998000199980003 | 0.00026664000266640004 | 1143 |
