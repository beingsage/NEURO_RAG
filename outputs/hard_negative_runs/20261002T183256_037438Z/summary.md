# Synthetic Hard-Negative Retrieval Diagnostic

- Candidates: `768` from `128` source episodes; queries: `802`; seeds: `[0, 1, 2]`
- Counterfactuals: reversed edges, changed relations, changed entities, event-time shifts, and changed SQL fields.
- This is a synthetic diagnostic, not evidence of public-benchmark performance or a published-method reproduction.

Values show means and 95% query-source-cluster bootstrap intervals.

| Method | R@1 | R@5 | P@5 | MRR | Retrieval accuracy |
| --- | ---: | ---: | ---: | ---: | ---: |
| `bm25` | 0.688 [0.657, 0.719] | 0.893 [0.873, 0.913] | 0.219 [0.209, 0.229] | 0.810 [0.788, 0.833] | 0.746 [0.716, 0.776] |
| `dense_vector_rag` | 0.664 [0.633, 0.696] | 0.881 [0.860, 0.901] | 0.207 [0.200, 0.214] | 0.813 [0.791, 0.834] | 0.722 [0.692, 0.753] |

Reference: `bm25`; paired cluster test: two-sided paired sign-flip permutation over independent clusters; p-values use Benjamini-Hochberg across methods and metrics.

| Method | Metric | Delta | 95% paired CI | p | BH-adjusted p | Clusters |
| --- | --- | ---: | --- | ---: | ---: | ---: |
| `dense_vector_rag` | `recall_at_1` | -0.024 | [-0.035, -0.012] | 9.999000099990002e-05 | 0.00011427428685702859 | 802 |
| `dense_vector_rag` | `recall_at_5` | -0.012 | [-0.017, -0.008] | 9.999000099990002e-05 | 0.00011427428685702859 | 802 |
| `dense_vector_rag` | `recall_at_10` | -0.016 | [-0.022, -0.011] | 9.999000099990002e-05 | 0.00011427428685702859 | 802 |
| `dense_vector_rag` | `precision_at_1` | -0.024 | [-0.036, -0.014] | 9.999000099990002e-05 | 0.00011427428685702859 | 802 |
| `dense_vector_rag` | `precision_at_5` | -0.011 | [-0.016, -0.007] | 9.999000099990002e-05 | 0.00011427428685702859 | 802 |
| `dense_vector_rag` | `precision_at_10` | -0.008 | [-0.010, -0.005] | 9.999000099990002e-05 | 0.00011427428685702859 | 802 |
| `dense_vector_rag` | `mrr` | 0.002 | [-0.004, 0.009] | 0.47505249475052497 | 0.47505249475052497 | 802 |
| `dense_vector_rag` | `retrieval_accuracy` | -0.024 | [-0.035, -0.014] | 9.999000099990002e-05 | 0.00011427428685702859 | 802 |
