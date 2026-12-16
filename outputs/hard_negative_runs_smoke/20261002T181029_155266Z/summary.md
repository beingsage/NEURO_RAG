# Synthetic Hard-Negative Retrieval Diagnostic

- Candidates: `60` from `12` source episodes; queries: `106`; seeds: `[0, 1, 2]`
- Counterfactuals: reversed edges, changed relations, changed entities, and changed SQL fields.
- This is a synthetic diagnostic, not evidence of public-benchmark performance or a published-method reproduction.

| Method | R@1 | R@5 | P@5 | MRR | Retrieval accuracy |
| --- | ---: | ---: | ---: | ---: | ---: |
| `bm25` | 0.774 | 0.943 | 0.192 | 0.841 | 0.783 |
| `dense_vector_rag` | 0.717 | 0.934 | 0.189 | 0.830 | 0.726 |

Reference: `bm25`; paired cluster test: two-sided paired sign-flip permutation over independent clusters.
