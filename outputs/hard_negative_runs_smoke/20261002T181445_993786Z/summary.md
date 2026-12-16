# Synthetic Hard-Negative Retrieval Diagnostic

- Candidates: `72` from `12` source episodes; queries: `118`; seeds: `[0, 1, 2]`
- Counterfactuals: reversed edges, changed relations, changed entities, event-time shifts, and changed SQL fields.
- This is a synthetic diagnostic, not evidence of public-benchmark performance or a published-method reproduction.

| Method | R@1 | R@5 | P@5 | MRR | Retrieval accuracy |
| --- | ---: | ---: | ---: | ---: | ---: |
| `bm25` | 0.797 | 0.949 | 0.193 | 0.856 | 0.805 |
| `dense_vector_rag` | 0.729 | 0.941 | 0.190 | 0.833 | 0.737 |

Reference: `bm25`; paired cluster test: two-sided paired sign-flip permutation over independent clusters.
