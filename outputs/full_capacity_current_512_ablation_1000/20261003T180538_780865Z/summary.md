# Full-Model Capacity Scaling

- Run ID: `20261003T180538_780865Z`
- Git SHA: `10c03ed`
- Seeds: `[0]`
- Model path: `full_multimodal_memory_exact`
- Preset: `fast`
- Query sample size per checkpoint and seed: `32`
- Text enabled: `True`
- Synthetic corpus: `diverse_entities`

## Retrieval and resource results

Single-answer Recall@K is the fraction of sampled queries whose target engram appears in the first K ranked stored engrams. Since each query has one target, Precision@K is Recall@K/K. MRR uses the target engram rank. Candidate ranking uses Jaccard overlap between CA3 activity after cue retrieval and every current CA3 engram. Episode records retain each input episode and its provenance; unique engrams are the neural candidate memories after familiarity-based merging. Spike traces are disabled to keep per-episode storage lightweight.

Retrieval table entries are mean ± sample standard deviation across seeds. Paired bootstrap intervals and paired t-tests use seed-level results; with three seeds, treat these inferential statistics as exploratory. Per-query values are preserved in `summary.json`.

| Stored records | Distinct inputs | Graph entities / relations | Engrams / unique CA3 patterns (% records) | Mean assembly size | Cue condition | Top-1 / R@1 / P@1 | R@5 | P@5 | R@10 | P@10 | MRR | Target Jaccard | Retrieved active neurons | Mean query ms | Encoding seconds | Peak RSS MB |
| ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1000 | 1000 | 1674 / 16 | 625.0 / 608.0 (62.5%) | 14.4 | `full_multimodal` | 0.844 (1 seed) / 0.844 (1 seed) | 0.938 (1 seed) | 0.188 (1 seed) | 0.938 (1 seed) | 0.094 (1 seed) | 0.866 (1 seed) | 0.607 (1 seed) | 16.375 (1 seed) | 502.433 (1 seed) | 997.5 | 184.6 |
| 1000 | 1000 | 1674 / 16 | 625.0 / 608.0 (62.5%) | 14.4 | `partial_sql_40` | 0.031 (1 seed) / 0.031 (1 seed) | 0.062 (1 seed) | 0.013 (1 seed) | 0.062 (1 seed) | 0.006 (1 seed) | 0.052 (1 seed) | 0.083 (1 seed) | 5.562 (1 seed) | 501.656 (1 seed) | 997.5 | 184.6 |
| 1000 | 1000 | 1674 / 16 | 625.0 / 608.0 (62.5%) | 14.4 | `partial_sql_40_plus_graph` | 0.000 (1 seed) / 0.000 (1 seed) | 0.031 (1 seed) | 0.006 (1 seed) | 0.156 (1 seed) | 0.016 (1 seed) | 0.043 (1 seed) | 0.119 (1 seed) | 7.312 (1 seed) | 500.175 (1 seed) | 997.5 | 184.6 |
| 1000 | 1000 | 1674 / 16 | 625.0 / 608.0 (62.5%) | 14.4 | `graph_only` | 0.000 (1 seed) / 0.000 (1 seed) | 0.000 (1 seed) | 0.000 (1 seed) | 0.031 (1 seed) | 0.003 (1 seed) | 0.016 (1 seed) | 0.038 (1 seed) | 5.656 (1 seed) | 502.376 (1 seed) | 997.5 | 184.6 |
| 1000 | 1000 | 1674 / 16 | 625.0 / 608.0 (62.5%) | 14.4 | `text_only` | 0.000 (1 seed) / 0.000 (1 seed) | 0.062 (1 seed) | 0.013 (1 seed) | 0.094 (1 seed) | 0.009 (1 seed) | 0.036 (1 seed) | 0.132 (1 seed) | 15.406 (1 seed) | 494.712 (1 seed) | 997.5 | 184.6 |

## Paired changes from the smallest checkpoint

Intervals are paired bootstrap 95% confidence intervals across matched seeds. A single seed does not provide an interval or a significance test. Query-level scores are also retained in `summary.json`.

| Stored episode records | Cue condition | Metric | Mean delta | Bootstrap 95% CI | Paired t p |
| ---: | --- | --- | ---: | ---: | ---: |

Proxy capacity results are not included in this report. This run encodes episodes and performs cue retrieval with the full `MultiModalMemory` implementation.
CA3 capacity-only mode disables CA1 relation-head training because this report measures CA3 assemblies; CA3 encoding, STDP, familiarity merging, and cue retrieval stay on the exact model path.
