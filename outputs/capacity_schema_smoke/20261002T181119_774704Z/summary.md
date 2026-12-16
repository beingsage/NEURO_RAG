# Full-Model Capacity Scaling

- Run ID: `20261002T181119_774704Z`
- Git SHA: `10c03ed`
- Seeds: `[7]`
- Model path: `full_multimodal_memory_exact`
- Preset: `fast`
- Query sample size per checkpoint and seed: `2`
- Text enabled: `True`
- Synthetic corpus: `diverse_entities`

## Retrieval and resource results

Single-answer Recall@K is the fraction of sampled queries whose target engram appears in the first K ranked stored engrams. Since each query has one target, Precision@K is Recall@K/K. MRR uses the target engram rank. Candidate ranking uses Jaccard overlap between CA3 activity after cue retrieval and every current CA3 engram. Episode records retain each input episode and its provenance; unique engrams are the neural candidate memories after familiarity-based merging. Spike traces are disabled to keep per-episode storage lightweight.

Retrieval table entries are mean ± sample standard deviation across seeds. Paired bootstrap intervals and paired t-tests use seed-level results; with three seeds, treat these inferential statistics as exploratory. Per-query values are preserved in `summary.json`.

| Stored records | Distinct inputs | Graph entities / relations | Engrams / unique CA3 patterns (% records) | Mean assembly size | Cue condition | Top-1 / R@1 / P@1 | R@5 | P@5 | R@10 | P@10 | MRR | Target Jaccard | Retrieved active neurons | Mean query ms | Encoding seconds | Peak RSS MB |
| ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 4 | 8 / 4 | 4.0 / 4.0 (100.0%) | 54.2 | `full_multimodal` | 0.500 (1 seed) / 0.500 (1 seed) | 1.000 (1 seed) | 0.200 (1 seed) | 1.000 (1 seed) | 0.100 (1 seed) | 0.750 (1 seed) | 0.744 (1 seed) | 116.500 (1 seed) | 2422.231 (1 seed) | 4.1 | 263.1 |
| 4 | 4 | 8 / 4 | 4.0 / 4.0 (100.0%) | 54.2 | `partial_sql_40` | 0.500 (1 seed) / 0.500 (1 seed) | 1.000 (1 seed) | 0.200 (1 seed) | 1.000 (1 seed) | 0.100 (1 seed) | 0.750 (1 seed) | 0.573 (1 seed) | 107.000 (1 seed) | 2152.809 (1 seed) | 4.1 | 263.1 |
| 4 | 4 | 8 / 4 | 4.0 / 4.0 (100.0%) | 54.2 | `partial_sql_40_plus_graph` | 0.500 (1 seed) / 0.500 (1 seed) | 1.000 (1 seed) | 0.200 (1 seed) | 1.000 (1 seed) | 0.100 (1 seed) | 0.750 (1 seed) | 0.550 (1 seed) | 107.000 (1 seed) | 2368.675 (1 seed) | 4.1 | 263.1 |
| 4 | 4 | 8 / 4 | 4.0 / 4.0 (100.0%) | 54.2 | `graph_only` | 0.500 (1 seed) / 0.500 (1 seed) | 1.000 (1 seed) | 0.200 (1 seed) | 1.000 (1 seed) | 0.100 (1 seed) | 0.667 (1 seed) | 0.461 (1 seed) | 87.500 (1 seed) | 1759.135 (1 seed) | 4.1 | 263.1 |
| 4 | 4 | 8 / 4 | 4.0 / 4.0 (100.0%) | 54.2 | `text_only` | 0.500 (1 seed) / 0.500 (1 seed) | 1.000 (1 seed) | 0.200 (1 seed) | 1.000 (1 seed) | 0.100 (1 seed) | 0.667 (1 seed) | 0.579 (1 seed) | 105.000 (1 seed) | 2351.672 (1 seed) | 4.1 | 263.1 |

## Paired changes from the smallest checkpoint

Intervals are paired bootstrap 95% confidence intervals across matched seeds. A single seed does not provide an interval or a significance test. Query-level scores are also retained in `summary.json`.

| Stored episode records | Cue condition | Metric | Mean delta | Bootstrap 95% CI | Paired t p |
| ---: | --- | --- | ---: | ---: | ---: |

Proxy capacity results are not included in this report. This run encodes episodes and performs cue retrieval with the full `MultiModalMemory` implementation.
CA3 capacity-only mode disables CA1 relation-head training because this report measures CA3 assemblies; CA3 encoding, STDP, familiarity merging, and cue retrieval stay on the exact model path.
