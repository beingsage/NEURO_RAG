# Full-Model Capacity Scaling

- Run ID: `20261002T154224_129034Z`
- Git SHA: `10c03ed`
- Seeds: `[0]`
- Model path: `full_multimodal_memory_exact`
- Preset: `fast`
- Query sample size per checkpoint and seed: `4`
- Text enabled: `True`
- Synthetic corpus: `diverse_entities`

## Retrieval and resource results

Single-answer Recall@K is the fraction of sampled queries whose target engram appears in the first K ranked stored engrams. MRR uses the target engram rank. Candidate ranking uses Jaccard overlap between CA3 activity after cue retrieval and every current CA3 engram. Episode records retain each input episode and its provenance; unique engrams are the neural candidate memories after familiarity-based merging. Spike traces are disabled to keep per-episode storage lightweight.

Retrieval table entries are mean ± sample standard deviation across seeds. Paired bootstrap intervals and paired t-tests use seed-level results; with three seeds, treat these inferential statistics as exploratory. Per-query values are preserved in `summary.json`.

| Stored records | Distinct inputs | Graph entities / relations | Engrams / unique CA3 patterns (% records) | Mean assembly size | Cue condition | Top-1 / R@1 | Recall@5 | Recall@10 | MRR | Target Jaccard | Retrieved active neurons | Mean query ms | Encoding seconds | Peak RSS MB |
| ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 30 | 30 | 60 / 16 | 30.0 / 25.0 (100.0%) | 49.7 | `full_multimodal` | 0.250 (1 seed) | 0.500 (1 seed) | 0.750 (1 seed) | 0.417 (1 seed) | 0.823 (1 seed) | 70.750 (1 seed) | 2212.997 (1 seed) | 53.8 | 173.2 |
| 30 | 30 | 60 / 16 | 30.0 / 25.0 (100.0%) | 49.7 | `partial_sql_40` | 0.000 (1 seed) | 0.500 (1 seed) | 0.750 (1 seed) | 0.192 (1 seed) | 0.740 (1 seed) | 66.000 (1 seed) | 1723.124 (1 seed) | 53.8 | 173.2 |
| 30 | 30 | 60 / 16 | 30.0 / 25.0 (100.0%) | 49.7 | `partial_sql_40_plus_graph` | 0.000 (1 seed) | 0.750 (1 seed) | 0.750 (1 seed) | 0.282 (1 seed) | 0.798 (1 seed) | 68.750 (1 seed) | 1964.138 (1 seed) | 53.8 | 173.2 |
| 30 | 30 | 60 / 16 | 30.0 / 25.0 (100.0%) | 49.7 | `graph_only` | 0.000 (1 seed) | 0.250 (1 seed) | 0.500 (1 seed) | 0.136 (1 seed) | 0.712 (1 seed) | 65.500 (1 seed) | 1717.199 (1 seed) | 53.8 | 173.2 |
| 30 | 30 | 60 / 16 | 30.0 / 25.0 (100.0%) | 49.7 | `text_only` | 0.000 (1 seed) | 0.000 (1 seed) | 0.000 (1 seed) | 0.062 (1 seed) | 0.796 (1 seed) | 71.750 (1 seed) | 1939.769 (1 seed) | 53.8 | 173.2 |

## Paired changes from the smallest checkpoint

Intervals are paired bootstrap 95% confidence intervals across matched seeds. A single seed does not provide an interval or a significance test. Query-level scores are also retained in `summary.json`.

| Stored episode records | Cue condition | Metric | Mean delta | Bootstrap 95% CI | Paired t p |
| ---: | --- | --- | ---: | ---: | ---: |

Proxy capacity results are not included in this report. This run encodes episodes and performs cue retrieval with the full `MultiModalMemory` implementation.
CA3 capacity-only mode disables CA1 relation-head training because this report measures CA3 assemblies; CA3 encoding, STDP, familiarity merging, and cue retrieval stay on the exact model path.
