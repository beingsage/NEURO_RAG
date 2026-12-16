# Full-Model Capacity Scaling

- Run ID: `20261002T164805_154985Z`
- Git SHA: `10c03ed`
- Seeds: `[0]`
- Model path: `full_multimodal_memory_exact`
- Preset: `fast`
- Query sample size per checkpoint and seed: `8`
- Text enabled: `True`
- Synthetic corpus: `diverse_entities`

## Retrieval and resource results

Single-answer Recall@K is the fraction of sampled queries whose target engram appears in the first K ranked stored engrams. MRR uses the target engram rank. Candidate ranking uses Jaccard overlap between CA3 activity after cue retrieval and every current CA3 engram. Episode records retain each input episode and its provenance; unique engrams are the neural candidate memories after familiarity-based merging. Spike traces are disabled to keep per-episode storage lightweight.

Retrieval table entries are mean ± sample standard deviation across seeds. Paired bootstrap intervals and paired t-tests use seed-level results; with three seeds, treat these inferential statistics as exploratory. Per-query values are preserved in `summary.json`.

| Stored records | Distinct inputs | Graph entities / relations | Engrams / unique CA3 patterns (% records) | Mean assembly size | Cue condition | Top-1 / R@1 | Recall@5 | Recall@10 | MRR | Target Jaccard | Retrieved active neurons | Mean query ms | Encoding seconds | Peak RSS MB |
| ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 30 | 30 | 60 / 16 | 18.0 / 14.0 (60.0%) | 4.9 | `full_multimodal` | 0.250 (1 seed) | 0.625 (1 seed) | 0.625 (1 seed) | 0.445 (1 seed) | 0.521 (1 seed) | 16.000 (1 seed) | 193.377 (1 seed) | 5.8 | 263.1 |
| 30 | 30 | 60 / 16 | 18.0 / 14.0 (60.0%) | 4.9 | `partial_sql_40` | 0.125 (1 seed) | 0.500 (1 seed) | 0.750 (1 seed) | 0.303 (1 seed) | 0.269 (1 seed) | 10.250 (1 seed) | 171.285 (1 seed) | 5.8 | 263.1 |
| 30 | 30 | 60 / 16 | 18.0 / 14.0 (60.0%) | 4.9 | `partial_sql_40_plus_graph` | 0.250 (1 seed) | 0.625 (1 seed) | 0.750 (1 seed) | 0.413 (1 seed) | 0.352 (1 seed) | 10.875 (1 seed) | 177.080 (1 seed) | 5.8 | 263.1 |
| 30 | 30 | 60 / 16 | 18.0 / 14.0 (60.0%) | 4.9 | `graph_only` | 0.250 (1 seed) | 0.375 (1 seed) | 0.625 (1 seed) | 0.377 (1 seed) | 0.178 (1 seed) | 6.750 (1 seed) | 156.230 (1 seed) | 5.8 | 263.1 |
| 30 | 30 | 60 / 16 | 18.0 / 14.0 (60.0%) | 4.9 | `text_only` | 0.250 (1 seed) | 0.625 (1 seed) | 0.625 (1 seed) | 0.434 (1 seed) | 0.520 (1 seed) | 16.750 (1 seed) | 187.791 (1 seed) | 5.8 | 263.1 |

## Paired changes from the smallest checkpoint

Intervals are paired bootstrap 95% confidence intervals across matched seeds. A single seed does not provide an interval or a significance test. Query-level scores are also retained in `summary.json`.

| Stored episode records | Cue condition | Metric | Mean delta | Bootstrap 95% CI | Paired t p |
| ---: | --- | --- | ---: | ---: | ---: |

Proxy capacity results are not included in this report. This run encodes episodes and performs cue retrieval with the full `MultiModalMemory` implementation.
CA3 capacity-only mode disables CA1 relation-head training because this report measures CA3 assemblies; CA3 encoding, STDP, familiarity merging, and cue retrieval stay on the exact model path.
