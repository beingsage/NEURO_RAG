# Full-Model Capacity Scaling

- Run ID: `20261002T162610_135477Z`
- Git SHA: `10c03ed`
- Seeds: `[0]`
- Model path: `full_multimodal_memory_exact`
- Preset: `baseline`
- Query sample size per checkpoint and seed: `8`
- Text enabled: `True`
- Synthetic corpus: `diverse_entities`

## Retrieval and resource results

Single-answer Recall@K is the fraction of sampled queries whose target engram appears in the first K ranked stored engrams. MRR uses the target engram rank. Candidate ranking uses Jaccard overlap between CA3 activity after cue retrieval and every current CA3 engram. Episode records retain each input episode and its provenance; unique engrams are the neural candidate memories after familiarity-based merging. Spike traces are disabled to keep per-episode storage lightweight.

Retrieval table entries are mean ± sample standard deviation across seeds. Paired bootstrap intervals and paired t-tests use seed-level results; with three seeds, treat these inferential statistics as exploratory. Per-query values are preserved in `summary.json`.

| Stored records | Distinct inputs | Graph entities / relations | Engrams / unique CA3 patterns (% records) | Mean assembly size | Cue condition | Top-1 / R@1 | Recall@5 | Recall@10 | MRR | Target Jaccard | Retrieved active neurons | Mean query ms | Encoding seconds | Peak RSS MB |
| ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 30 | 30 | 60 / 16 | 7.0 / 7.0 (23.3%) | 45.1 | `full_multimodal` | 0.625 (1 seed) | 0.875 (1 seed) | 1.000 (1 seed) | 0.750 (1 seed) | 0.768 (1 seed) | 77.625 (1 seed) | 583.436 (1 seed) | 15.0 | 263.1 |
| 30 | 30 | 60 / 16 | 7.0 / 7.0 (23.3%) | 45.1 | `partial_sql_40` | 0.250 (1 seed) | 0.875 (1 seed) | 1.000 (1 seed) | 0.562 (1 seed) | 0.595 (1 seed) | 70.125 (1 seed) | 527.872 (1 seed) | 15.0 | 263.1 |
| 30 | 30 | 60 / 16 | 7.0 / 7.0 (23.3%) | 45.1 | `partial_sql_40_plus_graph` | 0.125 (1 seed) | 0.875 (1 seed) | 1.000 (1 seed) | 0.479 (1 seed) | 0.657 (1 seed) | 73.375 (1 seed) | 551.444 (1 seed) | 15.0 | 263.1 |
| 30 | 30 | 60 / 16 | 7.0 / 7.0 (23.3%) | 45.1 | `graph_only` | 0.375 (1 seed) | 1.000 (1 seed) | 1.000 (1 seed) | 0.635 (1 seed) | 0.401 (1 seed) | 50.250 (1 seed) | 415.507 (1 seed) | 15.0 | 263.1 |
| 30 | 30 | 60 / 16 | 7.0 / 7.0 (23.3%) | 45.1 | `text_only` | 0.125 (1 seed) | 0.875 (1 seed) | 1.000 (1 seed) | 0.521 (1 seed) | 0.755 (1 seed) | 77.625 (1 seed) | 581.817 (1 seed) | 15.0 | 263.1 |

## Paired changes from the smallest checkpoint

Intervals are paired bootstrap 95% confidence intervals across matched seeds. A single seed does not provide an interval or a significance test. Query-level scores are also retained in `summary.json`.

| Stored episode records | Cue condition | Metric | Mean delta | Bootstrap 95% CI | Paired t p |
| ---: | --- | --- | ---: | ---: | ---: |

Proxy capacity results are not included in this report. This run encodes episodes and performs cue retrieval with the full `MultiModalMemory` implementation.
CA3 capacity-only mode disables CA1 relation-head training because this report measures CA3 assemblies; CA3 encoding, STDP, familiarity merging, and cue retrieval stay on the exact model path.
