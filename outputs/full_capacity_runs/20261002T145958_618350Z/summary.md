# Full-Model Capacity Scaling

- Run ID: `20261002T145958_618350Z`
- Git SHA: `10c03ed`
- Seeds: `[0]`
- Model path: `full_multimodal_memory_exact`
- Preset: `fast`
- Query sample size per checkpoint and seed: `12`
- Text enabled: `True`
- Synthetic corpus: `diverse_entities`

## Retrieval and resource results

Single-answer Recall@K is the fraction of sampled queries whose target engram appears in the first K ranked stored engrams. MRR uses the target engram rank. Candidate ranking uses Jaccard overlap between CA3 activity after cue retrieval and every current CA3 engram. Episode records retain each input episode and its provenance; unique engrams are the neural candidate memories after familiarity-based merging. Spike traces are disabled to keep per-episode storage lightweight.

Retrieval table entries are mean ± sample standard deviation across seeds. Paired bootstrap intervals and paired t-tests use seed-level results; with three seeds, treat these inferential statistics as exploratory. Per-query values are preserved in `summary.json`.

| Stored records | Distinct inputs | Graph entities / relations | Unique engrams (% of records) | Cue condition | Top-1 / R@1 | Recall@5 | Recall@10 | MRR | Target Jaccard | Mean query ms | Encoding seconds | Peak RSS MB |
| ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 30 | 30 | 60 / 16 | 30.0 (100.0%) | `full_multimodal` | 0.000 (1 seed) | 0.167 (1 seed) | 0.333 (1 seed) | 0.120 (1 seed) | 0.000 (1 seed) | 292.199 (1 seed) | 126.7 | 233.5 |
| 30 | 30 | 60 / 16 | 30.0 (100.0%) | `partial_sql_40` | 0.000 (1 seed) | 0.167 (1 seed) | 0.333 (1 seed) | 0.120 (1 seed) | 0.000 (1 seed) | 293.171 (1 seed) | 126.7 | 233.5 |
| 30 | 30 | 60 / 16 | 30.0 (100.0%) | `partial_sql_40_plus_graph` | 0.000 (1 seed) | 0.167 (1 seed) | 0.333 (1 seed) | 0.120 (1 seed) | 0.000 (1 seed) | 280.545 (1 seed) | 126.7 | 233.5 |
| 30 | 30 | 60 / 16 | 30.0 (100.0%) | `graph_only` | 0.000 (1 seed) | 0.167 (1 seed) | 0.333 (1 seed) | 0.120 (1 seed) | 0.000 (1 seed) | 259.359 (1 seed) | 126.7 | 233.5 |
| 30 | 30 | 60 / 16 | 30.0 (100.0%) | `text_only` | 0.000 (1 seed) | 0.167 (1 seed) | 0.333 (1 seed) | 0.120 (1 seed) | 0.000 (1 seed) | 261.031 (1 seed) | 126.7 | 233.5 |

## Paired changes from the smallest checkpoint

Intervals are paired bootstrap 95% confidence intervals across matched seeds. A single seed does not provide an interval or a significance test. Query-level scores are also retained in `summary.json`.

| Stored episode records | Cue condition | Metric | Mean delta | Bootstrap 95% CI | Paired t p |
| ---: | --- | --- | ---: | ---: | ---: |

Proxy capacity results are not included in this report. This run encodes episodes and performs cue retrieval with the full `MultiModalMemory` implementation.
