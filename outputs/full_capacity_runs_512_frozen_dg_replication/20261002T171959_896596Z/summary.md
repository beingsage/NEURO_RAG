# Full-Model Capacity Scaling

- Run ID: `20261002T171959_896596Z`
- Git SHA: `10c03ed`
- Seeds: `[1, 2]`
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
| 100 | 100 | 197 / 16 | 100.0 / 80.5 (100.0%) | 3.5 | `full_multimodal` | 0.625 ± 0.000 | 0.688 ± 0.088 | 0.750 ± 0.000 | 0.653 ± 0.014 | 0.535 ± 0.050 | 6.500 ± 0.177 | 587.987 ± 48.554 | 74.8 | 263.1 |
| 100 | 100 | 197 / 16 | 100.0 / 80.5 (100.0%) | 3.5 | `partial_sql_40` | 0.125 ± 0.000 | 0.250 ± 0.000 | 0.250 ± 0.000 | 0.178 ± 0.009 | 0.065 ± 0.012 | 1.938 ± 0.088 | 560.532 ± 37.337 | 74.8 | 263.1 |
| 100 | 100 | 197 / 16 | 100.0 / 80.5 (100.0%) | 3.5 | `partial_sql_40_plus_graph` | 0.125 ± 0.000 | 0.250 ± 0.000 | 0.312 ± 0.088 | 0.200 ± 0.026 | 0.082 ± 0.032 | 2.000 ± 0.000 | 566.850 ± 44.068 | 74.8 | 263.1 |
| 100 | 100 | 197 / 16 | 100.0 / 80.5 (100.0%) | 3.5 | `graph_only` | 0.062 ± 0.088 | 0.250 ± 0.000 | 0.250 ± 0.000 | 0.152 ± 0.038 | 0.058 ± 0.047 | 1.625 ± 0.530 | 567.624 ± 44.375 | 74.8 | 263.1 |
| 100 | 100 | 197 / 16 | 100.0 / 80.5 (100.0%) | 3.5 | `text_only` | 0.188 ± 0.088 | 0.250 ± 0.177 | 0.312 ± 0.265 | 0.244 ± 0.121 | 0.196 ± 0.069 | 5.562 ± 0.442 | 573.424 ± 37.031 | 74.8 | 263.1 |
| 500 | 500 | 908 / 16 | 420.0 / 400.5 (84.0%) | 9.3 | `full_multimodal` | 0.688 ± 0.088 | 0.875 ± 0.000 | 0.875 ± 0.000 | 0.743 ± 0.070 | 0.595 ± 0.050 | 13.562 ± 0.088 | 614.114 ± 64.763 | 374.4 | 263.1 |
| 500 | 500 | 908 / 16 | 420.0 / 400.5 (84.0%) | 9.3 | `partial_sql_40` | 0.000 ± 0.000 | 0.188 ± 0.265 | 0.188 ± 0.265 | 0.069 ± 0.066 | 0.089 ± 0.039 | 6.250 ± 2.121 | 609.293 ± 59.054 | 374.4 | 263.1 |
| 500 | 500 | 908 / 16 | 420.0 / 400.5 (84.0%) | 9.3 | `partial_sql_40_plus_graph` | 0.000 ± 0.000 | 0.188 ± 0.088 | 0.188 ± 0.088 | 0.077 ± 0.040 | 0.088 ± 0.040 | 6.250 ± 1.768 | 630.409 ± 80.739 | 374.4 | 263.1 |
| 500 | 500 | 908 / 16 | 420.0 / 400.5 (84.0%) | 9.3 | `graph_only` | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.125 ± 0.000 | 0.026 ± 0.010 | 0.045 ± 0.002 | 4.375 ± 0.177 | 679.614 ± 109.962 | 374.4 | 263.1 |
| 500 | 500 | 908 / 16 | 420.0 / 400.5 (84.0%) | 9.3 | `text_only` | 0.125 ± 0.000 | 0.125 ± 0.000 | 0.250 ± 0.177 | 0.158 ± 0.012 | 0.158 ± 0.051 | 12.812 ± 0.619 | 609.096 ± 61.578 | 374.4 | 263.1 |

## Paired changes from the smallest checkpoint

Intervals are paired bootstrap 95% confidence intervals across matched seeds. A single seed does not provide an interval or a significance test. Query-level scores are also retained in `summary.json`.

| Stored episode records | Cue condition | Metric | Mean delta | Bootstrap 95% CI | Paired t p |
| ---: | --- | --- | ---: | ---: | ---: |
| 500 | `full_multimodal` | `recall_at_1` | 0.062 | [0.000, 0.125] | 0.5 |
| 500 | `full_multimodal` | `recall_at_5` | 0.188 | [0.125, 0.250] | 0.2048 |
| 500 | `full_multimodal` | `mrr` | 0.090 | [0.030, 0.149] | 0.3718 |
| 500 | `partial_sql_40` | `recall_at_1` | -0.125 | [-0.125, -0.125] | 0 |
| 500 | `partial_sql_40` | `recall_at_5` | -0.062 | [-0.250, 0.125] | 0.7952 |
| 500 | `partial_sql_40` | `mrr` | -0.110 | [-0.150, -0.069] | 0.2255 |
| 500 | `partial_sql_40_plus_graph` | `recall_at_1` | -0.125 | [-0.125, -0.125] | 0 |
| 500 | `partial_sql_40_plus_graph` | `recall_at_5` | -0.062 | [-0.125, 0.000] | 0.5 |
| 500 | `partial_sql_40_plus_graph` | `mrr` | -0.123 | [-0.170, -0.077] | 0.2305 |
| 500 | `graph_only` | `recall_at_1` | -0.062 | [-0.125, 0.000] | 0.5 |
| 500 | `graph_only` | `recall_at_5` | -0.250 | [-0.250, -0.250] | 0 |
| 500 | `graph_only` | `mrr` | -0.126 | [-0.160, -0.091] | 0.17 |
| 500 | `text_only` | `recall_at_1` | -0.062 | [-0.125, 0.000] | 0.5 |
| 500 | `text_only` | `recall_at_5` | -0.125 | [-0.250, 0.000] | 0.5 |
| 500 | `text_only` | `mrr` | -0.087 | [-0.164, -0.009] | 0.4653 |

Proxy capacity results are not included in this report. This run encodes episodes and performs cue retrieval with the full `MultiModalMemory` implementation.
CA3 capacity-only mode disables CA1 relation-head training because this report measures CA3 assemblies; CA3 encoding, STDP, familiarity merging, and cue retrieval stay on the exact model path.
