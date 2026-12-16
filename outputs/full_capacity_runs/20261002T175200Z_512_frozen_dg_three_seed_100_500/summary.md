# Full-Model Capacity Scaling

- Run ID: `20261002T175200Z_512_frozen_dg_three_seed_100_500`
- Git SHA: `10c03ed`
- Seeds: `[0, 1, 2]`
- Model path: `full_multimodal_memory_exact`
- Preset: `fast`
- Query sample size per checkpoint and seed: `8`
- Text enabled: `True`
- Synthetic corpus: `diverse_entities`

- Composite report sources: `/media/sagesujal/DEV1/bytes/research/outputs/full_capacity_runs/20261002T165320_631368Z; /media/sagesujal/DEV1/bytes/research/outputs/full_capacity_runs_512_frozen_dg_replication/20261002T171959_896596Z`

## Retrieval and resource results

Single-answer Recall@K is the fraction of sampled queries whose target engram appears in the first K ranked stored engrams. Since each query has one target, Precision@K is Recall@K/K. MRR uses the target engram rank. Candidate ranking uses Jaccard overlap between CA3 activity after cue retrieval and every current CA3 engram. Episode records retain each input episode and its provenance; unique engrams are the neural candidate memories after familiarity-based merging. Spike traces are disabled to keep per-episode storage lightweight.

Retrieval table entries are mean ± sample standard deviation across seeds. Paired bootstrap intervals and paired t-tests use seed-level results; with three seeds, treat these inferential statistics as exploratory. Per-query values are preserved in `summary.json`.

| Stored records | Distinct inputs | Graph entities / relations | Engrams / unique CA3 patterns (% records) | Mean assembly size | Cue condition | Top-1 / R@1 / P@1 | R@5 | P@5 | R@10 | P@10 | MRR | Target Jaccard | Retrieved active neurons | Mean query ms | Encoding seconds | Peak RSS MB |
| ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 100 | 198 / 16 | 100.0 / 81.7 (100.0%) | 3.8 | `full_multimodal` | 0.667 ± 0.072 / 0.667 ± 0.072 | 0.708 ± 0.072 | 0.142 ± 0.014 | 0.750 ± 0.000 | 0.075 ± 0.000 | 0.688 ± 0.062 | 0.578 ± 0.082 | 6.458 ± 0.144 | 1098.358 ± 884.655 | 110.9 | 263.1 |
| 100 | 100 | 198 / 16 | 100.0 / 81.7 (100.0%) | 3.8 | `partial_sql_40` | 0.083 ± 0.072 / 0.083 ± 0.072 | 0.208 ± 0.072 | 0.042 ± 0.014 | 0.208 ± 0.072 | 0.021 ± 0.007 | 0.148 ± 0.052 | 0.062 ± 0.010 | 1.708 ± 0.402 | 1045.869 ± 841.043 | 110.9 | 263.1 |
| 100 | 100 | 198 / 16 | 100.0 / 81.7 (100.0%) | 3.8 | `partial_sql_40_plus_graph` | 0.125 ± 0.000 / 0.125 ± 0.000 | 0.292 ± 0.072 | 0.058 ± 0.014 | 0.375 ± 0.125 | 0.037 ± 0.013 | 0.230 ± 0.054 | 0.110 ± 0.053 | 2.292 ± 0.505 | 1020.577 ± 786.496 | 110.9 | 263.1 |
| 100 | 100 | 198 / 16 | 100.0 / 81.7 (100.0%) | 3.8 | `graph_only` | 0.083 ± 0.072 / 0.083 ± 0.072 | 0.208 ± 0.072 | 0.042 ± 0.014 | 0.250 ± 0.000 | 0.025 ± 0.000 | 0.153 ± 0.027 | 0.064 ± 0.035 | 2.125 ± 0.944 | 1059.544 ± 852.608 | 110.9 | 263.1 |
| 100 | 100 | 198 / 16 | 100.0 / 81.7 (100.0%) | 3.8 | `text_only` | 0.167 ± 0.072 / 0.167 ± 0.072 | 0.250 ± 0.125 | 0.050 ± 0.025 | 0.292 ± 0.191 | 0.029 ± 0.019 | 0.231 ± 0.089 | 0.169 ± 0.067 | 5.750 ± 0.451 | 1104.138 ± 919.596 | 110.9 | 263.1 |
| 500 | 500 | 908 / 16 | 402.3 / 383.7 (80.5%) | 9.8 | `full_multimodal` | 0.750 ± 0.125 / 0.750 ± 0.125 | 0.875 ± 0.000 | 0.175 ± 0.000 | 0.875 ± 0.000 | 0.087 ± 0.000 | 0.787 ± 0.091 | 0.623 ± 0.061 | 14.375 ± 1.409 | 783.660 ± 297.213 | 578.5 | 263.1 |
| 500 | 500 | 908 / 16 | 402.3 / 383.7 (80.5%) | 9.8 | `partial_sql_40` | 0.000 ± 0.000 / 0.000 ± 0.000 | 0.125 ± 0.217 | 0.025 ± 0.043 | 0.125 ± 0.217 | 0.012 ± 0.022 | 0.051 ± 0.056 | 0.068 ± 0.046 | 5.250 ± 2.291 | 793.073 ± 321.044 | 578.5 | 263.1 |
| 500 | 500 | 908 / 16 | 402.3 / 383.7 (80.5%) | 9.8 | `partial_sql_40_plus_graph` | 0.000 ± 0.000 / 0.000 ± 0.000 | 0.125 ± 0.125 | 0.025 ± 0.025 | 0.125 ± 0.125 | 0.013 ± 0.013 | 0.057 ± 0.045 | 0.079 ± 0.032 | 5.833 ± 1.443 | 817.295 ± 328.692 | 578.5 | 263.1 |
| 500 | 500 | 908 / 16 | 402.3 / 383.7 (80.5%) | 9.8 | `graph_only` | 0.000 ± 0.000 / 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.083 ± 0.072 | 0.008 ± 0.007 | 0.019 ± 0.014 | 0.032 ± 0.023 | 3.750 ± 1.090 | 845.585 ± 297.800 | 578.5 | 263.1 |
| 500 | 500 | 908 / 16 | 402.3 / 383.7 (80.5%) | 9.8 | `text_only` | 0.083 ± 0.072 / 0.083 ± 0.072 | 0.083 ± 0.072 | 0.017 ± 0.014 | 0.208 ± 0.144 | 0.021 ± 0.014 | 0.119 ± 0.068 | 0.164 ± 0.037 | 13.042 ± 0.591 | 791.733 ± 319.320 | 578.5 | 263.1 |

## Paired changes from the smallest checkpoint

Intervals are paired bootstrap 95% confidence intervals across matched seeds. A single seed does not provide an interval or a significance test. Query-level scores are also retained in `summary.json`.

| Stored episode records | Cue condition | Metric | Mean delta | Bootstrap 95% CI | Paired t p |
| ---: | --- | --- | ---: | ---: | ---: |
| 500 | `full_multimodal` | `recall_at_1` | 0.083 | [0.000, 0.125] | 0.1835 |
| 500 | `full_multimodal` | `recall_at_5` | 0.167 | [0.125, 0.250] | 0.05719 |
| 500 | `full_multimodal` | `mrr` | 0.099 | [0.030, 0.149] | 0.108 |
| 500 | `partial_sql_40` | `recall_at_1` | -0.083 | [-0.125, 0.000] | 0.1835 |
| 500 | `partial_sql_40` | `recall_at_5` | -0.083 | [-0.250, 0.125] | 0.5286 |
| 500 | `partial_sql_40` | `mrr` | -0.097 | [-0.150, -0.069] | 0.06725 |
| 500 | `partial_sql_40_plus_graph` | `recall_at_1` | -0.125 | [-0.125, -0.125] | 0 |
| 500 | `partial_sql_40_plus_graph` | `recall_at_5` | -0.167 | [-0.375, 0.000] | 0.2697 |
| 500 | `partial_sql_40_plus_graph` | `mrr` | -0.173 | [-0.271, -0.077] | 0.09129 |
| 500 | `graph_only` | `recall_at_1` | -0.083 | [-0.125, 0.000] | 0.1835 |
| 500 | `graph_only` | `recall_at_5` | -0.208 | [-0.250, -0.125] | 0.03775 |
| 500 | `graph_only` | `mrr` | -0.134 | [-0.160, -0.091] | 0.02454 |
| 500 | `text_only` | `recall_at_1` | -0.083 | [-0.125, 0.000] | 0.1835 |
| 500 | `text_only` | `recall_at_5` | -0.167 | [-0.250, 0.000] | 0.1835 |
| 500 | `text_only` | `mrr` | -0.112 | [-0.164, -0.009] | 0.1617 |

Proxy capacity results are not included in this report. This run encodes episodes and performs cue retrieval with the full `MultiModalMemory` implementation.
CA3 capacity-only mode disables CA1 relation-head training because this report measures CA3 assemblies; CA3 encoding, STDP, familiarity merging, and cue retrieval stay on the exact model path.
