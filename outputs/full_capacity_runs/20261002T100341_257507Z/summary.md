# Full-Model Capacity Scaling

- Run ID: `20261002T100341_257507Z`
- Git SHA: `10c03ed`
- Seeds: `[0, 1, 2]`
- Model path: `full_multimodal_memory_exact`
- Preset: `fast`
- Query sample size per checkpoint and seed: `32`
- Text enabled: `True`

## Retrieval and resource results

Single-answer Recall@K is the fraction of sampled queries whose target engram appears in the first K ranked stored engrams. MRR uses the target engram rank. Candidate ranking uses Jaccard overlap between CA3 activity after cue retrieval and every current CA3 engram. Episode records retain each input episode and its provenance; unique engrams are the neural candidate memories after familiarity-based merging. Spike traces are disabled to keep per-episode storage lightweight.

Retrieval table entries are mean ± sample standard deviation across seeds. Paired bootstrap intervals and paired t-tests use seed-level results; with three seeds, treat these inferential statistics as exploratory. Per-query values are preserved in `summary.json`.

| Stored episode records | Unique engrams (% of records) | Cue condition | Top-1 / R@1 | Recall@5 | Recall@10 | MRR | Target Jaccard | Mean query ms | Encoding seconds | Peak RSS MB |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 34.0 (34.0%) | `full_multimodal` | 0.635 ± 0.148 | 0.698 ± 0.118 | 0.750 ± 0.136 | 0.679 ± 0.130 | 0.667 ± 0.118 | 156.227 ± 20.630 | 72.3 | 275.1 |
| 100 | 34.0 (34.0%) | `graph_only` | 0.635 ± 0.148 | 0.698 ± 0.118 | 0.750 ± 0.136 | 0.679 ± 0.130 | 0.661 ± 0.127 | 152.362 ± 20.810 | 72.3 | 275.1 |
| 100 | 34.0 (34.0%) | `partial_sql_40` | 0.635 ± 0.148 | 0.698 ± 0.118 | 0.750 ± 0.136 | 0.679 ± 0.130 | 0.667 ± 0.118 | 154.385 ± 19.489 | 72.3 | 275.1 |
| 100 | 34.0 (34.0%) | `partial_sql_40_plus_graph` | 0.635 ± 0.148 | 0.698 ± 0.118 | 0.750 ± 0.136 | 0.679 ± 0.130 | 0.667 ± 0.118 | 154.361 ± 20.816 | 72.3 | 275.1 |
| 100 | 34.0 (34.0%) | `text_only` | 0.635 ± 0.148 | 0.698 ± 0.118 | 0.750 ± 0.136 | 0.679 ± 0.130 | 0.667 ± 0.118 | 153.659 ± 19.531 | 72.3 | 275.1 |
| 500 | 34.0 (6.8%) | `full_multimodal` | 0.938 ± 0.031 | 0.938 ± 0.031 | 0.958 ± 0.036 | 0.942 ± 0.029 | 0.938 ± 0.031 | 158.767 ± 25.444 | 373.3 | 275.1 |
| 500 | 34.0 (6.8%) | `graph_only` | 0.938 ± 0.031 | 0.938 ± 0.031 | 0.958 ± 0.036 | 0.942 ± 0.029 | 0.938 ± 0.031 | 158.442 ± 27.148 | 373.3 | 275.1 |
| 500 | 34.0 (6.8%) | `partial_sql_40` | 0.938 ± 0.031 | 0.938 ± 0.031 | 0.958 ± 0.036 | 0.942 ± 0.029 | 0.938 ± 0.031 | 159.537 ± 27.740 | 373.3 | 275.1 |
| 500 | 34.0 (6.8%) | `partial_sql_40_plus_graph` | 0.938 ± 0.031 | 0.938 ± 0.031 | 0.958 ± 0.036 | 0.942 ± 0.029 | 0.938 ± 0.031 | 159.763 ± 27.320 | 373.3 | 275.1 |
| 500 | 34.0 (6.8%) | `text_only` | 0.927 ± 0.018 | 0.927 ± 0.018 | 0.948 ± 0.018 | 0.932 ± 0.016 | 0.927 ± 0.018 | 156.921 ± 26.138 | 373.3 | 275.1 |
| 1000 | 34.0 (3.4%) | `full_multimodal` | 0.958 ± 0.018 | 0.958 ± 0.018 | 0.969 ± 0.000 | 0.961 ± 0.017 | 0.958 ± 0.018 | 152.723 ± 12.964 | 709.6 | 275.1 |
| 1000 | 34.0 (3.4%) | `graph_only` | 0.958 ± 0.018 | 0.958 ± 0.018 | 0.969 ± 0.000 | 0.961 ± 0.017 | 0.958 ± 0.018 | 152.220 ± 11.729 | 709.6 | 275.1 |
| 1000 | 34.0 (3.4%) | `partial_sql_40` | 0.958 ± 0.018 | 0.958 ± 0.018 | 0.969 ± 0.000 | 0.961 ± 0.017 | 0.958 ± 0.018 | 155.918 ± 10.465 | 709.6 | 275.1 |
| 1000 | 34.0 (3.4%) | `partial_sql_40_plus_graph` | 0.958 ± 0.018 | 0.958 ± 0.018 | 0.969 ± 0.000 | 0.961 ± 0.017 | 0.958 ± 0.018 | 153.231 ± 11.823 | 709.6 | 275.1 |
| 1000 | 34.0 (3.4%) | `text_only` | 0.948 ± 0.018 | 0.948 ± 0.018 | 0.958 ± 0.018 | 0.951 ± 0.017 | 0.948 ± 0.018 | 151.494 ± 12.803 | 709.6 | 275.1 |

## Paired changes from the smallest checkpoint

Intervals are paired bootstrap 95% confidence intervals across matched seeds. A single seed does not provide an interval or a significance test. Query-level scores are also retained in `summary.json`.

| Stored episode records | Cue condition | Metric | Mean delta | Bootstrap 95% CI | Paired t p |
| ---: | --- | --- | ---: | ---: | ---: |
| 500 | `full_multimodal` | `mrr` | 0.263 | [0.164, 0.382] | 0.05396 |
| 500 | `full_multimodal` | `recall_at_1` | 0.302 | [0.188, 0.438] | 0.05362 |
| 500 | `full_multimodal` | `recall_at_5` | 0.240 | [0.156, 0.344] | 0.04907 |
| 500 | `graph_only` | `mrr` | 0.263 | [0.164, 0.382] | 0.05396 |
| 500 | `graph_only` | `recall_at_1` | 0.302 | [0.188, 0.438] | 0.05362 |
| 500 | `graph_only` | `recall_at_5` | 0.240 | [0.156, 0.344] | 0.04907 |
| 500 | `partial_sql_40` | `mrr` | 0.263 | [0.164, 0.382] | 0.05396 |
| 500 | `partial_sql_40` | `recall_at_1` | 0.302 | [0.188, 0.438] | 0.05362 |
| 500 | `partial_sql_40` | `recall_at_5` | 0.240 | [0.156, 0.344] | 0.04907 |
| 500 | `partial_sql_40_plus_graph` | `mrr` | 0.263 | [0.164, 0.382] | 0.05396 |
| 500 | `partial_sql_40_plus_graph` | `recall_at_1` | 0.302 | [0.188, 0.438] | 0.05362 |
| 500 | `partial_sql_40_plus_graph` | `recall_at_5` | 0.240 | [0.156, 0.344] | 0.04907 |
| 500 | `text_only` | `mrr` | 0.253 | [0.164, 0.382] | 0.06176 |
| 500 | `text_only` | `recall_at_1` | 0.292 | [0.188, 0.438] | 0.06038 |
| 500 | `text_only` | `recall_at_5` | 0.229 | [0.156, 0.344] | 0.05849 |
| 1,000 | `full_multimodal` | `mrr` | 0.282 | [0.193, 0.410] | 0.05025 |
| 1,000 | `full_multimodal` | `recall_at_1` | 0.323 | [0.219, 0.469] | 0.05008 |
| 1,000 | `full_multimodal` | `recall_at_5` | 0.260 | [0.188, 0.375] | 0.04619 |
| 1,000 | `graph_only` | `mrr` | 0.282 | [0.193, 0.410] | 0.05025 |
| 1,000 | `graph_only` | `recall_at_1` | 0.323 | [0.219, 0.469] | 0.05008 |
| 1,000 | `graph_only` | `recall_at_5` | 0.260 | [0.188, 0.375] | 0.04619 |
| 1,000 | `partial_sql_40` | `mrr` | 0.282 | [0.193, 0.410] | 0.05025 |
| 1,000 | `partial_sql_40` | `recall_at_1` | 0.323 | [0.219, 0.469] | 0.05008 |
| 1,000 | `partial_sql_40` | `recall_at_5` | 0.260 | [0.188, 0.375] | 0.04619 |
| 1,000 | `partial_sql_40_plus_graph` | `mrr` | 0.282 | [0.193, 0.410] | 0.05025 |
| 1,000 | `partial_sql_40_plus_graph` | `recall_at_1` | 0.323 | [0.219, 0.469] | 0.05008 |
| 1,000 | `partial_sql_40_plus_graph` | `recall_at_5` | 0.260 | [0.188, 0.375] | 0.04619 |
| 1,000 | `text_only` | `mrr` | 0.272 | [0.193, 0.410] | 0.05932 |
| 1,000 | `text_only` | `recall_at_1` | 0.312 | [0.219, 0.469] | 0.05789 |
| 1,000 | `text_only` | `recall_at_5` | 0.250 | [0.188, 0.375] | 0.05719 |

Proxy capacity results are not included in this report. This run encodes episodes and performs cue retrieval with the full `MultiModalMemory` implementation.
