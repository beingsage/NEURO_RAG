# Full-Model Capacity Scaling

- Run ID: `20261002T092857_614621Z`
- Git SHA: `10c03ed`
- Seeds: `[0, 1, 2]`
- Model path: `full_multimodal_memory_exact`
- Preset: `fast`
- Query sample size per checkpoint and seed: `32`
- Text enabled: `True`

## Retrieval and resource results

Single-answer Recall@K is the fraction of sampled queries whose target engram appears in the first K ranked stored engrams. MRR uses the target engram rank. Candidate ranking uses Jaccard overlap between CA3 activity after cue retrieval and every current CA3 engram. Stored episodes are input events; unique engrams are the model's candidate memories after familiarity-based merging.

| Stored episodes | Unique engrams (% of episodes) | Cue condition | Top-1 / R@1 | Recall@5 | Recall@10 | MRR | Target Jaccard | Mean query ms | Encoding seconds | Peak RSS MB |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 34.0 (34.0%) | `full_multimodal` | 0.635 ± 0.148 | 0.698 ± 0.118 | 0.750 ± 0.136 | 0.679 ± 0.130 | 0.667 ± 0.118 | 118.773 ± 4.707 | 40.7 | 275.1 |
| 100 | 34.0 (34.0%) | `partial_sql_40` | 0.635 ± 0.148 | 0.698 ± 0.118 | 0.750 ± 0.136 | 0.679 ± 0.130 | 0.667 ± 0.118 | 118.475 ± 5.593 | 40.7 | 275.1 |
| 100 | 34.0 (34.0%) | `partial_sql_40_plus_graph` | 0.635 ± 0.148 | 0.698 ± 0.118 | 0.750 ± 0.136 | 0.679 ± 0.130 | 0.667 ± 0.118 | 119.193 ± 4.776 | 40.7 | 275.1 |
| 100 | 34.0 (34.0%) | `graph_only` | 0.635 ± 0.148 | 0.698 ± 0.118 | 0.750 ± 0.136 | 0.679 ± 0.130 | 0.661 ± 0.127 | 117.192 ± 5.037 | 40.7 | 275.1 |
| 100 | 34.0 (34.0%) | `text_only` | 0.635 ± 0.148 | 0.698 ± 0.118 | 0.750 ± 0.136 | 0.679 ± 0.130 | 0.667 ± 0.118 | 117.283 ± 4.034 | 40.7 | 275.1 |
| 500 | 34.0 (6.8%) | `full_multimodal` | 0.938 ± 0.031 | 0.938 ± 0.031 | 0.958 ± 0.036 | 0.942 ± 0.029 | 0.938 ± 0.031 | 128.839 ± 13.217 | 258.3 | 275.1 |
| 500 | 34.0 (6.8%) | `partial_sql_40` | 0.938 ± 0.031 | 0.938 ± 0.031 | 0.958 ± 0.036 | 0.942 ± 0.029 | 0.938 ± 0.031 | 129.414 ± 14.161 | 258.3 | 275.1 |
| 500 | 34.0 (6.8%) | `partial_sql_40_plus_graph` | 0.938 ± 0.031 | 0.938 ± 0.031 | 0.958 ± 0.036 | 0.942 ± 0.029 | 0.938 ± 0.031 | 129.495 ± 14.835 | 258.3 | 275.1 |
| 500 | 34.0 (6.8%) | `graph_only` | 0.938 ± 0.031 | 0.938 ± 0.031 | 0.958 ± 0.036 | 0.942 ± 0.029 | 0.938 ± 0.031 | 128.700 ± 14.505 | 258.3 | 275.1 |
| 500 | 34.0 (6.8%) | `text_only` | 0.927 ± 0.018 | 0.927 ± 0.018 | 0.948 ± 0.018 | 0.932 ± 0.016 | 0.927 ± 0.018 | 126.754 ± 14.068 | 258.3 | 275.1 |
| 1,000 | 34.0 (3.4%) | `full_multimodal` | 0.958 ± 0.018 | 0.958 ± 0.018 | 0.969 ± 0.000 | 0.961 ± 0.017 | 0.958 ± 0.018 | 140.647 ± 41.150 | 543.6 | 275.1 |
| 1,000 | 34.0 (3.4%) | `partial_sql_40` | 0.958 ± 0.018 | 0.958 ± 0.018 | 0.969 ± 0.000 | 0.961 ± 0.017 | 0.958 ± 0.018 | 140.848 ± 41.732 | 543.6 | 275.1 |
| 1,000 | 34.0 (3.4%) | `partial_sql_40_plus_graph` | 0.958 ± 0.018 | 0.958 ± 0.018 | 0.969 ± 0.000 | 0.961 ± 0.017 | 0.958 ± 0.018 | 141.128 ± 41.918 | 543.6 | 275.1 |
| 1,000 | 34.0 (3.4%) | `graph_only` | 0.958 ± 0.018 | 0.958 ± 0.018 | 0.969 ± 0.000 | 0.961 ± 0.017 | 0.958 ± 0.018 | 140.739 ± 42.581 | 543.6 | 275.1 |
| 1,000 | 34.0 (3.4%) | `text_only` | 0.948 ± 0.018 | 0.948 ± 0.018 | 0.958 ± 0.018 | 0.951 ± 0.017 | 0.948 ± 0.018 | 140.985 ± 42.719 | 543.6 | 275.1 |

## Paired changes from the smallest checkpoint

Intervals are paired bootstrap 95% confidence intervals across matched seeds. A single seed does not provide an interval or a significance test. Query-level scores are also retained in `summary.json`.

| Stored episodes | Cue condition | Metric | Mean delta | Bootstrap 95% CI | Paired t p |
| ---: | --- | --- | ---: | ---: | ---: |
| 500 | `full_multimodal` | `recall_at_1` | 0.302 | [0.188, 0.438] | 0.05362 |
| 500 | `full_multimodal` | `recall_at_5` | 0.240 | [0.156, 0.344] | 0.04907 |
| 500 | `full_multimodal` | `mrr` | 0.263 | [0.164, 0.382] | 0.05396 |
| 500 | `partial_sql_40` | `recall_at_1` | 0.302 | [0.188, 0.438] | 0.05362 |
| 500 | `partial_sql_40` | `recall_at_5` | 0.240 | [0.156, 0.344] | 0.04907 |
| 500 | `partial_sql_40` | `mrr` | 0.263 | [0.164, 0.382] | 0.05396 |
| 500 | `partial_sql_40_plus_graph` | `recall_at_1` | 0.302 | [0.188, 0.438] | 0.05362 |
| 500 | `partial_sql_40_plus_graph` | `recall_at_5` | 0.240 | [0.156, 0.344] | 0.04907 |
| 500 | `partial_sql_40_plus_graph` | `mrr` | 0.263 | [0.164, 0.382] | 0.05396 |
| 500 | `graph_only` | `recall_at_1` | 0.302 | [0.188, 0.438] | 0.05362 |
| 500 | `graph_only` | `recall_at_5` | 0.240 | [0.156, 0.344] | 0.04907 |
| 500 | `graph_only` | `mrr` | 0.263 | [0.164, 0.382] | 0.05396 |
| 500 | `text_only` | `recall_at_1` | 0.292 | [0.188, 0.438] | 0.06038 |
| 500 | `text_only` | `recall_at_5` | 0.229 | [0.156, 0.344] | 0.05849 |
| 500 | `text_only` | `mrr` | 0.253 | [0.164, 0.382] | 0.06176 |
| 1,000 | `full_multimodal` | `recall_at_1` | 0.323 | [0.219, 0.469] | 0.05008 |
| 1,000 | `full_multimodal` | `recall_at_5` | 0.260 | [0.188, 0.375] | 0.04619 |
| 1,000 | `full_multimodal` | `mrr` | 0.282 | [0.193, 0.410] | 0.05025 |
| 1,000 | `partial_sql_40` | `recall_at_1` | 0.323 | [0.219, 0.469] | 0.05008 |
| 1,000 | `partial_sql_40` | `recall_at_5` | 0.260 | [0.188, 0.375] | 0.04619 |
| 1,000 | `partial_sql_40` | `mrr` | 0.282 | [0.193, 0.410] | 0.05025 |
| 1,000 | `partial_sql_40_plus_graph` | `recall_at_1` | 0.323 | [0.219, 0.469] | 0.05008 |
| 1,000 | `partial_sql_40_plus_graph` | `recall_at_5` | 0.260 | [0.188, 0.375] | 0.04619 |
| 1,000 | `partial_sql_40_plus_graph` | `mrr` | 0.282 | [0.193, 0.410] | 0.05025 |
| 1,000 | `graph_only` | `recall_at_1` | 0.323 | [0.219, 0.469] | 0.05008 |
| 1,000 | `graph_only` | `recall_at_5` | 0.260 | [0.188, 0.375] | 0.04619 |
| 1,000 | `graph_only` | `mrr` | 0.282 | [0.193, 0.410] | 0.05025 |
| 1,000 | `text_only` | `recall_at_1` | 0.312 | [0.219, 0.469] | 0.05789 |
| 1,000 | `text_only` | `recall_at_5` | 0.250 | [0.188, 0.375] | 0.05719 |
| 1,000 | `text_only` | `mrr` | 0.272 | [0.193, 0.410] | 0.05932 |

Proxy capacity results are not included in this report. This run encodes episodes and performs cue retrieval with the full `MultiModalMemory` implementation.
