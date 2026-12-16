# Full-Model Capacity Scaling

- Run ID: `20261002T091445_703809Z`
- Git SHA: `10c03ed`
- Seeds: `[0]`
- Model path: `full_multimodal_memory_exact`
- Preset: `fast`
- Query sample size per checkpoint and seed: `32`
- Text enabled: `True`

## Retrieval and resource results

Single-answer Recall@K is the fraction of sampled queries whose target engram appears in the first K ranked stored engrams. MRR uses the target engram rank. Candidate ranking uses Jaccard overlap between CA3 activity after cue retrieval and every current CA3 engram.

| Stored episodes | Cue condition | Top-1 / R@1 | Recall@5 | Recall@10 | MRR | Target Jaccard | Mean query ms | Encoding seconds | Peak RSS MB |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | `full_multimodal` | 0.750 ± 0.000 | 0.781 ± 0.000 | 0.844 ± 0.000 | 0.778 ± 0.000 | 0.750 ± 0.000 | 124.151 ± 0.000 | 38.4 | 275.1 |
| 100 | `partial_sql_40` | 0.750 ± 0.000 | 0.781 ± 0.000 | 0.844 ± 0.000 | 0.778 ± 0.000 | 0.750 ± 0.000 | 124.740 ± 0.000 | 38.4 | 275.1 |
| 100 | `partial_sql_40_plus_graph` | 0.750 ± 0.000 | 0.781 ± 0.000 | 0.844 ± 0.000 | 0.778 ± 0.000 | 0.750 ± 0.000 | 123.510 ± 0.000 | 38.4 | 275.1 |
| 100 | `graph_only` | 0.750 ± 0.000 | 0.781 ± 0.000 | 0.844 ± 0.000 | 0.778 ± 0.000 | 0.750 ± 0.000 | 122.521 ± 0.000 | 38.4 | 275.1 |
| 100 | `text_only` | 0.750 ± 0.000 | 0.781 ± 0.000 | 0.844 ± 0.000 | 0.778 ± 0.000 | 0.750 ± 0.000 | 121.436 ± 0.000 | 38.4 | 275.1 |
| 500 | `full_multimodal` | 0.938 ± 0.000 | 0.938 ± 0.000 | 0.938 ± 0.000 | 0.941 ± 0.000 | 0.938 ± 0.000 | 136.375 ± 0.000 | 266.4 | 275.1 |
| 500 | `partial_sql_40` | 0.938 ± 0.000 | 0.938 ± 0.000 | 0.938 ± 0.000 | 0.941 ± 0.000 | 0.938 ± 0.000 | 136.208 ± 0.000 | 266.4 | 275.1 |
| 500 | `partial_sql_40_plus_graph` | 0.938 ± 0.000 | 0.938 ± 0.000 | 0.938 ± 0.000 | 0.941 ± 0.000 | 0.938 ± 0.000 | 134.803 ± 0.000 | 266.4 | 275.1 |
| 500 | `graph_only` | 0.938 ± 0.000 | 0.938 ± 0.000 | 0.938 ± 0.000 | 0.941 ± 0.000 | 0.938 ± 0.000 | 136.006 ± 0.000 | 266.4 | 275.1 |
| 500 | `text_only` | 0.938 ± 0.000 | 0.938 ± 0.000 | 0.938 ± 0.000 | 0.941 ± 0.000 | 0.938 ± 0.000 | 134.578 ± 0.000 | 266.4 | 275.1 |
| 1,000 | `full_multimodal` | 0.969 ± 0.000 | 0.969 ± 0.000 | 0.969 ± 0.000 | 0.970 ± 0.000 | 0.969 ± 0.000 | 127.116 ± 0.000 | 559.7 | 275.1 |
| 1,000 | `partial_sql_40` | 0.969 ± 0.000 | 0.969 ± 0.000 | 0.969 ± 0.000 | 0.970 ± 0.000 | 0.969 ± 0.000 | 126.926 ± 0.000 | 559.7 | 275.1 |
| 1,000 | `partial_sql_40_plus_graph` | 0.969 ± 0.000 | 0.969 ± 0.000 | 0.969 ± 0.000 | 0.970 ± 0.000 | 0.969 ± 0.000 | 127.045 ± 0.000 | 559.7 | 275.1 |
| 1,000 | `graph_only` | 0.969 ± 0.000 | 0.969 ± 0.000 | 0.969 ± 0.000 | 0.970 ± 0.000 | 0.969 ± 0.000 | 125.949 ± 0.000 | 559.7 | 275.1 |
| 1,000 | `text_only` | 0.969 ± 0.000 | 0.969 ± 0.000 | 0.969 ± 0.000 | 0.970 ± 0.000 | 0.969 ± 0.000 | 126.952 ± 0.000 | 559.7 | 275.1 |

## Paired changes from the smallest checkpoint

Intervals are paired bootstrap 95% confidence intervals across matched seeds. Query-level scores are also retained in `summary.json`.

| Stored episodes | Cue condition | Metric | Mean delta | Bootstrap 95% CI | Paired t p |
| ---: | --- | --- | ---: | ---: | ---: |
| 500 | `full_multimodal` | `recall_at_1` | 0.188 | [0.188, 0.188] | n/a |
| 500 | `full_multimodal` | `recall_at_5` | 0.156 | [0.156, 0.156] | n/a |
| 500 | `full_multimodal` | `mrr` | 0.164 | [0.164, 0.164] | n/a |
| 500 | `partial_sql_40` | `recall_at_1` | 0.188 | [0.188, 0.188] | n/a |
| 500 | `partial_sql_40` | `recall_at_5` | 0.156 | [0.156, 0.156] | n/a |
| 500 | `partial_sql_40` | `mrr` | 0.164 | [0.164, 0.164] | n/a |
| 500 | `partial_sql_40_plus_graph` | `recall_at_1` | 0.188 | [0.188, 0.188] | n/a |
| 500 | `partial_sql_40_plus_graph` | `recall_at_5` | 0.156 | [0.156, 0.156] | n/a |
| 500 | `partial_sql_40_plus_graph` | `mrr` | 0.164 | [0.164, 0.164] | n/a |
| 500 | `graph_only` | `recall_at_1` | 0.188 | [0.188, 0.188] | n/a |
| 500 | `graph_only` | `recall_at_5` | 0.156 | [0.156, 0.156] | n/a |
| 500 | `graph_only` | `mrr` | 0.164 | [0.164, 0.164] | n/a |
| 500 | `text_only` | `recall_at_1` | 0.188 | [0.188, 0.188] | n/a |
| 500 | `text_only` | `recall_at_5` | 0.156 | [0.156, 0.156] | n/a |
| 500 | `text_only` | `mrr` | 0.164 | [0.164, 0.164] | n/a |
| 1,000 | `full_multimodal` | `recall_at_1` | 0.219 | [0.219, 0.219] | n/a |
| 1,000 | `full_multimodal` | `recall_at_5` | 0.188 | [0.188, 0.188] | n/a |
| 1,000 | `full_multimodal` | `mrr` | 0.193 | [0.193, 0.193] | n/a |
| 1,000 | `partial_sql_40` | `recall_at_1` | 0.219 | [0.219, 0.219] | n/a |
| 1,000 | `partial_sql_40` | `recall_at_5` | 0.188 | [0.188, 0.188] | n/a |
| 1,000 | `partial_sql_40` | `mrr` | 0.193 | [0.193, 0.193] | n/a |
| 1,000 | `partial_sql_40_plus_graph` | `recall_at_1` | 0.219 | [0.219, 0.219] | n/a |
| 1,000 | `partial_sql_40_plus_graph` | `recall_at_5` | 0.188 | [0.188, 0.188] | n/a |
| 1,000 | `partial_sql_40_plus_graph` | `mrr` | 0.193 | [0.193, 0.193] | n/a |
| 1,000 | `graph_only` | `recall_at_1` | 0.219 | [0.219, 0.219] | n/a |
| 1,000 | `graph_only` | `recall_at_5` | 0.188 | [0.188, 0.188] | n/a |
| 1,000 | `graph_only` | `mrr` | 0.193 | [0.193, 0.193] | n/a |
| 1,000 | `text_only` | `recall_at_1` | 0.219 | [0.219, 0.219] | n/a |
| 1,000 | `text_only` | `recall_at_5` | 0.188 | [0.188, 0.188] | n/a |
| 1,000 | `text_only` | `mrr` | 0.193 | [0.193, 0.193] | n/a |

Proxy capacity results are not included in this report. This run encodes episodes and performs cue retrieval with the full `MultiModalMemory` implementation.
