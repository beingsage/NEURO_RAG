# Full-Model Capacity Scaling

- Run ID: `20261002T162917_694998Z`
- Git SHA: `10c03ed`
- Seeds: `[0, 1, 2]`
- Model path: `full_multimodal_memory_exact`
- Preset: `fast`
- Query sample size per checkpoint and seed: `32`
- Text enabled: `True`
- Synthetic corpus: `diverse_entities`

## Retrieval and resource results

Single-answer Recall@K is the fraction of sampled queries whose target engram appears in the first K ranked stored engrams. MRR uses the target engram rank. Candidate ranking uses Jaccard overlap between CA3 activity after cue retrieval and every current CA3 engram. Episode records retain each input episode and its provenance; unique engrams are the neural candidate memories after familiarity-based merging. Spike traces are disabled to keep per-episode storage lightweight.

Retrieval table entries are mean ± sample standard deviation across seeds. Paired bootstrap intervals and paired t-tests use seed-level results; with three seeds, treat these inferential statistics as exploratory. Per-query values are preserved in `summary.json`.

| Stored records | Distinct inputs | Graph entities / relations | Engrams / unique CA3 patterns (% records) | Mean assembly size | Cue condition | Top-1 / R@1 | Recall@5 | Recall@10 | MRR | Target Jaccard | Retrieved active neurons | Mean query ms | Encoding seconds | Peak RSS MB |
| ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 100 | 198 / 16 | 21.0 / 15.7 (21.0%) | 4.6 | `full_multimodal` | 0.750 ± 0.054 | 0.823 ± 0.048 | 0.896 ± 0.018 | 0.799 ± 0.041 | 0.778 ± 0.098 | 16.667 ± 2.082 | 207.731 ± 18.792 | 23.2 | 263.1 |
| 100 | 100 | 198 / 16 | 21.0 / 15.7 (21.0%) | 4.6 | `partial_sql_40` | 0.750 ± 0.054 | 0.823 ± 0.048 | 0.896 ± 0.018 | 0.800 ± 0.041 | 0.754 ± 0.082 | 16.219 ± 2.003 | 204.224 ± 18.659 | 23.2 | 263.1 |
| 100 | 100 | 198 / 16 | 21.0 / 15.7 (21.0%) | 4.6 | `partial_sql_40_plus_graph` | 0.750 ± 0.054 | 0.823 ± 0.048 | 0.896 ± 0.018 | 0.799 ± 0.041 | 0.772 ± 0.096 | 16.552 ± 2.121 | 207.174 ± 20.060 | 23.2 | 263.1 |
| 100 | 100 | 198 / 16 | 21.0 / 15.7 (21.0%) | 4.6 | `graph_only` | 0.583 ± 0.100 | 0.812 ± 0.054 | 0.917 ± 0.018 | 0.706 ± 0.072 | 0.522 ± 0.095 | 13.281 ± 2.531 | 190.075 ± 17.723 | 23.2 | 263.1 |
| 100 | 100 | 198 / 16 | 21.0 / 15.7 (21.0%) | 4.6 | `text_only` | 0.750 ± 0.054 | 0.823 ± 0.048 | 0.896 ± 0.018 | 0.799 ± 0.041 | 0.778 ± 0.098 | 16.667 ± 2.082 | 205.676 ± 19.854 | 23.2 | 263.1 |
| 500 | 500 | 908 / 16 | 21.0 / 15.7 (4.2%) | 4.6 | `full_multimodal` | 0.958 ± 0.018 | 0.969 ± 0.000 | 0.979 ± 0.018 | 0.966 ± 0.008 | 0.920 ± 0.051 | 17.000 ± 2.000 | 214.348 ± 16.177 | 154.3 | 263.1 |
| 500 | 500 | 908 / 16 | 21.0 / 15.7 (4.2%) | 4.6 | `partial_sql_40` | 0.958 ± 0.018 | 0.969 ± 0.000 | 0.979 ± 0.018 | 0.966 ± 0.008 | 0.913 ± 0.048 | 16.906 ± 1.955 | 212.872 ± 16.761 | 154.3 | 263.1 |
| 500 | 500 | 908 / 16 | 21.0 / 15.7 (4.2%) | 4.6 | `partial_sql_40_plus_graph` | 0.958 ± 0.018 | 0.969 ± 0.000 | 0.979 ± 0.018 | 0.966 ± 0.008 | 0.920 ± 0.051 | 17.000 ± 2.000 | 213.810 ± 17.770 | 154.3 | 263.1 |
| 500 | 500 | 908 / 16 | 21.0 / 15.7 (4.2%) | 4.6 | `graph_only` | 0.938 ± 0.000 | 0.969 ± 0.000 | 0.979 ± 0.018 | 0.955 ± 0.001 | 0.843 ± 0.010 | 16.271 ± 2.115 | 208.473 ± 15.256 | 154.3 | 263.1 |
| 500 | 500 | 908 / 16 | 21.0 / 15.7 (4.2%) | 4.6 | `text_only` | 0.958 ± 0.018 | 0.969 ± 0.000 | 0.979 ± 0.018 | 0.966 ± 0.008 | 0.920 ± 0.051 | 17.000 ± 2.000 | 212.810 ± 16.741 | 154.3 | 263.1 |
| 1000 | 1000 | 1680 / 16 | 21.0 / 15.7 (2.1%) | 4.6 | `full_multimodal` | 0.969 ± 0.000 | 0.979 ± 0.018 | 0.990 ± 0.018 | 0.973 ± 0.003 | 0.928 ± 0.053 | 17.000 ± 2.000 | 218.922 ± 19.822 | 319.9 | 263.1 |
| 1000 | 1000 | 1680 / 16 | 21.0 / 15.7 (2.1%) | 4.6 | `partial_sql_40` | 0.969 ± 0.000 | 0.979 ± 0.018 | 0.990 ± 0.018 | 0.973 ± 0.003 | 0.928 ± 0.053 | 17.000 ± 2.000 | 218.504 ± 19.583 | 319.9 | 263.1 |
| 1000 | 1000 | 1680 / 16 | 21.0 / 15.7 (2.1%) | 4.6 | `partial_sql_40_plus_graph` | 0.969 ± 0.000 | 0.979 ± 0.018 | 0.990 ± 0.018 | 0.973 ± 0.003 | 0.928 ± 0.053 | 17.000 ± 2.000 | 217.400 ± 19.795 | 319.9 | 263.1 |
| 1000 | 1000 | 1680 / 16 | 21.0 / 15.7 (2.1%) | 4.6 | `graph_only` | 0.948 ± 0.018 | 0.979 ± 0.018 | 0.990 ± 0.018 | 0.963 ± 0.012 | 0.850 ± 0.033 | 16.365 ± 2.081 | 212.518 ± 19.369 | 319.9 | 263.1 |
| 1000 | 1000 | 1680 / 16 | 21.0 / 15.7 (2.1%) | 4.6 | `text_only` | 0.969 ± 0.000 | 0.979 ± 0.018 | 0.990 ± 0.018 | 0.973 ± 0.003 | 0.928 ± 0.053 | 17.000 ± 2.000 | 215.604 ± 19.397 | 319.9 | 263.1 |

## Paired changes from the smallest checkpoint

Intervals are paired bootstrap 95% confidence intervals across matched seeds. A single seed does not provide an interval or a significance test. Query-level scores are also retained in `summary.json`.

| Stored episode records | Cue condition | Metric | Mean delta | Bootstrap 95% CI | Paired t p |
| ---: | --- | --- | ---: | ---: | ---: |
| 500 | `full_multimodal` | `recall_at_1` | 0.208 | [0.156, 0.250] | 0.01705 |
| 500 | `full_multimodal` | `recall_at_5` | 0.146 | [0.094, 0.188] | 0.03391 |
| 500 | `full_multimodal` | `mrr` | 0.166 | [0.125, 0.203] | 0.01814 |
| 500 | `partial_sql_40` | `recall_at_1` | 0.208 | [0.156, 0.250] | 0.01705 |
| 500 | `partial_sql_40` | `recall_at_5` | 0.146 | [0.094, 0.188] | 0.03391 |
| 500 | `partial_sql_40` | `mrr` | 0.166 | [0.125, 0.202] | 0.01772 |
| 500 | `partial_sql_40_plus_graph` | `recall_at_1` | 0.208 | [0.156, 0.250] | 0.01705 |
| 500 | `partial_sql_40_plus_graph` | `recall_at_5` | 0.146 | [0.094, 0.188] | 0.03391 |
| 500 | `partial_sql_40_plus_graph` | `mrr` | 0.166 | [0.125, 0.203] | 0.01814 |
| 500 | `graph_only` | `recall_at_1` | 0.354 | [0.281, 0.469] | 0.02578 |
| 500 | `graph_only` | `recall_at_5` | 0.156 | [0.125, 0.219] | 0.03775 |
| 500 | `graph_only` | `mrr` | 0.250 | [0.200, 0.331] | 0.02589 |
| 500 | `text_only` | `recall_at_1` | 0.208 | [0.156, 0.250] | 0.01705 |
| 500 | `text_only` | `recall_at_5` | 0.146 | [0.094, 0.188] | 0.03391 |
| 500 | `text_only` | `mrr` | 0.166 | [0.125, 0.203] | 0.01814 |
| 1,000 | `full_multimodal` | `recall_at_1` | 0.219 | [0.156, 0.250] | 0.0198 |
| 1,000 | `full_multimodal` | `recall_at_5` | 0.156 | [0.094, 0.188] | 0.03775 |
| 1,000 | `full_multimodal` | `mrr` | 0.174 | [0.126, 0.205] | 0.01898 |
| 1,000 | `partial_sql_40` | `recall_at_1` | 0.219 | [0.156, 0.250] | 0.0198 |
| 1,000 | `partial_sql_40` | `recall_at_5` | 0.156 | [0.094, 0.188] | 0.03775 |
| 1,000 | `partial_sql_40` | `mrr` | 0.174 | [0.126, 0.203] | 0.01868 |
| 1,000 | `partial_sql_40_plus_graph` | `recall_at_1` | 0.219 | [0.156, 0.250] | 0.0198 |
| 1,000 | `partial_sql_40_plus_graph` | `recall_at_5` | 0.156 | [0.094, 0.188] | 0.03775 |
| 1,000 | `partial_sql_40_plus_graph` | `mrr` | 0.174 | [0.126, 0.205] | 0.01898 |
| 1,000 | `graph_only` | `recall_at_1` | 0.365 | [0.312, 0.469] | 0.0198 |
| 1,000 | `graph_only` | `recall_at_5` | 0.167 | [0.125, 0.219] | 0.02627 |
| 1,000 | `graph_only` | `mrr` | 0.257 | [0.219, 0.332] | 0.02062 |
| 1,000 | `text_only` | `recall_at_1` | 0.219 | [0.156, 0.250] | 0.0198 |
| 1,000 | `text_only` | `recall_at_5` | 0.156 | [0.094, 0.188] | 0.03775 |
| 1,000 | `text_only` | `mrr` | 0.174 | [0.126, 0.205] | 0.01898 |

Proxy capacity results are not included in this report. This run encodes episodes and performs cue retrieval with the full `MultiModalMemory` implementation.
CA3 capacity-only mode disables CA1 relation-head training because this report measures CA3 assemblies; CA3 encoding, STDP, familiarity merging, and cue retrieval stay on the exact model path.
