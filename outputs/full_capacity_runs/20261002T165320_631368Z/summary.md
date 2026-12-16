# Full-Model Capacity Scaling

- Run ID: `20261002T165320_631368Z`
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
| 100 | 100 | 199 / 16 | 100.0 / 84.0 (100.0%) | 4.5 | `full_multimodal` | 0.750 (1 seed) | 0.750 (1 seed) | 0.750 (1 seed) | 0.759 (1 seed) | 0.664 (1 seed) | 6.375 (1 seed) | 2119.100 (1 seed) | 183.1 | 263.1 |
| 100 | 100 | 199 / 16 | 100.0 / 84.0 (100.0%) | 4.5 | `partial_sql_40` | 0.000 (1 seed) | 0.125 (1 seed) | 0.125 (1 seed) | 0.088 (1 seed) | 0.056 (1 seed) | 1.250 (1 seed) | 2016.543 (1 seed) | 183.1 | 263.1 |
| 100 | 100 | 199 / 16 | 100.0 / 84.0 (100.0%) | 4.5 | `partial_sql_40_plus_graph` | 0.125 (1 seed) | 0.375 (1 seed) | 0.500 (1 seed) | 0.288 (1 seed) | 0.165 (1 seed) | 2.875 (1 seed) | 1928.031 (1 seed) | 183.1 | 263.1 |
| 100 | 100 | 199 / 16 | 100.0 / 84.0 (100.0%) | 4.5 | `graph_only` | 0.125 (1 seed) | 0.125 (1 seed) | 0.250 (1 seed) | 0.154 (1 seed) | 0.074 (1 seed) | 3.125 (1 seed) | 2043.385 (1 seed) | 183.1 | 263.1 |
| 100 | 100 | 199 / 16 | 100.0 / 84.0 (100.0%) | 4.5 | `text_only` | 0.125 (1 seed) | 0.250 (1 seed) | 0.250 (1 seed) | 0.203 (1 seed) | 0.116 (1 seed) | 6.125 (1 seed) | 2165.566 (1 seed) | 183.1 | 263.1 |
| 500 | 500 | 909 / 16 | 367.0 / 350.0 (73.4%) | 10.8 | `full_multimodal` | 0.875 (1 seed) | 0.875 (1 seed) | 0.875 (1 seed) | 0.876 (1 seed) | 0.680 (1 seed) | 16.000 (1 seed) | 1122.754 (1 seed) | 986.5 | 263.1 |
| 500 | 500 | 909 / 16 | 367.0 / 350.0 (73.4%) | 10.8 | `partial_sql_40` | 0.000 (1 seed) | 0.000 (1 seed) | 0.000 (1 seed) | 0.016 (1 seed) | 0.026 (1 seed) | 3.250 (1 seed) | 1160.633 (1 seed) | 986.5 | 263.1 |
| 500 | 500 | 909 / 16 | 367.0 / 350.0 (73.4%) | 10.8 | `partial_sql_40_plus_graph` | 0.000 (1 seed) | 0.000 (1 seed) | 0.000 (1 seed) | 0.017 (1 seed) | 0.063 (1 seed) | 5.000 (1 seed) | 1191.067 (1 seed) | 986.5 | 263.1 |
| 500 | 500 | 909 / 16 | 367.0 / 350.0 (73.4%) | 10.8 | `graph_only` | 0.000 (1 seed) | 0.000 (1 seed) | 0.000 (1 seed) | 0.005 (1 seed) | 0.005 (1 seed) | 2.500 (1 seed) | 1177.527 (1 seed) | 986.5 | 263.1 |
| 500 | 500 | 909 / 16 | 367.0 / 350.0 (73.4%) | 10.8 | `text_only` | 0.000 (1 seed) | 0.000 (1 seed) | 0.125 (1 seed) | 0.041 (1 seed) | 0.176 (1 seed) | 13.500 (1 seed) | 1157.008 (1 seed) | 986.5 | 263.1 |
| 1000 | 1000 | 1674 / 16 | 625.0 / 608.0 (62.5%) | 14.4 | `full_multimodal` | 0.875 (1 seed) | 0.875 (1 seed) | 0.875 (1 seed) | 0.885 (1 seed) | 0.569 (1 seed) | 17.125 (1 seed) | 637.643 (1 seed) | 1492.9 | 263.1 |
| 1000 | 1000 | 1674 / 16 | 625.0 / 608.0 (62.5%) | 14.4 | `partial_sql_40` | 0.000 (1 seed) | 0.000 (1 seed) | 0.000 (1 seed) | 0.009 (1 seed) | 0.056 (1 seed) | 6.125 (1 seed) | 629.274 (1 seed) | 1492.9 | 263.1 |
| 1000 | 1000 | 1674 / 16 | 625.0 / 608.0 (62.5%) | 14.4 | `partial_sql_40_plus_graph` | 0.000 (1 seed) | 0.125 (1 seed) | 0.375 (1 seed) | 0.096 (1 seed) | 0.144 (1 seed) | 8.125 (1 seed) | 621.086 (1 seed) | 1492.9 | 263.1 |
| 1000 | 1000 | 1674 / 16 | 625.0 / 608.0 (62.5%) | 14.4 | `graph_only` | 0.000 (1 seed) | 0.000 (1 seed) | 0.000 (1 seed) | 0.017 (1 seed) | 0.069 (1 seed) | 5.875 (1 seed) | 626.472 (1 seed) | 1492.9 | 263.1 |
| 1000 | 1000 | 1674 / 16 | 625.0 / 608.0 (62.5%) | 14.4 | `text_only` | 0.000 (1 seed) | 0.000 (1 seed) | 0.125 (1 seed) | 0.036 (1 seed) | 0.177 (1 seed) | 18.125 (1 seed) | 622.130 (1 seed) | 1492.9 | 263.1 |

## Paired changes from the smallest checkpoint

Intervals are paired bootstrap 95% confidence intervals across matched seeds. A single seed does not provide an interval or a significance test. Query-level scores are also retained in `summary.json`.

| Stored episode records | Cue condition | Metric | Mean delta | Bootstrap 95% CI | Paired t p |
| ---: | --- | --- | ---: | ---: | ---: |
| 500 | `full_multimodal` | `recall_at_1` | 0.125 | n/a | n/a |
| 500 | `full_multimodal` | `recall_at_5` | 0.125 | n/a | n/a |
| 500 | `full_multimodal` | `mrr` | 0.117 | n/a | n/a |
| 500 | `partial_sql_40` | `recall_at_1` | 0.000 | n/a | n/a |
| 500 | `partial_sql_40` | `recall_at_5` | -0.125 | n/a | n/a |
| 500 | `partial_sql_40` | `mrr` | -0.072 | n/a | n/a |
| 500 | `partial_sql_40_plus_graph` | `recall_at_1` | -0.125 | n/a | n/a |
| 500 | `partial_sql_40_plus_graph` | `recall_at_5` | -0.375 | n/a | n/a |
| 500 | `partial_sql_40_plus_graph` | `mrr` | -0.271 | n/a | n/a |
| 500 | `graph_only` | `recall_at_1` | -0.125 | n/a | n/a |
| 500 | `graph_only` | `recall_at_5` | -0.125 | n/a | n/a |
| 500 | `graph_only` | `mrr` | -0.149 | n/a | n/a |
| 500 | `text_only` | `recall_at_1` | -0.125 | n/a | n/a |
| 500 | `text_only` | `recall_at_5` | -0.250 | n/a | n/a |
| 500 | `text_only` | `mrr` | -0.162 | n/a | n/a |
| 1,000 | `full_multimodal` | `recall_at_1` | 0.125 | n/a | n/a |
| 1,000 | `full_multimodal` | `recall_at_5` | 0.125 | n/a | n/a |
| 1,000 | `full_multimodal` | `mrr` | 0.126 | n/a | n/a |
| 1,000 | `partial_sql_40` | `recall_at_1` | 0.000 | n/a | n/a |
| 1,000 | `partial_sql_40` | `recall_at_5` | -0.125 | n/a | n/a |
| 1,000 | `partial_sql_40` | `mrr` | -0.079 | n/a | n/a |
| 1,000 | `partial_sql_40_plus_graph` | `recall_at_1` | -0.125 | n/a | n/a |
| 1,000 | `partial_sql_40_plus_graph` | `recall_at_5` | -0.250 | n/a | n/a |
| 1,000 | `partial_sql_40_plus_graph` | `mrr` | -0.192 | n/a | n/a |
| 1,000 | `graph_only` | `recall_at_1` | -0.125 | n/a | n/a |
| 1,000 | `graph_only` | `recall_at_5` | -0.125 | n/a | n/a |
| 1,000 | `graph_only` | `mrr` | -0.137 | n/a | n/a |
| 1,000 | `text_only` | `recall_at_1` | -0.125 | n/a | n/a |
| 1,000 | `text_only` | `recall_at_5` | -0.250 | n/a | n/a |
| 1,000 | `text_only` | `mrr` | -0.167 | n/a | n/a |

Proxy capacity results are not included in this report. This run encodes episodes and performs cue retrieval with the full `MultiModalMemory` implementation.
CA3 capacity-only mode disables CA1 relation-head training because this report measures CA3 assemblies; CA3 encoding, STDP, familiarity merging, and cue retrieval stay on the exact model path.
