# Full-Model Capacity Scaling

- Run ID: `20261003T153801_654588Z`
- Git SHA: `10c03ed`
- Seeds: `[0, 1, 2]`
- Model path: `full_multimodal_memory_exact`
- Preset: `fast`
- Query sample size per checkpoint and seed: `32`
- Text enabled: `True`
- Synthetic corpus: `diverse_entities`

## Retrieval and resource results

Single-answer Recall@K is the fraction of sampled queries whose target engram appears in the first K ranked stored engrams. Since each query has one target, Precision@K is Recall@K/K. MRR uses the target engram rank. Candidate ranking uses Jaccard overlap between CA3 activity after cue retrieval and every current CA3 engram. Episode records retain each input episode and its provenance; unique engrams are the neural candidate memories after familiarity-based merging. Spike traces are disabled to keep per-episode storage lightweight.

Retrieval table entries are mean ± sample standard deviation across seeds. Paired bootstrap intervals and paired t-tests use seed-level results; with three seeds, treat these inferential statistics as exploratory. Per-query values are preserved in `summary.json`.

| Stored records | Distinct inputs | Graph entities / relations | Engrams / unique CA3 patterns (% records) | Mean assembly size | Cue condition | Top-1 / R@1 / P@1 | R@5 | P@5 | R@10 | P@10 | MRR | Target Jaccard | Retrieved active neurons | Mean query ms | Encoding seconds | Peak RSS MB |
| ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 100 | 198 / 16 | 100.0 / 81.7 (100.0%) | 3.8 | `full_multimodal` | 0.583 ± 0.036 / 0.583 ± 0.036 | 0.771 ± 0.048 | 0.154 ± 0.010 | 0.802 ± 0.018 | 0.080 ± 0.002 | 0.672 ± 0.037 | 0.577 ± 0.010 | 6.688 ± 0.585 | 629.450 ± 13.852 | 76.2 | 180.5 |
| 100 | 100 | 198 / 16 | 100.0 / 81.7 (100.0%) | 3.8 | `partial_sql_40` | 0.062 ± 0.031 / 0.062 ± 0.031 | 0.135 ± 0.095 | 0.027 ± 0.019 | 0.271 ± 0.065 | 0.027 ± 0.007 | 0.127 ± 0.045 | 0.073 ± 0.019 | 2.021 ± 0.366 | 623.440 ± 21.458 | 76.2 | 180.5 |
| 100 | 100 | 198 / 16 | 100.0 / 81.7 (100.0%) | 3.8 | `partial_sql_40_plus_graph` | 0.083 ± 0.048 / 0.083 ± 0.048 | 0.208 ± 0.095 | 0.042 ± 0.019 | 0.323 ± 0.100 | 0.032 ± 0.010 | 0.160 ± 0.063 | 0.099 ± 0.006 | 2.573 ± 0.362 | 620.563 ± 20.323 | 76.2 | 180.5 |
| 100 | 100 | 198 / 16 | 100.0 / 81.7 (100.0%) | 3.8 | `graph_only` | 0.052 ± 0.036 / 0.052 ± 0.036 | 0.156 ± 0.136 | 0.031 ± 0.027 | 0.250 ± 0.136 | 0.025 ± 0.014 | 0.124 ± 0.072 | 0.040 ± 0.037 | 1.969 ± 0.375 | 618.717 ± 19.548 | 76.2 | 180.5 |
| 100 | 100 | 198 / 16 | 100.0 / 81.7 (100.0%) | 3.8 | `text_only` | 0.073 ± 0.065 / 0.073 ± 0.065 | 0.167 ± 0.095 | 0.033 ± 0.019 | 0.240 ± 0.072 | 0.024 ± 0.007 | 0.135 ± 0.068 | 0.131 ± 0.025 | 6.073 ± 0.776 | 633.233 ± 23.351 | 76.2 | 180.5 |
| 500 | 500 | 908 / 16 | 402.3 / 383.7 (80.5%) | 9.8 | `full_multimodal` | 0.812 ± 0.054 / 0.812 ± 0.054 | 0.885 ± 0.018 | 0.177 ± 0.004 | 0.906 ± 0.000 | 0.091 ± 0.000 | 0.848 ± 0.030 | 0.598 ± 0.011 | 13.802 ± 0.804 | 695.769 ± 85.173 | 477.6 | 181.7 |
| 500 | 500 | 908 / 16 | 402.3 / 383.7 (80.5%) | 9.8 | `partial_sql_40` | 0.010 ± 0.018 / 0.010 ± 0.018 | 0.052 ± 0.018 | 0.010 ± 0.004 | 0.094 ± 0.031 | 0.009 ± 0.003 | 0.041 ± 0.007 | 0.067 ± 0.015 | 5.260 ± 1.561 | 688.796 ± 82.799 | 477.6 | 181.7 |
| 500 | 500 | 908 / 16 | 402.3 / 383.7 (80.5%) | 9.8 | `partial_sql_40_plus_graph` | 0.021 ± 0.036 / 0.021 ± 0.036 | 0.083 ± 0.079 | 0.017 ± 0.016 | 0.156 ± 0.083 | 0.016 ± 0.008 | 0.069 ± 0.041 | 0.094 ± 0.015 | 6.000 ± 1.547 | 689.238 ± 91.423 | 477.6 | 181.7 |
| 500 | 500 | 908 / 16 | 402.3 / 383.7 (80.5%) | 9.8 | `graph_only` | 0.021 ± 0.036 / 0.021 ± 0.036 | 0.042 ± 0.048 | 0.008 ± 0.010 | 0.062 ± 0.062 | 0.006 ± 0.006 | 0.045 ± 0.038 | 0.047 ± 0.020 | 3.573 ± 0.888 | 680.716 ± 85.123 | 477.6 | 181.7 |
| 500 | 500 | 908 / 16 | 402.3 / 383.7 (80.5%) | 9.8 | `text_only` | 0.042 ± 0.036 / 0.042 ± 0.036 | 0.083 ± 0.036 | 0.017 ± 0.007 | 0.240 ± 0.110 | 0.024 ± 0.011 | 0.089 ± 0.032 | 0.159 ± 0.024 | 12.688 ± 0.882 | 691.017 ± 82.640 | 477.6 | 181.7 |

## Paired changes from the smallest checkpoint

Intervals are paired bootstrap 95% confidence intervals across matched seeds. A single seed does not provide an interval or a significance test. Query-level scores are also retained in `summary.json`.

| Stored episode records | Cue condition | Metric | Mean delta | Bootstrap 95% CI | Paired t p |
| ---: | --- | --- | ---: | ---: | ---: |
| 500 | `full_multimodal` | `recall_at_1` | 0.229 | [0.156, 0.312] | 0.03709 |
| 500 | `full_multimodal` | `recall_at_5` | 0.115 | [0.062, 0.188] | 0.09274 |
| 500 | `full_multimodal` | `mrr` | 0.176 | [0.109, 0.230] | 0.03818 |
| 500 | `partial_sql_40` | `recall_at_1` | -0.052 | [-0.062, -0.031] | 0.03775 |
| 500 | `partial_sql_40` | `recall_at_5` | -0.083 | [-0.156, 0.000] | 0.2079 |
| 500 | `partial_sql_40` | `mrr` | -0.086 | [-0.122, -0.037] | 0.076 |
| 500 | `partial_sql_40_plus_graph` | `recall_at_1` | -0.062 | [-0.125, -0.031] | 0.1835 |
| 500 | `partial_sql_40_plus_graph` | `recall_at_5` | -0.125 | [-0.312, -0.031] | 0.314 |
| 500 | `partial_sql_40_plus_graph` | `mrr` | -0.091 | [-0.190, -0.040] | 0.2079 |
| 500 | `graph_only` | `recall_at_1` | -0.031 | [-0.031, -0.031] | 0 |
| 500 | `graph_only` | `recall_at_5` | -0.115 | [-0.219, -0.062] | 0.1588 |
| 500 | `graph_only` | `mrr` | -0.079 | [-0.118, -0.058] | 0.05698 |
| 500 | `text_only` | `recall_at_1` | -0.031 | [-0.094, 0.062] | 0.5799 |
| 500 | `text_only` | `recall_at_5` | -0.083 | [-0.125, 0.000] | 0.1835 |
| 500 | `text_only` | `mrr` | -0.046 | [-0.109, 0.031] | 0.3804 |

Proxy capacity results are not included in this report. This run encodes episodes and performs cue retrieval with the full `MultiModalMemory` implementation.
CA3 capacity-only mode disables CA1 relation-head training because this report measures CA3 assemblies; CA3 encoding, STDP, familiarity merging, and cue retrieval stay on the exact model path.
