# Corrected episodic-memory evaluation

- Run: `20261223T084934_768366Z`
- Git revision: `2739c987654413805c3fe3b7b50c1a6c42e672c6`
- Seeds: `[0, 1]`
- Independent synthetic test candidates per seed: `4`
- Test source groups per seed: `2`
- Train / development / test are generated from distinct source namespaces and independent seeds.
- Each test group contains hard distractors sharing its source entity and relation.
- All methods use graph-only query cues, the same test episode IDs, and the same candidate count.
- The CA1 readout is trained on train episodes only; dev/test episodes are stored but withheld from CA1 supervision.
- Synthetic results are diagnostics, not external benchmark evidence.

## Matched retrieval results

| Condition | Recall@1 mean | Source-group hierarchical 95% CI | Across-seed 95% CI | Mean target margin | Mean rank | Mean latency (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `graph_only_ec` | 0.125 | [0.0, 0.375] | [0.0, 0.25] | -0.016 | 2.88 | 293.630 |
| `graph_cue_nearest_neighbor` | 1.000 | [1.0, 1.0] | [1.0, 1.0] | 0.269 | 1.00 | 0.092 |
| `graph_only_read_only_dg` | 0.042 | [0.0, 0.125] | [0.0, 0.08333333333333333] | -0.021 | 3.12 | 293.243 |
| `hebbian_associative_baseline` | 0.250 | [0.16666666666666666, 0.3333333333333333] | [0.25, 0.25] | -0.001 | 2.50 | 0.170 |
| `no_ca3_recurrence` | 0.333 | [0.25, 0.4583333333333333] | [0.25, 0.41666666666666663] | 0.000 | 2.25 | 74.821 |
| `hebbian_baseline_no_ca3_recurrence` | 0.250 | [0.20833333333333331, 0.29166666666666663] | [0.25, 0.25] | -0.001 | 2.50 | 0.238 |
| `count_preserving_timing_shuffle` | 0.250 | [0.125, 0.375] | [0.25, 0.25] | -0.008 | 2.50 | 366.464 |
| `hebbian_baseline_timing_shuffle` | 0.250 | [0.20833333333333331, 0.29166666666666663] | [0.25, 0.25] | -0.001 | 2.50 | 0.207 |
| `masked_graph_replay` | 0.125 | [0.0, 0.375] | [0.0, 0.25] | -0.016 | 2.88 | 294.984 |
| `hebbian_baseline_masked_graph_replay` | 0.250 | [0.16666666666666666, 0.3333333333333333] | [0.25, 0.25] | -0.001 | 2.50 | 0.157 |

Each seed selects between CA3 assembly Jaccard and CA1 reconstructed-feature cosine using development mean reciprocal rank only. The selected scoring mode is then frozen for the corresponding test evaluation and reused for the matched DG and ablation comparisons.

## Retrieval-stage diagnostics

| Condition | CA3 MRR | CA3 target margin | CA1 MRR | CA1 target margin | CA1 top-10 score spread |
|---|---:|---:|---:|---:|---:|
| `graph_only_ec` | 0.427 [0.3194444444444445, 0.6006944444444444] | -0.016 | 0.521 [0.3958333333333333, 0.6458333333333333] | -0.001 | 0.001235 |
| `graph_only_read_only_dg` | 0.365 [0.3194444444444445, 0.4131944444444444] | -0.021 | 0.458 [0.3611111111111111, 0.6006944444444444] | -0.001 | 0.001530 |
| `no_ca3_recurrence` | 0.583 [0.5208333333333333, 0.6631944444444444] | 0.000 | 0.521 [0.4409722222222222, 0.6006944444444444] | -0.000 | 0.001531 |
| `count_preserving_timing_shuffle` | 0.521 [0.4409722222222222, 0.6006944444444444] | -0.008 | 0.521 [0.4409722222222222, 0.6006944444444444] | -0.000 | 0.000864 |
| `masked_graph_replay` | 0.427 [0.3194444444444445, 0.6006944444444444] | -0.016 | 0.521 [0.3958333333333333, 0.6458333333333333] | -0.001 | 0.001295 |

## Cost and controls

Read-only DG retrieval is compared with EC-only retrieval on the same standard memory state; DG dictionary arrays are checked before and after the read-only condition. The timing-shuffle condition permutes relation delays and input-bridge axonal delays within pathway while preserving their value multisets and spike counts. The recurrence control sets CA3 recurrent scale to zero. The opt-in masked graph replay condition records its replay presentations and direct weight-update events.

| Condition | Storage / fit seconds | Replay presentations | Replay weight updates | Synaptic/associator parameter update events |
|---|---:|---:|---:|---:|
| `count_preserving_timing_shuffle` | 14.990 | 0 | 0 | 29762 |
| `hebbian_associative_baseline` | 0.026 | 0 | 0 | 25917 |
| `hebbian_baseline_masked_graph_replay` | 0.029 | 0 | 0 | 30857 |
| `hebbian_baseline_no_ca3_recurrence` | 0.043 | 0 | 0 | 25985 |
| `hebbian_baseline_timing_shuffle` | 0.031 | 0 | 0 | 25924 |
| `masked_graph_replay` | 21.651 | 8 | 36 | 28953 |
| `no_ca3_recurrence` | 4.853 | 0 | 0 | 6095 |
| `standard_ec_only` | 14.570 | 0 | 0 | 28932 |

The simple associative baseline is a one-shot Hebbian matrix with `8` full-episode writes per seed. It uses the same SQL/graph/text encoder features, candidate episode IDs, and graph-only query mask; each condition-specific baseline is scored against that condition's stored CA3 assemblies. The masked-replay baseline also receives the same additional graph-only cue presentation. These controls match encoded presentations and candidate sets, not simulator FLOPs or wall-clock compute.

## Reproducibility and interpretation

- Source SHA-256 values are in `manifest.json`; generated split SHA-256 values are in `summary.json`.
- Per-query rows, including source-group IDs and latency/operation counters, are in `per_query.jsonl`.
- `primary_comparison.png` and `interference.png` are generated from this run only.
- Query intervals resample queries; hierarchical intervals resample source groups within seed; seed intervals resample seed-level means.
- This run uses 2 seeds and synthetic source groups. Confidence intervals are exploratory; do not treat them as external generalization or proof of a timing/recurrent mechanism.
