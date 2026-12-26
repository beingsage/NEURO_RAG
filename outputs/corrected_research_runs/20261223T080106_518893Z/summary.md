# Corrected episodic-memory evaluation

- Run: `20261223T080106_518893Z`
- Git revision: `2739c987654413805c3fe3b7b50c1a6c42e672c6`
- Seeds: `[0, 1, 2]`
- Independent synthetic test candidates per seed: `96`
- Test source groups per seed: `12`
- Train / development / test are generated from distinct source namespaces and independent seeds.
- Each test group contains hard distractors sharing its source entity and relation.
- All methods use graph-only query cues, the same test episode IDs, and the same candidate count.
- The CA1 readout is trained on train episodes only; dev/test episodes are stored but withheld from CA1 supervision.
- Synthetic results are diagnostics, not external benchmark evidence.

## Matched retrieval results

| Condition | Recall@1 mean | Source-group hierarchical 95% CI | Across-seed 95% CI | Mean target margin | Mean rank | Mean latency (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `graph_only_ec` | 0.012 | [0.009424603174603176, 0.015956959706959706] | [0.010416666666666666, 0.014033882783882784] | -0.002 | 47.95 | 315.529 |
| `graph_only_read_only_dg` | 0.012 | [0.010035103785103786, 0.016644536019536027] | [0.010416666666666666, 0.015064102564102566] | -0.001 | 47.80 | 352.129 |
| `hebbian_associative_baseline` | 0.010 | [0.010111416361416362, 0.010645604395604396] | [0.010416666666666666, 0.010416666666666666] | -0.000 | 48.50 | 1.507 |
| `no_ca3_recurrence` | 0.018 | [0.0074450904392764855, 0.030123926225852096] | [0.010416666666666666, 0.026926256613756614] | -0.005 | 44.59 | 89.661 |
| `hebbian_baseline_no_ca3_recurrence` | 0.010 | [0.0094244943957115, 0.011330409356725144] | [0.010416666666666664, 0.010416666666666666] | -0.001 | 48.42 | 1.539 |
| `count_preserving_timing_shuffle` | 0.014 | [0.009057971014492754, 0.020274681760055806] | [0.010416666666666666, 0.017312834224598932] | -0.005 | 45.95 | 402.282 |
| `hebbian_baseline_timing_shuffle` | 0.010 | [0.00980392156862745, 0.010910048575589658] | [0.010416666666666664, 0.010416666666666666] | -0.000 | 48.50 | 1.620 |
| `masked_graph_replay` | 0.012 | [0.006229542316439246, 0.02032178971734893] | [0.010416666666666666, 0.013486842105263158] | -0.006 | 48.17 | 344.943 |
| `hebbian_baseline_masked_graph_replay` | 0.010 | [0.010107973927875245, 0.010684697855750488] | [0.010416666666666666, 0.01041666666666667] | -0.000 | 48.50 | 1.423 |

Each seed selects between CA3 assembly Jaccard and CA1 reconstructed-feature cosine using development mean reciprocal rank only. The selected scoring mode is then frozen for the corresponding test evaluation and reused for the matched DG and ablation comparisons.

## Retrieval-stage diagnostics

| Condition | CA3 MRR | CA3 target margin | CA1 MRR | CA1 target margin | CA1 top-10 score spread |
|---|---:|---:|---:|---:|---:|
| `graph_only_ec` | 0.056 [0.05176124053706559, 0.06572382701570545] | -0.002 | 0.054 [0.05235288068075641, 0.054556542700078765] | -0.000 | 0.000000 |
| `graph_only_read_only_dg` | 0.057 [0.05308022640215537, 0.06712111737731398] | -0.001 | 0.054 [0.05235288068075641, 0.054556542700078765] | -0.000 | 0.000000 |
| `no_ca3_recurrence` | 0.071 [0.04698632573665805, 0.09774849737149577] | -0.013 | 0.069 [0.04595079407940084, 0.09438801182003147] | -0.000 | 0.000092 |
| `count_preserving_timing_shuffle` | 0.063 [0.05161372168944857, 0.07928082181201179] | -0.005 | 0.055 [0.04930840891851933, 0.06491368561128721] | -0.000 | 0.000015 |
| `masked_graph_replay` | 0.056 [0.049701435949069644, 0.06418896653060312] | -0.006 | 0.054 [0.04914038886234309, 0.06188837022944282] | -0.000 | 0.000016 |

## Cost and controls

Read-only DG retrieval is compared with EC-only retrieval on the same standard memory state; DG dictionary arrays are checked before and after the read-only condition. The timing-shuffle condition permutes relation delays and input-bridge axonal delays within pathway while preserving their value multisets and spike counts. The recurrence control sets CA3 recurrent scale to zero. The opt-in masked graph replay condition records its replay presentations and direct weight-update events.

| Condition | Storage / fit seconds | Replay presentations | Replay weight updates | Synaptic/associator parameter update events |
|---|---:|---:|---:|---:|
| `count_preserving_timing_shuffle` | 273.836 | 0 | 0 | 439756 |
| `hebbian_associative_baseline` | 0.602 | 0 | 0 | 524693 |
| `hebbian_baseline_masked_graph_replay` | 0.593 | 0 | 0 | 624307 |
| `hebbian_baseline_no_ca3_recurrence` | 0.573 | 0 | 0 | 523447 |
| `hebbian_baseline_timing_shuffle` | 0.598 | 0 | 0 | 524520 |
| `masked_graph_replay` | 365.478 | 160 | 139 | 456059 |
| `no_ca3_recurrence` | 86.112 | 0 | 0 | 44981 |
| `standard_ec_only` | 253.545 | 0 | 0 | 455328 |

The simple associative baseline is a one-shot Hebbian matrix with `160` full-episode writes per seed. It uses the same SQL/graph/text encoder features, candidate episode IDs, and graph-only query mask; each condition-specific baseline is scored against that condition's stored CA3 assemblies. The masked-replay baseline also receives the same additional graph-only cue presentation. These controls match encoded presentations and candidate sets, not simulator FLOPs or wall-clock compute.

## Reproducibility and interpretation

- Source SHA-256 values are in `manifest.json`; generated split SHA-256 values are in `summary.json`.
- Per-query rows, including source-group IDs and latency/operation counters, are in `per_query.jsonl`.
- `primary_comparison.png` and `interference.png` are generated from this run only.
- Query intervals resample queries; hierarchical intervals resample source groups within seed; seed intervals resample seed-level means.
- This run uses 3 seeds and synthetic source groups. Confidence intervals are exploratory; do not treat them as external generalization or proof of a timing/recurrent mechanism.
