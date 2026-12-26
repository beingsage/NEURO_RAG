# Corrected episodic-memory evaluation

- Run: `20261221T133123_923759Z`
- Git revision: `2739c987654413805c3fe3b7b50c1a6c42e672c6`
- Seeds: `[0, 1, 2]`
- Independent synthetic test candidates per seed: `48`
- Test source groups per seed: `8`
- Train / development / test are generated from distinct source namespaces and independent seeds.
- Each test group contains hard distractors sharing its source entity and relation.
- All methods use graph-only query cues, the same test episode IDs, and the same candidate count.
- The CA1 readout is trained on train episodes only; dev/test episodes are stored but withheld from CA1 supervision.
- Synthetic results are diagnostics, not external benchmark evidence.

## Matched retrieval results

| Condition | Recall@1 mean | Source-group hierarchical 95% CI | Across-seed 95% CI | Mean target margin | Mean rank | Mean latency (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `graph_only_ec` | 0.026 | [0.018026004728132386, 0.045656028368794316] | [0.020833333333333332, 0.03679078014184397] | -0.001 | 24.25 | 385.742 |
| `graph_only_read_only_dg` | 0.021 | [0.01979905437352246, 0.02112884160756501] | [0.019946808510638295, 0.020833333333333332] | -0.001 | 24.51 | 444.209 |
| `hebbian_associative_baseline` | 0.021 | [0.020390070921985817, 0.021128841607565015] | [0.020833333333333332, 0.020833333333333332] | -0.000 | 24.50 | 0.843 |
| `no_ca3_recurrence` | 0.029 | [0.010877886099240265, 0.05724151234567901] | [0.020833333333333332, 0.042361111111111106] | -0.011 | 22.73 | 51.868 |
| `hebbian_baseline_no_ca3_recurrence` | 0.021 | [0.01818613485280152, 0.023148148148148147] | [0.020833333333333332, 0.020833333333333332] | -0.001 | 24.49 | 0.675 |
| `count_preserving_timing_shuffle` | 0.026 | [0.017875038544557506, 0.045360520094562644] | [0.020833333333333332, 0.03679078014184397] | -0.001 | 24.25 | 370.568 |
| `hebbian_baseline_timing_shuffle` | 0.021 | [0.020380434782608692, 0.02128301983759893] | [0.020833333333333332, 0.020833333333333332] | -0.000 | 24.50 | 0.768 |
| `masked_graph_replay` | 0.021 | [0.020537825059101653, 0.02112884160756501] | [0.020833333333333332, 0.020833333333333332] | -0.000 | 24.50 | 383.205 |
| `hebbian_baseline_masked_graph_replay` | 0.021 | [0.020537825059101653, 0.02112884160756501] | [0.020833333333333332, 0.020833333333333332] | -0.000 | 24.50 | 1.324 |

## Cost and controls

Read-only DG retrieval is compared with EC-only retrieval on the same standard memory state; DG dictionary arrays are checked before and after the read-only condition. The timing-shuffle condition permutes relation delays and input-bridge axonal delays within pathway while preserving their value multisets and spike counts. The recurrence control sets CA3 recurrent scale to zero. The opt-in masked graph replay condition records its replay presentations and direct weight-update events.

| Condition | Storage / fit seconds | Replay presentations | Replay weight updates | Synaptic/associator parameter update events |
|---|---:|---:|---:|---:|
| `count_preserving_timing_shuffle` | 125.926 | 0 | 0 | 241109 |
| `hebbian_associative_baseline` | 0.329 | 0 | 0 | 273716 |
| `hebbian_baseline_masked_graph_replay` | 0.481 | 0 | 0 | 326012 |
| `hebbian_baseline_no_ca3_recurrence` | 0.246 | 0 | 0 | 273178 |
| `hebbian_baseline_timing_shuffle` | 0.297 | 0 | 0 | 273653 |
| `masked_graph_replay` | 211.230 | 84 | 108 | 253587 |
| `no_ca3_recurrence` | 47.078 | 0 | 0 | 36672 |
| `standard_ec_only` | 162.455 | 0 | 0 | 253039 |

The simple associative baseline is a one-shot Hebbian matrix with `84` full-episode writes per seed. It uses the same SQL/graph/text encoder features, candidate episode IDs, and graph-only query mask; each condition-specific baseline is scored against that condition's stored CA3 assemblies. The masked-replay baseline also receives the same additional graph-only cue presentation. These controls match encoded presentations and candidate sets, not simulator FLOPs or wall-clock compute.

## Reproducibility and interpretation

- Source SHA-256 values are in `manifest.json`; generated split SHA-256 values are in `summary.json`.
- Per-query rows, including source-group IDs and latency/operation counters, are in `per_query.jsonl`.
- `primary_comparison.png` and `interference.png` are generated from this run only.
- Query intervals resample queries; hierarchical intervals resample source groups within seed; seed intervals resample seed-level means.
- With three seeds and synthetic source groups, confidence intervals are exploratory. Do not treat them as external generalization or proof of a timing/recurrent mechanism.
## Paired comparisons

| Comparison | Metric | Mean paired difference | Query-bootstrap 95% CI | Source-group 95% CI |
|---|---|---:|---|---|
| `ec_only_minus_associative` | `expected_recall_at_1` | 0.00531915 | [-0.002364066193853428, 0.01965130023640662] | [-0.003250591016548463, 0.02526595744680851] |
| `ec_only_minus_associative` | `expected_reciprocal_rank` | 0.00520833 | [-0.0023148148148148112, 0.01924189814814815] | [-0.0030381944444444393, 0.024884259259259262] |
| `ec_only_minus_associative` | `expected_rank` | -0.25 | [-0.9305555555555556, 0.1111111111111111] | [-1.2291666666666667, 0.1460069444444451] |
| `ec_only_minus_associative` | `target_margin` | -0.001264 | [-0.0021855582558266314, -0.000422403891284463] | [-0.00393598997442554, 0.0] |
| `ec_only_minus_associative` | `query_latency_ms` | 384.899 | [358.01653709603397, 412.05872283931694] | [270.7577641732338, 576.1565636319606] |
| `read_only_dg_minus_ec_only` | `expected_recall_at_1` | -0.00561466 | [-0.020094562647754135, 0.0019208037825059103] | [-0.025709219858156027, 0.0026595744680851063] |
| `read_only_dg_minus_ec_only` | `expected_reciprocal_rank` | -0.00549769 | [-0.01953125, 0.00202546296296296] | [-0.025173611111111115, 0.0026041666666666626] |
| `read_only_dg_minus_ec_only` | `expected_rank` | 0.263889 | [-0.09027777777777778, 0.9513888888888888] | [-0.125, 1.2222222222222223] |
| `read_only_dg_minus_ec_only` | `target_margin` | 0.000828039 | [-8.311170212766226e-05, 0.001720720055161543] | [-0.00020008372734436897, 0.003285066981875492] |
| `read_only_dg_minus_ec_only` | `query_latency_ms` | 58.4678 | [42.53599277066308, 74.43755495761472] | [28.606292689914646, 99.58657064761951] |
| `no_ca3_recurrence_minus_ec_only` | `expected_recall_at_1` | 0.00292515 | [-0.005884105664413732, 0.013711426856650707] | [-0.010245856727738376, 0.017332987310824194] |
| `no_ca3_recurrence_minus_ec_only` | `expected_reciprocal_rank` | 0.0100832 | [-0.006905128200332387, 0.02915536656081273] | [-0.01774918546310369, 0.0411936031859098] |
| `no_ca3_recurrence_minus_ec_only` | `expected_rank` | -1.52083 | [-2.833420138888889, -0.29852430555555526] | [-4.208333333333333, 0.8266493055555565] |
| `no_ca3_recurrence_minus_ec_only` | `target_margin` | -0.00940394 | [-0.010702940307328606, -0.008037055506304175] | [-0.01247014135145784, -0.005771569025807723] |
| `no_ca3_recurrence_minus_ec_only` | `query_latency_ms` | -333.874 | [-361.2353088479075, -308.1345497290647] | [-533.2547327810418, -221.35551007846703] |
| `timing_shuffle_minus_ec_only` | `expected_recall_at_1` | -2.50571e-18 | [-0.020364454851474978, 0.020380595384931643] | [-0.001773049645390071, 0.0016317196011923104] |
| `timing_shuffle_minus_ec_only` | `expected_reciprocal_rank` | 0 | [-0.018666497950377756, 0.018844418007975726] | [-0.00202546296296296, 0.0017458491976662677] |
| `timing_shuffle_minus_ec_only` | `expected_rank` | 0 | [-0.5, 0.5695312500000003] | [-0.3057291666666666, 0.37517361111111175] |
| `timing_shuffle_minus_ec_only` | `target_margin` | -8.61899e-05 | [-0.0010558264381402708, 0.0008189580870764341] | [-0.0014559938928290017, 0.0013205526004728138] |
| `timing_shuffle_minus_ec_only` | `query_latency_ms` | -15.1733 | [-57.1697831057839, 27.50151848533497] | [-318.7962616678923, 268.98743441043604] |
| `masked_replay_minus_ec_only` | `expected_recall_at_1` | -0.00531915 | [-0.019494388421000788, 0.0022101556343577617] | [-0.02526595744680851, 0.002955082742316784] |
| `masked_replay_minus_ec_only` | `expected_reciprocal_rank` | -0.00520833 | [-0.018311236349113854, 0.0018359701199624813] | [-0.024508511890485765, 0.0023824669264582168] |
| `masked_replay_minus_ec_only` | `expected_rank` | 0.25 | [0.052083333333333336, 0.6076388888888888] | [0.0, 0.875] |
| `masked_replay_minus_ec_only` | `target_margin` | 0.00122513 | [0.00046788810086682224, 0.002080947719661152] | [0.0, 0.004007984879826634] |
| `masked_replay_minus_ec_only` | `query_latency_ms` | -2.53694 | [-43.64544894727681, 37.66269288926181] | [-241.56289339778928, 270.91586778426245] |

