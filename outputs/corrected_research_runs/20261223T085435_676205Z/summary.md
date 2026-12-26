# Corrected episodic-memory evaluation

- Run: `20261223T085435_676205Z`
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
| `graph_only_ec` | 0.125 | [0.0, 0.375] | [0.0, 0.25] | -0.016 | 2.88 | 348.464 |
| `graph_cue_nearest_neighbor` | 1.000 | [1.0, 1.0] | [1.0, 1.0] | 0.269 | 1.00 | 0.080 |
| `graph_only_read_only_dg` | 0.042 | [0.0, 0.125] | [0.0, 0.08333333333333333] | -0.021 | 3.12 | 381.196 |
| `hebbian_associative_baseline` | 0.250 | [0.16666666666666666, 0.3333333333333333] | [0.25, 0.25] | -0.001 | 2.50 | 0.188 |
| `no_ca3_recurrence` | 0.333 | [0.25, 0.4583333333333333] | [0.25, 0.41666666666666663] | 0.000 | 2.25 | 61.579 |
| `hebbian_baseline_no_ca3_recurrence` | 0.250 | [0.20833333333333331, 0.29166666666666663] | [0.25, 0.25] | -0.001 | 2.50 | 0.162 |
| `count_preserving_timing_shuffle` | 0.250 | [0.125, 0.375] | [0.25, 0.25] | -0.008 | 2.50 | 300.904 |
| `hebbian_baseline_timing_shuffle` | 0.250 | [0.20833333333333331, 0.29166666666666663] | [0.25, 0.25] | -0.001 | 2.50 | 0.187 |
| `masked_graph_replay` | 0.125 | [0.0, 0.375] | [0.0, 0.25] | -0.016 | 2.88 | 273.303 |
| `hebbian_baseline_masked_graph_replay` | 0.250 | [0.16666666666666666, 0.3333333333333333] | [0.25, 0.25] | -0.001 | 2.50 | 0.154 |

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
| `count_preserving_timing_shuffle` | 14.873 | 0 | 0 | 29762 |
| `hebbian_associative_baseline` | 0.031 | 0 | 0 | 25917 |
| `hebbian_baseline_masked_graph_replay` | 0.030 | 0 | 0 | 30857 |
| `hebbian_baseline_no_ca3_recurrence` | 0.034 | 0 | 0 | 25985 |
| `hebbian_baseline_timing_shuffle` | 0.031 | 0 | 0 | 25924 |
| `masked_graph_replay` | 19.466 | 8 | 36 | 28953 |
| `no_ca3_recurrence` | 3.951 | 0 | 0 | 6095 |
| `standard_ec_only` | 14.878 | 0 | 0 | 28932 |

The simple associative baseline is a one-shot Hebbian matrix with `8` full-episode writes per seed. It uses the same SQL/graph/text encoder features, candidate episode IDs, and graph-only query mask; each condition-specific baseline is scored against that condition's stored CA3 assemblies. The masked-replay baseline also receives the same additional graph-only cue presentation. These controls match encoded presentations and candidate sets, not simulator FLOPs or wall-clock compute.

## Reproducibility and interpretation

- Source SHA-256 values are in `manifest.json`; generated split SHA-256 values are in `summary.json`.
- Per-query rows, including source-group IDs and latency/operation counters, are in `per_query.jsonl`.
- `primary_comparison.png` and `interference.png` are generated from this run only.
- Query intervals resample queries; hierarchical intervals resample source groups within seed; seed intervals resample seed-level means.
- This run uses 2 seeds and synthetic source groups. Confidence intervals are exploratory; do not treat them as external generalization or proof of a timing/recurrent mechanism.
## Paired comparisons

| Comparison | Metric | Mean paired difference | Query-bootstrap 95% CI | Source-group 95% CI |
|---|---|---:|---|---|
| `ec_only_minus_associative` | `expected_recall_at_1` | -0.125 | [-0.3333333333333333, 0.20833333333333337] | [-0.3333333333333333, 0.16666666666666669] |
| `ec_only_minus_associative` | `expected_reciprocal_rank` | -0.09375 | [-0.24999999999999994, 0.15625000000000003] | [-0.24999999999999994, 0.125] |
| `ec_only_minus_associative` | `expected_rank` | 0.375 | [-0.625, 1.0] | [-0.5, 1.0] |
| `ec_only_minus_associative` | `target_margin` | -0.0155121 | [-0.02631288452545294, -0.003262543069295354] | [-0.026751328867111887, -0.002808238562343787] |
| `ec_only_minus_associative` | `query_latency_ms` | 348.276 | [300.5131483879893, 397.4957785001152] | [271.4070513752631, 415.6644322501961] |
| `ec_only_minus_nearest_neighbor` | `expected_recall_at_1` | -0.875 | [-1.0, -0.625] | [-1.0, -0.625] |
| `ec_only_minus_nearest_neighbor` | `expected_reciprocal_rank` | -0.572917 | [-0.6805555555555556, -0.3993055555555555] | [-0.6805555555555556, -0.3993055555555555] |
| `ec_only_minus_nearest_neighbor` | `expected_rank` | 1.875 | [1.25, 2.375] | [1.25, 2.375] |
| `ec_only_minus_nearest_neighbor` | `target_margin` | -0.285718 | [-0.34385010003053906, -0.23961761575227114] | [-0.3734313476956284, -0.2349248158756137] |
| `ec_only_minus_nearest_neighbor` | `query_latency_ms` | 348.384 | [299.88638087513664, 395.79074502529465] | [271.5504148752643, 415.75080737504777] |
| `read_only_dg_minus_ec_only` | `expected_recall_at_1` | -0.0833333 | [-0.375, 0.125] | [-0.25, 0.0] |
| `read_only_dg_minus_ec_only` | `expected_reciprocal_rank` | -0.0625 | [-0.28125, 0.09374999999999997] | [-0.1875, 0.0] |
| `read_only_dg_minus_ec_only` | `expected_rank` | 0.25 | [-0.375, 1.125] | [0.0, 0.75] |
| `read_only_dg_minus_ec_only` | `target_margin` | -0.00429531 | [-0.015090194264569895, 0.004129687981806951] | [-0.008200354609929114, -0.0015706907184705743] |
| `read_only_dg_minus_ec_only` | `query_latency_ms` | 32.7318 | [-18.66559486258552, 80.35618475014417] | [-29.71096937517359, 102.82296712500738] |
| `read_only_dg_minus_ec_only` | `ca3_expected_recall_at_1` | -0.0833333 | [-0.375, 0.125] | [-0.25, 0.0] |
| `read_only_dg_minus_ec_only` | `ca3_expected_reciprocal_rank` | -0.0625 | [-0.28125, 0.09374999999999997] | [-0.1875, 0.0] |
| `read_only_dg_minus_ec_only` | `ca3_target_margin` | -0.00429531 | [-0.01492397086031455, 0.0040712688868331515] | [-0.008200354609929114, -0.0015706907184705743] |
| `read_only_dg_minus_ec_only` | `ca1_expected_recall_at_1` | -0.0833333 | [-0.20833333333333331, 0.0] | [-0.25, 0.0] |
| `read_only_dg_minus_ec_only` | `ca1_expected_reciprocal_rank` | -0.0625 | [-0.15624999999999994, 0.0] | [-0.18749999999999994, 0.0] |
| `read_only_dg_minus_ec_only` | `ca1_target_margin` | -0.000176965 | [-0.0005908806245670337, 0.00022702667037396092] | [-0.0005841015050593867, 0.0003200447788760663] |
| `read_only_dg_minus_ec_only` | `ca1_top_score_spread` | 0.000294819 | [-9.324973892598128e-05, 0.000678951071214226] | [-0.00026015706172452524, 0.000774746202056642] |
| `no_ca3_recurrence_minus_ec_only` | `expected_recall_at_1` | 0.208333 | [-0.11458333333333337, 0.5104166666666666] | [-4.163336342344337e-17, 0.375] |
| `no_ca3_recurrence_minus_ec_only` | `expected_reciprocal_rank` | 0.15625 | [-0.04340277777777782, 0.34461805555555547] | [0.027777777777777728, 0.26736111111111105] |
| `no_ca3_recurrence_minus_ec_only` | `expected_rank` | -0.625 | [-1.1875, 0.0] | [-1.0, -0.25] |
| `no_ca3_recurrence_minus_ec_only` | `target_margin` | 0.0164874 | [0.002378018520659892, 0.029252910114091882] | [0.004155585106382975, 0.02727750154178228] |
| `no_ca3_recurrence_minus_ec_only` | `query_latency_ms` | -286.885 | [-331.752613243458, -239.3084790409489] | [-351.58082537498103, -211.70283300034498] |
| `no_ca3_recurrence_minus_ec_only` | `ca3_expected_recall_at_1` | 0.208333 | [-0.09375000000000003, 0.47916666666666663] | [-4.163336342344337e-17, 0.375] |
| `no_ca3_recurrence_minus_ec_only` | `ca3_expected_reciprocal_rank` | 0.15625 | [-0.026041666666666706, 0.3360243055555558] | [0.027777777777777728, 0.26736111111111105] |
| `no_ca3_recurrence_minus_ec_only` | `ca3_target_margin` | 0.0164874 | [0.0029671479918285735, 0.029807590386987343] | [0.004155585106382975, 0.02727750154178228] |
| `no_ca3_recurrence_minus_ec_only` | `ca1_expected_recall_at_1` | 1.38778e-17 | [-0.29166666666666663, 0.2916666666666667] | [-0.20833333333333331, 0.20833333333333337] |
| `no_ca3_recurrence_minus_ec_only` | `ca1_expected_reciprocal_rank` | -1.38778e-17 | [-0.18836805555555558, 0.18229166666666663] | [-0.11458333333333336, 0.11458333333333333] |
| `no_ca3_recurrence_minus_ec_only` | `ca1_target_margin` | 0.000462201 | [-0.0013870015793125256, 0.002360152910201959] | [-0.0010268007878467544, 0.0017820082512966517] |
| `no_ca3_recurrence_minus_ec_only` | `ca1_top_score_spread` | 0.000295819 | [-0.0014629897967530783, 0.002217659066716088] | [-0.0021021031954485125, 0.0033705650694870054] |
| `timing_shuffle_minus_ec_only` | `expected_recall_at_1` | 0.125 | [-0.1875, 0.4375] | [-0.125, 0.375] |
| `timing_shuffle_minus_ec_only` | `expected_reciprocal_rank` | 0.09375 | [-0.11979166666666673, 0.3211805555555555] | [-0.07986111111111119, 0.28125] |
| `timing_shuffle_minus_ec_only` | `expected_rank` | -0.375 | [-1.25, 0.375] | [-1.125, 0.25] |
| `timing_shuffle_minus_ec_only` | `target_margin` | 0.00822204 | [-0.00256893453206908, 0.01974457003546098] | [-0.0015851449275362528, 0.018029216774591433] |
| `timing_shuffle_minus_ec_only` | `query_latency_ms` | -47.5602 | [-92.37772821591932, -0.6281102905660408] | [-105.68687087550188, 22.854942875142115] |
| `timing_shuffle_minus_ec_only` | `ca3_expected_recall_at_1` | 0.125 | [-0.1875, 0.4375] | [-0.125, 0.375] |
| `timing_shuffle_minus_ec_only` | `ca3_expected_reciprocal_rank` | 0.09375 | [-0.1258680555555556, 0.3211805555555555] | [-0.07986111111111119, 0.28125] |
| `timing_shuffle_minus_ec_only` | `ca3_target_margin` | 0.00822204 | [-0.00251394831174839, 0.01994024389068763] | [-0.0015851449275362528, 0.018029216774591433] |
| `timing_shuffle_minus_ec_only` | `ca1_expected_recall_at_1` | 6.93889e-18 | [-0.062499999999999986, 0.08333333333333334] | [-0.04166666666666666, 0.04166666666666668] |
| `timing_shuffle_minus_ec_only` | `ca1_expected_reciprocal_rank` | -1.38778e-17 | [-0.05642361111111112, 0.07899305555555552] | [-0.04513888888888891, 0.04513888888888887] |
| `timing_shuffle_minus_ec_only` | `ca1_target_margin` | 0.000273655 | [5.1598281721756956e-05, 0.0005538614346772691] | [6.121332481595632e-05, 0.0005092584602560402] |
| `timing_shuffle_minus_ec_only` | `ca1_top_score_spread` | -0.000371085 | [-0.0007209455577168872, -6.21342241383586e-05] | [-0.0007656086094655346, 2.343793959744267e-05] |
| `masked_replay_minus_ec_only` | `expected_recall_at_1` | 0 | [0.0, 0.0] | [0.0, 0.0] |
| `masked_replay_minus_ec_only` | `expected_reciprocal_rank` | 0 | [0.0, 0.0] | [0.0, 0.0] |
| `masked_replay_minus_ec_only` | `expected_rank` | 0 | [0.0, 0.0] | [0.0, 0.0] |
| `masked_replay_minus_ec_only` | `target_margin` | 0 | [-0.0001662234042553168, 0.0001662234042553168] | [0.0, 0.0] |
| `masked_replay_minus_ec_only` | `query_latency_ms` | -75.1611 | [-109.07161475656437, -38.767732081373644] | [-120.54999574968406, -16.73801700042077] |
| `masked_replay_minus_ec_only` | `ca3_expected_recall_at_1` | 0 | [0.0, 0.0] | [0.0, 0.0] |
| `masked_replay_minus_ec_only` | `ca3_expected_reciprocal_rank` | 0 | [0.0, 0.0] | [0.0, 0.0] |
| `masked_replay_minus_ec_only` | `ca3_target_margin` | 0 | [-0.0001662234042553168, 0.0001662234042553168] | [0.0, 0.0] |
| `masked_replay_minus_ec_only` | `ca1_expected_recall_at_1` | 0 | [0.0, 0.0] | [0.0, 0.0] |
| `masked_replay_minus_ec_only` | `ca1_expected_reciprocal_rank` | 0 | [0.0, 0.0] | [0.0, 0.0] |
| `masked_replay_minus_ec_only` | `ca1_target_margin` | -6.84455e-05 | [-0.00014918063756830247, -1.0220404935173955e-05] | [-0.00013174658087081181, -5.144323291322861e-06] |
| `masked_replay_minus_ec_only` | `ca1_top_score_spread` | 6.0017e-05 | [-2.447090541088173e-05, 0.00015114562522850587] | [-2.010068034599688e-05, 0.00013025602274585601] |

