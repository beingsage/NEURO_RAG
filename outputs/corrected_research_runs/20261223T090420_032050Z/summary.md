# Corrected episodic-memory evaluation

- Run: `20261223T090420_032050Z`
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
| `graph_only_ec` | 0.125 | [0.0, 0.375] | [0.0, 0.25] | -0.016 | 2.88 | 250.426 |
| `graph_cue_nearest_neighbor` | 1.000 | [1.0, 1.0] | [1.0, 1.0] | 0.269 | 1.00 | 0.096 |
| `graph_only_read_only_dg` | 0.042 | [0.0, 0.125] | [0.0, 0.08333333333333333] | -0.021 | 3.12 | 238.084 |
| `hebbian_associative_baseline` | 0.250 | [0.16666666666666666, 0.3333333333333333] | [0.25, 0.25] | -0.001 | 2.50 | 0.133 |
| `no_ca3_recurrence` | 0.333 | [0.25, 0.4583333333333333] | [0.25, 0.41666666666666663] | 0.000 | 2.25 | 60.917 |
| `hebbian_baseline_no_ca3_recurrence` | 0.250 | [0.20833333333333331, 0.29166666666666663] | [0.25, 0.25] | -0.001 | 2.50 | 0.268 |
| `count_preserving_timing_shuffle` | 0.250 | [0.125, 0.375] | [0.25, 0.25] | -0.008 | 2.50 | 220.304 |
| `hebbian_baseline_timing_shuffle` | 0.250 | [0.20833333333333331, 0.29166666666666663] | [0.25, 0.25] | -0.001 | 2.50 | 0.144 |
| `masked_graph_replay` | 0.125 | [0.0, 0.375] | [0.0, 0.25] | -0.016 | 2.88 | 275.175 |
| `hebbian_baseline_masked_graph_replay` | 0.250 | [0.16666666666666666, 0.3333333333333333] | [0.25, 0.25] | -0.001 | 2.50 | 0.159 |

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
| `count_preserving_timing_shuffle` | 12.319 | 0 | 0 | 29762 |
| `hebbian_associative_baseline` | 0.023 | 0 | 0 | 25917 |
| `hebbian_baseline_masked_graph_replay` | 0.029 | 0 | 0 | 30857 |
| `hebbian_baseline_no_ca3_recurrence` | 0.043 | 0 | 0 | 25985 |
| `hebbian_baseline_timing_shuffle` | 0.027 | 0 | 0 | 25924 |
| `masked_graph_replay` | 15.555 | 8 | 36 | 28953 |
| `no_ca3_recurrence` | 3.646 | 0 | 0 | 6095 |
| `standard_ec_only` | 11.979 | 0 | 0 | 28932 |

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
| `ec_only_minus_associative` | `query_latency_ms` | 250.293 | [226.71395075954024, 276.05656271546195] | [219.33827737541378, 284.3791778747118] |
| `ec_only_minus_nearest_neighbor` | `expected_recall_at_1` | -0.875 | [-1.0, -0.625] | [-1.0, -0.625] |
| `ec_only_minus_nearest_neighbor` | `expected_reciprocal_rank` | -0.572917 | [-0.6805555555555556, -0.3993055555555555] | [-0.6805555555555556, -0.3993055555555555] |
| `ec_only_minus_nearest_neighbor` | `expected_rank` | 1.875 | [1.25, 2.375] | [1.25, 2.375] |
| `ec_only_minus_nearest_neighbor` | `target_margin` | -0.285718 | [-0.34385010003053906, -0.23961761575227114] | [-0.3734313476956284, -0.2349248158756137] |
| `ec_only_minus_nearest_neighbor` | `query_latency_ms` | 250.33 | [227.99283484709747, 275.3467152156418] | [219.41457125035413, 284.36752112497743] |
| `read_only_dg_minus_ec_only` | `expected_recall_at_1` | -0.0833333 | [-0.375, 0.125] | [-0.25, 0.0] |
| `read_only_dg_minus_ec_only` | `expected_reciprocal_rank` | -0.0625 | [-0.28125, 0.09374999999999997] | [-0.1875, 0.0] |
| `read_only_dg_minus_ec_only` | `expected_rank` | 0.25 | [-0.375, 1.125] | [0.0, 0.75] |
| `read_only_dg_minus_ec_only` | `target_margin` | -0.00429531 | [-0.015090194264569895, 0.004129687981806951] | [-0.008200354609929114, -0.0015706907184705743] |
| `read_only_dg_minus_ec_only` | `query_latency_ms` | -12.3425 | [-35.198165090636735, 9.18970912482564] | [-47.90803112496178, 17.368657124734455] |
| `read_only_dg_minus_ec_only` | `ca3_expected_recall_at_1` | -0.0833333 | [-0.375, 0.125] | [-0.25, 0.0] |
| `read_only_dg_minus_ec_only` | `ca3_expected_reciprocal_rank` | -0.0625 | [-0.28125, 0.09374999999999997] | [-0.1875, 0.0] |
| `read_only_dg_minus_ec_only` | `ca3_target_margin` | -0.00429531 | [-0.01492397086031455, 0.0040712688868331515] | [-0.008200354609929114, -0.0015706907184705743] |
| `read_only_dg_minus_ec_only` | `ca3_cue_expected_recall_at_1` | -0.0833333 | [-0.375, 0.125] | [-0.25, 0.0] |
| `read_only_dg_minus_ec_only` | `ca3_cue_expected_reciprocal_rank` | -0.0625 | [-0.28125, 0.09374999999999997] | [-0.1875, 0.0] |
| `read_only_dg_minus_ec_only` | `ca3_cue_target_margin` | -0.00320232 | [-0.011132622248197957, 0.0027561854665887346] | [-0.0067577440093513075, -0.0009448665497759079] |
| `read_only_dg_minus_ec_only` | `ca3_early_expected_recall_at_1` | 0 | [0.0, 0.0] | [0.0, 0.0] |
| `read_only_dg_minus_ec_only` | `ca3_early_expected_reciprocal_rank` | 0 | [0.0, 0.0] | [0.0, 0.0] |
| `read_only_dg_minus_ec_only` | `ca3_early_post_cue_target_margin` | -0.000899815 | [-0.0019043444379505392, 3.28755113968085e-05] | [-0.001795977011494275, -0.00010958503798948888] |
| `read_only_dg_minus_ec_only` | `ca3_late_expected_recall_at_1` | 0 | [0.0, 0.0] | [0.0, 0.0] |
| `read_only_dg_minus_ec_only` | `ca3_late_expected_reciprocal_rank` | 0 | [0.0, 0.0] | [0.0, 0.0] |
| `read_only_dg_minus_ec_only` | `ca3_late_post_cue_target_margin` | 8.68085e-05 | [-0.00036658537354979044, 0.0004642741586741725] | [-0.0004888298332036967, 0.00041288322110556025] |
| `read_only_dg_minus_ec_only` | `dg_expected_recall_at_1` | 0 | [0.0, 0.0] | [0.0, 0.0] |
| `read_only_dg_minus_ec_only` | `dg_expected_reciprocal_rank` | 0 | [0.0, 0.0] | [0.0, 0.0] |
| `read_only_dg_minus_ec_only` | `dg_target_margin` | 0 | [0.0, 0.0] | [0.0, 0.0] |
| `read_only_dg_minus_ec_only` | `ca1_expected_recall_at_1` | -0.0833333 | [-0.20833333333333331, 0.0] | [-0.25, 0.0] |
| `read_only_dg_minus_ec_only` | `ca1_expected_reciprocal_rank` | -0.0625 | [-0.12499999999999997, 0.0] | [-0.18749999999999994, 0.0] |
| `read_only_dg_minus_ec_only` | `ca1_target_margin` | -0.000176965 | [-0.0005989845581340497, 0.00020844804002530248] | [-0.0005841015050593867, 0.0003200447788760663] |
| `read_only_dg_minus_ec_only` | `ca1_top_score_spread` | 0.000294819 | [-9.94592341393985e-05, 0.0006922790687165774] | [-0.00026015706172452524, 0.000774746202056642] |
| `no_ca3_recurrence_minus_ec_only` | `expected_recall_at_1` | 0.208333 | [-0.11458333333333337, 0.5104166666666666] | [-4.163336342344337e-17, 0.375] |
| `no_ca3_recurrence_minus_ec_only` | `expected_reciprocal_rank` | 0.15625 | [-0.04340277777777782, 0.34461805555555547] | [0.027777777777777728, 0.26736111111111105] |
| `no_ca3_recurrence_minus_ec_only` | `expected_rank` | -0.625 | [-1.1875, 0.0] | [-1.0, -0.25] |
| `no_ca3_recurrence_minus_ec_only` | `target_margin` | 0.0164874 | [0.002378018520659892, 0.029252910114091882] | [0.004155585106382975, 0.02727750154178228] |
| `no_ca3_recurrence_minus_ec_only` | `query_latency_ms` | -189.509 | [-210.95038597525217, -168.60239887500938] | [-217.98858612476124, -163.03450900022654] |
| `no_ca3_recurrence_minus_ec_only` | `ca3_expected_recall_at_1` | 0.208333 | [-0.09375000000000003, 0.47916666666666663] | [-4.163336342344337e-17, 0.375] |
| `no_ca3_recurrence_minus_ec_only` | `ca3_expected_reciprocal_rank` | 0.15625 | [-0.026041666666666706, 0.3360243055555558] | [0.027777777777777728, 0.26736111111111105] |
| `no_ca3_recurrence_minus_ec_only` | `ca3_target_margin` | 0.0164874 | [0.0029671479918285735, 0.029807590386987343] | [0.004155585106382975, 0.02727750154178228] |
| `no_ca3_recurrence_minus_ec_only` | `ca3_cue_expected_recall_at_1` | 0.166667 | [-0.23958333333333334, 0.5] | [-0.12500000000000003, 0.375] |
| `no_ca3_recurrence_minus_ec_only` | `ca3_cue_expected_reciprocal_rank` | 0.125 | [-0.13975694444444448, 0.33072916666666663] | [-0.06597222222222224, 0.26736111111111105] |
| `no_ca3_recurrence_minus_ec_only` | `ca3_cue_target_margin` | 0.00737789 | [-0.008698338860230928, 0.02062686876900531] | [-0.00740314429649587, 0.017480031170855254] |
| `no_ca3_recurrence_minus_ec_only` | `ca3_early_expected_recall_at_1` | 0.0416667 | [-0.3125, 0.38541666666666663] | [-0.2916666666666667, 0.375] |
| `no_ca3_recurrence_minus_ec_only` | `ca3_early_expected_reciprocal_rank` | 0.03125 | [-0.19704861111111116, 0.25086805555555547] | [-0.17708333333333337, 0.2395833333333333] |
| `no_ca3_recurrence_minus_ec_only` | `ca3_early_post_cue_target_margin` | 0.00300647 | [-0.0036184767785598965, 0.009172745459897158] | [-0.0031116592127665155, 0.008898305084745761] |
| `no_ca3_recurrence_minus_ec_only` | `ca3_late_expected_recall_at_1` | 0 | [-0.375, 0.25] | [-0.25, 0.25] |
| `no_ca3_recurrence_minus_ec_only` | `ca3_late_expected_reciprocal_rank` | -6.93889e-17 | [-0.23958333333333343, 0.15972222222222215] | [-0.1597222222222223, 0.15972222222222215] |
| `no_ca3_recurrence_minus_ec_only` | `ca3_late_post_cue_target_margin` | 0.000691165 | [-8.457829026507677e-05, 0.001310365533085588] | [0.00017270858326412595, 0.001209621275410749] |
| `no_ca3_recurrence_minus_ec_only` | `dg_expected_recall_at_1` | 0 | [0.0, 0.0] | [0.0, 0.0] |
| `no_ca3_recurrence_minus_ec_only` | `dg_expected_reciprocal_rank` | 0 | [0.0, 0.0] | [0.0, 0.0] |
| `no_ca3_recurrence_minus_ec_only` | `dg_target_margin` | 0 | [0.0, 0.0] | [0.0, 0.0] |
| `no_ca3_recurrence_minus_ec_only` | `ca1_expected_recall_at_1` | 1.38778e-17 | [-0.29166666666666663, 0.28125] | [-0.20833333333333331, 0.20833333333333337] |
| `no_ca3_recurrence_minus_ec_only` | `ca1_expected_reciprocal_rank` | -1.38778e-17 | [-0.19444444444444448, 0.18229166666666663] | [-0.11458333333333336, 0.11458333333333333] |
| `no_ca3_recurrence_minus_ec_only` | `ca1_target_margin` | 0.000462201 | [-0.0013442569459028238, 0.002310871657312774] | [-0.0010268007878467544, 0.0017820082512966517] |
| `no_ca3_recurrence_minus_ec_only` | `ca1_top_score_spread` | 0.000295819 | [-0.001471640230623806, 0.002197290751395707] | [-0.0021021031954485125, 0.0033705650694870054] |
| `timing_shuffle_minus_ec_only` | `expected_recall_at_1` | 0.125 | [-0.1875, 0.4375] | [-0.125, 0.375] |
| `timing_shuffle_minus_ec_only` | `expected_reciprocal_rank` | 0.09375 | [-0.11979166666666673, 0.3211805555555555] | [-0.07986111111111119, 0.28125] |
| `timing_shuffle_minus_ec_only` | `expected_rank` | -0.375 | [-1.25, 0.375] | [-1.125, 0.25] |
| `timing_shuffle_minus_ec_only` | `target_margin` | 0.00822204 | [-0.00256893453206908, 0.01974457003546098] | [-0.0015851449275362528, 0.018029216774591433] |
| `timing_shuffle_minus_ec_only` | `query_latency_ms` | -30.1222 | [-60.30276318731751, 2.047801981257181] | [-73.74677249981687, 14.907846499909283] |
| `timing_shuffle_minus_ec_only` | `ca3_expected_recall_at_1` | 0.125 | [-0.1875, 0.4375] | [-0.125, 0.375] |
| `timing_shuffle_minus_ec_only` | `ca3_expected_reciprocal_rank` | 0.09375 | [-0.1258680555555556, 0.3211805555555555] | [-0.07986111111111119, 0.28125] |
| `timing_shuffle_minus_ec_only` | `ca3_target_margin` | 0.00822204 | [-0.00251394831174839, 0.01994024389068763] | [-0.0015851449275362528, 0.018029216774591433] |
| `timing_shuffle_minus_ec_only` | `ca3_cue_expected_recall_at_1` | 0.125 | [-0.1875, 0.4375] | [-0.125, 0.375] |
| `timing_shuffle_minus_ec_only` | `ca3_cue_expected_reciprocal_rank` | 0.09375 | [-0.11979166666666669, 0.3211805555555555] | [-0.07986111111111119, 0.28125] |
| `timing_shuffle_minus_ec_only` | `ca3_cue_target_margin` | 0.00563267 | [-0.0018897330995519275, 0.013442431326709553] | [-0.0007914474965907137, 0.01205678940190924] |
| `timing_shuffle_minus_ec_only` | `ca3_early_expected_recall_at_1` | 0 | [-0.25, 0.15625] | [-0.125, 0.125] |
| `timing_shuffle_minus_ec_only` | `ca3_early_expected_reciprocal_rank` | -3.46945e-17 | [-0.15972222222222227, 0.11979166666666662] | [-0.07986111111111119, 0.07986111111111108] |
| `timing_shuffle_minus_ec_only` | `ca3_early_post_cue_target_margin` | 0.0023646 | [-0.0010744812974868552, 0.005464640561075394] | [0.0001412429378531005, 0.005515780245470482] |
| `timing_shuffle_minus_ec_only` | `ca3_late_expected_recall_at_1` | 0 | [-0.25, 0.15625] | [-0.125, 0.125] |
| `timing_shuffle_minus_ec_only` | `ca3_late_expected_reciprocal_rank` | -3.46945e-17 | [-0.15972222222222227, 0.09982638888888884] | [-0.07986111111111119, 0.07986111111111108] |
| `timing_shuffle_minus_ec_only` | `ca3_late_post_cue_target_margin` | 0.000378285 | [-0.0002596935508782953, 0.0009475357332873724] | [6.96439211542773e-05, 0.0008291202143289279] |
| `timing_shuffle_minus_ec_only` | `dg_expected_recall_at_1` | 0 | [0.0, 0.0] | [0.0, 0.0] |
| `timing_shuffle_minus_ec_only` | `dg_expected_reciprocal_rank` | 0 | [0.0, 0.0] | [0.0, 0.0] |
| `timing_shuffle_minus_ec_only` | `dg_target_margin` | 0 | [0.0, 0.0] | [0.0, 0.0] |
| `timing_shuffle_minus_ec_only` | `ca1_expected_recall_at_1` | 6.93889e-18 | [-0.062499999999999986, 0.08333333333333334] | [-0.04166666666666666, 0.04166666666666668] |
| `timing_shuffle_minus_ec_only` | `ca1_expected_reciprocal_rank` | -1.38778e-17 | [-0.05642361111111112, 0.09027777777777775] | [-0.04513888888888891, 0.04513888888888887] |
| `timing_shuffle_minus_ec_only` | `ca1_target_margin` | 0.000273655 | [4.851920725454373e-05, 0.000561315870877352] | [6.121332481595632e-05, 0.0005092584602560402] |
| `timing_shuffle_minus_ec_only` | `ca1_top_score_spread` | -0.000371085 | [-0.0007202194330132843, -5.950267319529232e-05] | [-0.0007656086094655346, 2.343793959744267e-05] |
| `masked_replay_minus_ec_only` | `expected_recall_at_1` | 0 | [0.0, 0.0] | [0.0, 0.0] |
| `masked_replay_minus_ec_only` | `expected_reciprocal_rank` | 0 | [0.0, 0.0] | [0.0, 0.0] |
| `masked_replay_minus_ec_only` | `expected_rank` | 0 | [0.0, 0.0] | [0.0, 0.0] |
| `masked_replay_minus_ec_only` | `target_margin` | 0 | [-0.0001662234042553168, 0.0001662234042553168] | [0.0, 0.0] |
| `masked_replay_minus_ec_only` | `query_latency_ms` | 24.7495 | [-22.783076249993428, 66.78339112499998] | [-43.322539374912594, 87.01623575029771] |
| `masked_replay_minus_ec_only` | `ca3_expected_recall_at_1` | 0 | [0.0, 0.0] | [0.0, 0.0] |
| `masked_replay_minus_ec_only` | `ca3_expected_reciprocal_rank` | 0 | [0.0, 0.0] | [0.0, 0.0] |
| `masked_replay_minus_ec_only` | `ca3_target_margin` | 0 | [-0.0001662234042553168, 0.0001662234042553168] | [0.0, 0.0] |
| `masked_replay_minus_ec_only` | `ca3_cue_expected_recall_at_1` | 0 | [0.0, 0.0] | [0.0, 0.0] |
| `masked_replay_minus_ec_only` | `ca3_cue_expected_reciprocal_rank` | 0 | [0.0, 0.0] | [0.0, 0.0] |
| `masked_replay_minus_ec_only` | `ca3_cue_target_margin` | 0 | [0.0, 0.0] | [0.0, 0.0] |
| `masked_replay_minus_ec_only` | `ca3_early_expected_recall_at_1` | 0 | [0.0, 0.0] | [0.0, 0.0] |
| `masked_replay_minus_ec_only` | `ca3_early_expected_reciprocal_rank` | 0 | [0.0, 0.0] | [0.0, 0.0] |
| `masked_replay_minus_ec_only` | `ca3_early_post_cue_target_margin` | 3.53107e-05 | [-0.00010958503798948888, 0.00021551724137930384] | [-0.00010958503798948888, 0.00021551724137930384] |
| `masked_replay_minus_ec_only` | `ca3_late_expected_recall_at_1` | 0 | [0.0, 0.0] | [0.0, 0.0] |
| `masked_replay_minus_ec_only` | `ca3_late_expected_reciprocal_rank` | 0 | [0.0, 0.0] | [0.0, 0.0] |
| `masked_replay_minus_ec_only` | `ca3_late_post_cue_target_margin` | -1.56633e-06 | [-0.00016083999182910438, 0.0001971523636677937] | [-8.415418494166129e-05, 8.237187797079364e-05] |
| `masked_replay_minus_ec_only` | `dg_expected_recall_at_1` | 0 | [0.0, 0.0] | [0.0, 0.0] |
| `masked_replay_minus_ec_only` | `dg_expected_reciprocal_rank` | 0 | [0.0, 0.0] | [0.0, 0.0] |
| `masked_replay_minus_ec_only` | `dg_target_margin` | 0 | [0.0, 0.0] | [0.0, 0.0] |
| `masked_replay_minus_ec_only` | `ca1_expected_recall_at_1` | 0 | [0.0, 0.0] | [0.0, 0.0] |
| `masked_replay_minus_ec_only` | `ca1_expected_reciprocal_rank` | 0 | [0.0, 0.0] | [0.0, 0.0] |
| `masked_replay_minus_ec_only` | `ca1_target_margin` | -6.84455e-05 | [-0.00014419518521674446, -1.0220404935173955e-05] | [-0.00013174658087081181, -5.144323291322861e-06] |
| `masked_replay_minus_ec_only` | `ca1_top_score_spread` | 6.0017e-05 | [-2.4302745959249234e-05, 0.0001486629932462985] | [-2.010068034599688e-05, 0.00013025602274585601] |

