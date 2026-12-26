# Evaluation Runs

_Automatically generated from local `outputs/**/summary.json` artifacts at 2026-12-23T18:51:20+00:00._

Regenerate this index with `python tools/generate_evals_report.py`. It discovers the newest completed run in each output family and includes its benchmark scores and provenance. Active runs without a completed `summary.json` are not shown. To create fresh benchmark results, run the relevant experiment command first; this report does not silently launch compute-heavy evaluations or download datasets.

## Iteration 016

The identifiability-aware synthetic benchmark and its decision, limitations, and per-cohort results are documented in [NEURO_RAG Iteration 016](./NEURO_RAG_Iteration_016.md). The ten-stream run across loads 16/32/64/128/256 is indexed at [20261225T-final4](./outputs/iteration016_identifiability/20261225T-final4/summary.md). The unique-partial feedforward separation gate failed, so recurrence remained disabled. The run uses synthetic EC/DG and legacy-CA3 projection controls, not actual simulator pathways; no spiking advantage is claimed.

## Iteration 017

Mask-aware multi-view representation results are documented in [NEURO-RAG Iteration 017](./NEURO_RAG_Iteration_017.md). The completed ten-stream run covers loads 16/32/64/128/256 at [20261225T-final](./outputs/iteration017_representation/20261225T-final/summary.md). Dense multi-view representations reached 92.4% Recall@1 on identifying cues at load 256; the matched actual-DG feature control reached 87.1% on unique-partial cues. Ambiguous cues retain a 0.25 identity ceiling, and no CA3/recurrence claim is made.

## Iteration 018

Capacity, direct readout, continual-learning, and recurrence-disabled CA3 findings are documented in [NEURO-RAG Iteration 018](./NEURO_RAG_Iteration_018.md). The [completed run artifacts](./outputs/iteration018_associative/20261225T-final7/summary.md) use ten disjoint development/evaluation seed pairs across loads 32/64/128/256 and dimensions 32–1024; actual EC/DG→CA3 tests use three seeds at load 64. Oracle RLS reconstructs at 1.0% NRE at 1024-D, while learned-dense RLS is 79.7% and actual DG write-time RLS is 41.2%. CA3 output identity was worse than its EC/DG inputs in this exploratory subset. MIRP did not show an advantage; recurrence and default simulator were unchanged.

## Iteration 019

Cue-derived capacity, nonlinear binding, direct reconstruction, and recurrence-disabled CA3 findings are documented in [NEURO-RAG Iteration 019](./NEURO_RAG_Iteration_019.md). The [completed confirmatory run](./outputs/iteration019_capacity_binding/20261225T-confirmatory/summary.md) used ten disjoint development/evaluation seed pairs at loads 32/64/128/256 and dimensions 128/256/512/1024. Random Fourier and learned sparse competitive representations reached near-zero in-sample NRE and identifying Recall@1 above 99%, but direct NRE remained above 0.67. DG→CA3 support recalled 12.5% versus 26.25% for DG write-time, paired CA3 degradation of 13.75 points. Recurrence, MIRP, and the default simulator were unchanged.

## Iteration 020

Mask-conditioned associative completion and autonomous reconstruction are documented in [NEURO-RAG Iteration 020](./NEURO_RAG_Iteration_020.md). The [one-seed smoke](./outputs/iteration020_associative_completion/20261225T152744Z/summary.md) at load 32 and dimension 128 separates complete-view fitting from held-out reconstruction. Complete-view ridge reached 0.0093 NRE, while partial-cue methods remained at 0.7341–1.5820 held-out NRE. Tensor missing-modality, target-independent confidence, and identifiability controls are covered by 16 focused 019/020 tests. Full ten-seed and matched-resource gates remain incomplete; recurrence and MIRP remain disabled.

## Iteration 020B

Identifiability-controlled reconstruction is documented in [NEURO-RAG Iteration 020B](./NEURO_RAG_Iteration_020B.md). The [one-seed smoke](./outputs/iteration020b_associative_completion/20261225T154646Z/summary.md) audits the exact complete and partial observations, uses nested 1/2/4/8/16-view prefixes, and compares four representations under ridge, RLS, LMS, and kernel controls. Complete clean NRE is near 0.0047 for the sparse/Fourier/raw controls, but clean identifying partial-cue NRE remains 0.5162–1.0978 and the proposed 0.20 gate is unmet. Full supervision ablations, corruption curves, canonical decomposition, and confirmatory intervals remain incomplete; recurrence and MIRP remain disabled.

## Iteration 020C

Decoder geometry and mask-conditioned reconstruction are documented in [NEURO-RAG Iteration 020C](./NEURO_RAG_Iteration_020C.md). The [one-seed smoke](./outputs/iteration020c_decoder_geometry/20261225T155304Z/summary.md) aggregates complete ridge, multiview ridge, RLS, LMS, kernel ridge, canonical completion, mask-specific ridge, mask-conditioned ridge, nearest-neighbor, and complete-code controls independently across nested exposures. Direct weight decoders remain above 0.20 NRE on clean identifying partial cues, while kernel ridge reaches 0.0773–0.1152 NRE as an episode-bank method and candidate/complete-code controls are explicitly labeled as lookup/oracle baselines. Recurrence and MIRP remain disabled.

## Iteration 020G

Error-correcting binding and codebook feasibility are documented in [NEURO-RAG Iteration 020G](./NEURO_RAG_Iteration_020G.md). The [one-seed 15% smoke](./outputs/iteration020g_error_correction/20261225T163914Z/summary.md) shows correction restores clean-stage behavior but corrected clean NRE remains above the 0.20 gate for all tested representations. Modality codebooks contain collisions and zero minimum distance in this synthetic load. Recurrence and MIRP remain disabled.

## Iteration 020F

Distributed verification and identifiability limits are documented in [NEURO-RAG Iteration 020F](./NEURO_RAG_Iteration_020F.md). The one-instance smoke or decisive grid reports exact training-query overlap, corruption-aware compatibility, independent-memory confidence calibration, covariance familiarity and separate negative-cohort acceptance risk. Recurrence and MIRP remain disabled.

## Iteration 020D

Bank-free nonlinear reconstruction is documented in [NEURO-RAG Iteration 020D](./NEURO_RAG_Iteration_020D.md). The [one-seed smoke](./outputs/iteration020d_bank_free_memory/20261225T160434Z/summary.md) tests weight-only RFF/ReLU consolidation against exact kernel ridge and nearest-neighbor banks. Raw and sparse 16-view weight-only controls reach 0.1856–0.1945 NRE, below the proposed 0.20 numerical threshold, while exact kernel remains 0.0773–0.1152 NRE. Valid unstored combinations audit to zero candidates, decomposition residuals are near `1e-16`, and serialization contains no episode-bank keys. Calibrated bank-free confidence still has 89.58% false acceptance in the sparse smoke and does not pass the abstention gate. Recurrence and MIRP remain disabled.

## Iteration 020E

Bank-free familiarity and calibrated reconstruction are documented in [NEURO-RAG Iteration 020E](./NEURO_RAG_Iteration_020E.md). The [one-seed smoke](./outputs/iteration020e_uncertainty_memory/20261225T161555Z/summary.md) confirms strict serialized reload but retains false acceptance above the 5% gate. The runner adds per-decoder perturbation confidence, ambiguity-aware supervision audits, corruption grids and positive-only familiarity diagnostics. Reconstruction and abstention remain non-confirmatory until independent seed pairs pass. Recurrence and MIRP remain disabled.

## Latest run by experiment family

| Family | Latest run | Dataset / task | Highlights | Provenance |
|---|---|---|---|---|
| `ablation_runs` | [20260813T174601_179963Z](./outputs/ablation_runs/20260813T174601_179963Z/summary.md) | n/a | seeds=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9] | no source hash recorded |
| `bridge_lr_sweeps` | [20260813T163939_500090Z](./outputs/bridge_lr_sweeps/20260813T163939_500090Z/summary.md) | n/a | seeds=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9] | no source hash recorded |
| `ca3_attractor_study` | [20261223T123557_014799Z](./outputs/ca3_attractor_study/20261223T123557_014799Z/summary.md) | n/a | seeds=[0]; status=ORACLE_DIAGNOSTIC | no source hash recorded |

### ca3_attractor_study: methods in the latest run

| Oracle condition | Target overlap | Target Jaccard | Active count |
|---|---:|---:|---:|
| `stimulated=0.25` | 0.3169 | 0.3165 | 27.62 |
| `stimulated=0.5` | 0.5817 | 0.581 | 50.62 |
| `stimulated=0.75` | 0.8268 | 0.823 | 72.38 |
| `stimulated=1.0` | 1 | 0.988 | 88.12 |

| `capacity_full_ca3_512_frozen_dg_probe` | [20261002T165135_638431Z](./outputs/capacity_full_ca3_512_frozen_dg_probe/20261002T165135_638431Z/summary.md) | diverse_entities | seeds=[0] | SHA-256 `fe803d56c9d040bf…` |
| `capacity_full_ca3_512_sparse_probe` | [20261002T164839_535214Z](./outputs/capacity_full_ca3_512_sparse_probe/20261002T164839_535214Z/summary.md) | diverse_entities | seeds=[0] | SHA-256 `eb43145d788dd5ab…` |
| `capacity_full_ca3_gain90_spread_probe` | [20261002T162751_603115Z](./outputs/capacity_full_ca3_gain90_spread_probe/20261002T162751_603115Z/summary.md) | diverse_entities | seeds=[0] | SHA-256 `8c37e0316fc9ae62…` |
| `capacity_full_ca3_no_recurrence_probe` | [20261002T162705_746190Z](./outputs/capacity_full_ca3_no_recurrence_probe/20261002T162705_746190Z/summary.md) | diverse_entities | seeds=[0] | SHA-256 `8c37e0316fc9ae62…` |
| `capacity_full_ca3_random_anchors_probe` | [20261002T164805_154985Z](./outputs/capacity_full_ca3_random_anchors_probe/20261002T164805_154985Z/summary.md) | diverse_entities | seeds=[0] | SHA-256 `eb43145d788dd5ab…` |
| `capacity_full_ca3_sparser_bridge_probe` | [20261002T162841_256820Z](./outputs/capacity_full_ca3_sparser_bridge_probe/20261002T162841_256820Z/summary.md) | diverse_entities | seeds=[0] | SHA-256 `8c37e0316fc9ae62…` |
| `capacity_full_ca3_spread_baseline_probe` | [20261002T162610_135477Z](./outputs/capacity_full_ca3_spread_baseline_probe/20261002T162610_135477Z/summary.md) | diverse_entities | seeds=[0] | SHA-256 `8c37e0316fc9ae62…` |
| `capacity_full_ca3_spread_probe` | [20261002T162515_421313Z](./outputs/capacity_full_ca3_spread_probe/20261002T162515_421313Z/summary.md) | diverse_entities | seeds=[0] | SHA-256 `8c37e0316fc9ae62…` |
| `capacity_runs` | [20260813T153953_154497Z](./outputs/capacity_runs/20260813T153953_154497Z/summary.md) | n/a | seeds=[0, 1, 2, 3, 4] | no source hash recorded |
| `capacity_runs_test` | [20260813T155941_918134Z](./outputs/capacity_runs_test/20260813T155941_918134Z/summary.md) | n/a | seeds=[0] | no source hash recorded |
| `capacity_schema_smoke` | [20261002T181119_774704Z](./outputs/capacity_schema_smoke/20261002T181119_774704Z/summary.md) | diverse_entities | seeds=[7] | SHA-256 `74a808efa301adf8…` |
| `cera_multiseed` | [20261008T192129948565Z](./outputs/cera_multiseed/20261008T192129948565Z/summary.md) | n/a | No standard metadata fields found. | 3 source file hashes |
| `complex_export_smoke/fb15k237` | [20261002T172651_632553Z](./outputs/complex_export_smoke/fb15k237/20261002T172651_632553Z/summary.md) | FB15k-237 | dataset=FB15k-237; seeds=[0]; query_count=24; methods=['complex', 'relation_frequency']; evidence=insufficient_for_strong_claims | SHA-256 `6bac33de57e2cd26…` |

### complex_export_smoke/fb15k237: methods in the latest run

| Method | Recall@1 | MRR | Mean query latency (ms) |
|---|---:|---:|---:|
| `complex` | 0 | 0.01496 | 1.618 |
| `relation_frequency` | 0.125 | 0.2346 | 0.7378 |

| `complex_integration_smoke/fb15k237` | [20261002T164505_076348Z](./outputs/complex_integration_smoke/fb15k237/20261002T164505_076348Z/summary.md) | FB15k-237 | dataset=FB15k-237; seeds=[0]; query_count=24; methods=['complex', 'relation_frequency']; evidence=insufficient_for_strong_claims | SHA-256 `042e86915fd444d0…` |

### complex_integration_smoke/fb15k237: methods in the latest run

| Method | Recall@1 | MRR | Mean query latency (ms) |
|---|---:|---:|---:|
| `complex` | 0 | 0.01496 | 1.495 |
| `relation_frequency` | 0.125 | 0.2346 | 0.1908 |

| `corrected_research_runs` | [20261223T091903_062506Z](./outputs/corrected_research_runs/20261223T091903_062506Z/summary.md) | synthetic diagnostic | seeds=[0, 1, 2, 3, 4]; candidate_count=96; status=SYNTHETIC_DIAGNOSTIC | 4 source file hashes |

### corrected_research_runs: methods in the latest run

| Method | Recall@1 | MRR | Mean query latency (ms) |
|---|---:|---:|---:|
| `count_preserving_timing_shuffle` | 0.01497 | 0.06145 | 501.3 |
| `graph_cue_nearest_neighbor` | 1 | 1 | 0.1259 |
| `graph_only_ec` | 0.01197 | 0.05605 | 394.7 |
| `graph_only_read_only_dg` | 0.01218 | 0.05651 | 440 |
| `hebbian_associative_baseline` | 0.01042 | 0.05361 | 1.788 |
| `hebbian_baseline_masked_graph_replay` | 0.01042 | 0.05361 | 1.315 |
| `hebbian_baseline_no_ca3_recurrence` | 0.01042 | 0.05362 | 1.573 |
| `hebbian_baseline_timing_shuffle` | 0.01042 | 0.05361 | 2.52 |
| `masked_graph_replay` | 0.01212 | 0.05565 | 357.6 |
| `no_ca3_recurrence` | 0.01818 | 0.07005 | 100.7 |

### corrected_research_runs: paired comparisons

| Comparison | Metric | Mean paired difference | Source-group 95% CI |
|---|---|---:|---|
| `ec_only_minus_associative` | `expected_recall_at_1` | 0.001557 | [-0.0018362312030075188, 0.007390278581068057] |
| `ec_only_minus_associative` | `expected_reciprocal_rank` | 0.002438 | [-0.0022237713336054786, 0.009884619487179386] |
| `ec_only_minus_nearest_neighbor` | `expected_recall_at_1` | -0.988 | [-0.9914694247638328, -0.9826643652400234] |
| `ec_only_minus_nearest_neighbor` | `expected_reciprocal_rank` | -0.9439 | [-0.948238704489833, -0.9370765571260486] |
| `read_only_dg_minus_ec_only` | `expected_recall_at_1` | 0.000206 | [0.0, 0.0008241758241758243] |
| `read_only_dg_minus_ec_only` | `expected_reciprocal_rank` | 0.0004595 | [0.0, 0.0018890751507731338] |
| `no_ca3_recurrence_minus_ec_only` | `expected_recall_at_1` | 0.006208 | [-0.002092397591915387, 0.015415805880470628] |
| `no_ca3_recurrence_minus_ec_only` | `expected_reciprocal_rank` | 0.014 | [-0.0022320835098904174, 0.03172773335905209] |
| `timing_shuffle_minus_ec_only` | `expected_recall_at_1` | 0.003001 | [-0.0010437772748659558, 0.009884042959749229] |
| `timing_shuffle_minus_ec_only` | `expected_reciprocal_rank` | 0.005396 | [-0.0014179476207299, 0.014951018601054836] |
| `masked_replay_minus_ec_only` | `expected_recall_at_1` | 0.0001452 | [-0.003041275062656642, 0.005461074561403512] |
| `masked_replay_minus_ec_only` | `expected_reciprocal_rank` | -0.0003982 | [-0.004822825721409183, 0.005366196962860013] |

| `dg_ca3_sweeps` | [20260813T170523_956410Z](./outputs/dg_ca3_sweeps/20260813T170523_956410Z/summary.md) | n/a | seeds=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9] | no source hash recorded |
| `eval_runs` | [20261002T100444_194867Z](./outputs/eval_runs/20261002T100444_194867Z/summary.md) | n/a | No standard metadata fields found. | no source hash recorded |
| `fb15k237_current_smoke/fb15k237` | [20261008T192835_839825Z](./outputs/fb15k237_current_smoke/fb15k237/20261008T192835_839825Z/summary.md) | FB15k-237 | dataset=FB15k-237; seeds=[0, 1, 2]; query_count=400; independent_cluster_count=200; methods=['distmult', 'relation_frequency']; evidence=insufficient_for_strong_claims | SHA-256 `55af752315501d37…` |

### fb15k237_current_smoke/fb15k237: methods in the latest run

| Method | Recall@1 | MRR | Mean query latency (ms) |
|---|---:|---:|---:|
| `distmult` | 0.01667 | 0.03292 | 0.5341 |
| `relation_frequency` | 0.1725 | 0.2289 | 0.2099 |

| `full_capacity_current_512_ablation` | [20261003T153801_654588Z](./outputs/full_capacity_current_512_ablation/20261003T153801_654588Z/summary.md) | diverse_entities | seeds=[0, 1, 2] | SHA-256 `e5c8033d5276c21e…` |
| `full_capacity_current_512_ablation_1000` | [20261003T180538_780865Z](./outputs/full_capacity_current_512_ablation_1000/20261003T180538_780865Z/summary.md) | diverse_entities | seeds=[0] | SHA-256 `e5c8033d5276c21e…` |
| `full_capacity_runs` | [20261002T175200Z_512_frozen_dg_three_seed_100_500](./outputs/full_capacity_runs/20261002T175200Z_512_frozen_dg_three_seed_100_500/summary.md) | diverse_entities | seeds=[0, 1, 2] | SHA-256 `fe803d56c9d040bf…` |
| `full_capacity_runs_512_frozen_dg_replication` | [20261002T171959_896596Z](./outputs/full_capacity_runs_512_frozen_dg_replication/20261002T171959_896596Z/summary.md) | diverse_entities | seeds=[1, 2] | SHA-256 `fe803d56c9d040bf…` |
| `hard_negative_runs` | [20261002T183535_940317Z](./outputs/hard_negative_runs/20261002T183535_940317Z/summary.md) | synthetic-hard-negatives | dataset=synthetic-hard-negatives; task=synthetic hard-negative retrieval diagnostic; seeds=[0, 1, 2]; query_count=1143; candidate_count=1152; independent_cluster_count=1143; methods=['bm25', 'dense_vector_rag']; evidence=insufficient_for_strong_claims | no source hash recorded |

### hard_negative_runs: methods in the latest run

| Method | Recall@1 | MRR | Mean query latency (ms) |
|---|---:|---:|---:|
| `bm25` | 0.7003 | 0.8185 | 1.126 |
| `dense_vector_rag` | 0.6854 | 0.826 | 3.207 |

| `hard_negative_runs_smoke` | [20261002T181445_993786Z](./outputs/hard_negative_runs_smoke/20261002T181445_993786Z/summary.md) | synthetic-hard-negatives | dataset=synthetic-hard-negatives; task=synthetic hard-negative retrieval diagnostic; seeds=[0, 1, 2]; query_count=118; candidate_count=72; independent_cluster_count=118; methods=['bm25', 'dense_vector_rag']; evidence=insufficient_for_strong_claims | no source hash recorded |

### hard_negative_runs_smoke: methods in the latest run

| Method | Recall@1 | MRR | Mean query latency (ms) |
|---|---:|---:|---:|
| `bm25` | 0.7966 | 0.8561 | 0.3783 |
| `dense_vector_rag` | 0.7288 | 0.8334 | 4.23 |

| `hopfield_rewiring_study_cpu` | [20261223T101809_905202Z](./outputs/hopfield_rewiring_study_cpu/20261223T101809_905202Z/summary.md) | n/a | buffer_size=16 | 2 source file hashes |
| `hopfield_roadmap/capacity_surface` | [20261223T114501_928095Z](./outputs/hopfield_roadmap/capacity_surface/20261223T114501_928095Z/summary.md) | n/a | stage=stage2_capacity_surface; candidate_budget=8; buffer_size=16; loads=[64, 128]; fanouts=[4, 8] | 1 source file hashes |

### hopfield_roadmap/capacity_surface: methods in the latest run

| Method | Recall@1 | MRR | Mean query latency (ms) |
|---|---:|---:|---:|
| `gradient_rewiring|load=64|fanout=4` | 0 | n/a | n/a |
| `key_value_nn|load=64|fanout=4` | 1 | n/a | n/a |
| `modern_hopfield|load=64|fanout=4` | 1 | n/a | n/a |
| `random_swaps|load=64|fanout=4` | 0.0625 | n/a | n/a |
| `sparse_no_repair|load=64|fanout=4` | 0.0625 | n/a | n/a |
| `targeted_swaps|load=64|fanout=4` | 0.04688 | n/a | n/a |
| `weight_only_replay|load=64|fanout=4` | 0.01562 | n/a | n/a |
| `gradient_rewiring|load=64|fanout=8` | 0 | n/a | n/a |
| `key_value_nn|load=64|fanout=8` | 1 | n/a | n/a |
| `modern_hopfield|load=64|fanout=8` | 1 | n/a | n/a |
| `random_swaps|load=64|fanout=8` | 0.01562 | n/a | n/a |
| `sparse_no_repair|load=64|fanout=8` | 0.01562 | n/a | n/a |
| `targeted_swaps|load=64|fanout=8` | 0.01562 | n/a | n/a |
| `weight_only_replay|load=64|fanout=8` | 0.01562 | n/a | n/a |
| `gradient_rewiring|load=64|fanout=4` | 0 | n/a | n/a |
| `key_value_nn|load=64|fanout=4` | 1 | n/a | n/a |
| `modern_hopfield|load=64|fanout=4` | 1 | n/a | n/a |
| `random_swaps|load=64|fanout=4` | 0.04688 | n/a | n/a |
| `sparse_no_repair|load=64|fanout=4` | 0.04688 | n/a | n/a |
| `targeted_swaps|load=64|fanout=4` | 0.04688 | n/a | n/a |
| `weight_only_replay|load=64|fanout=4` | 0.03125 | n/a | n/a |
| `gradient_rewiring|load=64|fanout=8` | 0.01562 | n/a | n/a |
| `key_value_nn|load=64|fanout=8` | 1 | n/a | n/a |
| `modern_hopfield|load=64|fanout=8` | 1 | n/a | n/a |
| `random_swaps|load=64|fanout=8` | 0.0625 | n/a | n/a |
| `sparse_no_repair|load=64|fanout=8` | 0.0625 | n/a | n/a |
| `targeted_swaps|load=64|fanout=8` | 0.04688 | n/a | n/a |
| `weight_only_replay|load=64|fanout=8` | 0.03125 | n/a | n/a |
| `gradient_rewiring|load=128|fanout=4` | 0 | n/a | n/a |
| `key_value_nn|load=128|fanout=4` | 1 | n/a | n/a |
| `modern_hopfield|load=128|fanout=4` | 1 | n/a | n/a |
| `random_swaps|load=128|fanout=4` | 0.03125 | n/a | n/a |
| `sparse_no_repair|load=128|fanout=4` | 0.04688 | n/a | n/a |
| `targeted_swaps|load=128|fanout=4` | 0.007812 | n/a | n/a |
| `weight_only_replay|load=128|fanout=4` | 0.007812 | n/a | n/a |
| `gradient_rewiring|load=128|fanout=8` | 0 | n/a | n/a |
| `key_value_nn|load=128|fanout=8` | 1 | n/a | n/a |
| `modern_hopfield|load=128|fanout=8` | 1 | n/a | n/a |
| `random_swaps|load=128|fanout=8` | 0.03906 | n/a | n/a |
| `sparse_no_repair|load=128|fanout=8` | 0.03906 | n/a | n/a |
| `targeted_swaps|load=128|fanout=8` | 0.04688 | n/a | n/a |
| `weight_only_replay|load=128|fanout=8` | 0.02344 | n/a | n/a |
| `gradient_rewiring|load=128|fanout=4` | 0 | n/a | n/a |
| `key_value_nn|load=128|fanout=4` | 1 | n/a | n/a |
| `modern_hopfield|load=128|fanout=4` | 1 | n/a | n/a |
| `random_swaps|load=128|fanout=4` | 0.04688 | n/a | n/a |
| `sparse_no_repair|load=128|fanout=4` | 0.04688 | n/a | n/a |
| `targeted_swaps|load=128|fanout=4` | 0.03125 | n/a | n/a |
| `weight_only_replay|load=128|fanout=4` | 0.02344 | n/a | n/a |
| `gradient_rewiring|load=128|fanout=8` | 0 | n/a | n/a |
| `key_value_nn|load=128|fanout=8` | 1 | n/a | n/a |
| `modern_hopfield|load=128|fanout=8` | 1 | n/a | n/a |
| `random_swaps|load=128|fanout=8` | 0.01562 | n/a | n/a |
| `sparse_no_repair|load=128|fanout=8` | 0.03125 | n/a | n/a |
| `targeted_swaps|load=128|fanout=8` | 0.02344 | n/a | n/a |
| `weight_only_replay|load=128|fanout=8` | 0.007812 | n/a | n/a |

| `hopfield_roadmap/sequential` | [20261223T115904_422794Z](./outputs/hopfield_roadmap/sequential/20261223T115904_422794Z/summary.md) | n/a | stage=stage1_sequential_retention; fanout=8; candidate_budget=8; buffer_size=16 | 1 source file hashes |

### hopfield_roadmap/sequential: methods in the latest run

| Method | Recall@1 | MRR | Mean query latency (ms) |
|---|---:|---:|---:|
| `gradient_rewiring` | 0.001465 | 0.2449 | n/a |
| `key_value_nn` | 0.9821 | 0.9781 | n/a |
| `modern_hopfield` | 0.9821 | 0.9781 | n/a |
| `random_swaps` | 0.03271 | 0.1069 | n/a |
| `sparse_no_repair` | 0.03491 | 0.0437 | n/a |
| `targeted_swaps` | 0.02173 | 0.127 | n/a |
| `weight_only_replay` | 0.0166 | 0.05322 | n/a |

| `iteration012_ca1_control` | [20261223T150430Z](./outputs/iteration012_ca1_control/20261223T150430Z/summary.md) | n/a | seeds=[0, 1, 2] | no source hash recorded |
| `iteration012_cell_stimulation` | [20261223T151719Z](./outputs/iteration012_cell_stimulation/20261223T151719Z/summary.md) | n/a | seeds=[0] | no source hash recorded |
| `iteration012_routing_control` | [20261223T150618Z](./outputs/iteration012_routing_control/20261223T150618Z/summary.md) | n/a | seeds=[0, 1, 2] | no source hash recorded |
| `iteration013_ca1_learning` | [20261223T154348Z](./outputs/iteration013_ca1_learning/20261223T154348Z/summary.md) | CA1 learning and sequential retention on frozen CA3 representations | task=CA1 learning and sequential retention on frozen CA3 representations; seeds=[0, 1, 2, 3, 4, 5]; query_count=48; status=CA1_LEARNING_RETENTION_DIAGNOSTIC | no source hash recorded |

### iteration013_ca1_learning: methods in the latest run

| Representation / learner | Independent-query MSE | Mean candidate rank | Unique target wins |
|---|---:|---:|---:|
| `binary_support/batch_ridge` | 0.06485 | 1.333 | 36 |
| `binary_support/online_12_updates` | 0.1121 | 4.021 | 6 |
| `binary_support/online_1_update` | 0.1476 | 4.25 | 7 |
| `binary_support/online_bias_free` | 0.1738 | 3.75 | 9 |
| `binary_support/recursive_least_squares` | 0.09105 | 2.125 | 24 |
| `binary_support/static_associative` | 0.06806 | 1.854 | 31 |
| `normalized_rate/batch_ridge` | 0.06488 | 1.5 | 31 |
| `normalized_rate/online_12_updates` | 0.1119 | 3.979 | 6 |
| `normalized_rate/online_1_update` | 0.147 | 4.25 | 7 |
| `normalized_rate/online_bias_free` | 0.1731 | 4.104 | 8 |
| `normalized_rate/recursive_least_squares` | 0.08727 | 1.75 | 28 |
| `normalized_rate/static_associative` | 0.07384 | 1.896 | 29 |
| `temporal_active_only/batch_ridge` | 0.07392 | 2.104 | 21 |
| `temporal_active_only/online_12_updates` | 0.1125 | 4.062 | 6 |
| `temporal_active_only/online_1_update` | 0.1471 | 4.021 | 8 |
| `temporal_active_only/online_bias_free` | 0.174 | 4.292 | 7 |
| `temporal_active_only/recursive_least_squares` | 0.09347 | 2.75 | 18 |
| `temporal_active_only/static_associative` | 0.1053 | 2.604 | 23 |
| `temporal_features/batch_ridge` | 0.08395 | 1.771 | 25 |
| `temporal_features/online_12_updates` | 0.1249 | 4.5 | 6 |
| `temporal_features/online_1_update` | 0.1374 | 4.396 | 6 |
| `temporal_features/online_bias_free` | 0.159 | 4.417 | 8 |
| `temporal_features/recursive_least_squares` | 0.09895 | 3.875 | 8 |
| `temporal_features/static_associative` | 0.1219 | 2.833 | 19 |

| `iteration014_alignment` | [20261223T162335Z](./outputs/iteration014_alignment/20261223T162335Z/summary.md) | n/a | task=Cross-modal write/query alignment and hidden SQL payload recovery; methods=['online_tuned', 'batch_ridge', 'rls', 'static_association', 'direct_cue']; status=CROSS_MODAL_ALIGNMENT_HIDDEN_PAYLOAD_DIAGNOSTIC | 2 source file hashes |

### iteration014_alignment: methods in the latest run

| Representation / readout | City exact | Department exact | Salary MAE |
|---|---:|---:|---:|
| `ca3_binary_support/direct_cue` | 1 | 1 | 0 |
| `ca3_binary_support/full_write/batch_ridge` | 0.5417 | 0.7083 | 37,886 |
| `ca3_binary_support/full_write/online_tuned` | 0.3333 | 0.6875 | 87,512 |
| `ca3_binary_support/full_write/rls` | 0.5208 | 0.75 | 41,187 |
| `ca3_binary_support/full_write/static_association` | 0.8542 | 0.8333 | 9,365 |
| `ca3_binary_support/masked_write/batch_ridge` | 0.7917 | 0.875 | 29,189 |
| `ca3_binary_support/masked_write/online_tuned` | 0.3333 | 0.75 | 87,518 |
| `ca3_binary_support/masked_write/rls` | 0.5625 | 0.8958 | 39,969 |
| `ca3_binary_support/masked_write/static_association` | 0.8542 | 0.8333 | 9,365 |
| `ca3_rate/direct_cue` | 1 | 1 | 0 |
| `ca3_rate/full_write/batch_ridge` | 0.5625 | 0.6042 | 38,159 |
| `ca3_rate/full_write/online_tuned` | 0.3125 | 0.1042 | 45,093 |
| `ca3_rate/full_write/rls` | 0.5417 | 0.5417 | 41,264 |
| `ca3_rate/full_write/static_association` | 0.6667 | 0.625 | 20,618 |
| `ca3_rate/masked_write/batch_ridge` | 0.6458 | 0.6875 | 29,106 |
| `ca3_rate/masked_write/online_tuned` | 0.3333 | 0.5625 | 87,521 |
| `ca3_rate/masked_write/rls` | 0.5833 | 0.6458 | 40,077 |
| `ca3_rate/masked_write/static_association` | 0.6667 | 0.625 | 20,618 |
| `ca3_temporal_active/direct_cue` | 1 | 1 | 0 |
| `ca3_temporal_active/full_write/batch_ridge` | 0.5417 | 0.6667 | 36,730 |
| `ca3_temporal_active/full_write/online_tuned` | 0.3333 | 0.6042 | 87,526 |
| `ca3_temporal_active/full_write/rls` | 0.4792 | 0.6875 | 41,564 |
| `ca3_temporal_active/full_write/static_association` | 0.7292 | 0.6458 | 24,373 |
| `ca3_temporal_active/masked_write/batch_ridge` | 0.7292 | 0.7292 | 34,181 |
| `ca3_temporal_active/masked_write/online_tuned` | 0.3333 | 0.6458 | 87,535 |
| `ca3_temporal_active/masked_write/rls` | 0.6458 | 0.7917 | 40,052 |
| `ca3_temporal_active/masked_write/static_association` | 0.7292 | 0.6458 | 24,373 |
| `dg/direct_cue` | 1 | 1 | 0 |
| `dg/full_write/batch_ridge` | 0.6667 | 0.7917 | 35,831 |
| `dg/full_write/online_tuned` | 0.3333 | 0.7292 | 74,120 |
| `dg/full_write/rls` | 0.7083 | 0.7917 | 41,103 |
| `dg/full_write/static_association` | 1 | 1 | 0 |
| `dg/masked_write/batch_ridge` | 0.9375 | 1 | 20,865 |
| `dg/masked_write/online_tuned` | 0.4583 | 0.8958 | 58,005 |
| `dg/masked_write/rls` | 0.9167 | 0.9792 | 34,460 |
| `dg/masked_write/static_association` | 1 | 1 | 0 |
| `ec/direct_cue` | 1 | 1 | 0 |
| `ec/full_write/batch_ridge` | 0.8542 | 0.9792 | 36,909 |
| `ec/full_write/online_tuned` | 0.3542 | 0.9167 | 84,279 |
| `ec/full_write/rls` | 0.75 | 0.9583 | 38,696 |
| `ec/full_write/static_association` | 1 | 1 | 0 |
| `ec/masked_write/batch_ridge` | 1 | 1 | 9,898 |
| `ec/masked_write/online_tuned` | 0.3333 | 1 | 82,282 |
| `ec/masked_write/rls` | 0.8542 | 1 | 35,641 |
| `ec/masked_write/static_association` | 1 | 1 | 0 |

| `iteration015_ca3` | [20261223T-final](./outputs/iteration015_ca3/20261223T-final/summary.md) | n/a | task=CA3 causal representation, raw-input robustness, sparse plasticity and completion; status=CA3_CAUSAL_INFORMATION_PRESERVATION_DIAGNOSTIC | 2 source file hashes |

### iteration015_ca3: methods in the latest run

| CA3 representation / control | Unique identity | Mean rank | Target margin |
|---|---:|---:|---:|
| `clean/dg_ca3/recurrence_1.0/ca3_native` | 0 | 64.25 | -0.05468 |
| `clean/dg_ca3/recurrence_1.0/ca3_projections|competitive_topk_8` | 0 | 29.58 | -0.1719 |
| `clean/dg_ca3/recurrence_1.0/ca3_projections|random_sparse_128` | 0 | 67.58 | -0.0599 |
| `clean/dg_ca3/recurrence_1.0/ca3_projections|random_sparse_256` | 0 | 64.92 | -0.06334 |
| `clean/dg_ca3/recurrence_1.0/ca3_projections|random_sparse_32` | 0.04167 | 62.38 | -0.08237 |
| `clean/dg_ca3/recurrence_1.0/ca3_projections|random_sparse_64` | 0 | 56.71 | -0.07825 |
| `clean/dg_ca3/recurrence_1.0/ca3_projections|signed_hash_128` | 0 | 71.62 | -0.0819 |
| `clean/dg_ca3/recurrence_1.0/ca3_projections|signed_hash_256` | 0 | 66.29 | -0.06552 |
| `clean/dg_ca3/recurrence_1.0/ca3_projections|signed_hash_32` | 0 | 52.62 | -0.09077 |
| `clean/dg_ca3/recurrence_1.0/ca3_projections|signed_hash_64` | 0 | 64.46 | -0.08573 |
| `clean/dg_ca3/recurrence_1.0/dg_native` | 0.04167 | 26.38 | -0.3279 |
| `clean/dg_ca3/recurrence_1.0/dg_native_projections|competitive_topk_8` | 0.04167 | 25.38 | -0.3597 |
| `clean/dg_ca3/recurrence_1.0/dg_native_projections|random_sparse_128` | 0.08333 | 42.58 | -0.3437 |
| `clean/dg_ca3/recurrence_1.0/dg_native_projections|random_sparse_256` | 0.04167 | 42.21 | -0.3914 |
| `clean/dg_ca3/recurrence_1.0/dg_native_projections|random_sparse_32` | 0 | 46.25 | -0.5247 |
| `clean/dg_ca3/recurrence_1.0/dg_native_projections|random_sparse_64` | 0 | 44.29 | -0.4238 |
| `clean/dg_ca3/recurrence_1.0/dg_native_projections|signed_hash_128` | 0.04167 | 34.75 | -0.4071 |
| `clean/dg_ca3/recurrence_1.0/dg_native_projections|signed_hash_256` | 0.04167 | 31.46 | -0.3704 |
| `clean/dg_ca3/recurrence_1.0/dg_native_projections|signed_hash_32` | 0.04167 | 44.62 | -0.4688 |
| `clean/dg_ca3/recurrence_1.0/dg_native_projections|signed_hash_64` | 0.04167 | 29.83 | -0.3497 |
| `clean/dg_ca3/recurrence_1.0/ec_native` | 0.08333 | 2.417 | -0.04017 |
| `clean/dg_ca3/recurrence_1.0/ec_native_projections|competitive_topk_8` | 0 | 13.75 | -0.09666 |
| `clean/dg_ca3/recurrence_1.0/ec_native_projections|random_sparse_128` | 0.2083 | 2.542 | -0.03305 |
| `clean/dg_ca3/recurrence_1.0/ec_native_projections|random_sparse_256` | 0.1667 | 2.542 | -0.04695 |
| `clean/dg_ca3/recurrence_1.0/ec_native_projections|random_sparse_32` | 0.1667 | 4.833 | -0.05755 |
| `clean/dg_ca3/recurrence_1.0/ec_native_projections|random_sparse_64` | 0.08333 | 2.917 | -0.05228 |
| `clean/dg_ca3/recurrence_1.0/ec_native_projections|signed_hash_128` | 0.25 | 3.125 | -0.04277 |
| `clean/dg_ca3/recurrence_1.0/ec_native_projections|signed_hash_256` | 0.2917 | 2.833 | -0.04259 |
| `clean/dg_ca3/recurrence_1.0/ec_native_projections|signed_hash_32` | 0.125 | 3.208 | -0.05948 |
| `clean/dg_ca3/recurrence_1.0/ec_native_projections|signed_hash_64` | 0.125 | 2.792 | -0.03799 |
| `clean/ec_ca3/recurrence_1.0/ca3_native` | 0.08333 | 42.67 | -0.02484 |
| `clean/ec_ca3/recurrence_1.0/ca3_projections|competitive_topk_8` | 0 | 21.33 | -0.1667 |
| `clean/ec_ca3/recurrence_1.0/ca3_projections|random_sparse_128` | 0.08333 | 38.67 | -0.03793 |
| `clean/ec_ca3/recurrence_1.0/ca3_projections|random_sparse_256` | 0.08333 | 45.58 | -0.03185 |
| `clean/ec_ca3/recurrence_1.0/ca3_projections|random_sparse_32` | 0.04167 | 53.79 | -0.09034 |
| `clean/ec_ca3/recurrence_1.0/ca3_projections|random_sparse_64` | 0.04167 | 48.75 | -0.04654 |
| `clean/ec_ca3/recurrence_1.0/ca3_projections|signed_hash_128` | 0 | 49.88 | -0.04888 |
| `clean/ec_ca3/recurrence_1.0/ca3_projections|signed_hash_256` | 0.08333 | 43.21 | -0.02934 |
| `clean/ec_ca3/recurrence_1.0/ca3_projections|signed_hash_32` | 0.04167 | 42.08 | -0.08916 |
| `clean/ec_ca3/recurrence_1.0/ca3_projections|signed_hash_64` | 0 | 49.04 | -0.04876 |
| `clean/ec_ca3/recurrence_1.0/dg_native` | 0.04167 | 26.38 | -0.3279 |
| `clean/ec_ca3/recurrence_1.0/dg_native_projections|competitive_topk_8` | 0.04167 | 25.38 | -0.3597 |
| `clean/ec_ca3/recurrence_1.0/dg_native_projections|random_sparse_128` | 0.08333 | 42.58 | -0.3437 |
| `clean/ec_ca3/recurrence_1.0/dg_native_projections|random_sparse_256` | 0.04167 | 42.21 | -0.3914 |
| `clean/ec_ca3/recurrence_1.0/dg_native_projections|random_sparse_32` | 0 | 46.25 | -0.5247 |
| `clean/ec_ca3/recurrence_1.0/dg_native_projections|random_sparse_64` | 0 | 44.29 | -0.4238 |
| `clean/ec_ca3/recurrence_1.0/dg_native_projections|signed_hash_128` | 0.04167 | 34.75 | -0.4071 |
| `clean/ec_ca3/recurrence_1.0/dg_native_projections|signed_hash_256` | 0.04167 | 31.46 | -0.3704 |
| `clean/ec_ca3/recurrence_1.0/dg_native_projections|signed_hash_32` | 0.04167 | 44.62 | -0.4688 |
| `clean/ec_ca3/recurrence_1.0/dg_native_projections|signed_hash_64` | 0.04167 | 29.83 | -0.3497 |
| `clean/ec_ca3/recurrence_1.0/ec_native` | 0.08333 | 2.417 | -0.04017 |
| `clean/ec_ca3/recurrence_1.0/ec_native_projections|competitive_topk_8` | 0 | 13.75 | -0.09666 |
| `clean/ec_ca3/recurrence_1.0/ec_native_projections|random_sparse_128` | 0.2083 | 2.542 | -0.03305 |
| `clean/ec_ca3/recurrence_1.0/ec_native_projections|random_sparse_256` | 0.1667 | 2.542 | -0.04695 |
| `clean/ec_ca3/recurrence_1.0/ec_native_projections|random_sparse_32` | 0.1667 | 4.833 | -0.05755 |
| `clean/ec_ca3/recurrence_1.0/ec_native_projections|random_sparse_64` | 0.08333 | 2.917 | -0.05228 |
| `clean/ec_ca3/recurrence_1.0/ec_native_projections|signed_hash_128` | 0.25 | 3.125 | -0.04277 |
| `clean/ec_ca3/recurrence_1.0/ec_native_projections|signed_hash_256` | 0.2917 | 2.833 | -0.04259 |
| `clean/ec_ca3/recurrence_1.0/ec_native_projections|signed_hash_32` | 0.125 | 3.208 | -0.05948 |
| `clean/ec_ca3/recurrence_1.0/ec_native_projections|signed_hash_64` | 0.125 | 2.792 | -0.03799 |

| `neural_adapter_smoke` | [20261008T191050_667544Z](./outputs/neural_adapter_smoke/20261008T191050_667544Z/summary.md) | n/a | No standard metadata fields found. | 3 source file hashes |
| `novelty_diagnostics` | [20261008T193013_749391Z](./outputs/novelty_diagnostics/20261008T193013_749391Z/summary.md) | n/a | No standard metadata fields found. | 3 source file hashes |
| `novelty_diagnostics/current_source_residual` | [20261008T201400_378771Z](./outputs/novelty_diagnostics/current_source_residual/20261008T201400_378771Z/summary.md) | n/a | No standard metadata fields found. | 3 source file hashes |
| `public_associative_controls_current/locomo` | [20261008T191650_766610Z](./outputs/public_associative_controls_current/locomo/20261008T191650_766610Z/summary.md) | LoCoMo-10 | dataset=LoCoMo-10; seeds=[0, 1, 2]; query_count=12; conversation_count=9; independent_cluster_count=9; methods=['bm25', 'willshaw_associative', 'storkey_hopfield', 'sparse_distributed_memory', 'kanerva_machine_fixed_feature', 'flyhash_associative']; evidence=insufficient_for_strong_claims | SHA-256 `55af752315501d37…` |

### public_associative_controls_current/locomo: methods in the latest run

| Method | Recall@1 | MRR | Mean query latency (ms) |
|---|---:|---:|---:|
| `bm25` | 0.7727 | 0.8818 | 0.1143 |
| `flyhash_associative` | 0.1212 | 0.2412 | 4.649 |
| `kanerva_machine_fixed_feature` | 0.09091 | 0.1698 | 1.153 |
| `sparse_distributed_memory` | 0.0303 | 0.158 | 0.6773 |
| `storkey_hopfield` | 0.09091 | 0.2957 | 0.2372 |
| `willshaw_associative` | 0.3636 | 0.5864 | 0.1601 |

| `public_benchmarks/fb15k237` | [20261221T135047_434265Z](./outputs/public_benchmarks/fb15k237/20261221T135047_434265Z/summary.md) | FB15k-237 | dataset=FB15k-237; seeds=[0, 1, 2]; query_count=40932; independent_cluster_count=20466; methods=['distmult', 'relation_frequency']; evidence=insufficient_for_strong_claims | SHA-256 `42afb22901c2df9e…` |

### public_benchmarks/fb15k237: methods in the latest run

| Method | Recall@1 | MRR | Mean query latency (ms) |
|---|---:|---:|---:|
| `distmult` | 0.1285 | 0.2143 | 0.4525 |
| `relation_frequency` | 0.17 | 0.2334 | 0.2177 |

| `public_benchmarks/fb15k237_current_snapshot/fb15k237` | [20261008T200622_935667Z](./outputs/public_benchmarks/fb15k237_current_snapshot/fb15k237/20261008T200622_935667Z/summary.md) | FB15k-237 | dataset=FB15k-237; seeds=[0, 1, 2]; query_count=40932; independent_cluster_count=20466; methods=['complex', 'relation_frequency']; evidence=insufficient_for_strong_claims | SHA-256 `55af752315501d37…` |

### public_benchmarks/fb15k237_current_snapshot/fb15k237: methods in the latest run

| Method | Recall@1 | MRR | Mean query latency (ms) |
|---|---:|---:|---:|
| `complex` | 0.1234 | 0.2132 | 0.3022 |
| `relation_frequency` | 0.17 | 0.2334 | 0.09553 |

| `public_benchmarks/fb15k237_current_source/fb15k237` | [20261003T181548_291491Z](./outputs/public_benchmarks/fb15k237_current_source/fb15k237/20261003T181548_291491Z/summary.md) | FB15k-237 | dataset=FB15k-237; seeds=[0, 1, 2]; query_count=40932; independent_cluster_count=20466; methods=['complex', 'relation_frequency']; evidence=insufficient_for_strong_claims | SHA-256 `512e3da2ad9f71ea…` |

### public_benchmarks/fb15k237_current_source/fb15k237: methods in the latest run

| Method | Recall@1 | MRR | Mean query latency (ms) |
|---|---:|---:|---:|
| `complex` | 0.1234 | 0.2132 | 0.5214 |
| `relation_frequency` | 0.17 | 0.2334 | 0.2785 |

| `public_benchmarks/locomo` | [20261223T120341_517466Z](./outputs/public_benchmarks/locomo/20261223T120341_517466Z/summary.md) | LoCoMo-10 | dataset=LoCoMo-10; seeds=[0, 1]; query_count=10; conversation_count=10; independent_cluster_count=10; methods=['bm25', 'dense_vector_rag']; evidence=insufficient_for_strong_claims | SHA-256 `42afb22901c2df9e…` |

### public_benchmarks/locomo: methods in the latest run

| Method | Recall@1 | MRR | Mean query latency (ms) |
|---|---:|---:|---:|
| `bm25` | 1 | 1 | 0.1621 |
| `dense_vector_rag` | 0.5 | 0.6567 | 0.2207 |

| `public_benchmarks/locomo_encoder_probe` | [20261221T164441_443641Z](./outputs/public_benchmarks/locomo_encoder_probe/20261221T164441_443641Z/summary.md) | LoCoMo-10 | dataset=LoCoMo-10; task=text-only retrieval using the spiking model's exact text-encoder spike-count representation; seeds=[0]; query_count=10; conversation_count=10 | 3 source file hashes |

### public_benchmarks/locomo_encoder_probe: methods in the latest run

| Method | Recall@1 | MRR | Mean query latency (ms) |
|---|---:|---:|---:|
| `mrr` | n/a | n/a | n/a |
| `recall_at_1` | n/a | n/a | n/a |
| `recall_at_10` | n/a | n/a | n/a |
| `recall_at_5` | n/a | n/a | n/a |

| `public_benchmarks/longmemeval` | [20261223T120345_733250Z](./outputs/public_benchmarks/longmemeval/20261223T120345_733250Z/summary.md) | LongMemEval-S-cleaned | dataset=LongMemEval-S-cleaned; seeds=[0, 1]; query_count=10; independent_cluster_count=10; methods=['bm25', 'dense_vector_rag']; evidence=insufficient_for_strong_claims | SHA-256 `42afb22901c2df9e…` |

### public_benchmarks/longmemeval: methods in the latest run

| Method | Recall@1 | MRR | Mean query latency (ms) |
|---|---:|---:|---:|
| `bm25` | 0.5833 | 0.87 | 0.6227 |
| `dense_vector_rag` | 0.1 | 0.3853 | 0.5362 |

| `public_benchmarks/longmemeval_current_baselines/longmemeval` | [20261003T171933_191278Z](./outputs/public_benchmarks/longmemeval_current_baselines/longmemeval/20261003T171933_191278Z/summary.md) | LongMemEval-S-cleaned | dataset=LongMemEval-S-cleaned; seeds=[0, 1, 2]; query_count=470; independent_cluster_count=470; methods=['bm25', 'dense_vector_rag', 'modern_hopfield', 'neural_associative_memory', 'hipporag_ppr']; evidence=insufficient_for_strong_claims | SHA-256 `512e3da2ad9f71ea…` |

### public_benchmarks/longmemeval_current_baselines/longmemeval: methods in the latest run

| Method | Recall@1 | MRR | Mean query latency (ms) |
|---|---:|---:|---:|
| `bm25` | 0.5324 | 0.8791 | 0.4808 |
| `dense_vector_rag` | 0.1556 | 0.3622 | 0.4625 |
| `hipporag_ppr` | 0.26 | 0.4937 | 319.5 |
| `modern_hopfield` | 0.1556 | 0.3622 | 0.6382 |
| `neural_associative_memory` | 0.1556 | 0.3622 | 0.4985 |

| `public_benchmarks/longmemeval_current_controls/longmemeval` | [20261003T172710_746721Z](./outputs/public_benchmarks/longmemeval_current_controls/longmemeval/20261003T172710_746721Z/summary.md) | LongMemEval-S-cleaned | dataset=LongMemEval-S-cleaned; seeds=[0, 1, 2]; query_count=470; independent_cluster_count=470; methods=['bm25', 'graph_rag', 'snn_memory']; evidence=insufficient_for_strong_claims | SHA-256 `512e3da2ad9f71ea…` |

### public_benchmarks/longmemeval_current_controls/longmemeval: methods in the latest run

| Method | Recall@1 | MRR | Mean query latency (ms) |
|---|---:|---:|---:|
| `bm25` | 0.5324 | 0.8791 | 0.4439 |
| `graph_rag` | 0.03085 | 0.1261 | 61.78 |
| `snn_memory` | 0.05922 | 0.2056 | 6.242 |

| `public_qa/locomo_reader_contexts/locomo` | [20261008T201250_215828Z](./outputs/public_qa/locomo_reader_contexts/locomo/20261008T201250_215828Z/summary.md) | LoCoMo-10 | dataset=LoCoMo-10; seeds=[0]; query_count=1986; conversation_count=10; independent_cluster_count=10; methods=['bm25']; evidence=insufficient_for_strong_claims | SHA-256 `55af752315501d37…` |

### public_qa/locomo_reader_contexts/locomo: methods in the latest run

| Method | Recall@1 | MRR | Mean query latency (ms) |
|---|---:|---:|---:|
| `bm25` | 0.6316 | 0.7815 | 0.05248 |

| `public_qa/longmemeval_reader_contexts/longmemeval` | [20261008T202115_155297Z](./outputs/public_qa/longmemeval_reader_contexts/longmemeval/20261008T202115_155297Z/summary.md) | LongMemEval-S-cleaned | dataset=LongMemEval-S-cleaned; seeds=[0]; query_count=470; independent_cluster_count=470; methods=['bm25']; evidence=insufficient_for_strong_claims | SHA-256 `55af752315501d37…` |

### public_qa/longmemeval_reader_contexts/longmemeval: methods in the latest run

| Method | Recall@1 | MRR | Mean query latency (ms) |
|---|---:|---:|---:|
| `bm25` | 0.5324 | 0.8791 | 1.01 |

| `recurrence_identity_study` | [20261223T142320_807927Z](./outputs/recurrence_identity_study/20261223T142320_807927Z/summary.md) | n/a | seeds=[0, 1, 2]; status=IDENTITY_RECURRENT_DIAGNOSTIC | no source hash recorded |

### recurrence_identity_study: methods in the latest run

| Recurrence scale / stage | Candidate Recall@1 | MRR | Target margin |
|---|---:|---:|---:|
| `scale=0.0|ca1_readout` | 0.1667 | 0.3845 | -0.07736 |
| `scale=0.0|cue` | 0.4583 | 0.6375 | -0.004732 |
| `scale=0.0|early` | 0.125 | 0.3708 | -0.007699 |
| `scale=0.0|ever` | 0.4583 | 0.6444 | -0.004616 |
| `scale=0.0|final_window` | 0 | 0 | 0 |
| `scale=0.0|late` | 0 | 0 | 0 |
| `scale=0.0|oracle_ca1_readout` | 0.08333 | 0.3227 | -0.068 |
| `scale=0.0|oracle_cue` | 0.8333 | 0.9097 | 0.03659 |
| `scale=0.0|oracle_early` | 0 | 0 | 0 |
| `scale=0.0|oracle_ever` | 0.8333 | 0.9097 | 0.03659 |
| `scale=0.0|oracle_final_window` | 0 | 0 | 0 |
| `scale=0.0|oracle_late` | 0 | 0 | 0 |
| `scale=0.5|ca1_readout` | 0.125 | 0.364 | -0.07871 |
| `scale=0.5|cue` | 0.4583 | 0.6219 | -0.005313 |
| `scale=0.5|early` | 0.1667 | 0.3694 | -0.01469 |
| `scale=0.5|ever` | 0.4583 | 0.6179 | -0.006393 |
| `scale=0.5|final_window` | 0 | 0.008333 | -0.0001271 |
| `scale=0.5|late` | 0 | 0.008333 | -0.0001271 |
| `scale=0.5|oracle_ca1_readout` | 0.08333 | 0.3284 | -0.07125 |
| `scale=0.5|oracle_cue` | 0.9167 | 0.9444 | 0.05208 |
| `scale=0.5|oracle_early` | 0.04167 | 0.1653 | -0.001414 |
| `scale=0.5|oracle_ever` | 0.9167 | 0.9444 | 0.05246 |
| `scale=0.5|oracle_final_window` | 0 | 0 | 0 |
| `scale=0.5|oracle_late` | 0 | 0 | 0 |
| `scale=1.0|ca1_readout` | 0.1667 | 0.3724 | -0.07874 |
| `scale=1.0|cue` | 0.4167 | 0.5941 | -0.009167 |
| `scale=1.0|early` | 0.125 | 0.3417 | -0.01183 |
| `scale=1.0|ever` | 0.4167 | 0.5994 | -0.007872 |
| `scale=1.0|final_window` | 0 | 0 | 0 |
| `scale=1.0|late` | 0 | 0 | 0 |
| `scale=1.0|oracle_ca1_readout` | 0.04167 | 0.3002 | -0.07268 |
| `scale=1.0|oracle_cue` | 0.9167 | 0.9444 | 0.05841 |
| `scale=1.0|oracle_early` | 0.04167 | 0.157 | -0.002001 |
| `scale=1.0|oracle_ever` | 0.9167 | 0.9444 | 0.0586 |
| `scale=1.0|oracle_final_window` | 0 | 0 | 0 |
| `scale=1.0|oracle_late` | 0 | 0 | 0 |

| `scoring_audit` | [20261223T145031_461594Z](./outputs/scoring_audit/20261223T145031_461594Z/summary.md) | n/a | status=FROZEN_CUE_SCORING_AUDIT | no source hash recorded |
| `stage_recruitment_study` | [20261223T140758_838214Z](./outputs/stage_recruitment_study/20261223T140758_838214Z/summary.md) | n/a | seeds=[0, 1, 2]; status=COVERAGE_CONTROLLED_DIAGNOSTIC | no source hash recorded |

### stage_recruitment_study: methods in the latest run

| Measurement | Value | Related measure | Value |
|---|---:|---:|---:|
| `ordinary/cue target recall` | 0.5037 | cue precision | 0.804 |
| `ordinary/cue Jaccard` | 0.4485 | cue active cells | 53.67 |
| `ordinary/late-window target recall` | 0 | late precision | 0 |
| `ordinary/late-window Jaccard` | 0 | late active cells | 0 |
| `ordinary/ever target recall` | 0.5346 | ever precision | 0.8082 |
| `ordinary/ever Jaccard` | 0.4735 | ever active cells | 56.67 |
| `ordinary/CA1 exact Recall@1` | 0.125 | CA1 MRR | 0.3408 |
| `oracle=0.25/late target recall` | 0 | late precision | 0 |
| `oracle=0.25/late Jaccard` | 0 | late active cells | 0 |
| `oracle=0.25/CA1 Recall@1` | 0.08333 | CA1 MRR | 0.3284 |
| `oracle=0.5/late target recall` | 0 | late precision | 0 |
| `oracle=0.5/late Jaccard` | 0 | late active cells | 0 |
| `oracle=0.5/CA1 Recall@1` | 0.125 | CA1 MRR | 0.3558 |
| `oracle=0.75/late target recall` | 0 | late precision | 0 |
| `oracle=0.75/late Jaccard` | 0 | late active cells | 0 |
| `oracle=0.75/CA1 Recall@1` | 0.125 | CA1 MRR | 0.3623 |
| `oracle=1.0/late target recall` | 0 | late precision | 0 |
| `oracle=1.0/late Jaccard` | 0 | late active cells | 0 |
| `oracle=1.0/CA1 Recall@1` | 0.1667 | CA1 MRR | 0.3845 |

| `static_identity_study` | [20261223T141924_056106Z](./outputs/static_identity_study/20261223T141924_056106Z/summary.md) | n/a | seeds=[0, 1, 2]; status=STATIC_IDENTITY_DIAGNOSTIC | no source hash recorded |

### static_identity_study: methods in the latest run

| Method | Candidate Recall@1 | MRR | Target margin |
|---|---:|---:|---:|
| `nearest_neighbor` | 1 | 1 | 0.2564 |
| `recurrent` | 0.4167 | 0.5994 | -0.007872 |
| `static_linear_kernel` | 1 | 1 | 3.333 |


## External benchmark interpretation

- LoCoMo-10 is a long-term conversation QA dataset with annotated dialogue evidence IDs. It provides natural text and evidence links, but only ten conversation source clusters and no native SQL/graph-triple track. The upstream repository page did not expose a license file when checked; verify permission and citation requirements before redistribution or publication.
- FB15k-237 provides structured knowledge-graph triples and standard train/validation/test splits. If natural-language text is generated from triples (as in the current runner), this is a generated text view of the same structured fact, not independent text evidence. Report link prediction separately from multimodal binding.
- Wikidata5M combines knowledge-graph triples with a corpus of Wikipedia pages. The added runner creates deterministic entity-disjoint train/development/test partitions and ranks linked records from shared text inputs. Queries are templated from source text and relation labels; candidate text includes the linked object excerpt, so this is not naturally authored QA or answer generation. Wikidata structured data is CC0 and Wikipedia text is generally CC BY-SA 4.0; the project page does not specify a dataset-package license, so release-specific attribution/share-alike terms must be verified before publication or redistribution.
- Archived run summaries are included for transparency, but their reported source revisions may predate current evaluation fixes. Check each run's manifest/source hashes before using it as current evidence.
- The generated report is an index, not a manuscript-ready claim. Use source-disjoint evaluation, matched candidate pools, query/source-group uncertainty, and explicit method reproduction status in any paper.

## Refresh commands

```bash
python tools/run_corrected_research_suite.py
python tools/analyze_paired_synthetic_run.py outputs/corrected_research_runs/<run-id>
python tools/public_dataset_runners.py --dataset locomo --granularity session --seeds 0 --methods spiking_multimodal_memory bm25 semantic_vector_rag --ca3-neuron-backend numpy
python tools/public_dataset_runners.py --dataset fb15k237 --seeds 0 1 2
python tools/wikidata5m_linked_retrieval.py --triples <triples.tsv> --entity-text <entity-text.tsv> --seeds 13 29 47
python tools/generate_evals_report.py
```
