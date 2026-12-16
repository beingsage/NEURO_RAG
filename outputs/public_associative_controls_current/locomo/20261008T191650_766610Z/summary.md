# LoCoMo Evidence Retrieval Benchmark

- Dataset: `LoCoMo-10` (9 conversations)
- QA queries: `12`; evidence-bearing queries: `11`; no-evidence queries: `1`
- Candidate unit: `conversation session, relevant when it contains an annotated evidence dia_id`; modality track: `dialogue text plus released BLIP image captions`
- Source: [official LoCoMo repository](https://github.com/snap-research/locomo); [ACL 2024 paper](https://aclanthology.org/2024.acl-long.747/)
- Seeds: `[0, 1, 2]`; methods: `['bm25', 'willshaw_associative', 'storkey_hopfield', 'sparse_distributed_memory', 'kanerva_machine_fixed_feature', 'flyhash_associative']`
- Data SHA-256: `79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4`
- Evaluation source SHA-256: `55af752315501d376ea18596d9fbdc238f4423785425c6f85fee695b7d1c7252`

Recall@K, Precision@K, and MRR average answerable questions. Precision@K uses K as its denominator. Retrieval accuracy is top-1 evidence accuracy across all queries, counting no-evidence questions as incorrect because this retrieval-only runner has no abstention decision. Raw QA answers are never passed to a method.

## Method implementation notes

| Method | Status | Protocol | Reference |
| --- | --- | --- | --- |
| `bm25` | `standard_baseline` | Okapi BM25 over the shared candidate text; k1=1.5, b=0.75, Robertson-Sparck Jones IDF | [paper](https://doi.org/10.1561/1500000019) |
| `flyhash_associative` | `algorithmic_adaptation_fixed_representation` | seeded sparse random projection followed by fixed winner-take-all hashing; candidate codes ranked by binary overlap | [paper](https://arxiv.org/abs/2001.04907) |
| `kanerva_machine_fixed_feature` | `algorithmic_adaptation_fixed_representation` | seeded binary hard locations with distributed address writes and distance-weighted episode votes; fixed hashed features, not a learned Kanerva Machine encoder | [paper](https://arxiv.org/abs/1804.01756) |
| `sparse_distributed_memory` | `algorithmic_adaptation_fixed_representation` | seeded random binary hard locations; nearest-address writes and weighted neighborhood reads into episode votes | [paper](https://ntrs.nasa.gov/citations/19890017031) |
| `storkey_hopfield` | `algorithmic_adaptation_fixed_representation` | bipolar hashed candidate patterns; symmetric Storkey local-field updates; three synchronous retrieval steps; no learned encoder | [paper](https://doi.org/10.1049/el:19971233) |
| `willshaw_associative` | `algorithmic_adaptation_fixed_representation` | binary feature-hashed Willshaw matrix; feature bits address one-hot episode outputs; threshold-free vote ranking | [paper](https://doi.org/10.1038/222960a0) |

## Retrieval quality

Values are means with 95% conversation-cluster bootstrap intervals; query latency excludes batch query preparation, which is reported separately.

| Method | R@1 | R@5 | R@10 | P@1 | P@5 | P@10 | MRR | Retrieval accuracy | Query ms | Fit sec | Query prep sec |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bm25` | 0.773 [0.550, 0.958] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.818 [0.583, 1.000] | 0.218 [0.200, 0.250] | 0.109 [0.100, 0.127] | 0.882 [0.700, 1.000] | 0.750 [0.500, 1.000] | 0.11 | 0.07 | 0.00 |
| `willshaw_associative` | 0.364 [0.100, 0.600] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.364 [0.100, 0.636] | 0.218 [0.200, 0.250] | 0.109 [0.100, 0.127] | 0.586 [0.404, 0.770] | 0.333 [0.091, 0.583] | 0.16 | 0.11 | 0.00 |
| `storkey_hopfield` | 0.091 [0.000, 0.333] | 0.409 [0.111, 0.682] | 0.864 [0.636, 1.000] | 0.091 [0.000, 0.300] | 0.091 [0.025, 0.156] | 0.091 [0.067, 0.100] | 0.296 [0.157, 0.480] | 0.083 [0.000, 0.300] | 0.24 | 0.34 | 0.00 |
| `sparse_distributed_memory` | 0.030 [0.000, 0.083] | 0.227 [0.033, 0.485] | 0.394 [0.148, 0.667] | 0.030 [0.000, 0.083] | 0.048 [0.008, 0.100] | 0.045 [0.019, 0.069] | 0.158 [0.071, 0.272] | 0.028 [0.000, 0.077] | 0.68 | 0.23 | 0.00 |
| `kanerva_machine_fixed_feature` | 0.091 [0.000, 0.250] | 0.167 [0.014, 0.347] | 0.379 [0.133, 0.653] | 0.091 [0.000, 0.250] | 0.036 [0.005, 0.072] | 0.042 [0.017, 0.067] | 0.170 [0.063, 0.334] | 0.083 [0.000, 0.231] | 1.15 | 0.38 | 0.00 |
| `flyhash_associative` | 0.121 [0.000, 0.278] | 0.212 [0.000, 0.472] | 0.470 [0.296, 0.628] | 0.152 [0.000, 0.306] | 0.048 [0.000, 0.100] | 0.052 [0.033, 0.067] | 0.241 [0.077, 0.408] | 0.139 [0.000, 0.282] | 4.65 | 1.97 | 0.00 |

## Between-seed variation

Per-seed values and mean ± sample SD show run-to-run variation. The confidence intervals in the retrieval table resample evaluation clusters and answer a different question.

| Method | Metric | Per-seed values | Mean ± SD |
| --- | --- | --- | ---: |
| `bm25` | `mrr` | `0.8818, 0.8818, 0.8818` | 0.8818 ± 0.0000 |
| `bm25` | `recall_at_1` | `0.7727, 0.7727, 0.7727` | 0.7727 ± 0.0000 |
| `bm25` | `precision_at_5` | `0.2182, 0.2182, 0.2182` | 0.2182 ± 0.0000 |
| `willshaw_associative` | `mrr` | `0.5864, 0.5864, 0.5864` | 0.5864 ± 0.0000 |
| `willshaw_associative` | `recall_at_1` | `0.3636, 0.3636, 0.3636` | 0.3636 ± 0.0000 |
| `willshaw_associative` | `precision_at_5` | `0.2182, 0.2182, 0.2182` | 0.2182 ± 0.0000 |
| `storkey_hopfield` | `mrr` | `0.2957, 0.2957, 0.2957` | 0.2957 ± 0.0000 |
| `storkey_hopfield` | `recall_at_1` | `0.0909, 0.0909, 0.0909` | 0.0909 ± 0.0000 |
| `storkey_hopfield` | `precision_at_5` | `0.0909, 0.0909, 0.0909` | 0.0909 ± 0.0000 |
| `sparse_distributed_memory` | `mrr` | `0.1738, 0.1758, 0.1242` | 0.1580 ± 0.0293 |
| `sparse_distributed_memory` | `recall_at_1` | `0.0909, 0.0000, 0.0000` | 0.0303 ± 0.0525 |
| `sparse_distributed_memory` | `precision_at_5` | `0.0364, 0.0545, 0.0545` | 0.0485 ± 0.0105 |
| `kanerva_machine_fixed_feature` | `mrr` | `0.1583, 0.1773, 0.1738` | 0.1698 ± 0.0101 |
| `kanerva_machine_fixed_feature` | `recall_at_1` | `0.0909, 0.0909, 0.0909` | 0.0909 ± 0.0000 |
| `kanerva_machine_fixed_feature` | `precision_at_5` | `0.0364, 0.0364, 0.0364` | 0.0364 ± 0.0000 |
| `flyhash_associative` | `mrr` | `0.2284, 0.1600, 0.3352` | 0.2412 ± 0.0883 |
| `flyhash_associative` | `recall_at_1` | `0.1364, 0.0000, 0.2273` | 0.1212 ± 0.1144 |
| `flyhash_associative` | `precision_at_5` | `0.0364, 0.0545, 0.0545` | 0.0485 ± 0.0105 |

## Retrieval by QA category

| Method | Category | Queries | R@5 | P@5 | MRR | Top-1 accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `bm25` | `1` | 1 | 1.000 | 0.400 | 1.000 | 1.000 |
| `bm25` | `2` | 3 | 1.000 | 0.200 | 0.833 | 0.667 |
| `bm25` | `3` | 1 | n/a | n/a | n/a | 0.000 |
| `bm25` | `4` | 4 | 1.000 | 0.200 | 0.800 | 0.750 |
| `bm25` | `5` | 3 | 1.000 | 0.200 | 1.000 | 1.000 |
| `willshaw_associative` | `1` | 1 | 1.000 | 0.400 | 0.500 | 0.000 |
| `willshaw_associative` | `2` | 3 | 1.000 | 0.200 | 0.556 | 0.333 |
| `willshaw_associative` | `3` | 1 | n/a | n/a | n/a | 0.000 |
| `willshaw_associative` | `4` | 4 | 1.000 | 0.200 | 0.508 | 0.250 |
| `willshaw_associative` | `5` | 3 | 1.000 | 0.200 | 0.750 | 0.667 |
| `storkey_hopfield` | `1` | 1 | 0.500 | 0.200 | 0.250 | 0.000 |
| `storkey_hopfield` | `2` | 3 | 0.333 | 0.067 | 0.423 | 0.333 |
| `storkey_hopfield` | `3` | 1 | n/a | n/a | n/a | 0.000 |
| `storkey_hopfield` | `4` | 4 | 0.250 | 0.050 | 0.159 | 0.000 |
| `storkey_hopfield` | `5` | 3 | 0.667 | 0.133 | 0.367 | 0.000 |
| `sparse_distributed_memory` | `1` | 1 | 0.167 | 0.067 | 0.256 | 0.000 |
| `sparse_distributed_memory` | `2` | 3 | 0.444 | 0.089 | 0.262 | 0.111 |
| `sparse_distributed_memory` | `3` | 1 | n/a | n/a | n/a | 0.000 |
| `sparse_distributed_memory` | `4` | 4 | 0.083 | 0.017 | 0.074 | 0.000 |
| `sparse_distributed_memory` | `5` | 3 | 0.222 | 0.044 | 0.133 | 0.000 |
| `kanerva_machine_fixed_feature` | `1` | 1 | 0.167 | 0.067 | 0.113 | 0.000 |
| `kanerva_machine_fixed_feature` | `2` | 3 | 0.556 | 0.111 | 0.412 | 0.333 |
| `kanerva_machine_fixed_feature` | `3` | 1 | n/a | n/a | n/a | 0.000 |
| `kanerva_machine_fixed_feature` | `4` | 4 | 0.000 | 0.000 | 0.059 | 0.000 |
| `kanerva_machine_fixed_feature` | `5` | 3 | 0.000 | 0.000 | 0.094 | 0.000 |
| `flyhash_associative` | `1` | 1 | 0.333 | 0.133 | 0.697 | 0.667 |
| `flyhash_associative` | `2` | 3 | 0.222 | 0.044 | 0.218 | 0.111 |
| `flyhash_associative` | `3` | 1 | n/a | n/a | n/a | 0.000 |
| `flyhash_associative` | `4` | 4 | 0.000 | 0.000 | 0.077 | 0.000 |
| `flyhash_associative` | `5` | 3 | 0.444 | 0.089 | 0.331 | 0.222 |

## Paired statistical comparisons

Reference: `bm25`. two-sided paired sign-flip permutation over independent clusters. 95% percentile paired-cluster bootstrap. P-values use Benjamini-Hochberg across methods and metrics.
Each evidence query is evaluated against the same candidate units for every method. Resampling and sign flips operate on the source conversation as the independent cluster.

| Method | Metric | Mean delta vs reference | 95% paired CI | p | BH-adjusted p | Conversations | Paired queries |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| `willshaw_associative` | `recall_at_1` | -0.406 | [-0.750, -0.125] | 0.125 | 0.1471 | 8 | 11 |
| `willshaw_associative` | `recall_at_5` | 0.000 | [0.000, 0.000] | 1 | 1 | 8 | 11 |
| `willshaw_associative` | `recall_at_10` | 0.000 | [0.000, 0.000] | 1 | 1 | 8 | 11 |
| `willshaw_associative` | `precision_at_1` | -0.438 | [-0.750, -0.125] | 0.125 | 0.1471 | 8 | 11 |
| `willshaw_associative` | `precision_at_5` | 0.000 | [0.000, 0.000] | 1 | 1 | 8 | 11 |
| `willshaw_associative` | `precision_at_10` | 0.000 | [0.000, 0.000] | 1 | 1 | 8 | 11 |
| `willshaw_associative` | `mrr` | -0.276 | [-0.484, -0.094] | 0.0625 | 0.08065 | 8 | 11 |
| `willshaw_associative` | `retrieval_accuracy` | -0.389 | [-0.722, -0.111] | 0.125 | 0.1471 | 9 | 12 |
| `storkey_hopfield` | `recall_at_1` | -0.656 | [-0.906, -0.344] | 0.03125 | 0.04167 | 8 | 11 |
| `storkey_hopfield` | `recall_at_5` | -0.594 | [-0.875, -0.281] | 0.03125 | 0.04167 | 8 | 11 |
| `storkey_hopfield` | `recall_at_10` | -0.156 | [-0.406, 0.000] | 0.5 | 0.5556 | 8 | 11 |
| `storkey_hopfield` | `precision_at_1` | -0.688 | [-0.938, -0.375] | 0.03125 | 0.04167 | 8 | 11 |
| `storkey_hopfield` | `precision_at_5` | -0.125 | [-0.175, -0.063] | 0.03125 | 0.04167 | 8 | 11 |
| `storkey_hopfield` | `precision_at_10` | -0.019 | [-0.044, 0.000] | 0.5 | 0.5556 | 8 | 11 |
| `storkey_hopfield` | `mrr` | -0.563 | [-0.773, -0.326] | 0.01562 | 0.025 | 8 | 11 |
| `storkey_hopfield` | `retrieval_accuracy` | -0.611 | [-0.889, -0.278] | 0.03125 | 0.04167 | 9 | 12 |
| `sparse_distributed_memory` | `recall_at_1` | -0.760 | [-0.958, -0.500] | 0.01562 | 0.025 | 8 | 11 |
| `sparse_distributed_memory` | `recall_at_5` | -0.802 | [-0.958, -0.594] | 0.007812 | 0.025 | 8 | 11 |
| `sparse_distributed_memory` | `recall_at_10` | -0.667 | [-0.875, -0.417] | 0.01562 | 0.025 | 8 | 11 |
| `sparse_distributed_memory` | `precision_at_1` | -0.792 | [-1.000, -0.500] | 0.01562 | 0.025 | 8 | 11 |
| `sparse_distributed_memory` | `precision_at_5` | -0.171 | [-0.208, -0.121] | 0.007812 | 0.025 | 8 | 11 |
| `sparse_distributed_memory` | `precision_at_10` | -0.069 | [-0.090, -0.044] | 0.01562 | 0.025 | 8 | 11 |
| `sparse_distributed_memory` | `mrr` | -0.734 | [-0.886, -0.542] | 0.007812 | 0.025 | 8 | 11 |
| `sparse_distributed_memory` | `retrieval_accuracy` | -0.704 | [-0.944, -0.426] | 0.01562 | 0.025 | 9 | 12 |
| `kanerva_machine_fixed_feature` | `recall_at_1` | -0.719 | [-0.938, -0.469] | 0.01562 | 0.025 | 8 | 11 |
| `kanerva_machine_fixed_feature` | `recall_at_5` | -0.844 | [-0.990, -0.656] | 0.007812 | 0.025 | 8 | 11 |
| `kanerva_machine_fixed_feature` | `recall_at_10` | -0.677 | [-0.885, -0.427] | 0.01562 | 0.025 | 8 | 11 |
| `kanerva_machine_fixed_feature` | `precision_at_1` | -0.750 | [-0.938, -0.500] | 0.01562 | 0.025 | 8 | 11 |
| `kanerva_machine_fixed_feature` | `precision_at_5` | -0.179 | [-0.217, -0.138] | 0.007812 | 0.025 | 8 | 11 |
| `kanerva_machine_fixed_feature` | `precision_at_10` | -0.071 | [-0.092, -0.046] | 0.01562 | 0.025 | 8 | 11 |
| `kanerva_machine_fixed_feature` | `mrr` | -0.727 | [-0.903, -0.514] | 0.007812 | 0.025 | 8 | 11 |
| `kanerva_machine_fixed_feature` | `retrieval_accuracy` | -0.667 | [-0.889, -0.389] | 0.01562 | 0.025 | 9 | 12 |
| `flyhash_associative` | `recall_at_1` | -0.698 | [-0.938, -0.438] | 0.01562 | 0.025 | 8 | 11 |
| `flyhash_associative` | `recall_at_5` | -0.854 | [-1.000, -0.646] | 0.007812 | 0.025 | 8 | 11 |
| `flyhash_associative` | `recall_at_10` | -0.573 | [-0.729, -0.406] | 0.007812 | 0.025 | 8 | 11 |
| `flyhash_associative` | `precision_at_1` | -0.708 | [-0.938, -0.458] | 0.01562 | 0.025 | 8 | 11 |
| `flyhash_associative` | `precision_at_5` | -0.179 | [-0.200, -0.138] | 0.007812 | 0.025 | 8 | 11 |
| `flyhash_associative` | `precision_at_10` | -0.060 | [-0.077, -0.044] | 0.007812 | 0.025 | 8 | 11 |
| `flyhash_associative` | `mrr` | -0.678 | [-0.852, -0.481] | 0.007812 | 0.025 | 8 | 11 |
| `flyhash_associative` | `retrieval_accuracy` | -0.630 | [-0.870, -0.352] | 0.01562 | 0.025 | 9 | 12 |
