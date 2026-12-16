# LoCoMo Evidence Retrieval Benchmark

- Dataset: `LoCoMo-10` (10 conversations)
- QA queries: `1986`; evidence-bearing queries: `1977`; no-evidence queries: `9`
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
| `bm25` | 0.632 [0.599, 0.660] | 0.863 [0.841, 0.884] | 0.928 [0.913, 0.939] | 0.679 [0.650, 0.708] | 0.200 [0.196, 0.204] | 0.112 [0.107, 0.116] | 0.782 [0.759, 0.803] | 0.676 [0.645, 0.706] | 0.16 | 0.15 | 0.00 |
| `willshaw_associative` | 0.336 [0.307, 0.360] | 0.674 [0.639, 0.705] | 0.823 [0.792, 0.854] | 0.365 [0.333, 0.391] | 0.155 [0.146, 0.165] | 0.099 [0.094, 0.105] | 0.523 [0.493, 0.549] | 0.363 [0.333, 0.390] | 0.14 | 0.21 | 0.00 |
| `storkey_hopfield` | 0.107 [0.092, 0.123] | 0.403 [0.373, 0.433] | 0.631 [0.586, 0.676] | 0.121 [0.103, 0.141] | 0.094 [0.086, 0.103] | 0.076 [0.070, 0.082] | 0.283 [0.262, 0.305] | 0.121 [0.103, 0.140] | 0.25 | 0.66 | 0.00 |
| `sparse_distributed_memory` | 0.035 [0.031, 0.038] | 0.176 [0.161, 0.195] | 0.358 [0.323, 0.401] | 0.044 [0.039, 0.049] | 0.045 [0.041, 0.051] | 0.046 [0.041, 0.051] | 0.157 [0.146, 0.169] | 0.044 [0.039, 0.049] | 0.92 | 0.41 | 0.00 |
| `kanerva_machine_fixed_feature` | 0.034 [0.028, 0.038] | 0.175 [0.158, 0.194] | 0.356 [0.319, 0.404] | 0.043 [0.036, 0.050] | 0.045 [0.041, 0.049] | 0.046 [0.041, 0.052] | 0.157 [0.144, 0.169] | 0.043 [0.036, 0.049] | 1.49 | 0.59 | 0.00 |
| `flyhash_associative` | 0.062 [0.053, 0.072] | 0.242 [0.212, 0.279] | 0.438 [0.399, 0.487] | 0.077 [0.066, 0.089] | 0.061 [0.053, 0.071] | 0.056 [0.050, 0.063] | 0.202 [0.184, 0.223] | 0.077 [0.066, 0.089] | 3.36 | 1.71 | 0.00 |

## Between-seed variation

Per-seed values and mean ± sample SD show run-to-run variation. The confidence intervals in the retrieval table resample evaluation clusters and answer a different question.

| Method | Metric | Per-seed values | Mean ± SD |
| --- | --- | --- | ---: |
| `bm25` | `mrr` | `0.7815, 0.7815, 0.7815` | 0.7815 ± 0.0000 |
| `bm25` | `recall_at_1` | `0.6316, 0.6316, 0.6316` | 0.6316 ± 0.0000 |
| `bm25` | `precision_at_5` | `0.1997, 0.1997, 0.1997` | 0.1997 ± 0.0000 |
| `willshaw_associative` | `mrr` | `0.5232, 0.5232, 0.5232` | 0.5232 ± 0.0000 |
| `willshaw_associative` | `recall_at_1` | `0.3357, 0.3357, 0.3357` | 0.3357 ± 0.0000 |
| `willshaw_associative` | `precision_at_5` | `0.1554, 0.1554, 0.1554` | 0.1554 ± 0.0000 |
| `storkey_hopfield` | `mrr` | `0.2834, 0.2834, 0.2834` | 0.2834 ± 0.0000 |
| `storkey_hopfield` | `recall_at_1` | `0.1073, 0.1073, 0.1073` | 0.1073 ± 0.0000 |
| `storkey_hopfield` | `precision_at_5` | `0.0943, 0.0943, 0.0943` | 0.0943 ± 0.0000 |
| `sparse_distributed_memory` | `mrr` | `0.1570, 0.1643, 0.1509` | 0.1574 ± 0.0067 |
| `sparse_distributed_memory` | `recall_at_1` | `0.0347, 0.0364, 0.0329` | 0.0347 ± 0.0018 |
| `sparse_distributed_memory` | `precision_at_5` | `0.0448, 0.0487, 0.0428` | 0.0454 ± 0.0030 |
| `kanerva_machine_fixed_feature` | `mrr` | `0.1602, 0.1564, 0.1533` | 0.1566 ± 0.0035 |
| `kanerva_machine_fixed_feature` | `recall_at_1` | `0.0373, 0.0288, 0.0349` | 0.0337 ± 0.0044 |
| `kanerva_machine_fixed_feature` | `precision_at_5` | `0.0460, 0.0470, 0.0422` | 0.0451 ± 0.0026 |
| `flyhash_associative` | `mrr` | `0.1903, 0.1940, 0.2223` | 0.2022 ± 0.0175 |
| `flyhash_associative` | `recall_at_1` | `0.0493, 0.0603, 0.0766` | 0.0621 ± 0.0137 |
| `flyhash_associative` | `precision_at_5` | `0.0584, 0.0571, 0.0682` | 0.0612 ± 0.0061 |

## Retrieval by QA category

| Method | Category | Queries | R@5 | P@5 | MRR | Top-1 accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `bm25` | `1` | 282 | 0.527 | 0.262 | 0.621 | 0.468 |
| `bm25` | `2` | 321 | 0.856 | 0.186 | 0.733 | 0.620 |
| `bm25` | `3` | 96 | 0.582 | 0.166 | 0.538 | 0.365 |
| `bm25` | `4` | 841 | 0.964 | 0.193 | 0.843 | 0.754 |
| `bm25` | `5` | 446 | 0.946 | 0.189 | 0.850 | 0.769 |
| `willshaw_associative` | `1` | 282 | 0.391 | 0.201 | 0.473 | 0.291 |
| `willshaw_associative` | `2` | 321 | 0.594 | 0.128 | 0.424 | 0.255 |
| `willshaw_associative` | `3` | 96 | 0.507 | 0.139 | 0.391 | 0.208 |
| `willshaw_associative` | `4` | 841 | 0.768 | 0.154 | 0.564 | 0.413 |
| `willshaw_associative` | `5` | 446 | 0.765 | 0.153 | 0.575 | 0.426 |
| `storkey_hopfield` | `1` | 282 | 0.248 | 0.132 | 0.318 | 0.131 |
| `storkey_hopfield` | `2` | 321 | 0.331 | 0.071 | 0.244 | 0.097 |
| `storkey_hopfield` | `3` | 96 | 0.231 | 0.072 | 0.215 | 0.062 |
| `storkey_hopfield` | `4` | 841 | 0.468 | 0.094 | 0.293 | 0.132 |
| `storkey_hopfield` | `5` | 446 | 0.464 | 0.093 | 0.286 | 0.123 |
| `sparse_distributed_memory` | `1` | 282 | 0.178 | 0.095 | 0.243 | 0.090 |
| `sparse_distributed_memory` | `2` | 321 | 0.204 | 0.045 | 0.162 | 0.042 |
| `sparse_distributed_memory` | `3` | 96 | 0.165 | 0.057 | 0.184 | 0.062 |
| `sparse_distributed_memory` | `4` | 841 | 0.166 | 0.033 | 0.136 | 0.034 |
| `sparse_distributed_memory` | `5` | 446 | 0.177 | 0.035 | 0.136 | 0.031 |
| `kanerva_machine_fixed_feature` | `1` | 282 | 0.172 | 0.094 | 0.241 | 0.082 |
| `kanerva_machine_fixed_feature` | `2` | 321 | 0.209 | 0.046 | 0.167 | 0.052 |
| `kanerva_machine_fixed_feature` | `3` | 96 | 0.201 | 0.061 | 0.205 | 0.076 |
| `kanerva_machine_fixed_feature` | `4` | 841 | 0.168 | 0.034 | 0.132 | 0.029 |
| `kanerva_machine_fixed_feature` | `5` | 446 | 0.161 | 0.032 | 0.133 | 0.031 |
| `flyhash_associative` | `1` | 282 | 0.230 | 0.121 | 0.299 | 0.134 |
| `flyhash_associative` | `2` | 321 | 0.262 | 0.057 | 0.199 | 0.078 |
| `flyhash_associative` | `3` | 96 | 0.181 | 0.065 | 0.221 | 0.087 |
| `flyhash_associative` | `4` | 841 | 0.240 | 0.048 | 0.178 | 0.062 |
| `flyhash_associative` | `5` | 446 | 0.253 | 0.051 | 0.185 | 0.067 |

## Paired statistical comparisons

Reference: `bm25`. two-sided paired sign-flip permutation over independent clusters. 95% percentile paired-cluster bootstrap. P-values use Benjamini-Hochberg across methods and metrics.
Each evidence query is evaluated against the same candidate units for every method. Resampling and sign flips operate on the source conversation as the independent cluster.

| Method | Metric | Mean delta vs reference | 95% paired CI | p | BH-adjusted p | Conversations | Paired queries |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| `willshaw_associative` | `recall_at_1` | -0.302 | [-0.339, -0.258] | 0.001953 | 0.001953 | 10 | 1977 |
| `willshaw_associative` | `recall_at_5` | -0.193 | [-0.221, -0.163] | 0.001953 | 0.001953 | 10 | 1977 |
| `willshaw_associative` | `recall_at_10` | -0.103 | [-0.126, -0.078] | 0.001953 | 0.001953 | 10 | 1977 |
| `willshaw_associative` | `precision_at_1` | -0.320 | [-0.353, -0.280] | 0.001953 | 0.001953 | 10 | 1977 |
| `willshaw_associative` | `precision_at_5` | -0.045 | [-0.052, -0.038] | 0.001953 | 0.001953 | 10 | 1977 |
| `willshaw_associative` | `precision_at_10` | -0.012 | [-0.015, -0.009] | 0.001953 | 0.001953 | 10 | 1977 |
| `willshaw_associative` | `mrr` | -0.262 | [-0.289, -0.229] | 0.001953 | 0.001953 | 10 | 1977 |
| `willshaw_associative` | `retrieval_accuracy` | -0.318 | [-0.353, -0.278] | 0.001953 | 0.001953 | 10 | 1986 |
| `storkey_hopfield` | `recall_at_1` | -0.523 | [-0.549, -0.493] | 0.001953 | 0.001953 | 10 | 1977 |
| `storkey_hopfield` | `recall_at_5` | -0.459 | [-0.491, -0.427] | 0.001953 | 0.001953 | 10 | 1977 |
| `storkey_hopfield` | `recall_at_10` | -0.292 | [-0.332, -0.247] | 0.001953 | 0.001953 | 10 | 1977 |
| `storkey_hopfield` | `precision_at_1` | -0.556 | [-0.582, -0.525] | 0.001953 | 0.001953 | 10 | 1977 |
| `storkey_hopfield` | `precision_at_5` | -0.105 | [-0.111, -0.098] | 0.001953 | 0.001953 | 10 | 1977 |
| `storkey_hopfield` | `precision_at_10` | -0.035 | [-0.039, -0.030] | 0.001953 | 0.001953 | 10 | 1977 |
| `storkey_hopfield` | `mrr` | -0.496 | [-0.522, -0.469] | 0.001953 | 0.001953 | 10 | 1977 |
| `storkey_hopfield` | `retrieval_accuracy` | -0.553 | [-0.580, -0.522] | 0.001953 | 0.001953 | 10 | 1986 |
| `sparse_distributed_memory` | `recall_at_1` | -0.595 | [-0.621, -0.566] | 0.001953 | 0.001953 | 10 | 1977 |
| `sparse_distributed_memory` | `recall_at_5` | -0.682 | [-0.708, -0.656] | 0.001953 | 0.001953 | 10 | 1977 |
| `sparse_distributed_memory` | `recall_at_10` | -0.560 | [-0.602, -0.519] | 0.001953 | 0.001953 | 10 | 1977 |
| `sparse_distributed_memory` | `precision_at_1` | -0.632 | [-0.659, -0.604] | 0.001953 | 0.001953 | 10 | 1977 |
| `sparse_distributed_memory` | `precision_at_5` | -0.153 | [-0.160, -0.146] | 0.001953 | 0.001953 | 10 | 1977 |
| `sparse_distributed_memory` | `precision_at_10` | -0.065 | [-0.070, -0.059] | 0.001953 | 0.001953 | 10 | 1977 |
| `sparse_distributed_memory` | `mrr` | -0.620 | [-0.645, -0.596] | 0.001953 | 0.001953 | 10 | 1977 |
| `sparse_distributed_memory` | `retrieval_accuracy` | -0.629 | [-0.657, -0.599] | 0.001953 | 0.001953 | 10 | 1986 |
| `kanerva_machine_fixed_feature` | `recall_at_1` | -0.596 | [-0.624, -0.565] | 0.001953 | 0.001953 | 10 | 1977 |
| `kanerva_machine_fixed_feature` | `recall_at_5` | -0.682 | [-0.711, -0.655] | 0.001953 | 0.001953 | 10 | 1977 |
| `kanerva_machine_fixed_feature` | `recall_at_10` | -0.559 | [-0.604, -0.512] | 0.001953 | 0.001953 | 10 | 1977 |
| `kanerva_machine_fixed_feature` | `precision_at_1` | -0.633 | [-0.662, -0.605] | 0.001953 | 0.001953 | 10 | 1977 |
| `kanerva_machine_fixed_feature` | `precision_at_5` | -0.153 | [-0.160, -0.146] | 0.001953 | 0.001953 | 10 | 1977 |
| `kanerva_machine_fixed_feature` | `precision_at_10` | -0.064 | [-0.071, -0.058] | 0.001953 | 0.001953 | 10 | 1977 |
| `kanerva_machine_fixed_feature` | `mrr` | -0.620 | [-0.647, -0.594] | 0.001953 | 0.001953 | 10 | 1977 |
| `kanerva_machine_fixed_feature` | `retrieval_accuracy` | -0.630 | [-0.659, -0.600] | 0.001953 | 0.001953 | 10 | 1986 |
| `flyhash_associative` | `recall_at_1` | -0.567 | [-0.592, -0.537] | 0.001953 | 0.001953 | 10 | 1977 |
| `flyhash_associative` | `recall_at_5` | -0.613 | [-0.650, -0.573] | 0.001953 | 0.001953 | 10 | 1977 |
| `flyhash_associative` | `recall_at_10` | -0.477 | [-0.524, -0.422] | 0.001953 | 0.001953 | 10 | 1977 |
| `flyhash_associative` | `precision_at_1` | -0.598 | [-0.624, -0.567] | 0.001953 | 0.001953 | 10 | 1977 |
| `flyhash_associative` | `precision_at_5` | -0.136 | [-0.145, -0.126] | 0.001953 | 0.001953 | 10 | 1977 |
| `flyhash_associative` | `precision_at_10` | -0.054 | [-0.060, -0.047] | 0.001953 | 0.001953 | 10 | 1977 |
| `flyhash_associative` | `mrr` | -0.574 | [-0.599, -0.544] | 0.001953 | 0.001953 | 10 | 1977 |
| `flyhash_associative` | `retrieval_accuracy` | -0.596 | [-0.624, -0.565] | 0.001953 | 0.001953 | 10 | 1986 |
