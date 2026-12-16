# LoCoMo Evidence Retrieval Benchmark
- Evidence gate: `insufficient_for_strong_claims`; seeds=3, queries=1986, independent clusters=n/a.
- Dataset: `LoCoMo-10` (10 conversations)
- QA queries: `1986`; evidence-bearing queries: `1977`; no-evidence queries: `9`
- Candidate unit: `conversation session, relevant when it contains an annotated evidence dia_id`; modality track: `dialogue text plus released BLIP image captions`
- Source: [official LoCoMo repository](https://github.com/snap-research/locomo); [ACL 2024 paper](https://aclanthology.org/2024.acl-long.747/)
- Seeds: `[0, 1, 2]`; methods: `['spiking_multimodal_memory', 'bm25', 'dense_vector_rag']`
- Data SHA-256: `79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4`
- Evaluation source SHA-256: `a12df5a5b5b7aa4fca066c23d05074873632b02cd5b04def2b613a41deae9bcf`

Recall@K, Precision@K, and MRR average answerable questions. Precision@K uses K as its denominator. Retrieval accuracy is top-1 evidence accuracy across all queries, counting no-evidence questions as incorrect because this retrieval-only runner has no abstention decision. Raw QA answers are never passed to a method.

## Retrieval quality

Values are means with 95% conversation-cluster bootstrap intervals; latency is mean per query.

| Method | R@1 | R@5 | R@10 | P@1 | P@5 | P@10 | MRR | Retrieval accuracy | Query ms | Fit sec |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bm25` | 0.626 [0.591, 0.657] | 0.865 [0.844, 0.885] | 0.929 [0.914, 0.941] | 0.673 [0.640, 0.706] | 0.200 [0.196, 0.204] | 0.112 [0.108, 0.117] | 0.778 [0.755, 0.801] | 0.670 [0.635, 0.704] | 0.24 | 0.12 |
| `dense_vector_rag` | 0.248 [0.219, 0.280] | 0.573 [0.534, 0.606] | 0.736 [0.702, 0.768] | 0.273 [0.245, 0.302] | 0.134 [0.124, 0.141] | 0.089 [0.084, 0.094] | 0.433 [0.407, 0.459] | 0.271 [0.244, 0.303] | 1.10 | 0.14 |
| `spiking_multimodal_memory` | 0.043 [0.030, 0.065] | 0.201 [0.163, 0.249] | 0.368 [0.312, 0.438] | 0.061 [0.045, 0.085] | 0.056 [0.047, 0.067] | 0.050 [0.042, 0.060] | 0.178 [0.154, 0.207] | 0.061 [0.044, 0.085] | 139.25 | 47.74 |

## Retrieval by QA category

| Method | Category | Queries | R@5 | P@5 | MRR | Top-1 accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `bm25` | `1` | 282 | 0.528 | 0.263 | 0.627 | 0.475 |
| `bm25` | `2` | 321 | 0.859 | 0.187 | 0.731 | 0.614 |
| `bm25` | `3` | 96 | 0.589 | 0.166 | 0.519 | 0.333 |
| `bm25` | `4` | 841 | 0.966 | 0.193 | 0.840 | 0.748 |
| `bm25` | `5` | 446 | 0.948 | 0.190 | 0.843 | 0.760 |
| `dense_vector_rag` | `1` | 282 | 0.337 | 0.179 | 0.394 | 0.216 |
| `dense_vector_rag` | `2` | 321 | 0.487 | 0.105 | 0.351 | 0.178 |
| `dense_vector_rag` | `3` | 96 | 0.362 | 0.110 | 0.305 | 0.146 |
| `dense_vector_rag` | `4` | 841 | 0.663 | 0.133 | 0.476 | 0.325 |
| `dense_vector_rag` | `5` | 446 | 0.657 | 0.131 | 0.462 | 0.300 |
| `spiking_multimodal_memory` | `1` | 282 | 0.285 | 0.150 | 0.356 | 0.191 |
| `spiking_multimodal_memory` | `2` | 321 | 0.228 | 0.051 | 0.180 | 0.056 |
| `spiking_multimodal_memory` | `3` | 96 | 0.300 | 0.103 | 0.247 | 0.073 |
| `spiking_multimodal_memory` | `4` | 841 | 0.169 | 0.034 | 0.134 | 0.034 |
| `spiking_multimodal_memory` | `5` | 446 | 0.168 | 0.034 | 0.131 | 0.029 |

## Paired statistical comparisons

Reference: `spiking_multimodal_memory`. two-sided paired sign-flip permutation over independent clusters. 95% percentile paired-cluster bootstrap. P-values use Benjamini-Hochberg across methods and metrics.
Each evidence query is evaluated against the same candidate units for every method. Resampling and sign flips operate on the source conversation as the independent cluster.

| Method | Metric | Mean delta vs reference | 95% paired CI | p | BH-adjusted p | Conversations | Paired queries |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| `bm25` | `mrr` | 0.591 | [0.543, 0.630] | 0.001953 | 0.002232 | 10 | 1977 |
| `bm25` | `precision_at_1` | 0.602 | [0.555, 0.643] | 0.001953 | 0.002232 | 10 | 1977 |
| `bm25` | `precision_at_10` | 0.060 | [0.052, 0.067] | 0.001953 | 0.002232 | 10 | 1977 |
| `bm25` | `precision_at_5` | 0.142 | [0.129, 0.152] | 0.001953 | 0.002232 | 10 | 1977 |
| `bm25` | `recall_at_1` | 0.574 | [0.528, 0.613] | 0.001953 | 0.002232 | 10 | 1977 |
| `bm25` | `recall_at_10` | 0.547 | [0.479, 0.609] | 0.001953 | 0.002232 | 10 | 1977 |
| `bm25` | `recall_at_5` | 0.654 | [0.598, 0.703] | 0.001953 | 0.002232 | 10 | 1977 |
| `bm25` | `retrieval_accuracy` | 0.599 | [0.549, 0.642] | 0.001953 | 0.002232 | 10 | 1986 |
| `dense_vector_rag` | `mrr` | 0.242 | [0.188, 0.288] | 0.001953 | 0.002232 | 10 | 1977 |
| `dense_vector_rag` | `precision_at_1` | 0.197 | [0.143, 0.242] | 0.003906 | 0.003906 | 10 | 1977 |
| `dense_vector_rag` | `precision_at_10` | 0.037 | [0.031, 0.043] | 0.001953 | 0.002232 | 10 | 1977 |
| `dense_vector_rag` | `precision_at_5` | 0.075 | [0.063, 0.085] | 0.001953 | 0.002232 | 10 | 1977 |
| `dense_vector_rag` | `recall_at_1` | 0.191 | [0.143, 0.234] | 0.001953 | 0.002232 | 10 | 1977 |
| `dense_vector_rag` | `recall_at_10` | 0.357 | [0.306, 0.410] | 0.001953 | 0.002232 | 10 | 1977 |
| `dense_vector_rag` | `recall_at_5` | 0.360 | [0.304, 0.409] | 0.001953 | 0.002232 | 10 | 1977 |
| `dense_vector_rag` | `retrieval_accuracy` | 0.196 | [0.142, 0.241] | 0.003906 | 0.003906 | 10 | 1986 |
