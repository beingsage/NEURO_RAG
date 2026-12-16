# LoCoMo Evidence Retrieval Benchmark
- Evidence gate: `insufficient_for_strong_claims`; seeds=3, queries=25, independent clusters=n/a.
- Dataset: `LoCoMo-10` (10 conversations)
- QA queries: `25`; evidence-bearing queries: `25`; no-evidence queries: `0`
- Candidate unit: `conversation session, relevant when it contains an annotated evidence dia_id`; modality track: `dialogue text plus released BLIP image captions`
- Source: [official LoCoMo repository](https://github.com/snap-research/locomo); [ACL 2024 paper](https://aclanthology.org/2024.acl-long.747/)
- Seeds: `[0, 1, 2]`; methods: `['spiking_multimodal_memory', 'bm25', 'dense_vector_rag', 'semantic_vector_rag']`
- Data SHA-256: `79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4`
- Evaluation source SHA-256: `042e86915fd444d0f575418e9c2e9d57611a859039e6829fc329cad16ebb2cb7`

Recall@K, Precision@K, and MRR average answerable questions. Precision@K uses K as its denominator. Retrieval accuracy is top-1 evidence accuracy across all queries, counting no-evidence questions as incorrect because this retrieval-only runner has no abstention decision. Raw QA answers are never passed to a method.

## Method implementation notes

| Method | Status | Protocol | Reference |
| --- | --- | --- | --- |
| `bm25` | `standard_baseline` | BM25 over the same candidate text representation and query tokenization | [paper](https://en.wikipedia.org/wiki/Okapi_BM25) |
| `dense_vector_rag` | `standard_baseline` | exact cosine retrieval over tf-idf or unigram-count vectors with no learned encoder | [paper](https://arxiv.org/abs/2004.04265) |
| `semantic_vector_rag` | `public_backbone_retrieval` | exact cosine retrieval over frozen MiniLM sentence embeddings with pinned revision | [paper](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) |
| `spiking_multimodal_memory` | `core_method_implementation` | full retriever implementation with CA3/DG/CA1 memory stack and deterministic evidence scoring | n/a |

## Retrieval quality

Values are means with 95% conversation-cluster bootstrap intervals; latency is mean per query.

| Method | R@1 | R@5 | R@10 | P@1 | P@5 | P@10 | MRR | Retrieval accuracy | Query ms | Fit sec |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `spiking_multimodal_memory` | 0.018 [0.000, 0.044] | 0.095 [0.047, 0.148] | 0.208 [0.122, 0.285] | 0.027 [0.000, 0.061] | 0.032 [0.015, 0.049] | 0.032 [0.020, 0.042] | 0.133 [0.097, 0.173] | 0.027 [0.000, 0.061] | 1268.50 | 395.14 |
| `bm25` | 0.775 [0.626, 0.913] | 0.864 [0.717, 0.982] | 0.979 [0.950, 1.000] | 0.880 [0.760, 1.000] | 0.216 [0.174, 0.258] | 0.128 [0.105, 0.152] | 0.910 [0.812, 1.000] | 0.880 [0.760, 1.000] | 0.32 | 0.14 |
| `dense_vector_rag` | 0.513 [0.387, 0.652] | 0.783 [0.632, 0.937] | 0.864 [0.781, 0.954] | 0.560 [0.448, 0.682] | 0.184 [0.144, 0.217] | 0.108 [0.091, 0.127] | 0.680 [0.564, 0.795] | 0.560 [0.444, 0.682] | 1.53 | 0.16 |
| `semantic_vector_rag` | 0.133 [0.000, 0.256] | 0.376 [0.206, 0.541] | 0.543 [0.352, 0.729] | 0.160 [0.000, 0.320] | 0.104 [0.058, 0.152] | 0.076 [0.044, 0.108] | 0.318 [0.182, 0.459] | 0.160 [0.000, 0.321] | 5.27 | 8.89 |

## Retrieval by QA category

| Method | Category | Queries | R@5 | P@5 | MRR | Top-1 accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `spiking_multimodal_memory` | `1` | 2 | 0.183 | 0.133 | 0.214 | 0.000 |
| `spiking_multimodal_memory` | `2` | 2 | 0.167 | 0.033 | 0.140 | 0.000 |
| `spiking_multimodal_memory` | `3` | 3 | 0.111 | 0.067 | 0.245 | 0.111 |
| `spiking_multimodal_memory` | `4` | 11 | 0.121 | 0.024 | 0.132 | 0.030 |
| `spiking_multimodal_memory` | `5` | 7 | 0.000 | 0.000 | 0.061 | 0.000 |
| `bm25` | `1` | 2 | 0.800 | 0.500 | 1.000 | 1.000 |
| `bm25` | `2` | 2 | 0.500 | 0.100 | 0.571 | 0.500 |
| `bm25` | `3` | 3 | 0.667 | 0.267 | 1.000 | 1.000 |
| `bm25` | `4` | 11 | 0.909 | 0.182 | 0.874 | 0.818 |
| `bm25` | `5` | 7 | 1.000 | 0.200 | 1.000 | 1.000 |
| `dense_vector_rag` | `1` | 2 | 0.450 | 0.300 | 0.750 | 0.500 |
| `dense_vector_rag` | `2` | 2 | 1.000 | 0.200 | 0.417 | 0.000 |
| `dense_vector_rag` | `3` | 3 | 0.222 | 0.133 | 0.464 | 0.333 |
| `dense_vector_rag` | `4` | 11 | 0.909 | 0.182 | 0.655 | 0.545 |
| `dense_vector_rag` | `5` | 7 | 0.857 | 0.171 | 0.867 | 0.857 |
| `semantic_vector_rag` | `1` | 2 | 0.200 | 0.200 | 0.312 | 0.000 |
| `semantic_vector_rag` | `2` | 2 | 0.500 | 0.100 | 0.281 | 0.000 |
| `semantic_vector_rag` | `3` | 3 | 0.333 | 0.200 | 0.431 | 0.333 |
| `semantic_vector_rag` | `4` | 11 | 0.273 | 0.055 | 0.278 | 0.182 |
| `semantic_vector_rag` | `5` | 7 | 0.571 | 0.114 | 0.343 | 0.143 |

## Paired statistical comparisons

Reference: `spiking_multimodal_memory`. two-sided paired sign-flip permutation over independent clusters. 95% percentile paired-cluster bootstrap. P-values use Benjamini-Hochberg across methods and metrics.
Each evidence query is evaluated against the same candidate units for every method. Resampling and sign flips operate on the source conversation as the independent cluster.

| Method | Metric | Mean delta vs reference | 95% paired CI | p | BH-adjusted p | Conversations | Paired queries |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| `bm25` | `recall_at_1` | 0.781 | [0.639, 0.917] | 0.001953 | 0.00293 | 10 | 25 |
| `bm25` | `recall_at_5` | 0.763 | [0.602, 0.900] | 0.001953 | 0.00293 | 10 | 25 |
| `bm25` | `recall_at_10` | 0.776 | [0.704, 0.861] | 0.001953 | 0.00293 | 10 | 25 |
| `bm25` | `precision_at_1` | 0.861 | [0.733, 0.967] | 0.001953 | 0.00293 | 10 | 25 |
| `bm25` | `precision_at_5` | 0.178 | [0.136, 0.218] | 0.001953 | 0.00293 | 10 | 25 |
| `bm25` | `precision_at_10` | 0.093 | [0.077, 0.114] | 0.001953 | 0.00293 | 10 | 25 |
| `bm25` | `mrr` | 0.782 | [0.660, 0.883] | 0.001953 | 0.00293 | 10 | 25 |
| `bm25` | `retrieval_accuracy` | 0.861 | [0.733, 0.967] | 0.001953 | 0.00293 | 10 | 25 |
| `dense_vector_rag` | `recall_at_1` | 0.563 | [0.393, 0.739] | 0.001953 | 0.00293 | 10 | 25 |
| `dense_vector_rag` | `recall_at_5` | 0.712 | [0.540, 0.863] | 0.001953 | 0.00293 | 10 | 25 |
| `dense_vector_rag` | `recall_at_10` | 0.680 | [0.556, 0.804] | 0.001953 | 0.00293 | 10 | 25 |
| `dense_vector_rag` | `precision_at_1` | 0.594 | [0.444, 0.750] | 0.001953 | 0.00293 | 10 | 25 |
| `dense_vector_rag` | `precision_at_5` | 0.154 | [0.119, 0.183] | 0.001953 | 0.00293 | 10 | 25 |
| `dense_vector_rag` | `precision_at_10` | 0.077 | [0.061, 0.094] | 0.001953 | 0.00293 | 10 | 25 |
| `dense_vector_rag` | `mrr` | 0.596 | [0.452, 0.730] | 0.001953 | 0.00293 | 10 | 25 |
| `dense_vector_rag` | `retrieval_accuracy` | 0.594 | [0.444, 0.756] | 0.001953 | 0.00293 | 10 | 25 |
| `semantic_vector_rag` | `recall_at_1` | 0.096 | [-0.011, 0.215] | 0.25 | 0.25 | 10 | 25 |
| `semantic_vector_rag` | `recall_at_5` | 0.207 | [0.007, 0.406] | 0.09766 | 0.1116 | 10 | 25 |
| `semantic_vector_rag` | `recall_at_10` | 0.312 | [0.031, 0.581] | 0.06641 | 0.08388 | 10 | 25 |
| `semantic_vector_rag` | `precision_at_1` | 0.111 | [-0.011, 0.267] | 0.25 | 0.25 | 10 | 25 |
| `semantic_vector_rag` | `precision_at_5` | 0.054 | [0.007, 0.109] | 0.07812 | 0.09375 | 10 | 25 |
| `semantic_vector_rag` | `precision_at_10` | 0.040 | [0.008, 0.072] | 0.05859 | 0.08073 | 10 | 25 |
| `semantic_vector_rag` | `mrr` | 0.151 | [0.024, 0.296] | 0.06055 | 0.08073 | 10 | 25 |
| `semantic_vector_rag` | `retrieval_accuracy` | 0.111 | [-0.011, 0.267] | 0.25 | 0.25 | 10 | 25 |
