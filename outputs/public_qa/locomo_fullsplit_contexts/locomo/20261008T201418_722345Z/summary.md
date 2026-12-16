# LoCoMo Evidence Retrieval Benchmark

- Dataset: `LoCoMo-10` (10 conversations)
- QA queries: `1986`; evidence-bearing queries: `1977`; no-evidence queries: `9`
- Candidate unit: `conversation session, relevant when it contains an annotated evidence dia_id`; modality track: `dialogue text plus released BLIP image captions`
- Source: [official LoCoMo repository](https://github.com/snap-research/locomo); [ACL 2024 paper](https://aclanthology.org/2024.acl-long.747/)
- Seeds: `[0, 1, 2]`; methods: `['bm25', 'semantic_vector_rag']`
- Data SHA-256: `79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4`
- Evaluation source SHA-256: `55af752315501d376ea18596d9fbdc238f4423785425c6f85fee695b7d1c7252`

Recall@K, Precision@K, and MRR average answerable questions. Precision@K uses K as its denominator. Retrieval accuracy is top-1 evidence accuracy across all queries, counting no-evidence questions as incorrect because this retrieval-only runner has no abstention decision. Raw QA answers are never passed to a method.

## Method implementation notes

| Method | Status | Protocol | Reference |
| --- | --- | --- | --- |
| `bm25` | `standard_baseline` | Okapi BM25 over the shared candidate text; k1=1.5, b=0.75, Robertson-Sparck Jones IDF | [paper](https://doi.org/10.1561/1500000019) |
| `semantic_vector_rag` | `public_backbone_retrieval` | exact cosine retrieval over frozen MiniLM sentence embeddings with pinned revision | [paper](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) |

## Retrieval quality

Values are means with 95% conversation-cluster bootstrap intervals; query latency excludes batch query preparation, which is reported separately.

| Method | R@1 | R@5 | R@10 | P@1 | P@5 | P@10 | MRR | Retrieval accuracy | Query ms | Fit sec | Query prep sec |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bm25` | 0.632 [0.599, 0.660] | 0.863 [0.841, 0.884] | 0.928 [0.913, 0.939] | 0.679 [0.650, 0.708] | 0.200 [0.196, 0.204] | 0.112 [0.107, 0.116] | 0.782 [0.759, 0.803] | 0.676 [0.645, 0.706] | 0.20 | 0.16 | 0.00 |
| `semantic_vector_rag` | 0.201 [0.173, 0.231] | 0.429 [0.391, 0.470] | 0.593 [0.553, 0.636] | 0.232 [0.201, 0.265] | 0.106 [0.097, 0.115] | 0.075 [0.070, 0.080] | 0.360 [0.328, 0.394] | 0.231 [0.200, 0.262] | 0.03 | 14.73 | 9.48 |

## Between-seed variation

Per-seed values and mean ± sample SD show run-to-run variation. The confidence intervals in the retrieval table resample evaluation clusters and answer a different question.

| Method | Metric | Per-seed values | Mean ± SD |
| --- | --- | --- | ---: |
| `bm25` | `mrr` | `0.7815, 0.7815, 0.7815` | 0.7815 ± 0.0000 |
| `bm25` | `recall_at_1` | `0.6316, 0.6316, 0.6316` | 0.6316 ± 0.0000 |
| `bm25` | `precision_at_5` | `0.1997, 0.1997, 0.1997` | 0.1997 ± 0.0000 |
| `semantic_vector_rag` | `mrr` | `0.3600, 0.3600, 0.3600` | 0.3600 ± 0.0000 |
| `semantic_vector_rag` | `recall_at_1` | `0.2011, 0.2011, 0.2011` | 0.2011 ± 0.0000 |
| `semantic_vector_rag` | `precision_at_5` | `0.1060, 0.1060, 0.1060` | 0.1060 ± 0.0000 |

## Retrieval by QA category

| Method | Category | Queries | R@5 | P@5 | MRR | Top-1 accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `bm25` | `1` | 282 | 0.527 | 0.262 | 0.621 | 0.468 |
| `bm25` | `2` | 321 | 0.856 | 0.186 | 0.733 | 0.620 |
| `bm25` | `3` | 96 | 0.582 | 0.166 | 0.538 | 0.365 |
| `bm25` | `4` | 841 | 0.964 | 0.193 | 0.843 | 0.754 |
| `bm25` | `5` | 446 | 0.946 | 0.189 | 0.850 | 0.769 |
| `semantic_vector_rag` | `1` | 282 | 0.378 | 0.194 | 0.475 | 0.319 |
| `semantic_vector_rag` | `2` | 321 | 0.527 | 0.116 | 0.408 | 0.271 |
| `semantic_vector_rag` | `3` | 96 | 0.263 | 0.092 | 0.293 | 0.146 |
| `semantic_vector_rag` | `4` | 841 | 0.419 | 0.084 | 0.319 | 0.201 |
| `semantic_vector_rag` | `5` | 446 | 0.442 | 0.088 | 0.343 | 0.222 |

## Paired statistical comparisons

Reference: `bm25`. two-sided paired sign-flip permutation over independent clusters. 95% percentile paired-cluster bootstrap. P-values use Benjamini-Hochberg across methods and metrics.
Each evidence query is evaluated against the same candidate units for every method. Resampling and sign flips operate on the source conversation as the independent cluster.

| Method | Metric | Mean delta vs reference | 95% paired CI | p | BH-adjusted p | Conversations | Paired queries |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| `semantic_vector_rag` | `recall_at_1` | -0.430 | [-0.460, -0.395] | 0.001953 | 0.001953 | 10 | 1977 |
| `semantic_vector_rag` | `recall_at_5` | -0.431 | [-0.470, -0.391] | 0.001953 | 0.001953 | 10 | 1977 |
| `semantic_vector_rag` | `recall_at_10` | -0.330 | [-0.368, -0.288] | 0.001953 | 0.001953 | 10 | 1977 |
| `semantic_vector_rag` | `precision_at_1` | -0.446 | [-0.479, -0.410] | 0.001953 | 0.001953 | 10 | 1977 |
| `semantic_vector_rag` | `precision_at_5` | -0.093 | [-0.101, -0.084] | 0.001953 | 0.001953 | 10 | 1977 |
| `semantic_vector_rag` | `precision_at_10` | -0.036 | [-0.041, -0.031] | 0.001953 | 0.001953 | 10 | 1977 |
| `semantic_vector_rag` | `mrr` | -0.419 | [-0.450, -0.386] | 0.001953 | 0.001953 | 10 | 1977 |
| `semantic_vector_rag` | `retrieval_accuracy` | -0.445 | [-0.478, -0.407] | 0.001953 | 0.001953 | 10 | 1986 |
