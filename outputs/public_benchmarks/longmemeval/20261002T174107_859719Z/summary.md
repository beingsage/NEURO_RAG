# LongMemEval-S Evidence Retrieval Benchmark
- Evidence gate: `insufficient_for_strong_claims`; seeds=3, queries=25, independent clusters=n/a.
- Dataset: `LongMemEval-S-cleaned`; official questions: `500`
- Evaluated answerable questions: `25`; abstention questions skipped per official retrieval protocol: `30`
- Candidate unit: `all user and assistant turns concatenated per official history session, with session date`; seed values: `[0, 1, 2]`
- Repeated session-ID entries preserved as separate timestamped candidates: `13`
- Source: [official LongMemEval repository](https://github.com/xiaowu0162/LongMemEval); [ICLR 2025 paper](https://arxiv.org/abs/2410.10813)
- Data SHA-256: `d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442`
- Evaluation source SHA-256: `92e903a5e4bbc4bcabea5c2bb75e25f5a59989f379b8967ef535f45168b4647d`

This is evidence-session retrieval only. Gold answers are not passed to retrievers; no answer generation or abstention classifier is evaluated. Recall@K, Precision@K, and MRR are computed on the answerable questions, matching the benchmark retrieval protocol.

## Method implementation notes

| Method | Status | Protocol | Reference |
| --- | --- | --- | --- |
| `bm25` | `standard_baseline` | BM25 over the same candidate text representation and query tokenization | [paper](https://en.wikipedia.org/wiki/Okapi_BM25) |
| `dense_vector_rag` | `standard_baseline` | exact cosine retrieval over tf-idf or unigram-count vectors with no learned encoder | [paper](https://arxiv.org/abs/2004.04265) |
| `semantic_vector_rag` | `public_backbone_retrieval` | exact cosine retrieval over frozen MiniLM sentence embeddings with pinned revision | [paper](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) |

## Retrieval quality

Values are means with 95% question-level bootstrap intervals; latency is mean per query.

| Method | R@1 | R@5 | R@10 | P@1 | P@5 | P@10 | MRR | Retrieval accuracy | Query ms | Fit sec |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bm25` | 0.540 [0.407, 0.673] | 0.913 [0.840, 0.980] | 0.953 [0.893, 1.000] | 0.840 [0.680, 0.960] | 0.312 [0.272, 0.360] | 0.164 [0.144, 0.184] | 0.891 [0.783, 0.980] | 0.840 [0.680, 0.960] | 0.86 | 1.76 |
| `dense_vector_rag` | 0.133 [0.033, 0.253] | 0.353 [0.200, 0.520] | 0.527 [0.360, 0.687] | 0.200 [0.040, 0.360] | 0.112 [0.064, 0.160] | 0.088 [0.060, 0.116] | 0.339 [0.210, 0.492] | 0.200 [0.040, 0.360] | 8.33 | 1.43 |
| `semantic_vector_rag` | 0.440 [0.293, 0.587] | 0.847 [0.707, 0.960] | 0.920 [0.820, 1.000] | 0.680 [0.480, 0.840] | 0.296 [0.232, 0.360] | 0.164 [0.136, 0.192] | 0.787 [0.652, 0.907] | 0.680 [0.480, 0.840] | 31.50 | 29.22 |

## Paired comparisons

Reference: `bm25`. two-sided paired sign-flip permutation over independent clusters. P-values use Benjamini-Hochberg across methods and metrics.
Question IDs are the independent clusters for resampling and paired sign flips.

| Method | Metric | Mean delta vs reference | 95% paired CI | p | BH-adjusted p | Questions |
| --- | --- | ---: | --- | ---: | ---: | ---: |
| `dense_vector_rag` | `recall_at_1` | -0.407 | [-0.553, -0.267] | 5e-05 | 0.0002667 | 25 |
| `dense_vector_rag` | `recall_at_5` | -0.560 | [-0.727, -0.387] | 5e-05 | 0.0002667 | 25 |
| `dense_vector_rag` | `recall_at_10` | -0.427 | [-0.607, -0.247] | 0.0005 | 0.001 | 25 |
| `dense_vector_rag` | `precision_at_1` | -0.640 | [-0.840, -0.440] | 0.0001 | 0.00032 | 25 |
| `dense_vector_rag` | `precision_at_5` | -0.200 | [-0.272, -0.136] | 0.0001 | 0.00032 | 25 |
| `dense_vector_rag` | `precision_at_10` | -0.076 | [-0.112, -0.044] | 0.0005 | 0.001 | 25 |
| `dense_vector_rag` | `mrr` | -0.552 | [-0.695, -0.404] | 5e-05 | 0.0002667 | 25 |
| `dense_vector_rag` | `retrieval_accuracy` | -0.640 | [-0.840, -0.440] | 0.00015 | 0.0004 | 25 |
| `semantic_vector_rag` | `recall_at_1` | -0.100 | [-0.220, 0.000] | 0.1873 | 0.2935 | 25 |
| `semantic_vector_rag` | `recall_at_5` | -0.067 | [-0.220, 0.060] | 0.4095 | 0.504 | 25 |
| `semantic_vector_rag` | `recall_at_10` | -0.033 | [-0.160, 0.067] | 0.6214 | 0.7101 | 25 |
| `semantic_vector_rag` | `precision_at_1` | -0.160 | [-0.360, 0.000] | 0.2192 | 0.2935 | 25 |
| `semantic_vector_rag` | `precision_at_5` | -0.016 | [-0.064, 0.032] | 0.7671 | 0.8182 | 25 |
| `semantic_vector_rag` | `precision_at_10` | -0.000 | [-0.020, 0.020] | 1 | 1 | 25 |
| `semantic_vector_rag` | `mrr` | -0.104 | [-0.218, 0.002] | 0.1013 | 0.1802 | 25 |
| `semantic_vector_rag` | `retrieval_accuracy` | -0.160 | [-0.360, 0.000] | 0.2201 | 0.2935 | 25 |
