# LongMemEval-S Evidence Retrieval Benchmark

- Dataset: `LongMemEval-S-cleaned`; official questions: `500`
- Evaluated answerable questions: `10`; abstention questions skipped per official retrieval protocol: `30`
- Answerable split coverage: `2.1%`; full split: `False`
- Candidate unit: `all user and assistant turns concatenated per official history session, with session date`; seed values: `[0, 1]`
- Repeated session-ID entries preserved as separate timestamped candidates: `13`
- Source: [official LongMemEval repository](https://github.com/xiaowu0162/LongMemEval); [ICLR 2025 paper](https://arxiv.org/abs/2410.10813)
- Data SHA-256: `d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442`
- Evaluation source SHA-256: `42afb22901c2df9edebf8f74743ce830785bcdf1c73a377f38ecb936503164e9`

This is evidence-session retrieval only. Gold answers are not passed to retrievers; no answer generation or abstention classifier is evaluated. Recall@K, Precision@K, and MRR are computed on the answerable questions, matching the benchmark retrieval protocol.

## Method implementation notes

| Method | Status | Protocol | Reference |
| --- | --- | --- | --- |
| `bm25` | `standard_baseline` | Okapi BM25 over the shared candidate text; k1=1.5, b=0.75, Robertson-Sparck Jones IDF | [paper](https://doi.org/10.1561/1500000019) |
| `dense_vector_rag` | `lexical_control` | exact cosine over unigram-count vectors; no learned dense encoder, ANN index, or RAG generation | n/a |

## Retrieval quality

Values are means with 95% question-level bootstrap intervals; query latency excludes batch query preparation, which is reported separately.

| Method | R@1 | R@5 | R@10 | P@1 | P@5 | P@10 | MRR | Retrieval accuracy | Query ms | Fit sec | Query prep sec |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bm25` | 0.583 [0.333, 0.800] | 0.967 [0.900, 1.000] | 0.967 [0.900, 1.000] | 0.800 [0.500, 1.000] | 0.300 [0.240, 0.360] | 0.150 [0.120, 0.180] | 0.870 [0.680, 1.000] | 0.800 [0.500, 1.000] | 0.62 | 0.43 | 0.00 |
| `dense_vector_rag` | 0.100 [0.000, 0.250] | 0.550 [0.250, 0.850] | 0.650 [0.350, 0.900] | 0.200 [0.000, 0.500] | 0.160 [0.080, 0.260] | 0.090 [0.050, 0.130] | 0.385 [0.185, 0.612] | 0.200 [0.000, 0.500] | 0.54 | 0.73 | 0.00 |

## Between-seed variation

Per-seed values and mean ± sample SD show run-to-run variation. The confidence intervals in the retrieval table resample evaluation clusters and answer a different question.

| Method | Metric | Per-seed values | Mean ± SD |
| --- | --- | --- | ---: |
| `bm25` | `mrr` | `0.8700, 0.8700` | 0.8700 ± 0.0000 |
| `bm25` | `recall_at_1` | `0.5833, 0.5833` | 0.5833 ± 0.0000 |
| `bm25` | `precision_at_5` | `0.3000, 0.3000` | 0.3000 ± 0.0000 |
| `dense_vector_rag` | `mrr` | `0.3853, 0.3853` | 0.3853 ± 0.0000 |
| `dense_vector_rag` | `recall_at_1` | `0.1000, 0.1000` | 0.1000 ± 0.0000 |
| `dense_vector_rag` | `precision_at_5` | `0.1600, 0.1600` | 0.1600 ± 0.0000 |


## Paired comparisons

Reference: `bm25`. two-sided paired sign-flip permutation over independent clusters. P-values use Benjamini-Hochberg across methods and metrics.
Question IDs are the independent clusters for resampling and paired sign flips.

| Method | Metric | Mean delta vs reference | 95% paired CI | p | BH-adjusted p | Questions |
| --- | --- | ---: | --- | ---: | ---: | ---: |
| `dense_vector_rag` | `recall_at_1` | -0.483 | [-0.767, -0.200] | 0.03125 | 0.0625 | 10 |
| `dense_vector_rag` | `recall_at_5` | -0.417 | [-0.700, -0.150] | 0.0625 | 0.08333 | 10 |
| `dense_vector_rag` | `recall_at_10` | -0.317 | [-0.583, -0.100] | 0.125 | 0.125 | 10 |
| `dense_vector_rag` | `precision_at_1` | -0.600 | [-0.900, -0.300] | 0.03125 | 0.0625 | 10 |
| `dense_vector_rag` | `precision_at_5` | -0.140 | [-0.240, -0.040] | 0.0625 | 0.08333 | 10 |
| `dense_vector_rag` | `precision_at_10` | -0.060 | [-0.110, -0.010] | 0.125 | 0.125 | 10 |
| `dense_vector_rag` | `mrr` | -0.485 | [-0.684, -0.280] | 0.007812 | 0.0625 | 10 |
| `dense_vector_rag` | `retrieval_accuracy` | -0.600 | [-0.900, -0.300] | 0.03125 | 0.0625 | 10 |
