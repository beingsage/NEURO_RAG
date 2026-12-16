# LongMemEval-S Evidence Retrieval Benchmark
- Evidence gate: `insufficient_for_strong_claims`; seeds=3, queries=470, independent clusters=470.
- Dataset: `LongMemEval-S-cleaned`; official questions: `500`
- Evaluated answerable questions: `470`; abstention questions skipped per official retrieval protocol: `30`
- Answerable split coverage: `100.0%`; full split: `True`
- Candidate unit: `all user and assistant turns concatenated per official history session, with session date`; seed values: `[0, 1, 2]`
- Repeated session-ID entries preserved as separate timestamped candidates: `13`
- Source: [official LongMemEval repository](https://github.com/xiaowu0162/LongMemEval); [ICLR 2025 paper](https://arxiv.org/abs/2410.10813)
- Data SHA-256: `d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442`
- Evaluation source SHA-256: `fec8cca623587193e7ba259eb2cc900bfe52d7724aeacd9d82111e86cd071c3b`

This is evidence-session retrieval only. Gold answers are not passed to retrievers; no answer generation or abstention classifier is evaluated. Recall@K, Precision@K, and MRR are computed on the answerable questions, matching the benchmark retrieval protocol.

## Method implementation notes

| Method | Status | Protocol | Reference |
| --- | --- | --- | --- |
| `bm25` | `standard_baseline` | Okapi BM25 over the shared candidate text; k1=1.5, b=0.75, Robertson-Sparck Jones IDF | [paper](https://doi.org/10.1561/1500000019) |
| `dense_vector_rag` | `lexical_control` | exact cosine over unigram-count vectors; no learned dense encoder, ANN index, or RAG generation | n/a |
| `modern_hopfield` | `algorithmic_reproduction_fixed_representation` | one-step modern Hopfield update; L2-normalized TF feature patterns; beta=8.0 fixed before evaluation | [paper](https://openreview.net/forum?id=tL89RnzIiCD) |
| `neural_associative_memory` | `algorithmic_reproduction_fixed_representation` | dense associative memory with p=3 polynomial similarity energy over L2-normalized TF feature patterns | [paper](https://arxiv.org/abs/1606.01164) |

## Retrieval quality

Values are means with 95% question-level bootstrap intervals; latency is mean per query.

| Method | R@1 | R@5 | R@10 | P@1 | P@5 | P@10 | MRR | Retrieval accuracy | Query ms | Fit sec |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bm25` | 0.532 [0.501, 0.563] | 0.875 [0.851, 0.899] | 0.924 [0.904, 0.944] | 0.828 [0.794, 0.862] | 0.315 [0.302, 0.329] | 0.171 [0.163, 0.179] | 0.879 [0.854, 0.903] | 0.828 [0.794, 0.862] | 0.94 | 35.83 |
| `dense_vector_rag` | 0.156 [0.129, 0.184] | 0.376 [0.338, 0.416] | 0.520 [0.480, 0.560] | 0.234 [0.198, 0.272] | 0.123 [0.110, 0.137] | 0.090 [0.083, 0.097] | 0.362 [0.329, 0.397] | 0.234 [0.196, 0.272] | 3.27 | 29.04 |
| `modern_hopfield` | 0.156 [0.129, 0.184] | 0.376 [0.338, 0.416] | 0.520 [0.480, 0.560] | 0.234 [0.198, 0.272] | 0.123 [0.110, 0.137] | 0.090 [0.083, 0.097] | 0.362 [0.329, 0.397] | 0.234 [0.196, 0.272] | 0.47 | 32.15 |
| `neural_associative_memory` | 0.156 [0.129, 0.184] | 0.376 [0.338, 0.416] | 0.520 [0.480, 0.560] | 0.234 [0.198, 0.272] | 0.123 [0.110, 0.137] | 0.090 [0.083, 0.097] | 0.362 [0.329, 0.397] | 0.234 [0.196, 0.272] | 3.59 | 31.94 |

## Between-seed variation

Per-seed values and mean ± sample SD show run-to-run variation. The confidence intervals in the retrieval table resample evaluation clusters and answer a different question.

| Method | Metric | Per-seed values | Mean ± SD |
| --- | --- | --- | ---: |
| `bm25` | `mrr` | `0.8791, 0.8791, 0.8791` | 0.8791 ± 0.0000 |
| `bm25` | `recall_at_1` | `0.5324, 0.5324, 0.5324` | 0.5324 ± 0.0000 |
| `bm25` | `precision_at_5` | `0.3153, 0.3153, 0.3153` | 0.3153 ± 0.0000 |
| `dense_vector_rag` | `mrr` | `0.3622, 0.3622, 0.3622` | 0.3622 ± 0.0000 |
| `dense_vector_rag` | `recall_at_1` | `0.1556, 0.1556, 0.1556` | 0.1556 ± 0.0000 |
| `dense_vector_rag` | `precision_at_5` | `0.1234, 0.1234, 0.1234` | 0.1234 ± 0.0000 |
| `modern_hopfield` | `mrr` | `0.3622, 0.3622, 0.3622` | 0.3622 ± 0.0000 |
| `modern_hopfield` | `recall_at_1` | `0.1556, 0.1556, 0.1556` | 0.1556 ± 0.0000 |
| `modern_hopfield` | `precision_at_5` | `0.1234, 0.1234, 0.1234` | 0.1234 ± 0.0000 |
| `neural_associative_memory` | `mrr` | `0.3622, 0.3622, 0.3622` | 0.3622 ± 0.0000 |
| `neural_associative_memory` | `recall_at_1` | `0.1556, 0.1556, 0.1556` | 0.1556 ± 0.0000 |
| `neural_associative_memory` | `precision_at_5` | `0.1234, 0.1234, 0.1234` | 0.1234 ± 0.0000 |


## Paired comparisons

Reference: `bm25`. two-sided paired sign-flip permutation over independent clusters. P-values use Benjamini-Hochberg across methods and metrics.
Question IDs are the independent clusters for resampling and paired sign flips.

| Method | Metric | Mean delta vs reference | 95% paired CI | p | BH-adjusted p | Questions |
| --- | --- | ---: | --- | ---: | ---: | ---: |
| `dense_vector_rag` | `recall_at_1` | -0.377 | [-0.411, -0.344] | 5e-05 | 5e-05 | 470 |
| `dense_vector_rag` | `recall_at_5` | -0.499 | [-0.539, -0.460] | 5e-05 | 5e-05 | 470 |
| `dense_vector_rag` | `recall_at_10` | -0.404 | [-0.443, -0.366] | 5e-05 | 5e-05 | 470 |
| `dense_vector_rag` | `precision_at_1` | -0.594 | [-0.638, -0.549] | 5e-05 | 5e-05 | 470 |
| `dense_vector_rag` | `precision_at_5` | -0.192 | [-0.209, -0.175] | 5e-05 | 5e-05 | 470 |
| `dense_vector_rag` | `precision_at_10` | -0.081 | [-0.090, -0.073] | 5e-05 | 5e-05 | 470 |
| `dense_vector_rag` | `mrr` | -0.517 | [-0.552, -0.482] | 5e-05 | 5e-05 | 470 |
| `dense_vector_rag` | `retrieval_accuracy` | -0.594 | [-0.636, -0.549] | 5e-05 | 5e-05 | 470 |
| `modern_hopfield` | `recall_at_1` | -0.377 | [-0.411, -0.343] | 5e-05 | 5e-05 | 470 |
| `modern_hopfield` | `recall_at_5` | -0.499 | [-0.538, -0.460] | 5e-05 | 5e-05 | 470 |
| `modern_hopfield` | `recall_at_10` | -0.404 | [-0.444, -0.364] | 5e-05 | 5e-05 | 470 |
| `modern_hopfield` | `precision_at_1` | -0.594 | [-0.640, -0.549] | 5e-05 | 5e-05 | 470 |
| `modern_hopfield` | `precision_at_5` | -0.192 | [-0.209, -0.176] | 5e-05 | 5e-05 | 470 |
| `modern_hopfield` | `precision_at_10` | -0.081 | [-0.090, -0.073] | 5e-05 | 5e-05 | 470 |
| `modern_hopfield` | `mrr` | -0.517 | [-0.551, -0.480] | 5e-05 | 5e-05 | 470 |
| `modern_hopfield` | `retrieval_accuracy` | -0.594 | [-0.638, -0.549] | 5e-05 | 5e-05 | 470 |
| `neural_associative_memory` | `recall_at_1` | -0.377 | [-0.411, -0.343] | 5e-05 | 5e-05 | 470 |
| `neural_associative_memory` | `recall_at_5` | -0.499 | [-0.540, -0.459] | 5e-05 | 5e-05 | 470 |
| `neural_associative_memory` | `recall_at_10` | -0.404 | [-0.443, -0.365] | 5e-05 | 5e-05 | 470 |
| `neural_associative_memory` | `precision_at_1` | -0.594 | [-0.638, -0.549] | 5e-05 | 5e-05 | 470 |
| `neural_associative_memory` | `precision_at_5` | -0.192 | [-0.209, -0.176] | 5e-05 | 5e-05 | 470 |
| `neural_associative_memory` | `precision_at_10` | -0.081 | [-0.090, -0.073] | 5e-05 | 5e-05 | 470 |
| `neural_associative_memory` | `mrr` | -0.517 | [-0.553, -0.482] | 5e-05 | 5e-05 | 470 |
| `neural_associative_memory` | `retrieval_accuracy` | -0.594 | [-0.638, -0.547] | 5e-05 | 5e-05 | 470 |
