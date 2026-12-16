# LongMemEval-S Evidence Retrieval Benchmark
- Evidence gate: `sufficient_for_review_claim`; seeds=3, queries=470, independent clusters=470.
- Dataset: `LongMemEval-S-cleaned`; official questions: `500`
- Evaluated answerable questions: `470`; abstention questions skipped per official retrieval protocol: `30`
- Answerable split coverage: `100.0%`; full split: `True`
- Candidate unit: `all user and assistant turns concatenated per official history session, with session date`; seed values: `[0, 1, 2]`
- Repeated session-ID entries preserved as separate timestamped candidates: `13`
- Source: [official LongMemEval repository](https://github.com/xiaowu0162/LongMemEval); [ICLR 2025 paper](https://arxiv.org/abs/2410.10813)
- Data SHA-256: `d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442`
- Evaluation source SHA-256: `512e3da2ad9f71ea12818a56aeaf4e2151a2a555ae87dd4d41e70d5c97a63a98`

This is evidence-session retrieval only. Gold answers are not passed to retrievers; no answer generation or abstention classifier is evaluated. Recall@K, Precision@K, and MRR are computed on the answerable questions, matching the benchmark retrieval protocol.

## Method implementation notes

| Method | Status | Protocol | Reference |
| --- | --- | --- | --- |
| `bm25` | `standard_baseline` | Okapi BM25 over the shared candidate text; k1=1.5, b=0.75, Robertson-Sparck Jones IDF | [paper](https://doi.org/10.1561/1500000019) |
| `semantic_vector_rag` | `public_backbone_retrieval` | exact cosine retrieval over frozen MiniLM sentence embeddings with pinned revision | [paper](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) |

## Retrieval quality

Values are means with 95% question-level bootstrap intervals; query latency excludes batch query preparation, which is reported separately.

| Method | R@1 | R@5 | R@10 | P@1 | P@5 | P@10 | MRR | Retrieval accuracy | Query ms | Fit sec | Query prep sec |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bm25` | 0.532 [0.501, 0.563] | 0.875 [0.851, 0.899] | 0.924 [0.904, 0.944] | 0.828 [0.794, 0.862] | 0.315 [0.302, 0.329] | 0.171 [0.163, 0.179] | 0.879 [0.854, 0.903] | 0.828 [0.794, 0.862] | 0.45 | 18.98 | 0.00 |
| `semantic_vector_rag` | 0.422 [0.388, 0.455] | 0.810 [0.780, 0.839] | 0.893 [0.868, 0.916] | 0.672 [0.630, 0.715] | 0.298 [0.283, 0.314] | 0.169 [0.160, 0.177] | 0.770 [0.738, 0.801] | 0.672 [0.630, 0.715] | 0.04 | 506.03 | 2.11 |

## Between-seed variation

Per-seed values and mean ± sample SD show run-to-run variation. The confidence intervals in the retrieval table resample evaluation clusters and answer a different question.

| Method | Metric | Per-seed values | Mean ± SD |
| --- | --- | --- | ---: |
| `bm25` | `mrr` | `0.8791, 0.8791, 0.8791` | 0.8791 ± 0.0000 |
| `bm25` | `recall_at_1` | `0.5324, 0.5324, 0.5324` | 0.5324 ± 0.0000 |
| `bm25` | `precision_at_5` | `0.3153, 0.3153, 0.3153` | 0.3153 ± 0.0000 |
| `semantic_vector_rag` | `mrr` | `0.7703, 0.7703, 0.7703` | 0.7703 ± 0.0000 |
| `semantic_vector_rag` | `recall_at_1` | `0.4216, 0.4216, 0.4216` | 0.4216 ± 0.0000 |
| `semantic_vector_rag` | `precision_at_5` | `0.2983, 0.2983, 0.2983` | 0.2983 ± 0.0000 |


## Paired comparisons

Reference: `bm25`. two-sided paired sign-flip permutation over independent clusters. P-values use Benjamini-Hochberg across methods and metrics.
Question IDs are the independent clusters for resampling and paired sign flips.

| Method | Metric | Mean delta vs reference | 95% paired CI | p | BH-adjusted p | Questions |
| --- | --- | ---: | --- | ---: | ---: | ---: |
| `semantic_vector_rag` | `recall_at_1` | -0.111 | [-0.142, -0.081] | 5e-05 | 0.0001 | 470 |
| `semantic_vector_rag` | `recall_at_5` | -0.065 | [-0.097, -0.032] | 0.0001 | 0.00016 | 470 |
| `semantic_vector_rag` | `recall_at_10` | -0.032 | [-0.059, -0.006] | 0.0223 | 0.02548 | 470 |
| `semantic_vector_rag` | `precision_at_1` | -0.155 | [-0.198, -0.111] | 5e-05 | 0.0001 | 470 |
| `semantic_vector_rag` | `precision_at_5` | -0.017 | [-0.029, -0.005] | 0.00755 | 0.01007 | 470 |
| `semantic_vector_rag` | `precision_at_10` | -0.002 | [-0.007, 0.003] | 0.4748 | 0.4748 | 470 |
| `semantic_vector_rag` | `mrr` | -0.109 | [-0.140, -0.078] | 5e-05 | 0.0001 | 470 |
| `semantic_vector_rag` | `retrieval_accuracy` | -0.155 | [-0.198, -0.111] | 5e-05 | 0.0001 | 470 |
