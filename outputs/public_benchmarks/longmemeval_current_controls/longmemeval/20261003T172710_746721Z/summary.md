# LongMemEval-S Evidence Retrieval Benchmark
- Evidence gate: `insufficient_for_strong_claims`; seeds=3, queries=470, independent clusters=470.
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
| `graph_rag` | `prototype_not_paper_reproduction` | token overlap plus relation/entity bonuses; does not reproduce GraphRAG community reports or map-reduce generation | [paper](https://arxiv.org/abs/2404.16130) |
| `snn_memory` | `prototype_not_paper_reproduction` | binary feature overlap control; does not reproduce the paper's graph populations, spike sequence, or STDP/R-STDP learning | [paper](https://arxiv.org/abs/2207.05561) |

## Retrieval quality

Values are means with 95% question-level bootstrap intervals; query latency excludes batch query preparation, which is reported separately.

| Method | R@1 | R@5 | R@10 | P@1 | P@5 | P@10 | MRR | Retrieval accuracy | Query ms | Fit sec | Query prep sec |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bm25` | 0.532 [0.501, 0.563] | 0.875 [0.851, 0.899] | 0.924 [0.904, 0.944] | 0.828 [0.794, 0.862] | 0.315 [0.302, 0.329] | 0.171 [0.163, 0.179] | 0.879 [0.854, 0.903] | 0.828 [0.794, 0.862] | 0.44 | 18.78 | 0.00 |
| `graph_rag` | 0.031 [0.017, 0.047] | 0.126 [0.098, 0.155] | 0.210 [0.177, 0.243] | 0.034 [0.019, 0.051] | 0.030 [0.023, 0.037] | 0.030 [0.025, 0.034] | 0.126 [0.109, 0.144] | 0.034 [0.019, 0.051] | 61.78 | 0.08 | 0.00 |
| `snn_memory` | 0.059 [0.040, 0.080] | 0.223 [0.189, 0.258] | 0.416 [0.377, 0.455] | 0.070 [0.047, 0.094] | 0.063 [0.054, 0.072] | 0.068 [0.061, 0.074] | 0.206 [0.184, 0.229] | 0.070 [0.049, 0.094] | 6.24 | 38.99 | 0.00 |

## Between-seed variation

Per-seed values and mean ± sample SD show run-to-run variation. The confidence intervals in the retrieval table resample evaluation clusters and answer a different question.

| Method | Metric | Per-seed values | Mean ± SD |
| --- | --- | --- | ---: |
| `bm25` | `mrr` | `0.8791, 0.8791, 0.8791` | 0.8791 ± 0.0000 |
| `bm25` | `recall_at_1` | `0.5324, 0.5324, 0.5324` | 0.5324 ± 0.0000 |
| `bm25` | `precision_at_5` | `0.3153, 0.3153, 0.3153` | 0.3153 ± 0.0000 |
| `graph_rag` | `mrr` | `0.1261, 0.1261, 0.1261` | 0.1261 ± 0.0000 |
| `graph_rag` | `recall_at_1` | `0.0309, 0.0309, 0.0309` | 0.0309 ± 0.0000 |
| `graph_rag` | `precision_at_5` | `0.0298, 0.0298, 0.0298` | 0.0298 ± 0.0000 |
| `snn_memory` | `mrr` | `0.2056, 0.2056, 0.2056` | 0.2056 ± 0.0000 |
| `snn_memory` | `recall_at_1` | `0.0592, 0.0592, 0.0592` | 0.0592 ± 0.0000 |
| `snn_memory` | `precision_at_5` | `0.0630, 0.0630, 0.0630` | 0.0630 ± 0.0000 |


## Paired comparisons

Reference: `bm25`. two-sided paired sign-flip permutation over independent clusters. P-values use Benjamini-Hochberg across methods and metrics.
Question IDs are the independent clusters for resampling and paired sign flips.

| Method | Metric | Mean delta vs reference | 95% paired CI | p | BH-adjusted p | Questions |
| --- | --- | ---: | --- | ---: | ---: | ---: |
| `graph_rag` | `recall_at_1` | -0.502 | [-0.533, -0.469] | 5e-05 | 5e-05 | 470 |
| `graph_rag` | `recall_at_5` | -0.749 | [-0.782, -0.713] | 5e-05 | 5e-05 | 470 |
| `graph_rag` | `recall_at_10` | -0.715 | [-0.750, -0.679] | 5e-05 | 5e-05 | 470 |
| `graph_rag` | `precision_at_1` | -0.794 | [-0.830, -0.755] | 5e-05 | 5e-05 | 470 |
| `graph_rag` | `precision_at_5` | -0.286 | [-0.302, -0.269] | 5e-05 | 5e-05 | 470 |
| `graph_rag` | `precision_at_10` | -0.141 | [-0.150, -0.132] | 5e-05 | 5e-05 | 470 |
| `graph_rag` | `mrr` | -0.753 | [-0.781, -0.725] | 5e-05 | 5e-05 | 470 |
| `graph_rag` | `retrieval_accuracy` | -0.794 | [-0.830, -0.755] | 5e-05 | 5e-05 | 470 |
| `snn_memory` | `recall_at_1` | -0.473 | [-0.507, -0.441] | 5e-05 | 5e-05 | 470 |
| `snn_memory` | `recall_at_5` | -0.651 | [-0.688, -0.615] | 5e-05 | 5e-05 | 470 |
| `snn_memory` | `recall_at_10` | -0.508 | [-0.547, -0.471] | 5e-05 | 5e-05 | 470 |
| `snn_memory` | `precision_at_1` | -0.757 | [-0.796, -0.717] | 5e-05 | 5e-05 | 470 |
| `snn_memory` | `precision_at_5` | -0.252 | [-0.269, -0.236] | 5e-05 | 5e-05 | 470 |
| `snn_memory` | `precision_at_10` | -0.103 | [-0.112, -0.094] | 5e-05 | 5e-05 | 470 |
| `snn_memory` | `mrr` | -0.673 | [-0.702, -0.644] | 5e-05 | 5e-05 | 470 |
| `snn_memory` | `retrieval_accuracy` | -0.757 | [-0.796, -0.719] | 5e-05 | 5e-05 | 470 |
