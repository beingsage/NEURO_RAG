# LongMemEval-S Evidence Retrieval Benchmark

- Dataset: `LongMemEval-S-cleaned`; official questions: `500`
- Evaluated answerable questions: `470`; abstention questions skipped per official retrieval protocol: `30`
- Answerable split coverage: `100.0%`; full split: `True`
- Candidate unit: `all user and assistant turns concatenated per official history session, with session date`; seed values: `[0]`
- Repeated session-ID entries preserved as separate timestamped candidates: `13`
- Source: [official LongMemEval repository](https://github.com/xiaowu0162/LongMemEval); [ICLR 2025 paper](https://arxiv.org/abs/2410.10813)
- Data SHA-256: `d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442`
- Evaluation source SHA-256: `55af752315501d376ea18596d9fbdc238f4423785425c6f85fee695b7d1c7252`

This is evidence-session retrieval only. Gold answers are not passed to retrievers; no answer generation or abstention classifier is evaluated. Recall@K, Precision@K, and MRR are computed on the answerable questions, matching the benchmark retrieval protocol.

A separate fixed-reader input also contains ranked contexts for abstention questions; those questions remain excluded from the retrieval metrics above. Gold labels are joined only after context retrieval.

## Method implementation notes

| Method | Status | Protocol | Reference |
| --- | --- | --- | --- |
| `bm25` | `standard_baseline` | Okapi BM25 over the shared candidate text; k1=1.5, b=0.75, Robertson-Sparck Jones IDF | [paper](https://doi.org/10.1561/1500000019) |

## Retrieval quality

Values are means with 95% question-level bootstrap intervals; query latency excludes batch query preparation, which is reported separately.

| Method | R@1 | R@5 | R@10 | P@1 | P@5 | P@10 | MRR | Retrieval accuracy | Query ms | Fit sec | Query prep sec |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bm25` | 0.532 [0.501, 0.563] | 0.875 [0.851, 0.899] | 0.924 [0.904, 0.944] | 0.828 [0.794, 0.862] | 0.315 [0.302, 0.329] | 0.171 [0.163, 0.179] | 0.879 [0.854, 0.903] | 0.828 [0.794, 0.862] | 1.01 | 42.26 | 0.00 |

## Between-seed variation

Per-seed values and mean ± sample SD show run-to-run variation. The confidence intervals in the retrieval table resample evaluation clusters and answer a different question.

| Method | Metric | Per-seed values | Mean ± SD |
| --- | --- | --- | ---: |
| `bm25` | `mrr` | `0.8791` | 0.8791 ± 0.0000 |
| `bm25` | `recall_at_1` | `0.5324` | 0.5324 ± 0.0000 |
| `bm25` | `precision_at_5` | `0.3153` | 0.3153 ± 0.0000 |


## Paired comparisons

Reference: `bm25`. two-sided paired sign-flip permutation over independent clusters. P-values use Benjamini-Hochberg across methods and metrics.
Question IDs are the independent clusters for resampling and paired sign flips.

| Method | Metric | Mean delta vs reference | 95% paired CI | p | BH-adjusted p | Questions |
| --- | --- | ---: | --- | ---: | ---: | ---: |
