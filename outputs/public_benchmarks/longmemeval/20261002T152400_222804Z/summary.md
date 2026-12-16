# LongMemEval-S Evidence Retrieval Benchmark
- Evidence gate: `insufficient_for_strong_claims`; seeds=1, queries=470, independent clusters=n/a.
- Dataset: `LongMemEval-S-cleaned`; official questions: `500`
- Evaluated answerable questions: `470`; abstention questions skipped per official retrieval protocol: `30`
- Candidate unit: `all user and assistant turns concatenated per official history session, with session date`; seed values: `[0]`
- Repeated session-ID entries preserved as separate timestamped candidates: `13`
- Source: [official LongMemEval repository](https://github.com/xiaowu0162/LongMemEval); [ICLR 2025 paper](https://arxiv.org/abs/2410.10813)
- Data SHA-256: `d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442`
- Evaluation source SHA-256: `8878ba77f40e9f5fb5b3c1a94cead6890cbb739aefe259b878de5c3d6f3aa82b`

This is evidence-session retrieval only. Gold answers are not passed to retrievers; no answer generation or abstention classifier is evaluated. Recall@K, Precision@K, and MRR are computed on the answerable questions, matching the benchmark retrieval protocol.

## Method implementation notes

| Method | Status | Protocol | Reference |
| --- | --- | --- | --- |
| `bm25` | `local_method` |  | n/a |
| `hipporag_ppr` | `algorithmic_reproduction_lexical_entity_extraction` | entity–passage graph, relation/co-occurrence links, personalized PageRank (damping=0.85, 30 iterations); lexical entity extraction substitutes for paper LLM OpenIE | [paper](https://arxiv.org/abs/2405.14831) |

## Retrieval quality

Values are means with 95% question-level bootstrap intervals; latency is mean per query.

| Method | R@1 | R@5 | R@10 | P@1 | P@5 | P@10 | MRR | Retrieval accuracy | Query ms | Fit sec |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bm25` | 0.533 [0.501, 0.564] | 0.877 [0.853, 0.902] | 0.940 [0.924, 0.956] | 0.830 [0.796, 0.862] | 0.317 [0.303, 0.331] | 0.174 [0.167, 0.182] | 0.883 [0.859, 0.907] | 0.830 [0.794, 0.864] | 1.15 | 44.52 |
| `hipporag_ppr` | 0.260 [0.227, 0.292] | 0.486 [0.445, 0.527] | 0.610 [0.571, 0.650] | 0.396 [0.351, 0.440] | 0.174 [0.157, 0.190] | 0.112 [0.103, 0.120] | 0.494 [0.455, 0.532] | 0.396 [0.351, 0.440] | 288.72 | 14.96 |

## Paired comparisons

Reference: `bm25`. two-sided paired sign-flip permutation over independent clusters. P-values use Benjamini-Hochberg across methods and metrics.
Question IDs are the independent clusters for resampling and paired sign flips.

| Method | Metric | Mean delta vs reference | 95% paired CI | p | BH-adjusted p | Questions |
| --- | --- | ---: | --- | ---: | ---: | ---: |
| `hipporag_ppr` | `recall_at_1` | -0.273 | [-0.309, -0.237] | 5e-05 | 5e-05 | 470 |
| `hipporag_ppr` | `recall_at_5` | -0.391 | [-0.436, -0.348] | 5e-05 | 5e-05 | 470 |
| `hipporag_ppr` | `recall_at_10` | -0.330 | [-0.372, -0.290] | 5e-05 | 5e-05 | 470 |
| `hipporag_ppr` | `precision_at_1` | -0.434 | [-0.485, -0.383] | 5e-05 | 5e-05 | 470 |
| `hipporag_ppr` | `precision_at_5` | -0.144 | [-0.161, -0.126] | 5e-05 | 5e-05 | 470 |
| `hipporag_ppr` | `precision_at_10` | -0.062 | [-0.071, -0.054] | 5e-05 | 5e-05 | 470 |
| `hipporag_ppr` | `mrr` | -0.390 | [-0.429, -0.348] | 5e-05 | 5e-05 | 470 |
| `hipporag_ppr` | `retrieval_accuracy` | -0.434 | [-0.483, -0.385] | 5e-05 | 5e-05 | 470 |
