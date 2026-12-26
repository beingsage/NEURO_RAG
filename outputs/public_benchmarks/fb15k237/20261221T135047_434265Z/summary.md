# FB15k-237 Filtered Link Prediction

- Entities: `14541`; relations: `237`; train/valid/test triples: `272115/17535/20466`
- Test triples evaluated: `20466` (both head and tail queries); seeds: `[0, 1, 2]`
- Filtered protocol: `all-entity head and tail prediction; filter every other known true triple across train, valid, and test; preserve target candidate`
- Training settings: `{'distmult': {'name': 'DistMult', 'dimension': 100, 'epochs': 20, 'negative_samples': 16, 'batch_size': 1024, 'evaluation_batch_size': 256, 'learning_rate': 0.001, 'optimizer': 'Adam', 'training_objective': 'uniform head/tail negative sampling with logistic softplus loss', 'reproduction_status': 'published_score_function_with_local_training_protocol', 'reference': 'https://arxiv.org/abs/1412.6575'}}`
- Dataset source: `https://raw.githubusercontent.com/TimDettmers/ConvE/master/FB15k-237.tar.gz`
- License: License terms were not verified in the download source; consult the original dataset and Freebase attribution terms before redistribution or publication.
- Data provenance: Structured triples use the published FB15k-237 train/valid/test split files downloaded from the configured ConvE repository URL; the combined split checksum is recorded.
- Text dependency: The reported DistMult/ComplEx link-prediction task consumes triples and entity/relation IDs only; no text is used. A separate retrieval adapter may template text from triples, but such text is not independent evidence and is not part of this score.
- Dataset SHA-256: `7eb9b9393f880f4ee04676696901300958cb62d8a2079f21f6fd3e897487ef67`

- Validation-only KGE grid: `False`
- Test split used for selection: `False`

MRR, Hits@K, Recall@K, and Precision@K are calculated from filtered all-entity ranks. Intervals resample held-out triples; paired tests cluster the head and tail prediction from the same triple.
Per-query metrics and ranked top-10 candidates are stored in `rankings.jsonl`; `summary.json` contains compact seed and method aggregates.

| Method | MRR | Hits@1 | Hits@3 | Hits@10 | R@1 | R@5 | R@10 | P@1 | P@5 | P@10 | Query ms | Fit sec |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `distmult` | 0.214 [0.211, 0.217] | 0.128 [0.126, 0.131] | 0.237 [0.233, 0.241] | 0.389 [0.385, 0.394] | 0.128 [0.126, 0.131] | 0.299 [0.294, 0.303] | 0.389 [0.385, 0.394] | 0.128 [0.126, 0.131] | 0.060 [0.059, 0.061] | 0.039 [0.038, 0.039] | 0.45 | 240.63 |
| `relation_frequency` | 0.233 [0.230, 0.237] | 0.170 [0.166, 0.174] | 0.250 [0.246, 0.254] | 0.354 [0.350, 0.358] | 0.170 [0.166, 0.174] | 0.293 [0.289, 0.297] | 0.354 [0.350, 0.359] | 0.170 [0.166, 0.173] | 0.059 [0.058, 0.059] | 0.035 [0.035, 0.036] | 0.22 | 0.00 |

## Between-seed variation

Per-seed values and mean ± sample SD show run-to-run variation. The confidence intervals above resample held-out triples.

| Method | Metric | Per-seed values | Mean ± SD |
| --- | --- | --- | ---: |
| `distmult` | `mrr` | `0.2119, 0.2143, 0.2167` | 0.2143 ± 0.0024 |
| `distmult` | `recall_at_1` | `0.1252, 0.1287, 0.1316` | 0.1285 ± 0.0032 |
| `distmult` | `hits_at_10` | `0.3904, 0.3870, 0.3905` | 0.3893 ± 0.0020 |
| `relation_frequency` | `mrr` | `0.2334, 0.2334, 0.2334` | 0.2334 ± 0.0000 |
| `relation_frequency` | `recall_at_1` | `0.1700, 0.1700, 0.1700` | 0.1700 ± 0.0000 |
| `relation_frequency` | `hits_at_10` | `0.3541, 0.3541, 0.3541` | 0.3541 ± 0.0000 |

## Paired significance versus distmult

- `relation_frequency` vs distmult, `recall_at_1`: delta 0.0415, 95% CI [0.03781821069090198, 0.04511629043291311], p=0.000999000999000999, BH-adjusted p=0.001332001332001332; 20466 test triples.
- `relation_frequency` vs distmult, `recall_at_5`: delta -0.0058, 95% CI [-0.010228549789895435, -0.0014249242646340284], p=0.012987012987012988, BH-adjusted p=0.012987012987012988; 20466 test triples.
- `relation_frequency` vs distmult, `recall_at_10`: delta -0.0352, 95% CI [-0.03957010000325744, -0.030603399133522266], p=0.000999000999000999, BH-adjusted p=0.001332001332001332; 20466 test triples.
- `relation_frequency` vs distmult, `precision_at_1`: delta 0.0415, 95% CI [0.0379403645069872, 0.04518978631225772], p=0.000999000999000999, BH-adjusted p=0.001332001332001332; 20466 test triples.
- `relation_frequency` vs distmult, `precision_at_5`: delta -0.0012, 95% CI [-0.0020375256523013775, -0.00033022248281703106], p=0.006993006993006993, BH-adjusted p=0.007992007992007992; 20466 test triples.
- `relation_frequency` vs distmult, `precision_at_10`: delta -0.0035, 95% CI [-0.003963524870516955, -0.0030603602723215735], p=0.000999000999000999, BH-adjusted p=0.001332001332001332; 20466 test triples.
- `relation_frequency` vs distmult, `mrr`: delta 0.0191, 95% CI [0.015803120308684478, 0.022385477640835778], p=0.000999000999000999, BH-adjusted p=0.001332001332001332; 20466 test triples.
- `relation_frequency` vs distmult, `retrieval_accuracy`: delta 0.0415, 95% CI [0.03782676145802795, 0.04513196683931073], p=0.000999000999000999, BH-adjusted p=0.001332001332001332; 20466 test triples.
