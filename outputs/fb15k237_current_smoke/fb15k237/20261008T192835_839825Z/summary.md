# FB15k-237 Filtered Link Prediction

- Entities: `14541`; relations: `237`; train/valid/test triples: `272115/17535/20466`
- Test triples evaluated: `200` (both head and tail queries); seeds: `[0, 1, 2]`
- Filtered protocol: `all-entity head and tail prediction; filter every other known true triple across train, valid, and test; preserve target candidate`
- Training settings: `{'distmult': {'name': 'DistMult', 'dimension': 32, 'epochs': 1, 'negative_samples': 4, 'batch_size': 4096, 'evaluation_batch_size': 256, 'learning_rate': 0.001, 'optimizer': 'Adam', 'training_objective': 'uniform head/tail negative sampling with logistic softplus loss', 'reproduction_status': 'published_score_function_with_local_training_protocol', 'reference': 'https://arxiv.org/abs/1412.6575'}}`
- Dataset SHA-256: `7eb9b9393f880f4ee04676696901300958cb62d8a2079f21f6fd3e897487ef67`

- Validation-only KGE grid: `False`
- Test split used for selection: `False`

MRR, Hits@K, Recall@K, and Precision@K are calculated from filtered all-entity ranks. Intervals resample held-out triples; paired tests cluster the head and tail prediction from the same triple.
Per-query metrics and ranked top-10 candidates are stored in `rankings.jsonl`; `summary.json` contains compact seed and method aggregates.

| Method | MRR | Hits@1 | Hits@3 | Hits@10 | R@1 | R@5 | R@10 | P@1 | P@5 | P@10 | Query ms | Fit sec |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `distmult` | 0.033 [0.020, 0.048] | 0.017 [0.007, 0.028] | 0.037 [0.022, 0.054] | 0.062 [0.038, 0.088] | 0.017 [0.007, 0.028] | 0.048 [0.028, 0.072] | 0.062 [0.039, 0.087] | 0.017 [0.008, 0.028] | 0.010 [0.006, 0.014] | 0.006 [0.004, 0.009] | 0.53 | 2.42 |
| `relation_frequency` | 0.229 [0.193, 0.266] | 0.172 [0.135, 0.210] | 0.243 [0.200, 0.287] | 0.323 [0.275, 0.367] | 0.172 [0.135, 0.212] | 0.280 [0.235, 0.325] | 0.323 [0.278, 0.367] | 0.172 [0.137, 0.210] | 0.056 [0.047, 0.065] | 0.032 [0.028, 0.037] | 0.21 | 0.00 |

## Between-seed variation

Per-seed values and mean ± sample SD show run-to-run variation. The confidence intervals above resample held-out triples.

| Method | Metric | Per-seed values | Mean ± SD |
| --- | --- | --- | ---: |
| `distmult` | `mrr` | `0.0300, 0.0299, 0.0389` | 0.0329 ± 0.0052 |
| `distmult` | `recall_at_1` | `0.0125, 0.0150, 0.0225` | 0.0167 ± 0.0052 |
| `distmult` | `hits_at_10` | `0.0575, 0.0650, 0.0625` | 0.0617 ± 0.0038 |
| `relation_frequency` | `mrr` | `0.2289, 0.2289, 0.2289` | 0.2289 ± 0.0000 |
| `relation_frequency` | `recall_at_1` | `0.1725, 0.1725, 0.1725` | 0.1725 ± 0.0000 |
| `relation_frequency` | `hits_at_10` | `0.3225, 0.3225, 0.3225` | 0.3225 ± 0.0000 |

## Paired significance versus distmult

- `relation_frequency` vs distmult, `recall_at_1`: delta 0.1558, 95% CI [0.11916666666666668, 0.19335416666666658], p=0.000999000999000999, BH-adjusted p=0.000999000999000999; 200 test triples.
- `relation_frequency` vs distmult, `recall_at_5`: delta 0.2317, 95% CI [0.19083333333333335, 0.2741874999999999], p=0.000999000999000999, BH-adjusted p=0.000999000999000999; 200 test triples.
- `relation_frequency` vs distmult, `recall_at_10`: delta 0.2608, 95% CI [0.22, 0.3025], p=0.000999000999000999, BH-adjusted p=0.000999000999000999; 200 test triples.
- `relation_frequency` vs distmult, `precision_at_1`: delta 0.1558, 95% CI [0.12, 0.19166666666666668], p=0.000999000999000999, BH-adjusted p=0.000999000999000999; 200 test triples.
- `relation_frequency` vs distmult, `precision_at_5`: delta 0.0463, 95% CI [0.037333333333333336, 0.055], p=0.000999000999000999, BH-adjusted p=0.000999000999000999; 200 test triples.
- `relation_frequency` vs distmult, `precision_at_10`: delta 0.0261, 95% CI [0.022164583333333335, 0.030166666666666665], p=0.000999000999000999, BH-adjusted p=0.000999000999000999; 200 test triples.
- `relation_frequency` vs distmult, `mrr`: delta 0.1959, 95% CI [0.1626850599481109, 0.23100127058954817], p=0.000999000999000999, BH-adjusted p=0.000999000999000999; 200 test triples.
- `relation_frequency` vs distmult, `retrieval_accuracy`: delta 0.1558, 95% CI [0.12166666666666667, 0.1916874999999999], p=0.000999000999000999, BH-adjusted p=0.000999000999000999; 200 test triples.
