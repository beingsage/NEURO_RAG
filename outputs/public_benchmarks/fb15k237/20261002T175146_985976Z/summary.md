# FB15k-237 Filtered Link Prediction
- Evidence gate: `insufficient_for_strong_claims`; seeds=3, queries=50, independent clusters=n/a.
- Entities: `14541`; relations: `237`; train/valid/test triples: `272115/17535/20466`
- Test triples evaluated: `25` (both head and tail queries); seeds: `[0, 1, 2]`
- Filtered protocol: `all-entity head and tail prediction; filter every other known true triple across train, valid, and test; preserve target candidate`
- Training settings: `{'distmult': {'name': 'DistMult', 'dimension': 100, 'epochs': 20, 'negative_samples': 16, 'batch_size': 1024, 'evaluation_batch_size': 256, 'learning_rate': 0.001, 'optimizer': 'Adam', 'training_objective': 'uniform head/tail negative sampling with logistic softplus loss', 'reproduction_status': 'published_score_function_with_local_training_protocol', 'reference': 'https://arxiv.org/abs/1412.6575'}}`
- Dataset SHA-256: `7eb9b9393f880f4ee04676696901300958cb62d8a2079f21f6fd3e897487ef67`

MRR, Hits@K, Recall@K, and Precision@K are calculated from filtered all-entity ranks. Intervals resample held-out triples; paired tests cluster the head and tail prediction from the same triple.
Per-query metrics and ranked top-10 candidates are stored in `rankings.jsonl`; `summary.json` contains compact seed and method aggregates.

| Method | MRR | Hits@1 | Hits@3 | Hits@10 | R@1 | R@5 | R@10 | P@1 | P@5 | P@10 | Query ms | Fit sec |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `distmult` | 0.242 [0.146, 0.353] | 0.160 [0.073, 0.267] | 0.287 [0.160, 0.427] | 0.373 [0.247, 0.513] | 0.160 [0.073, 0.267] | 0.313 [0.173, 0.460] | 0.373 [0.247, 0.507] | 0.160 [0.073, 0.267] | 0.063 [0.035, 0.091] | 0.037 [0.024, 0.051] | 1.27 | 207.60 |
| `relation_frequency` | 0.363 [0.243, 0.494] | 0.300 [0.180, 0.440] | 0.400 [0.260, 0.540] | 0.440 [0.320, 0.580] | 0.300 [0.180, 0.440] | 0.420 [0.280, 0.560] | 0.440 [0.320, 0.560] | 0.300 [0.180, 0.440] | 0.084 [0.056, 0.112] | 0.044 [0.032, 0.056] | 0.23 | 0.00 |

## Paired significance versus distmult

- `relation_frequency` vs distmult, `recall_at_1`: delta 0.1400, 95% CI [0.04666666666666666, 0.2533333333333333], p=0.02197802197802198, BH-adjusted p=0.04395604395604396; 25 test triples.
- `relation_frequency` vs distmult, `recall_at_5`: delta 0.1067, 95% CI [-0.026666666666666665, 0.2534999999999991], p=0.18181818181818182, BH-adjusted p=0.24375624375624375; 25 test triples.
- `relation_frequency` vs distmult, `recall_at_10`: delta 0.0667, 95% CI [-0.04000000000000001, 0.18016666666666575], p=0.3126873126873127, BH-adjusted p=0.3306693306693307; 25 test triples.
- `relation_frequency` vs distmult, `precision_at_1`: delta 0.1400, 95% CI [0.04, 0.24683333333333243], p=0.015984015984015984, BH-adjusted p=0.04395604395604396; 25 test triples.
- `relation_frequency` vs distmult, `precision_at_5`: delta 0.0213, 95% CI [-0.006666666666666667, 0.04933333333333333], p=0.18281718281718282, BH-adjusted p=0.24375624375624375; 25 test triples.
- `relation_frequency` vs distmult, `precision_at_10`: delta 0.0067, 95% CI [-0.005333333333333334, 0.018016666666666577], p=0.3306693306693307, BH-adjusted p=0.3306693306693307; 25 test triples.
- `relation_frequency` vs distmult, `mrr`: delta 0.1211, 95% CI [0.032690670097239576, 0.2171318179987518], p=0.014985014985014986, BH-adjusted p=0.04395604395604396; 25 test triples.
- `relation_frequency` vs distmult, `retrieval_accuracy`: delta 0.1400, 95% CI [0.04650000000000001, 0.2533333333333333], p=0.016983016983016984, BH-adjusted p=0.04395604395604396; 25 test triples.
