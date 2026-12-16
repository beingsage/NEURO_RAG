# FB15k-237 Filtered Link Prediction

- Entities: `14541`; relations: `237`; train/valid/test triples: `272115/17535/20466`
- Test triples evaluated: `12` (both head and tail queries); seeds: `[0]`
- Filtered protocol: `all-entity head and tail prediction; filter every other known true triple across train, valid, and test; preserve target candidate`
- Training settings: `{'complex': {'name': 'ComplEx', 'dimension': 16, 'epochs': 1, 'negative_samples': 2, 'batch_size': 4096, 'evaluation_batch_size': 256, 'learning_rate': 0.001, 'optimizer': 'Adam', 'training_objective': 'uniform head/tail negative sampling with logistic softplus loss', 'reproduction_status': 'published_score_function_with_local_training_protocol', 'reference': 'https://proceedings.mlr.press/v48/trouillon16.html'}}`
- Dataset SHA-256: `7eb9b9393f880f4ee04676696901300958cb62d8a2079f21f6fd3e897487ef67`

MRR, Hits@K, Recall@K, and Precision@K are calculated from filtered all-entity ranks. Intervals resample held-out triples; paired tests cluster the head and tail prediction from the same triple.
Per-query metrics and ranked top-10 candidates are stored in `rankings.jsonl`; `summary.json` contains compact seed and method aggregates.

| Method | MRR | Hits@1 | Hits@3 | Hits@10 | R@1 | R@5 | R@10 | P@1 | P@5 | P@10 | Query ms | Fit sec |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `complex` | 0.015 [0.001, 0.037] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.083 [0.000, 0.250] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.083 [0.000, 0.250] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.008 [0.000, 0.025] | 1.62 | 2.68 |
| `relation_frequency` | 0.235 [0.081, 0.426] | 0.125 [0.000, 0.333] | 0.333 [0.125, 0.542] | 0.375 [0.167, 0.583] | 0.125 [0.000, 0.333] | 0.333 [0.125, 0.542] | 0.375 [0.167, 0.583] | 0.125 [0.000, 0.333] | 0.067 [0.025, 0.108] | 0.037 [0.017, 0.058] | 0.74 | 0.00 |

## Paired significance versus complex

- `relation_frequency` vs complex, `recall_at_1`: delta 0.1250, 95% CI [0.0, 0.3333333333333333], p=0.5, BH-adjusted p=0.5; 12 test triples.
- `relation_frequency` vs complex, `recall_at_5`: delta 0.3333, 95% CI [0.125, 0.5416666666666666], p=0.03125, BH-adjusted p=0.08333333333333333; 12 test triples.
- `relation_frequency` vs complex, `recall_at_10`: delta 0.2917, 95% CI [0.041666666666666664, 0.5416666666666666], p=0.09375, BH-adjusted p=0.15; 12 test triples.
- `relation_frequency` vs complex, `precision_at_1`: delta 0.1250, 95% CI [0.0, 0.3333333333333333], p=0.5, BH-adjusted p=0.5; 12 test triples.
- `relation_frequency` vs complex, `precision_at_5`: delta 0.0667, 95% CI [0.025000000000000005, 0.10833333333333335], p=0.03125, BH-adjusted p=0.08333333333333333; 12 test triples.
- `relation_frequency` vs complex, `precision_at_10`: delta 0.0292, 95% CI [0.004166666666666667, 0.05416666666666667], p=0.09375, BH-adjusted p=0.15; 12 test triples.
- `relation_frequency` vs complex, `mrr`: delta 0.2196, 95% CI [0.07407442105526356, 0.40033878321114985], p=0.00048828125, BH-adjusted p=0.00390625; 12 test triples.
- `relation_frequency` vs complex, `retrieval_accuracy`: delta 0.1250, 95% CI [0.0, 0.3333333333333333], p=0.5, BH-adjusted p=0.5; 12 test triples.
