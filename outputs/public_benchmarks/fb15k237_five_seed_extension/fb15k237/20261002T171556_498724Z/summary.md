# FB15k-237 Filtered Link Prediction
- Evidence gate: `insufficient_for_strong_claims`; seeds=5, queries=40932, independent clusters=n/a.
- Entities: `14541`; relations: `237`; train/valid/test triples: `272115/17535/20466`
- Test triples evaluated: `20466` (both head and tail queries); seeds: `[0, 1, 2, 3, 4]`
- Filtered protocol: `all-entity head and tail prediction; filter every other known true triple across train, valid, and test; preserve target candidate`
- Training settings: `{'distmult': {'name': 'DistMult', 'dimension': 100, 'epochs': 20, 'negative_samples': 16, 'batch_size': 1024, 'evaluation_batch_size': 256, 'learning_rate': 0.001, 'optimizer': 'Adam', 'training_objective': 'uniform head/tail negative sampling with logistic softplus loss', 'reproduction_status': 'published_score_function_with_local_training_protocol', 'reference': 'https://arxiv.org/abs/1412.6575'}}`
- Dataset SHA-256: `7eb9b9393f880f4ee04676696901300958cb62d8a2079f21f6fd3e897487ef67`

MRR, Hits@K, Recall@K, and Precision@K are calculated from filtered all-entity ranks. Intervals resample held-out triples; paired tests cluster the head and tail prediction from the same triple.

| Method | MRR | Hits@1 | Hits@3 | Hits@10 | R@1 | R@5 | R@10 | P@1 | P@5 | P@10 | Query ms | Fit sec |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `distmult` | 0.214 [0.211, 0.217] | 0.128 [0.125, 0.131] | 0.237 [0.234, 0.241] | 0.391 [0.386, 0.395] | 0.128 [0.125, 0.131] | 0.300 [0.296, 0.304] | 0.391 [0.386, 0.395] | 0.128 [0.125, 0.131] | 0.060 [0.059, 0.061] | 0.039 [0.039, 0.039] | 0.53 | 209.69 |
| `relation_frequency` | 0.233 [0.230, 0.237] | 0.170 [0.166, 0.174] | 0.250 [0.246, 0.254] | 0.354 [0.350, 0.358] | 0.170 [0.166, 0.174] | 0.293 [0.289, 0.297] | 0.354 [0.350, 0.359] | 0.170 [0.166, 0.173] | 0.059 [0.058, 0.059] | 0.035 [0.035, 0.036] | 0.29 | 0.00 |

## Paired significance versus distmult

- `relation_frequency` vs distmult, `recall_at_1`: delta 0.0420, 95% CI [0.03843899638424705, 0.04549496726277729], p=0.000999000999000999, BH-adjusted p=0.001332001332001332; 20466 test triples.
- `relation_frequency` vs distmult, `recall_at_5`: delta -0.0069, 95% CI [-0.011160094791361283, -0.002711692563275677], p=0.001998001998001998, BH-adjusted p=0.001998001998001998; 20466 test triples.
- `relation_frequency` vs distmult, `recall_at_10`: delta -0.0366, 95% CI [-0.04105369881755107, -0.03204277826639304], p=0.000999000999000999, BH-adjusted p=0.001332001332001332; 20466 test triples.
- `relation_frequency` vs distmult, `precision_at_1`: delta 0.0420, 95% CI [0.03861025603439852, 0.0455782761653474], p=0.000999000999000999, BH-adjusted p=0.001332001332001332; 20466 test triples.
- `relation_frequency` vs distmult, `precision_at_5`: delta -0.0014, 95% CI [-0.0022515879996091075, -0.0005902228085605394], p=0.001998001998001998, BH-adjusted p=0.001998001998001998; 20466 test triples.
- `relation_frequency` vs distmult, `precision_at_10`: delta -0.0037, 95% CI [-0.004084909117560832, -0.0032057925339587616], p=0.000999000999000999, BH-adjusted p=0.001332001332001332; 20466 test triples.
- `relation_frequency` vs distmult, `mrr`: delta 0.0191, 95% CI [0.01594003527076959, 0.022365098239736928], p=0.000999000999000999, BH-adjusted p=0.001332001332001332; 20466 test triples.
- `relation_frequency` vs distmult, `retrieval_accuracy`: delta 0.0420, 95% CI [0.03839013485781296, 0.04555408970976253], p=0.000999000999000999, BH-adjusted p=0.001332001332001332; 20466 test triples.
