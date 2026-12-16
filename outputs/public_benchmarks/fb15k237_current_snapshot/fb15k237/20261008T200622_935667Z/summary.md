# FB15k-237 Filtered Link Prediction

- Entities: `14541`; relations: `237`; train/valid/test triples: `272115/17535/20466`
- Test triples evaluated: `20466` (both head and tail queries); seeds: `[0, 1, 2]`
- Filtered protocol: `all-entity head and tail prediction; filter every other known true triple across train, valid, and test; preserve target candidate`
- Training settings: `{'complex': {'name': 'ComplEx', 'dimension': 100, 'epochs': 20, 'negative_samples': 16, 'batch_size': 1024, 'evaluation_batch_size': 256, 'learning_rate': 0.001, 'optimizer': 'Adam', 'training_objective': 'uniform head/tail negative sampling with logistic softplus loss', 'reproduction_status': 'published_score_function_with_local_training_protocol', 'reference': 'https://proceedings.mlr.press/v48/trouillon16.html'}}`
- Dataset SHA-256: `7eb9b9393f880f4ee04676696901300958cb62d8a2079f21f6fd3e897487ef67`

- Validation-only KGE grid: `False`
- Test split used for selection: `False`

MRR, Hits@K, Recall@K, and Precision@K are calculated from filtered all-entity ranks. Intervals resample held-out triples; paired tests cluster the head and tail prediction from the same triple.
Per-query metrics and ranked top-10 candidates are stored in `rankings.jsonl`; `summary.json` contains compact seed and method aggregates.

| Method | MRR | Hits@1 | Hits@3 | Hits@10 | R@1 | R@5 | R@10 | P@1 | P@5 | P@10 | Query ms | Fit sec |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `complex` | 0.213 [0.210, 0.216] | 0.123 [0.121, 0.126] | 0.237 [0.233, 0.241] | 0.400 [0.396, 0.405] | 0.123 [0.121, 0.126] | 0.305 [0.301, 0.309] | 0.400 [0.396, 0.405] | 0.123 [0.120, 0.126] | 0.061 [0.060, 0.062] | 0.040 [0.040, 0.040] | 0.30 | 365.58 |
| `relation_frequency` | 0.233 [0.230, 0.237] | 0.170 [0.166, 0.174] | 0.250 [0.246, 0.254] | 0.354 [0.350, 0.358] | 0.170 [0.166, 0.174] | 0.293 [0.289, 0.297] | 0.354 [0.350, 0.359] | 0.170 [0.166, 0.173] | 0.059 [0.058, 0.059] | 0.035 [0.035, 0.036] | 0.10 | 0.00 |

## Between-seed variation

Per-seed values and mean ± sample SD show run-to-run variation. The confidence intervals above resample held-out triples.

| Method | Metric | Per-seed values | Mean ± SD |
| --- | --- | --- | ---: |
| `complex` | `mrr` | `0.2159, 0.2099, 0.2139` | 0.2132 ± 0.0030 |
| `complex` | `recall_at_1` | `0.1260, 0.1207, 0.1235` | 0.1234 ± 0.0027 |
| `complex` | `hits_at_10` | `0.4032, 0.3967, 0.4008` | 0.4002 ± 0.0033 |
| `relation_frequency` | `mrr` | `0.2334, 0.2334, 0.2334` | 0.2334 ± 0.0000 |
| `relation_frequency` | `recall_at_1` | `0.1700, 0.1700, 0.1700` | 0.1700 ± 0.0000 |
| `relation_frequency` | `hits_at_10` | `0.3541, 0.3541, 0.3541` | 0.3541 ± 0.0000 |

## Paired significance versus complex

- `relation_frequency` vs complex, `recall_at_1`: delta 0.0465, 95% CI [0.0425256115834392, 0.05058023062640476], p=0.000999000999000999, BH-adjusted p=0.000999000999000999; 20466 test triples.
- `relation_frequency` vs complex, `recall_at_5`: delta -0.0123, 95% CI [-0.01724934036939314, -0.007272020261246294], p=0.000999000999000999, BH-adjusted p=0.000999000999000999; 20466 test triples.
- `relation_frequency` vs complex, `recall_at_10`: delta -0.0461, 95% CI [-0.05092266849083031, -0.041002760676243526], p=0.000999000999000999, BH-adjusted p=0.000999000999000999; 20466 test triples.
- `relation_frequency` vs complex, `precision_at_1`: delta 0.0465, 95% CI [0.04269540538779764, 0.05049920192840157], p=0.000999000999000999, BH-adjusted p=0.000999000999000999; 20466 test triples.
- `relation_frequency` vs complex, `precision_at_5`: delta -0.0025, 95% CI [-0.003456138636437668, -0.001527614906022997], p=0.000999000999000999, BH-adjusted p=0.000999000999000999; 20466 test triples.
- `relation_frequency` vs complex, `precision_at_10`: delta -0.0046, 95% CI [-0.005097947001530994, -0.004114853089677188], p=0.000999000999000999, BH-adjusted p=0.000999000999000999; 20466 test triples.
- `relation_frequency` vs complex, `mrr`: delta 0.0202, 95% CI [0.016575695678255335, 0.02387925245583595], p=0.000999000999000999, BH-adjusted p=0.000999000999000999; 20466 test triples.
- `relation_frequency` vs complex, `retrieval_accuracy`: delta 0.0465, 95% CI [0.04237923059383042, 0.05049859115932115], p=0.000999000999000999, BH-adjusted p=0.000999000999000999; 20466 test triples.
