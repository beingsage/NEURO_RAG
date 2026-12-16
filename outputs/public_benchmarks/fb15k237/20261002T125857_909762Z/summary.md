# FB15k-237 Filtered Link Prediction
- Evidence gate: `insufficient_for_strong_claims`; seeds=1, queries=40932, independent clusters=n/a.
- Entities: `14541`; relations: `237`; train/valid/test triples: `272115/17535/20466`
- Test triples evaluated: `20466` (both head and tail queries); seeds: `[0]`
- Filtered protocol: `all-entity head and tail prediction; filter every other known true triple across train, valid, and test; preserve target candidate`
- Training settings: `{'name': 'DistMult', 'dimension': 100, 'epochs': 20, 'negative_samples': 16, 'batch_size': 1024, 'evaluation_batch_size': 256, 'learning_rate': 0.001, 'optimizer': 'Adam'}`
- Dataset SHA-256: `7eb9b9393f880f4ee04676696901300958cb62d8a2079f21f6fd3e897487ef67`

MRR, Hits@K, Recall@K, and Precision@K are calculated from filtered all-entity ranks. Intervals resample held-out triples; paired tests cluster the head and tail prediction from the same triple.

| Method | MRR | Hits@1 | Hits@3 | Hits@10 | R@1 | R@5 | R@10 | P@1 | P@5 | P@10 | Query ms | Fit sec |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `distmult` | 0.212 [0.208, 0.215] | 0.125 [0.122, 0.129] | 0.234 [0.230, 0.238] | 0.390 [0.385, 0.395] | 0.125 [0.122, 0.129] | 0.297 [0.293, 0.302] | 0.390 [0.385, 0.395] | 0.125 [0.122, 0.129] | 0.059 [0.059, 0.060] | 0.039 [0.039, 0.040] | 0.36 | 168.49 |
| `relation_frequency` | 0.233 [0.230, 0.237] | 0.170 [0.166, 0.174] | 0.250 [0.246, 0.254] | 0.354 [0.350, 0.358] | 0.170 [0.166, 0.174] | 0.293 [0.289, 0.297] | 0.354 [0.350, 0.359] | 0.170 [0.166, 0.173] | 0.059 [0.058, 0.059] | 0.035 [0.035, 0.036] | 0.19 | 0.00 |

## Paired significance versus DistMult

- `relation_frequency` vs DistMult, `recall_at_1`: delta 0.0448, 95% CI [0.040774333040164173, 0.048910387960519885], p=0.000999000999000999, BH-adjusted p=0.001332001332001332; 20466 test triples.
- `relation_frequency` vs DistMult, `recall_at_5`: delta -0.0045, 95% CI [-0.00962633147659533, 0.00031821069090198046], p=0.07292707292707293, BH-adjusted p=0.07292707292707293; 20466 test triples.
- `relation_frequency` vs DistMult, `recall_at_10`: delta -0.0362, 95% CI [-0.041264169842665885, -0.030953166226912934], p=0.000999000999000999, BH-adjusted p=0.001332001332001332; 20466 test triples.
- `relation_frequency` vs DistMult, `precision_at_1`: delta 0.0448, 95% CI [0.040774333040164173, 0.048959249486953973], p=0.000999000999000999, BH-adjusted p=0.001332001332001332; 20466 test triples.
- `relation_frequency` vs DistMult, `precision_at_5`: delta -0.0009, 95% CI [-0.0019055995309293463, 5.4114140525748045e-05], p=0.06393606393606394, BH-adjusted p=0.07292707292707293; 20466 test triples.
- `relation_frequency` vs DistMult, `precision_at_10`: delta -0.0036, 95% CI [-0.004138693442783153, -0.0031122349262190964], p=0.000999000999000999, BH-adjusted p=0.001332001332001332; 20466 test triples.
- `relation_frequency` vs DistMult, `mrr`: delta 0.0215, 95% CI [0.017717834957800258, 0.025147707729763172], p=0.000999000999000999, BH-adjusted p=0.001332001332001332; 20466 test triples.
- `relation_frequency` vs DistMult, `retrieval_accuracy`: delta 0.0448, 95% CI [0.04079937457246165, 0.048812664907651716], p=0.000999000999000999, BH-adjusted p=0.001332001332001332; 20466 test triples.
