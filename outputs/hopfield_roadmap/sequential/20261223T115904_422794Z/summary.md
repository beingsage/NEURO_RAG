# Sequential retention study

Run `20261223T115904_422794Z`; 32 independent test streams; 128 old then 128 new items.

Development selected `key_value_nn` as the strongest non-target baseline.

| Method | Old before (128 pool) | Old after (128 pool) | Old after (256 pool) | New after (256 pool) |
|---|---:|---:|---:|---:|
| `key_value_nn` | 1.0000 | 1.0000 | 0.9821 | 0.9781 |
| `modern_hopfield` | 1.0000 | 1.0000 | 0.9821 | 0.9781 |
| `sparse_no_repair` | 0.0576 | 0.0576 | 0.0349 | 0.0437 |
| `weight_only_replay` | 0.0576 | 0.0322 | 0.0166 | 0.0532 |
| `random_swaps` | 0.0576 | 0.0562 | 0.0327 | 0.1069 |
| `targeted_swaps` | 0.0576 | 0.0452 | 0.0217 | 0.1270 |
| `gradient_rewiring` | 0.0576 | 0.0183 | 0.0015 | 0.2449 |

Targeted minus selected baseline, old Recall@1: `-0.9603`, paired stream CI `[-0.965576171875, -0.9552001953125]`.
Targeted minus selected baseline, new Recall@1: `-0.8512`, paired stream CI `[-0.858154296875, -0.8438720703125]`.
Old gain gate met: `False`. New-item noninferiority gate met: `False`.

Each payload is a random unique label. Queries retain 8 of 16 active key features. The modern Hopfield control applies softmax to the same overlap scores, so its Recall@1 ordering matches key–value nearest-neighbor while score weights differ. This is a sparse feedforward mechanism benchmark, not a CA3 simulation.
