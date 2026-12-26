# Sequential retention study

Run `20261223T114442_829580Z`; 4 independent test streams; 128 old then 128 new items.

Development selected `key_value_nn` as the strongest non-target baseline.

| Method | Old before (128 pool) | Old after (128 pool) | Old after (256 pool) | New after (256 pool) |
|---|---:|---:|---:|---:|
| `key_value_nn` | 1.0000 | 1.0000 | 0.9824 | 0.9756 |
| `modern_hopfield` | 1.0000 | 1.0000 | 0.9824 | 0.9756 |
| `sparse_no_repair` | 0.0684 | 0.0684 | 0.0488 | 0.0391 |
| `weight_only_replay` | 0.0684 | 0.0332 | 0.0156 | 0.0488 |
| `random_swaps` | 0.0684 | 0.0605 | 0.0391 | 0.1016 |
| `targeted_swaps` | 0.0684 | 0.0547 | 0.0293 | 0.1250 |
| `gradient_rewiring` | 0.0684 | 0.0254 | 0.0059 | 0.2402 |

Targeted minus selected baseline, old Recall@1: `-0.9531`, paired stream CI `[-0.9560546875, -0.9501953125]`.
Targeted minus selected baseline, new Recall@1: `-0.8506`, paired stream CI `[-0.859375, -0.8388671875]`.
Old gain gate met: `False`. New-item noninferiority gate met: `False`.

Each payload is a random unique label. Queries retain 8 of 16 active key features. The modern Hopfield control applies softmax to the same overlap scores, so its Recall@1 ordering matches key–value nearest-neighbor while score weights differ. This is a sparse feedforward mechanism benchmark, not a CA3 simulation.
