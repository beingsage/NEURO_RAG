# Static versus recurrent identity study

The same episode cues and candidate set are scored by graph-cue nearest-neighbor (cosine), a static linear-kernel (dot product), and recurrent CA3 (assembly Jaccard). Recall@1 and MRR are comparable ranking metrics; score and margin units differ by method. The static methods have access to candidate cues and are not learned associative memories.

| Method | Recall@1 | MRR | Mean target score | Mean strongest-distractor score | Mean target margin |
|---|---:|---:|---:|---:|---:|
| Graph-cue nearest-neighbor | 1.0000 | 1.0000 | 1.0000 | 0.7436 | 0.2564 |
| Static linear kernel | 1.0000 | 1.0000 | 13.0000 | 9.6667 | 3.3333 |
| Recurrent CA3 | 0.4167 | 0.5994 | 0.3376 | 0.3455 | -0.0079 |

## Per-seed ranking results

| Seed | Nearest-neighbor R@1/MRR | Static-kernel R@1/MRR | Recurrent CA3 R@1/MRR |
|---:|---:|---:|---:|
| 0 | 1.0000/1.0000 | 1.0000/1.0000 | 0.5000/0.6533 |
| 1 | 1.0000/1.0000 | 1.0000/1.0000 | 0.3750/0.5938 |
| 2 | 1.0000/1.0000 | 1.0000/1.0000 | 0.3750/0.5510 |

Seeds: 0, 1, 2; episodes per seed: 8.
This is a small synthetic identity diagnostic, not evidence that the recurrent architecture should be replaced.
