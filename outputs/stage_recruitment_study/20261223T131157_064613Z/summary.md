# Ordinary cue versus coverage-matched oracle recruitment

Target recall is the fraction of target cells active. Precision is target-active/total-active. Jaccard is active intersection/union. These are coverage/selectivity metrics, not exact-episode Recall@1.

| Condition | EC reach | DG reach | Cue target recall/precision/Jaccard | Final target recall/precision/Jaccard | Final active cells | CA1 Recall@1 |
|---|---:|---:|---:|---:|---:|---:|
| Ordinary graph cue | 0.4199 | 0.1058 | 1.0000/0.5445/0.5445 | 0.5218/0.8199/0.4671 | 55.38 | 0.5000 |
| Oracle 25% | 0.2500 | 0.2500 | 0.3169 | 0.3169 | 0.3169 | 0.3169 | 0.5000 |
| Oracle 50% | 0.5000 | 0.5000 | 0.5817 | 0.5817 | 0.5817 | 0.5817 | 0.6250 |
| Oracle 75% | 0.7500 | 0.7500 | 0.8268 | 0.8268 | 0.8268 | 0.8268 | 0.6250 |
| Oracle 100% | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.8750 |
