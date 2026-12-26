# Ordinary cue versus coverage-matched oracle recruitment

Target recall is the fraction of target cells active. Precision is target-active/total-active. Jaccard is active intersection/union. These are coverage/selectivity metrics, not exact-episode Recall@1.

| Condition | EC reach | DG reach | Cue recall/precision/Jaccard | Early recall/precision/Jaccard | Late/final-window recall/precision/Jaccard | Ever-active recall/precision/Jaccard | CA1 Recall@1 |
|---|---:|---:|---:|---:|---:|---:|
| Ordinary graph cue | 0.4364 | 0.0673 | 1.0000/0.5375/0.5375 | 1.0000/0.5375/0.5375 | 1.0000/0.5375/0.5375 | 0.5346/0.8082/0.4735 | 0.1250 |
| Oracle 25% | 0.2500 | 0.2500 | 0.3230/0.9975/0.3227 | 0.0079/0.4583/0.0079 | 0.0000/0.0000/0.0000 | 0.3240/0.9975/0.3237 | 0.0833 |
| Oracle 50% | 0.5000 | 0.5000 | 0.5814/0.9977/0.5806 | 0.0176/0.5833/0.0176 | 0.0000/0.0000/0.0000 | 0.5814/0.9977/0.5806 | 0.1250 |
| Oracle 75% | 0.7500 | 0.7500 | 0.8105/0.9952/0.8072 | 0.0524/0.9757/0.0523 | 0.0000/0.0000/0.0000 | 0.8110/0.9946/0.8073 | 0.1250 |
| Oracle 100% | 1.0000 | 1.0000 | 1.0000/0.9910/0.9910 | 0.1055/0.9556/0.1055 | 0.0000/0.0000/0.0000 | 1.0000/0.9910/0.9910 | 0.1667 |
