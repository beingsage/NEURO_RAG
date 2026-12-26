# Ordinary cue versus coverage-matched oracle recruitment

Target recall is the fraction of target excitatory cells active. Precision is target-active/total-active and Jaccard is active intersection/union, both computed over excitatory CA3 cells only. Inhibitory active-cell counts are reported separately; these are coverage/selectivity metrics, not exact-episode Recall@1.

| Condition | EC reach | DG reach | Cue E/I active | Cue recall/precision/Jaccard | Early E/I active | Early recall/precision/Jaccard | Late E/I active | Late recall/precision/Jaccard | Ever E/I active | Ever recall/precision/Jaccard | CA1 Recall@1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Ordinary graph cue | 0.4364 | 0.0673 | 53.67/26.83 | 0.5037/0.8040/0.4485 | 13.33/27.67 | 0.1502/0.9583/0.1492 | 0.00/10.62 | 0.0000/0.0000/0.0000 | 56.67/27.67 | 0.5346/0.8082/0.4735 | 0.1250 |
| Oracle 25% | 0.2500 | 0.2500 | 27.79/26.33 | 0.3230/0.9975/0.3227 | 0.67/24.88 | 0.0079/0.4583/0.0079 | 0.00/0.33 | 0.0000/0.0000/0.0000 | 27.88/27.25 | 0.3240/0.9975/0.3237 | 0.0833 |
| Oracle 50% | 0.5000 | 0.5000 | 50.08/27.67 | 0.5814/0.9977/0.5806 | 1.54/27.12 | 0.0176/0.5833/0.0176 | 0.00/0.88 | 0.0000/0.0000/0.0000 | 50.08/27.67 | 0.5814/0.9977/0.5806 | 0.1250 |
| Oracle 75% | 0.7500 | 0.7500 | 70.04/27.67 | 0.8105/0.9952/0.8072 | 4.67/27.67 | 0.0524/0.9757/0.0523 | 0.00/5.04 | 0.0000/0.0000/0.0000 | 70.12/27.67 | 0.8110/0.9946/0.8073 | 0.1250 |
| Oracle 100% | 1.0000 | 1.0000 | 86.75/27.67 | 1.0000/0.9910/0.9910 | 9.25/28.50 | 0.1055/0.9556/0.1055 | 0.00/10.75 | 0.0000/0.0000/0.0000 | 86.75/28.50 | 1.0000/0.9910/0.9910 | 0.1667 |
