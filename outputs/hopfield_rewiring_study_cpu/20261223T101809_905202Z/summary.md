# Fixed-budget associative-memory rewiring study

Run ID: `20261223T101809_905202Z`

This is the first synthetic mechanism study. Each stream contains unique graph edges and randomized SQL payloads. The full SQL+graph episode is written once; retrieval uses graph-only cues and ranks the stored CA3 assemblies.

Protocol: 8 streams × 32 episodes; up to 8 possible swaps per failed cue; 16 older partial cues protected by the targeted rule.
Swap failure threshold: direct-access target margin ≤ `0.0`. Candidate choice uses a cosine score between cue-driven EC→CA3 input and each stored assembly. Final recall is measured from spiking CA3 activity.

## Results

| Condition | Graph encoder Recall@1 | Direct access Recall@1 | CA3 Recall@1 | CA3 margin | Direct reach | P95 query ms |
|---|---:|---:|---:|---:|---:|---:|
| Current graph replay | 1.000 | 0.301 | 0.209 | -0.0306 | 0.460 | 4275.01 |
| Top 16 assembly cells | 1.000 | 0.301 | 0.062 | -0.0399 | 0.460 | 4380.28 |
| Random swaps | 1.000 | 0.297 | 0.242 | -0.0335 | 0.478 | 4284.18 |
| Targeted swaps | 1.000 | 0.297 | 0.248 | -0.0291 | 0.467 | 4074.72 |

The confidence intervals below resample the independent streams, not individual queries:

| Condition | CA3 Recall@1 across-stream 95% bootstrap CI |
|---|---|
| Current graph replay | `[0.154296875, 0.267578125]` |
| Top 16 assembly cells | `[0.05241529833269263, 0.07240350029872089]` |
| Random swaps | `[0.173828125, 0.310546875]` |
| Targeted swaps | `[0.203125, 0.287109375]` |

Paired stream differences from the current replay arm:

| Condition | Metric | Mean paired difference | Across-stream 95% bootstrap CI |
|---|---|---:|---|
| Top 16 assembly cells | `ca3_expected_recall_at_1` | -0.1471 | `[-0.20107662245587338, -0.09377613871524718]` |
| Top 16 assembly cells | `direct_access_expected_recall_at_1` | 0.0000 | `[0.0, 0.0]` |
| Top 16 assembly cells | `ca3_target_margin` | -0.0094 | `[-0.020248988050829028, 0.0026676586564697595]` |
| Top 16 assembly cells | `direct_reach_fraction` | 0.0000 | `[0.0, 0.0]` |
| Random swaps | `ca3_expected_recall_at_1` | 0.0332 | `[0.001953125, 0.060546875]` |
| Random swaps | `direct_access_expected_recall_at_1` | -0.0039 | `[-0.05859375, 0.046875]` |
| Random swaps | `ca3_target_margin` | -0.0029 | `[-0.005536697436567845, 8.467013568322227e-05]` |
| Random swaps | `direct_reach_fraction` | 0.0180 | `[0.013565013688932747, 0.021944150595638194]` |
| Targeted swaps | `ca3_expected_recall_at_1` | 0.0391 | `[-0.0078125, 0.08984375]` |
| Targeted swaps | `direct_access_expected_recall_at_1` | -0.0039 | `[-0.03515625, 0.0234375]` |
| Targeted swaps | `ca3_target_margin` | 0.0015 | `[-0.002478294820067587, 0.006168155213232796]` |
| Targeted swaps | `direct_reach_fraction` | 0.0065 | `[0.0029809281870927865, 0.009960744599413431]` |

The mechanism-stage gate is 0.80 mean CA3 Recall@1 on these unique cues. Best condition: `Targeted swaps` at `0.248` (not met).

## Intervention cost and checks

| Stream | Random swaps | Targeted swaps | Candidate scores | Buffer cue scores | Search seconds | Buffer preserved |
|---:|---:|---:|---:|---:|---:|---|
| 101 | 15 | 11 | 96 | 1392 | 0.215 | True |
| 102 | 9 | 8 | 64 | 904 | 0.212 | True |
| 103 | 14 | 13 | 128 | 1896 | 0.333 | True |
| 104 | 14 | 13 | 120 | 1888 | 0.261 | True |
| 105 | 14 | 9 | 112 | 1776 | 0.282 | True |
| 106 | 14 | 12 | 112 | 1736 | 0.327 | True |
| 107 | 16 | 15 | 128 | 1816 | 0.337 | True |
| 108 | 15 | 12 | 120 | 1800 | 0.277 | True |

## Interpretation boundary

All conditions use identical initialization and episode order, with existing graph-only replay during each write. The 16-cell condition changes only the candidate assemblies; random and targeted rewiring evolve in separate memory instances and each makes at most one topology swap per failed cue. These generated development streams test the mechanism and implementation. They do not establish a publication result or external generalization. The direct-access score guides swaps; the final CA3 score includes recurrent dynamics. Review `adaptations.jsonl` for per-cue candidate counts, selected connections, margins, and buffer checks.

The existing spiking simulator uses NumPy/Python. CUDA accelerates the batched fixed-budget proposal scoring only; reported CA3 retrieval queries run on CPU.
