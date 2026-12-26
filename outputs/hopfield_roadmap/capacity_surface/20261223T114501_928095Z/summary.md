# Capacity and failure-boundary study

Run `20261223T114501_928095Z`; 8 conditions × 2 streams.

Frozen prediction: no-repair fixed-fanout model with paired and incidental key overlap. See `prediction.json` for assumptions and pre-run predictions.

| Load | Overlap | Erasure | Fanout | Prediction | Static sparse R@1 | Weight replay R@1 | Targeted R@1 | Exact key-value R@1 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | 0% | 25% | 4 | 0.055 | 0.062 | 0.016 | 0.047 | 1.000 |
| 64 | 0% | 25% | 8 | 0.040 | 0.016 | 0.016 | 0.016 | 1.000 |
| 64 | 50% | 25% | 4 | 0.054 | 0.047 | 0.031 | 0.047 | 1.000 |
| 64 | 50% | 25% | 8 | 0.039 | 0.062 | 0.031 | 0.047 | 1.000 |
| 128 | 0% | 25% | 4 | 0.055 | 0.047 | 0.008 | 0.008 | 1.000 |
| 128 | 0% | 25% | 8 | 0.038 | 0.039 | 0.023 | 0.047 | 1.000 |
| 128 | 50% | 25% | 4 | 0.054 | 0.047 | 0.023 | 0.031 | 1.000 |
| 128 | 50% | 25% | 8 | 0.037 | 0.031 | 0.008 | 0.023 | 1.000 |

Largest tested load at 80% Recall@1 is recorded per method/overlap/erasure/fanout in `summary.json`.
The held-out prediction load is `128`. Prediction error for every condition is included in `frozen_prediction_errors`.

This model measures a sparse feedforward associative rule; results do not establish spiking CA3 performance.
