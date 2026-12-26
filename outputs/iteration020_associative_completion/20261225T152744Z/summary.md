# NEURO-RAG Iteration 020 run summary

Run: `iteration020-smoke-20261225T152744Z`

Recurrence scale is 0.0. This is a recurrence-disabled feedforward reconstruction diagnostic.

## Held-out reconstruction
| Method | Mean cosine | Mean NRE | Categorical accuracy | Numeric RMSE |
|---|---:|---:|---:|---:|
| complete_view_ridge | 1.0000 | 0.0093 | 1.0000 | 0.0046 |
| partial_complete_ridge | 0.4502 | 0.8863 | 0.5000 | 0.5073 |
| multiview_ridge_held_out | 0.3430 | 1.5820 | 0.4688 | 0.9493 |
| canonical_completion_then_ridge | 0.3434 | 1.5706 | 0.4688 | 0.9419 |
| kernel_ridge_held_out | 0.5042 | 0.7341 | 0.5625 | 0.4132 |
| normalized_lms_held_out | 0.2853 | 0.9597 | 0.2812 | 0.4577 |

## Confidence

Top-two margin is computed only from observable scores; target labels are not inputs.

## Identifiability and scope

The hard benchmark labels queries only when the observable exact-candidate audit supports a unique match. Ambiguous and unstored queries are evaluated for abstention, not forced into Recall@1.

No recurrence or MIRP advancement is made.
