# Iteration 015 — Causal CA3 information preservation

Run: `20261223T-final`
Development seeds: `[0, 1]`; independent evaluation seeds: `[20, 21, 22]`.
Default model architecture and learning rules were not modified. The sparse-plasticity condition is an external experimental branch.

## Native identity

| Load | Cue | Pathway | Representation | Recurrence | Scorer | Unique win | Mean rank | Margin |
|---:|---|---|---|---:|---|---:|---:|---:|
| 16 | clean | ec_ca3 | ca3_native | 0.0 | cosine | 0.083 | 7.21 | -0.028 |
| 16 | clean | ec_ca3 | ca3_native | 0.0 | jaccard | 0.083 | 7.42 | -0.016 |
| 16 | clean | ec_ca3 | ca3_native | 1.0 | cosine | 0.167 | 6.33 | -0.025 |
| 16 | clean | ec_ca3 | ca3_native | 1.0 | jaccard | 0.167 | 6.75 | -0.026 |
| 16 | clean | ec_ca3 | ec_native | 1.0 | cosine | 0.208 | 2.38 | -0.040 |
| 16 | clean | ec_ca3 | ec_native | 1.0 | jaccard | 0.208 | 2.33 | -0.025 |
| 16 | clean | ec_ca3 | dg_native | 1.0 | cosine | 0.125 | 5.54 | -0.208 |
| 16 | clean | ec_ca3 | dg_native | 1.0 | jaccard | 0.292 | 2.62 | -0.021 |
| 16 | clean | dg_ca3 | ca3_native | 0.0 | cosine | 0.125 | 6.04 | -0.061 |
| 16 | clean | dg_ca3 | ca3_native | 0.0 | jaccard | 0.125 | 5.75 | -0.023 |
| 16 | clean | dg_ca3 | ca3_native | 1.0 | cosine | 0.167 | 5.62 | -0.047 |
| 16 | clean | dg_ca3 | ca3_native | 1.0 | jaccard | 0.208 | 5.38 | -0.025 |
| 16 | clean | dg_ca3 | ec_native | 1.0 | cosine | 0.208 | 2.38 | -0.040 |
| 16 | clean | dg_ca3 | ec_native | 1.0 | jaccard | 0.208 | 2.33 | -0.025 |
| 16 | clean | dg_ca3 | dg_native | 1.0 | cosine | 0.125 | 5.54 | -0.208 |
| 16 | clean | dg_ca3 | dg_native | 1.0 | jaccard | 0.292 | 2.62 | -0.021 |
| 16 | raw_corruption | ec_ca3 | ca3_native | 0.0 | cosine | 0.083 | 6.21 | -0.025 |
| 16 | raw_corruption | ec_ca3 | ca3_native | 0.0 | jaccard | 0.083 | 6.67 | -0.016 |
| 16 | raw_corruption | ec_ca3 | ca3_native | 1.0 | cosine | 0.167 | 6.79 | -0.028 |
| 16 | raw_corruption | ec_ca3 | ca3_native | 1.0 | jaccard | 0.208 | 7.00 | -0.029 |
| 16 | raw_corruption | dg_ca3 | ca3_native | 0.0 | cosine | 0.208 | 7.17 | -0.057 |
| 16 | raw_corruption | dg_ca3 | ca3_native | 0.0 | jaccard | 0.250 | 7.17 | -0.024 |
| 16 | raw_corruption | dg_ca3 | ca3_native | 1.0 | cosine | 0.208 | 6.88 | -0.043 |
| 16 | raw_corruption | dg_ca3 | ca3_native | 1.0 | jaccard | 0.125 | 6.92 | -0.027 |
| 32 | clean | ec_ca3 | ca3_native | 0.0 | cosine | 0.042 | 10.12 | -0.026 |
| 32 | clean | ec_ca3 | ca3_native | 0.0 | jaccard | 0.083 | 11.46 | -0.018 |
| 32 | clean | ec_ca3 | ca3_native | 1.0 | cosine | 0.000 | 13.29 | -0.036 |
| 32 | clean | ec_ca3 | ca3_native | 1.0 | jaccard | 0.000 | 13.12 | -0.039 |
| 32 | clean | ec_ca3 | ec_native | 1.0 | cosine | 0.208 | 2.25 | -0.021 |
| 32 | clean | ec_ca3 | ec_native | 1.0 | jaccard | 0.167 | 2.04 | -0.020 |
| 32 | clean | ec_ca3 | dg_native | 1.0 | cosine | 0.125 | 9.21 | -0.273 |
| 32 | clean | ec_ca3 | dg_native | 1.0 | jaccard | 0.042 | 8.25 | -0.052 |
| 32 | clean | dg_ca3 | ca3_native | 0.0 | cosine | 0.125 | 12.58 | -0.054 |
| 32 | clean | dg_ca3 | ca3_native | 0.0 | jaccard | 0.125 | 12.75 | -0.026 |
| 32 | clean | dg_ca3 | ca3_native | 1.0 | cosine | 0.042 | 11.58 | -0.042 |
| 32 | clean | dg_ca3 | ca3_native | 1.0 | jaccard | 0.042 | 10.62 | -0.037 |
| 32 | clean | dg_ca3 | ec_native | 1.0 | cosine | 0.208 | 2.25 | -0.021 |
| 32 | clean | dg_ca3 | ec_native | 1.0 | jaccard | 0.167 | 2.04 | -0.020 |
| 32 | clean | dg_ca3 | dg_native | 1.0 | cosine | 0.125 | 9.21 | -0.273 |
| 32 | clean | dg_ca3 | dg_native | 1.0 | jaccard | 0.042 | 8.25 | -0.052 |
| 32 | raw_corruption | ec_ca3 | ca3_native | 0.0 | cosine | 0.042 | 7.96 | -0.024 |
| 32 | raw_corruption | ec_ca3 | ca3_native | 0.0 | jaccard | 0.042 | 9.54 | -0.017 |
| 32 | raw_corruption | ec_ca3 | ca3_native | 1.0 | cosine | 0.000 | 13.67 | -0.039 |
| 32 | raw_corruption | ec_ca3 | ca3_native | 1.0 | jaccard | 0.000 | 12.88 | -0.040 |
| 32 | raw_corruption | dg_ca3 | ca3_native | 0.0 | cosine | 0.042 | 14.08 | -0.060 |
| 32 | raw_corruption | dg_ca3 | ca3_native | 0.0 | jaccard | 0.042 | 13.58 | -0.028 |
| 32 | raw_corruption | dg_ca3 | ca3_native | 1.0 | cosine | 0.042 | 15.83 | -0.053 |
| 32 | raw_corruption | dg_ca3 | ca3_native | 1.0 | jaccard | 0.042 | 15.17 | -0.043 |
| 64 | clean | ec_ca3 | ca3_native | 0.0 | cosine | 0.083 | 16.96 | -0.036 |
| 64 | clean | ec_ca3 | ca3_native | 0.0 | jaccard | 0.083 | 20.79 | -0.027 |
| 64 | clean | ec_ca3 | ca3_native | 1.0 | cosine | 0.042 | 29.54 | -0.052 |
| 64 | clean | ec_ca3 | ca3_native | 1.0 | jaccard | 0.042 | 26.79 | -0.045 |
| 64 | clean | ec_ca3 | ec_native | 1.0 | cosine | 0.125 | 2.96 | -0.055 |
| 64 | clean | ec_ca3 | ec_native | 1.0 | jaccard | 0.125 | 2.25 | -0.029 |
| 64 | clean | ec_ca3 | dg_native | 1.0 | cosine | 0.125 | 15.29 | -0.335 |
| 64 | clean | ec_ca3 | dg_native | 1.0 | jaccard | 0.083 | 14.83 | -0.088 |
| 64 | clean | dg_ca3 | ca3_native | 0.0 | cosine | 0.042 | 30.04 | -0.067 |
| 64 | clean | dg_ca3 | ca3_native | 0.0 | jaccard | 0.042 | 30.04 | -0.035 |
| 64 | clean | dg_ca3 | ca3_native | 1.0 | cosine | 0.000 | 32.29 | -0.062 |
| 64 | clean | dg_ca3 | ca3_native | 1.0 | jaccard | 0.000 | 32.46 | -0.051 |
| 64 | clean | dg_ca3 | ec_native | 1.0 | cosine | 0.125 | 2.96 | -0.055 |
| 64 | clean | dg_ca3 | ec_native | 1.0 | jaccard | 0.125 | 2.25 | -0.029 |
| 64 | clean | dg_ca3 | dg_native | 1.0 | cosine | 0.125 | 15.29 | -0.335 |
| 64 | clean | dg_ca3 | dg_native | 1.0 | jaccard | 0.083 | 14.83 | -0.088 |
| 64 | raw_corruption | ec_ca3 | ca3_native | 0.0 | cosine | 0.083 | 16.50 | -0.032 |
| 64 | raw_corruption | ec_ca3 | ca3_native | 0.0 | jaccard | 0.083 | 20.96 | -0.026 |
| 64 | raw_corruption | ec_ca3 | ca3_native | 1.0 | cosine | 0.042 | 29.38 | -0.055 |
| 64 | raw_corruption | ec_ca3 | ca3_native | 1.0 | jaccard | 0.083 | 27.50 | -0.047 |
| 64 | raw_corruption | dg_ca3 | ca3_native | 0.0 | cosine | 0.083 | 27.08 | -0.054 |
| 64 | raw_corruption | dg_ca3 | ca3_native | 0.0 | jaccard | 0.083 | 28.54 | -0.024 |
| 64 | raw_corruption | dg_ca3 | ca3_native | 1.0 | cosine | 0.000 | 30.83 | -0.057 |
| 64 | raw_corruption | dg_ca3 | ca3_native | 1.0 | jaccard | 0.000 | 29.92 | -0.046 |
| 128 | clean | ec_ca3 | ca3_native | 0.0 | cosine | 0.000 | 37.17 | -0.043 |
| 128 | clean | ec_ca3 | ca3_native | 0.0 | jaccard | 0.000 | 48.29 | -0.039 |
| 128 | clean | ec_ca3 | ca3_native | 1.0 | cosine | 0.083 | 42.67 | -0.025 |
| 128 | clean | ec_ca3 | ca3_native | 1.0 | jaccard | 0.083 | 36.88 | -0.026 |
| 128 | clean | ec_ca3 | ec_native | 1.0 | cosine | 0.083 | 2.42 | -0.040 |
| 128 | clean | ec_ca3 | ec_native | 1.0 | jaccard | 0.083 | 2.12 | -0.028 |
| 128 | clean | ec_ca3 | dg_native | 1.0 | cosine | 0.042 | 26.38 | -0.328 |
| 128 | clean | ec_ca3 | dg_native | 1.0 | jaccard | 0.125 | 22.92 | -0.091 |
| 128 | clean | dg_ca3 | ca3_native | 0.0 | cosine | 0.000 | 57.04 | -0.055 |
| 128 | clean | dg_ca3 | ca3_native | 0.0 | jaccard | 0.000 | 58.75 | -0.030 |
| 128 | clean | dg_ca3 | ca3_native | 1.0 | cosine | 0.000 | 64.25 | -0.055 |
| 128 | clean | dg_ca3 | ca3_native | 1.0 | jaccard | 0.000 | 61.88 | -0.052 |
| 128 | clean | dg_ca3 | ec_native | 1.0 | cosine | 0.083 | 2.42 | -0.040 |
| 128 | clean | dg_ca3 | ec_native | 1.0 | jaccard | 0.083 | 2.12 | -0.028 |
| 128 | clean | dg_ca3 | dg_native | 1.0 | cosine | 0.042 | 26.38 | -0.328 |
| 128 | clean | dg_ca3 | dg_native | 1.0 | jaccard | 0.125 | 22.92 | -0.091 |
| 128 | raw_corruption | ec_ca3 | ca3_native | 0.0 | cosine | 0.042 | 41.46 | -0.041 |
| 128 | raw_corruption | ec_ca3 | ca3_native | 0.0 | jaccard | 0.000 | 46.96 | -0.037 |
| 128 | raw_corruption | ec_ca3 | ca3_native | 1.0 | cosine | 0.000 | 43.92 | -0.028 |
| 128 | raw_corruption | ec_ca3 | ca3_native | 1.0 | jaccard | 0.000 | 37.21 | -0.027 |
| 128 | raw_corruption | dg_ca3 | ca3_native | 0.0 | cosine | 0.000 | 56.79 | -0.057 |
| 128 | raw_corruption | dg_ca3 | ca3_native | 0.0 | jaccard | 0.000 | 63.75 | -0.030 |
| 128 | raw_corruption | dg_ca3 | ca3_native | 1.0 | cosine | 0.000 | 64.88 | -0.053 |
| 128 | raw_corruption | dg_ca3 | ca3_native | 1.0 | jaccard | 0.000 | 65.04 | -0.044 |

## CA3 projection controls (DG pathway, clean cues, recurrence on)

| Load | Projection | Unique win | Mean rank | Target margin |
|---:|---|---:|---:|---:|
| 16 | competitive_topk_8 | 0.042 | 4.21 | -0.094 |
| 16 | random_sparse_128 | 0.208 | 6.62 | -0.067 |
| 16 | random_sparse_256 | 0.125 | 6.08 | -0.062 |
| 16 | random_sparse_32 | 0.167 | 6.58 | -0.092 |
| 16 | random_sparse_64 | 0.125 | 6.04 | -0.080 |
| 16 | signed_hash_128 | 0.208 | 6.21 | -0.069 |
| 16 | signed_hash_256 | 0.125 | 6.83 | -0.063 |
| 16 | signed_hash_32 | 0.042 | 9.08 | -0.169 |
| 16 | signed_hash_64 | 0.208 | 6.67 | -0.078 |
| 32 | competitive_topk_8 | 0.000 | 8.17 | -0.130 |
| 32 | random_sparse_128 | 0.000 | 11.04 | -0.058 |
| 32 | random_sparse_256 | 0.167 | 10.79 | -0.043 |
| 32 | random_sparse_32 | 0.000 | 16.58 | -0.106 |
| 32 | random_sparse_64 | 0.167 | 13.38 | -0.084 |
| 32 | signed_hash_128 | 0.083 | 11.38 | -0.055 |
| 32 | signed_hash_256 | 0.083 | 10.38 | -0.047 |
| 32 | signed_hash_32 | 0.042 | 15.25 | -0.103 |
| 32 | signed_hash_64 | 0.042 | 13.92 | -0.067 |
| 64 | competitive_topk_8 | 0.000 | 20.38 | -0.167 |
| 64 | random_sparse_128 | 0.000 | 34.21 | -0.082 |
| 64 | random_sparse_256 | 0.042 | 32.50 | -0.072 |
| 64 | random_sparse_32 | 0.000 | 35.71 | -0.115 |
| 64 | random_sparse_64 | 0.000 | 32.50 | -0.098 |
| 64 | signed_hash_128 | 0.000 | 29.67 | -0.073 |
| 64 | signed_hash_256 | 0.000 | 30.79 | -0.066 |
| 64 | signed_hash_32 | 0.000 | 29.62 | -0.102 |
| 64 | signed_hash_64 | 0.000 | 31.33 | -0.093 |
| 128 | competitive_topk_8 | 0.000 | 29.58 | -0.172 |
| 128 | random_sparse_128 | 0.000 | 67.58 | -0.060 |
| 128 | random_sparse_256 | 0.000 | 64.92 | -0.063 |
| 128 | random_sparse_32 | 0.042 | 62.38 | -0.082 |
| 128 | random_sparse_64 | 0.000 | 56.71 | -0.078 |
| 128 | signed_hash_128 | 0.000 | 71.62 | -0.082 |
| 128 | signed_hash_256 | 0.000 | 66.29 | -0.066 |
| 128 | signed_hash_32 | 0.000 | 52.62 | -0.091 |
| 128 | signed_hash_64 | 0.000 | 64.46 | -0.086 |

## Recurrence, pathway and completion

| Load | Pathway | Target recall after cue removal | Target precision | Best distractor overlap | Recurrence-on/off CA3 distance | Paired state/input verified |
|---:|---|---:|---:|---:|---:|---:|
| 16 | ec_ca3 | 0.281 | 0.437 | 23.19 | 0.312 | 1.000 |
| 16 | dg_ca3 | 0.221 | 0.351 | 20.65 | 0.184 | 1.000 |
| 32 | ec_ca3 | 0.431 | 0.506 | 40.71 | 0.450 | 1.000 |
| 32 | dg_ca3 | 0.350 | 0.440 | 34.27 | 0.354 | 1.000 |
| 64 | ec_ca3 | 0.508 | 0.546 | 55.96 | 0.493 | 1.000 |
| 64 | dg_ca3 | 0.445 | 0.510 | 50.12 | 0.451 | 1.000 |
| 128 | ec_ca3 | 0.472 | 0.585 | 55.21 | 0.479 | 1.000 |
| 128 | dg_ca3 | 0.438 | 0.548 | 54.38 | 0.467 | 1.000 |

## Hidden-payload baselines (largest load)

| Representation | Cue | Method | City exact | Department exact | Salary MAE | Balanced loss |
|---|---|---|---:|---:|---:|---:|
| ec_native | clean | batch_ridge | 0.292 | 0.125 | $47186 | 0.530 |
| ec_native | clean | rls | 0.417 | 0.083 | $41035 | 0.492 |
| ec_native | clean | nearest_neighbor | 0.292 | 0.167 | $39221 | 0.497 |
| ec_native | raw_corruption | batch_ridge | 0.250 | 0.125 | $46285 | 0.538 |
| ec_native | raw_corruption | rls | 0.417 | 0.042 | $41875 | 0.504 |
| ec_native | raw_corruption | nearest_neighbor | 0.208 | 0.125 | $44429 | 0.543 |
| dg_native | clean | batch_ridge | 0.125 | 0.042 | $54615 | 0.613 |
| dg_native | clean | rls | 0.042 | 0.042 | $48957 | 0.618 |
| dg_native | clean | nearest_neighbor | 0.125 | 0.042 | $49566 | 0.599 |
| dg_native | raw_corruption | batch_ridge | 0.208 | 0.125 | $49990 | 0.559 |
| dg_native | raw_corruption | rls | 0.167 | 0.083 | $53759 | 0.590 |
| dg_native | raw_corruption | nearest_neighbor | 0.167 | 0.042 | $44201 | 0.573 |
| ca3_native | clean | batch_ridge | 0.167 | 0.000 | $52763 | 0.608 |
| ca3_native | clean | rls | 0.167 | 0.000 | $49203 | 0.598 |
| ca3_native | clean | nearest_neighbor | 0.208 | 0.000 | $60356 | 0.619 |
| ca3_native | raw_corruption | batch_ridge | 0.208 | 0.042 | $61064 | 0.611 |
| ca3_native | raw_corruption | rls | 0.208 | 0.000 | $50992 | 0.593 |
| ca3_native | raw_corruption | nearest_neighbor | 0.208 | 0.000 | $74482 | 0.660 |

## Ambiguity, retention, and experimental plasticity

- Exact-key lookup clean-cue coverage: 0.000; ambiguous keys are rejected, with no payload score assigned to rejected queries.
- Temporal-context unique identification: 0.292; this requires the preceding public cue and does not apply to static cue-only retrieval.
- Fixed-cohort CA3 identity retention, unique wins: 0.000.
- Development-selected masked-write sparse plasticity branch: `lr=0.1/fanout=8`; held-out unique win rate 0.000.
- Hopfield control unique-win rate at largest load: 0.000.

Detailed per-seed resources, stream-level uncertainty, all projection variants, storage counts, codebook state, and full method metrics are in `seed_*.json` and `summary.json`.

## Interpretation boundary

The benchmark deliberately repeats public keys in groups of four, so exact lookup must reject ambiguity. Temporal-context scoring is reported separately from cue-only matching; it is valid only when query order is available. Each pathway comparison uses the same available cue-event count and active feedforward-synapse count (capped at 8 input events and 16 synapses). Persistent EC and DG route synapse totals still differ and are reported, so matched active input does not imply equal total stored parameter state. Spike counts are not energy measurements.
