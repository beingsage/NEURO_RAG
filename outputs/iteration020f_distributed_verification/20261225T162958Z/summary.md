# NEURO-RAG Iteration 020F summary

Run: `iteration020f-smoke-20261225T162958Z`

Recurrence scale is 0.0. MIRP is disabled.

## Decisive experiment

| Key | Representation | Decoder | Clean NRE | Corrupted NRE | Identifying coverage | Ambiguous false acceptance | Unstored false acceptance |
|---|---|---|---:|---:|---:|---:|---:|
| 32d128f128c0.15 | maskaware_raw | complete_ridge | 0.5216 | 1.1856 | 0.9844 | 1.0000 | 1.0000 |
| 32d128f128c0.15 | maskaware_raw | identifying_ridge | 0.1443 | 1.0132 | 0.9688 | 1.0000 | 0.9688 |
| 32d128f128c0.15 | maskaware_raw | rff_ridge | 0.4931 | 0.9707 | 0.9219 | 0.7188 | 0.9688 |
| 32d128f128c0.15 | maskaware_raw | relu_ridge | 0.4707 | 0.9402 | 0.9062 | 0.6562 | 0.9062 |
| 32d128f128c0.15 | random_fourier | complete_ridge | 0.5863 | 0.8758 | 0.9688 | 0.2188 | 0.9062 |
| 32d128f128c0.15 | random_fourier | identifying_ridge | 0.0118 | 0.8044 | 0.9531 | 0.6875 | 0.8750 |
| 32d128f128c0.15 | random_fourier | rff_ridge | 0.5249 | 0.9379 | 0.9844 | 0.5938 | 0.8750 |
| 32d128f128c0.15 | random_fourier | relu_ridge | 0.5651 | 0.9092 | 0.9688 | 0.6562 | 0.8750 |
| 32d128f128c0.15 | learned_sparse_competitive | complete_ridge | 0.4572 | 0.9958 | 0.9219 | 0.7812 | 0.9688 |
| 32d128f128c0.15 | learned_sparse_competitive | identifying_ridge | 0.0048 | 0.9254 | 0.9062 | 0.8125 | 0.9688 |
| 32d128f128c0.15 | learned_sparse_competitive | rff_ridge | 0.5468 | 0.9909 | 0.8594 | 0.7500 | 0.9062 |
| 32d128f128c0.15 | learned_sparse_competitive | relu_ridge | 0.5591 | 1.0296 | 0.8750 | 0.8438 | 0.9375 |

## Interpretation

This is a one-instance smoke or decisive grid, not a publication result. Training-query overlap is reported independently for every record.
