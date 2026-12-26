# NEURO-RAG Iteration 020C run summary

Run: `iteration020c-smoke-20261225T155304Z`

Recurrence scale is 0.0. MIRP is disabled.

## Clean identifying partial NRE
| Representation | Decoder | 1 view | 4 view | 16 view |
|---|---|---:|---:|---:|
| maskaware_raw | complete_view_ridge | 0.6241 | 0.6241 | 0.6241 |
| maskaware_raw | multiview_ridge | 1.2674 | 0.8152 | 0.5101 |
| maskaware_raw | sequential_rls | 1.0398 | 1.1566 | 0.5107 |
| maskaware_raw | normalized_lms | 0.8099 | 0.8270 | 0.8478 |
| maskaware_raw | kernel_ridge | 0.5427 | 0.3295 | 0.0807 |
| maskaware_raw | canonical_completion | 1.1877 | 0.7541 | 0.5091 |
| maskaware_raw | mask_specific_ridge | 0.9062 | 0.8232 | 0.5470 |
| maskaware_raw | mask_conditioned_ridge | 1.5105 | 0.8323 | 0.5132 |
| maskaware_raw | nearest_neighbor_candidate | 0.0000 | 0.0000 | 0.0000 |
| maskaware_raw | true_complete_code_oracle | 0.1563 | 0.1563 | 0.1563 |
| random_fourier | complete_view_ridge | 0.6023 | 0.6023 | 0.6023 |
| random_fourier | multiview_ridge | 0.7347 | 0.8600 | 0.4244 |
| random_fourier | sequential_rls | 0.7493 | 1.1633 | 0.4215 |
| random_fourier | normalized_lms | 0.9628 | 1.1528 | 1.1800 |
| random_fourier | kernel_ridge | 0.6009 | 0.4509 | 0.1152 |
| random_fourier | canonical_completion | 0.7328 | 0.8544 | 0.4254 |
| random_fourier | mask_specific_ridge | 0.8757 | 0.7267 | 0.2626 |
| random_fourier | mask_conditioned_ridge | 0.8115 | 0.8359 | 0.4176 |
| random_fourier | nearest_neighbor_candidate | 0.0000 | 0.0000 | 0.0000 |
| random_fourier | true_complete_code_oracle | 0.0093 | 0.0093 | 0.0093 |
| learned_sparse_competitive | complete_view_ridge | 0.5162 | 0.5162 | 0.5162 |
| learned_sparse_competitive | multiview_ridge | 0.5826 | 1.0319 | 0.4532 |
| learned_sparse_competitive | sequential_rls | 0.5836 | 1.2901 | 0.4530 |
| learned_sparse_competitive | normalized_lms | 0.8367 | 0.9212 | 1.0192 |
| learned_sparse_competitive | kernel_ridge | 0.4717 | 0.3481 | 0.0773 |
| learned_sparse_competitive | canonical_completion | 0.5819 | 1.0278 | 0.4532 |
| learned_sparse_competitive | mask_specific_ridge | 0.8654 | 0.7411 | 0.2850 |
| learned_sparse_competitive | mask_conditioned_ridge | 0.7047 | 0.9400 | 0.4424 |
| learned_sparse_competitive | nearest_neighbor_candidate | 0.0000 | 0.0000 | 0.0000 |
| learned_sparse_competitive | true_complete_code_oracle | 0.0047 | 0.0047 | 0.0047 |

## Scope

All decoders are aggregated independently. Oracle complete-code and candidate-bank entries are diagnostic baselines only.
