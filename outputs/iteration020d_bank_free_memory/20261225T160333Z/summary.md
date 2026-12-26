# NEURO-RAG Iteration 020D run summary

Run: `iteration020d-smoke-20261225T160333Z`

Recurrence scale is 0.0. MIRP is disabled.

## Bank-free clean identifying partial NRE
| Key | Representation | 16-view complete ridge | 16-view random Fourier | 16-view random ReLU | 16-view exact kernel |
|---|---|---:|---:|---:|---:|
| 32d128 | maskaware_raw | 0.6241 | 0.1862 | 0.1856 | 0.0807 |
| 32d128 | random_fourier | 0.6023 | 0.2382 | 0.2982 | 0.1152 |
| 32d128 | learned_sparse_competitive | 0.5162 | 0.1945 | 0.2357 | 0.0773 |

## Scope

Kernel and nearest-neighbor entries retain episode banks. The other entries are serialized weight-only inference controls.
