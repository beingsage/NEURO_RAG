# NEURO-RAG Iteration 019 run summary

Run: `20261225T-confirmatory`

All assigned random/orthogonal episode codes are diagnostic reconstruction oracles only; no cue retrieval scores use them.

## Capacity at load 256, dimension 1024

| Representation | Effective rank | Theoretical residual | In-sample NRE | Unique-partial R@1 | Corrupt R@1 |
|---|---:|---:|---:|---:|---:|
| maskaware_raw | 39.8 | 0.831 | 0.831 | 1.000 | 1.000 |
| linear_random | 38.7 | 0.831 | 0.828 | 1.000 | 1.000 |
| relu_random | 45.5 | 0.000 | 0.050 | 1.000 | 1.000 |
| random_fourier | 76.6 | 0.000 | 0.002 | 1.000 | 1.000 |
| tensor_binding | 206.5 | 0.000 | 0.000 | 0.000 | 0.000 |
| learned_sparse_competitive | 161.0 | 0.000 | 0.000 | 0.995 | 0.991 |
| multiview_contrastive | 37.8 | 0.831 | 0.829 | 0.998 | 0.998 |
| relu_kwta_k8 | 80.8 | 0.509 | 0.509 | 0.685 | 0.616 |
| relu_kwta_k16 | 84.5 | 0.276 | 0.278 | 0.907 | 0.873 |
| relu_kwta_k32 | 88.8 | 0.000 | 0.013 | 0.968 | 0.965 |
| relu_kwta_k64 | 86.9 | 0.000 | 0.004 | 0.997 | 0.993 |

## Advancement gates

CA3 pathway coverage: 10 seeds × load 64; recurrence scale 0.
MIRP advanced: False. No recurrence or default simulator changes were made.

Per-seed JSON includes spectra, payload reconstruction, cue consistency, drift, oracle-only capacity controls, online-learning calibration, stage-by-stage CA3 diagnostics, and storage/runtime counters.
