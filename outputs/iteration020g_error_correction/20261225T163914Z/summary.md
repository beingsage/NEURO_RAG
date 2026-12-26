# NEURO-RAG Iteration 020G summary

Run: `iteration020g-smoke-20261225T163914Z`

Recurrence scale is 0.0. MIRP is disabled.

## Stage-wise reconstruction

| Representation | Clean NRE | Corrupted NRE | Oracle-corrected NRE | Nearest-corrected NRE |
|---|---:|---:|---:|---:|
| maskaware_raw | 0.6816 | 1.0373 | 0.6816 | 0.6816 |
| random_fourier | 1.0435 | 1.5843 | 1.0435 | 1.0435 |
| learned_sparse_competitive | 1.8467 | 2.3276 | 1.8467 | 1.8467 |

## Status

If oracle correction closes the corrupted-cue gap, investigate correction. Otherwise localize the failure to representation or decoder capacity.
