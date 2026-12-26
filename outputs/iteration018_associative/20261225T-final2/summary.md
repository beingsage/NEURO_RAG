# NEURO-RAG Iteration 018 run summary

Run: `20261225T-final2`

No default simulator code was changed; all CA3 runs used recurrence scale 0.

## Load 256, dimension 128

| Representation | Effective rank | Theoretical residual | RLS direct NRE | NLMS direct NRE |
|---|---:|---:|---:|---:|
| oracle_orthogonal | 127.6 | 0.706 | 0.694 | 0.945 |
| random_dense | 100.0 | 0.709 | 0.700 | 0.948 |
| random_sparse | 99.7 | 0.709 | 0.701 | 0.948 |
| learned_dense | 31.8 | 0.780 | 0.846 | 0.978 |
| learned_sequential_dense | 18.5 | 0.856 | 0.959 | 1.003 |
| learned_sparse | 43.5 | 0.757 | 0.785 | 0.971 |
| actual_dg_write_time | 42.7 | 0.695 | 0.745 | 0.962 |
| actual_dg_retrospective | 13.9 | 0.692 | 0.832 | 0.979 |

## Decision gates

MIRP gate: defer mechanism claim; capacity/readout diagnosis takes priority
Actual CA3 coverage: 10 seeds × load 64 (representative route queries); synthetic capacity/readout/continual results use 10 evaluation seeds.

The per-seed JSON files contain singular spectra, overlap, theoretical and empirical residuals, direct payload metrics, readout operations/storage, retention matrices, drift, and actual pathway results.
