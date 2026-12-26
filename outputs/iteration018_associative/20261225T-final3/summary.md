# NEURO-RAG Iteration 018 run summary

Run: `20261225T-final3`

No default simulator code was changed; all CA3 runs used recurrence scale 0.

## Load 256, dimension 1024

| Representation | Effective rank | No-bias residual | Affine residual | RLS direct NRE | NLMS direct NRE |
|---|---:|---:|---:|---:|---:|
| oracle_orthogonal | 255.0 | 0.000 | 0.000 | 0.089 | 0.943 |
| random_dense | 225.3 | 0.000 | 0.000 | 0.125 | 0.944 |
| random_sparse | 225.1 | 0.000 | 0.000 | 0.125 | 0.944 |
| learned_dense | 36.9 | 0.780 | 0.778 | 0.832 | 0.977 |
| learned_sequential_dense | 20.4 | 0.856 | 0.854 | 0.957 | 1.003 |
| learned_sparse | 102.3 | 0.000 | 0.000 | 0.421 | 0.956 |
| actual_dg_write_time | 58.5 | 0.036 | 0.005 | 0.610 | 0.959 |
| actual_dg_retrospective | 15.5 | 0.331 | 0.326 | 0.793 | 0.978 |

## Decision gates

MIRP gate: oracle capacity is sufficient but learned-dense RLS remains weak; investigate representation/readout, then test MIRP only against matched-cost baselines
Actual CA3 coverage: 10 seeds × load 64 (representative route queries); synthetic capacity/readout/continual results use 10 evaluation seeds.

The per-seed JSON files contain singular spectra, overlap, theoretical and empirical residuals, direct payload metrics, readout operations/storage, retention matrices, drift, and actual pathway results.
