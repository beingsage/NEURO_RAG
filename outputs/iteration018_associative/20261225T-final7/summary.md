# NEURO-RAG Iteration 018 run summary

Run: `20261225T-final7`

No default simulator code was changed; all CA3 runs used recurrence scale 0.

## Load 256, dimension 1024

| Representation | Effective rank | No-bias residual | Affine residual | RLS direct NRE | NLMS direct NRE |
|---|---:|---:|---:|---:|---:|
| oracle_orthogonal | 255.0 | 0.000 | 0.000 | 0.010 | 0.943 |
| random_dense | 225.3 | 0.000 | 0.000 | 0.015 | 0.944 |
| random_sparse | 225.1 | 0.000 | 0.000 | 0.015 | 0.944 |
| learned_dense | 36.9 | 0.780 | 0.778 | 0.797 | 0.977 |
| learned_sequential_dense | 20.4 | 0.856 | 0.854 | 0.923 | 1.003 |
| learned_sparse | 102.3 | 0.000 | 0.000 | 0.154 | 0.956 |
| actual_dg_write_time | 78.0 | 0.043 | 0.021 | 0.412 | 0.954 |
| actual_dg_retrospective | 35.9 | 0.527 | 0.524 | 0.633 | 0.965 |

## Decision gates

MIRP gate: oracle capacity is sufficient but learned-dense RLS remains weak; investigate representation/readout, then test MIRP only against matched-cost baselines
Actual CA3 coverage: 3 seeds × load 64 (representative route queries); synthetic capacity/readout/continual results use 10 evaluation seeds.

The per-seed JSON files contain singular spectra, overlap, theoretical and empirical residuals, direct payload metrics, readout operations/storage, retention matrices, drift, and actual pathway results.
