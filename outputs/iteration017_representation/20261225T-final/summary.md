# NEURO_RAG Iteration 017 run summary

Run: `20261225T-final`

Mask-aware multi-view synthetic benchmark plus frozen actual EC/DG feature controls. No recurrence optimization or default simulator changes.

| Load | Cohort | Queries/seed | Exact candidate ceiling | Exact accepted |
|---:|---|---:|---:|---:|
| 16 | unique_partial | 16.0 | 1.000 | 1.000 |
| 16 | corrupted_identifying | 16.0 | 1.000 | 1.000 |
| 16 | fundamentally_ambiguous | 16.0 | 0.250 | 0.000 |
| 16 | temporal_context_resolvable | 15.0 | 1.000 | 1.000 |
| 16 | unstored_or_contradictory | 16.0 | 0.000 | 0.000 |
| 32 | unique_partial | 32.0 | 1.000 | 1.000 |
| 32 | corrupted_identifying | 32.0 | 1.000 | 1.000 |
| 32 | fundamentally_ambiguous | 32.0 | 0.250 | 0.000 |
| 32 | temporal_context_resolvable | 31.0 | 1.000 | 1.000 |
| 32 | unstored_or_contradictory | 32.0 | 0.000 | 0.000 |
| 64 | unique_partial | 64.0 | 1.000 | 1.000 |
| 64 | corrupted_identifying | 64.0 | 1.000 | 1.000 |
| 64 | fundamentally_ambiguous | 64.0 | 0.250 | 0.000 |
| 64 | temporal_context_resolvable | 63.0 | 1.000 | 1.000 |
| 64 | unstored_or_contradictory | 64.0 | 0.000 | 0.000 |
| 128 | unique_partial | 128.0 | 1.000 | 1.000 |
| 128 | corrupted_identifying | 128.0 | 1.000 | 1.000 |
| 128 | fundamentally_ambiguous | 128.0 | 0.250 | 0.000 |
| 128 | temporal_context_resolvable | 127.0 | 1.000 | 1.000 |
| 128 | unstored_or_contradictory | 128.0 | 0.000 | 0.000 |
| 256 | unique_partial | 256.0 | 1.000 | 1.000 |
| 256 | corrupted_identifying | 256.0 | 1.000 | 1.000 |
| 256 | fundamentally_ambiguous | 256.0 | 0.250 | 0.000 |
| 256 | temporal_context_resolvable | 255.0 | 1.000 | 1.000 |
| 256 | unstored_or_contradictory | 256.0 | 0.000 | 0.000 |

Per-seed artifacts contain mask-aware candidate metrics, direct payload reconstruction and candidate-selected payload scores, risk/coverage curves, online update accounting, storage, latency, and auxiliary state. The actual EC/DG feature baselines are frozen projections from the repository simulator; they do not imply an end-to-end CA3 or biological advantage.
