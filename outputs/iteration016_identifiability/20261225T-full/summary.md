# NEURO_RAG Iteration 016 run summary

Run: `20261225T-full`

Synthetic identifiability diagnostic. `existing_ca3_reference` is a fixed feedforward projection control, not a run of the project's spiking simulator. Recurrence stayed disabled in every V2 arm; no temporal advantage or spiking superiority is claimed.

| Load | Cohort | Queries/seed | Exact identity ceiling | Exact accepted |
|---:|---|---:|---:|---:|
| 16 | unique_partial | 16.0 | 1.000 | 1.000 |
| 16 | corrupted_identifying | 16.0 | 1.000 | 1.000 |
| 16 | fundamentally_ambiguous | 16.0 | 0.250 | 0.000 |
| 16 | temporal_context_resolvable | 16.0 | 1.000 | 1.000 |
| 16 | unstored_or_contradictory | 16.0 | 0.000 | 0.000 |
| 32 | unique_partial | 32.0 | 1.000 | 1.000 |
| 32 | corrupted_identifying | 32.0 | 1.000 | 1.000 |
| 32 | fundamentally_ambiguous | 32.0 | 0.250 | 0.000 |
| 32 | temporal_context_resolvable | 32.0 | 1.000 | 1.000 |
| 32 | unstored_or_contradictory | 32.0 | 0.000 | 0.000 |
| 64 | unique_partial | 64.0 | 1.000 | 1.000 |
| 64 | corrupted_identifying | 64.0 | 1.000 | 1.000 |
| 64 | fundamentally_ambiguous | 64.0 | 0.250 | 0.000 |
| 64 | temporal_context_resolvable | 64.0 | 1.000 | 1.000 |
| 64 | unstored_or_contradictory | 64.0 | 0.000 | 0.000 |
| 128 | unique_partial | 128.0 | 1.000 | 1.000 |
| 128 | corrupted_identifying | 128.0 | 1.000 | 1.000 |
| 128 | fundamentally_ambiguous | 128.0 | 0.250 | 0.000 |
| 128 | temporal_context_resolvable | 128.0 | 1.000 | 1.000 |
| 128 | unstored_or_contradictory | 128.0 | 0.000 | 0.000 |
| 256 | unique_partial | 256.0 | 1.000 | 1.000 |
| 256 | corrupted_identifying | 256.0 | 1.000 | 1.000 |
| 256 | fundamentally_ambiguous | 256.0 | 0.250 | 0.000 |
| 256 | temporal_context_resolvable | 256.0 | 1.000 | 1.000 |
| 256 | unstored_or_contradictory | 256.0 | 0.000 | 0.000 |

Per-seed/per-load detail and V2 ablations are in the adjacent JSON records. Query latency, process peak RSS, and NumPy-array storage are measured/estimated in the artifacts; array storage omits Python/object overhead and RSS is process-wide. The actual existing spiking CA3 and byte-accurate storage are not measured, so superiority and full-resource-matching claims remain gated.
