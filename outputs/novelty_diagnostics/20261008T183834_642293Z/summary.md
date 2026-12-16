# Novelty Component Diagnostics

- Run ID: `20261008T183834_642293Z`
- Git SHA: `10c03ed`
- Evaluations: `dg_recruitment, synaptic_kernel, conductance_synapse, theta_phase_gating, reentrant_refinement, rate_matched_delay_jitter`
- Evidence class: `synthetic diagnostic only`

| Evaluation | Key metric | Result |
| --- | --- | --- |
| `dg_recruitment` | unique codes fixed/recruit=12/4; recruited units=40; read-only match=1.0 | DIAGNOSTIC |
| `synaptic_kernel` | at-arrival=0.0, peak/weight=0.9999864413289752, inhibitory sign=True | DIAGNOSTIC |
| `conductance_synapse` | voltage-dependent=True; expected signs/reversals=True | DIAGNOSTIC |
| `theta_phase_gating` | correct/wrong Jaccard=0.496653443683638/0.0; queries=6 | DIAGNOSTIC |
| `reentrant_refinement` | one_shot MRR=0.675, ca1_reentrant MRR=0.4510416666666667 | DIAGNOSTIC |
| `rate_matched_delay_jitter` | input-rate invariant=True; delay_jitter_sd_0ms relation=0.25, delay_jitter_sd_0.5ms relation=0.25, delay_jitter_sd_1ms relation=0.25, delay_jitter_sd_2ms relation=0.25 | DIAGNOSTIC |

These outputs are mechanism diagnostics. They do not establish public benchmark performance, paper-faithful reproduction, hardware energy, or a research superiority claim.
