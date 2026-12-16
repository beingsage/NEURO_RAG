# Novelty Component Diagnostics

- Run ID: `20261008T201400_378771Z`
- Git SHA: `10c03ed`
- Completed: `5/5`
- Run complete: `True`
- Evaluations: `stdp_causality, temporal_relation_decoding, retrieval_noise, attractor_signatures, temporal_context`
- Evidence class: `synthetic diagnostic only`

| Evaluation | Key metric | Result |
| --- | --- | --- |
| `stdp_causality` | real_minus_shuffled=1.7771357111294956 | PASS |
| `temporal_relation_decoding` | timing=0.25; shuffled=0.25; folds=4 | DIAGNOSTIC |
| `retrieval_noise` | clean R@1=0.375, value_noise_5pct R@1=0.375, spike_dropout_25pct R@1=0.375, spike_jitter_1ms R@1=0.375 | DIAGNOSTIC |
| `attractor_signatures` | morph steps=9; mixed-cue target top-1=0.5; completion fractions=4; queries=75 | DIAGNOSTIC |
| `temporal_context` | sequential MRR=0.6238095238095239; shuffled MRR=0.32755102040816325; free-recall adjacent Δ=0.21428571428571425; queries=7 | DIAGNOSTIC |

These outputs are mechanism diagnostics. They do not establish public benchmark performance, paper-faithful reproduction, hardware energy, or a research superiority claim.
