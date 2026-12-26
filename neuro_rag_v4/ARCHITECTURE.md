# NEURO-RAG V4 — dual-path episodic memory prototype

V4 is an isolated online prototype. V3 remains the frozen scientific
reference. This implementation is a testable engineering baseline, not a
claim that the functional targets or biological-plasticity goals have been
met.

## Paths

* **Dense evidence:** the existing typed observation schema and EC encoder
  preserve modality values, presence, reliability, and context.
* **Sparse address:** an independent rectified random projection supplies DG
  addresses. Recruitment is adaptive:
  `k = round(k_min + (k_max - k_min) * u)`, where `u` is the fraction of
  configured feature dimensions not supported by observed reliability during
  acquisition. At retrieval `u` is at least that value and can increase with
  the normalized disagreement between the dense-to-sparse association and
  direct DG address. DG activity is realized with LIF neurons and global
  spike-driven inhibition before the adaptive top-k address is formed.
* **Associative completion:** fixed-size RLS synapses map the dense EC vector
  to a sparse DG/CA3 target. Acquisition adds a one-modality-masked view and
  a small noisy view transiently. A fixed-size recurrent matrix and learned
  CA3-to-EC decoder provide a bounded evidence-constrained refinement step.
* **Protected readout:** separate sequential RLS heads map CA3 state to each
  independently supplied payload.
* **Independent membership signal:** a fixed-size online logistic discriminator
  learns stored EC cues versus synthetic random negative cues. Its score is
  kept separate from evidence reconstruction error and cue uncertainty.

No episode-keyed payload or candidate bank is kept. All synaptic arrays have
fixed dimensions. The synthetic-negative verifier currently distinguishes
stored-like cues from random noise only; near-duplicate verification and the
declared 90% coverage / 5% false-acceptance targets are not established.

The CA3 update is an engineering baseline: Hebbian outer-product recurrence
plus a bounded projected-gradient approximation. It is not claimed to be a
biologically local rule or a convergent minimizer. The dense evidence path is
retained independently and constrains completion in observed coordinates.

## Initial engineering check

The regression fixture uses 24 sequentially stored episodes with 16-D
modalities, an 8-D context, 128-unit DG/CA3, and 3-D payloads. On its fixed
seed, mean complete-cue payload NRE is 0.0528. Persistent synaptic storage is
628,240 bytes before and after all 24 writes, with 72 online acquisition
updates (the episode write plus transient views). This is a clean-cue
implementation smoke gate only; it is not a ten-seed benchmark or evidence
that partial/corrupted reconstruction, verification, capacity, or resource
targets pass.
