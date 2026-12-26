# NEURO-RAG V3 architecture specification

V3 is a separate NumPy-only package. The legacy implementation remains
available in `spiking_multimodal_memory.py` for comparison; V3 does not import
it and does not load Transformers, Torch, or pretrained models during inference.

## Data flow

1. `MultimodalObservation` has fixed `sql`, `graph`, and `text` slots. A `None`
   slot means missing; a zero-valued finite vector is an observed value.
   Reliability is an explicit per-modality scalar in `[0, 1]`.
2. The SQL, graph, and text encoders are deterministic and stateless. The same
   transformation runs on acquisition and recall. Signed feature hashing is a
   baseline, not a claim of semantic generalization.
3. EC concatenates each value vector with presence and reliability scalars.
   Reliable evidence is tracked separately from representation values.
4. Rate DG applies `relu(Wx - b)`, hard top-k competition, and L2 normalization.
   If the entire ReLU population is silent, an exponentiated, max-shifted
   fallback preserves a nonzero sparse code rather than assigning every
   all-negative input the zero representation.
   The canonical benchmark trains it only on independently generated
   development episodes, then freezes it before evaluation acquisition.
   Rate DG uses explicit top-k competition; its LIF path uses spike counts and
   a global inhibitory population rather than an external top-k selector;
   input drive is peak-normalized so weak analog currents can still emit.
   Training is an online pairwise-cosine surrogate, not a globally optimized
   contrastive objective.
5. CA3 learns a linear feedforward map from an independently generated
   calibration basis. Its inverse is fitted on the same basis. Recurrence is
   disabled by default and cannot be enabled before a numerical
   feedforward-reconstruction gate passes.
6. CA3 retains an invertible feedforward permutation as its preservation
   reference. Residual-based recurrent acquisition is the diagnostic default
   for learning `J`, with positive Hebbian accumulation available as an
   ablation. Recurrence is disabled by default. Optional completion uses an
   observation decoder, the actual feature mask and reliability, bounded
   projected descent, and an L1 penalty; it does not clamp latent coordinates.
   Completion can use the ordinary sparse DG/CA3 cue, precompetition DG
   activity, or typed EC values with presence and reliability. The original
   EC evidence remains separately available to the evidence term in each
   mode. Random-feature completion is a bounded diagnostic alternative, not
   the default. Rate and spiking completion state is allocated lazily, only
   when that mode first acquires a view.
7. CA1 has distinct SQL, graph, text, and independent-payload readout heads.
   The default readout uses normalized error-driven sequential updates.
   `SequentialRLS` is available as a diagnostic reference. A second CA1 update
   accepts spike-count eligibility and verifies the teacher signal is exactly
   `target - current_prediction`.
8. Verification returns `RECALL`, `REQUEST_ADDITIONAL_CUE`, or `ABSTAIN` from
   reliability, associative support, ambiguity, evidence consistency, and
   readout uncertainty. It never receives labels, candidate sets, or episode
   identifiers.
9. Temporal context and delayed synapses are explicit opt-in mechanisms.
   `SequenceMemory` includes timing interventions; no timing advantage or
   causal-discovery claim is established by implementation alone.

## Mathematical specification

Let an observation have modality vectors `x_j`, observed mask `m_j`, and
reliability `r_j`. EC is

`e = concat_j(x_j if m_j else 0, m_j, r_j)`.

`m_j` and `r_j` are independent input channels, so observed zero and missing
are distinguishable. The pre-neural identifiability audit measures pairwise
distances, exact collisions, and effective rank on raw cue vectors.

Rate-coded DG activity is

`a = relu(W e - b)`, with `a_i = exp((W e - b)_i - max(W e - b))`
only if every ReLU output is zero; `z = normalize(top_k(a))`.

The implemented view-learning step uses pairwise cosine-gradient updates over
normalized nonlinear activations for independent positive views and hard
negative views, then updates a frequency-balancing bias. This is an online heuristic surrogate, not a globally optimized contrastive
objective. The benchmark selects its learning rate using independent
development groups and freezes the encoder before evaluation acquisition.
The LIF path evolves neuronal membrane states and spike-driven global
inhibition; the rate and spiking realizations are not yet equivalent.

The fitted feedforward CA3 map is `u = A z`, with independently fitted inverse
`z_hat = B u`. Calibration uses a spanning synthetic basis; recurrence is
allowed only when relative reconstruction error is below `1e-10`.

Completion acquisition is strictly online. Each newly acquired episode can
contribute its complete cue and transient partial/corrupted views to the
selected completion map; those views are discarded after that episode's
updates. No evaluation query, future episode, or replay buffer participates.
The configurable completion-input maps are `random_features`, `precompetition_dg`,
and `ec_mask_aware`; the latter receives typed EC value, presence, and
reliability channels. `fixed_count` evidence likelihood uses the exact
per-modality/context number of sign flips generated by the benchmark, while
`independent` is the corresponding independent Bernoulli model. Both use
group-wise log-space subset-partition calculations and have finite-difference
gradient coverage.

For recurrent state `s`, observation `q`, observed-feature mask `m`, reliability
vector `r`, learned observation decoder `D`, and sparse penalty `beta`, the
implemented objective is

`E(s|q,m,r) = -0.5 s^T W_sym s + lambda/2 ||m * sqrt(r) * (D(s)-q)||_2^2 + beta ||s||_1`.

Updates use a bounded proximal-gradient step with the symmetric part of `W`,
nonnegative activity, top-k projection, and energy backtracking. The
projection makes this constrained nonconvex optimization; global convergence
is not claimed. Evidence is scored in observed modality space only; missing
values and copied context metadata are excluded.

CA1 has no shared episodic bias. Each typed head uses
`W <- W + eta * outer(y - W s, s) / (epsilon + s^T s)`.
The eligibility variant applies the same normalization to the pre-spike
eligibility trace `e` and explicit teaching error
`delta = y - y_hat`; no hidden target lookup supplies that teaching signal at
inference. Learning rates are selected on independent development streams,
with retention scored after the full stream. Online acquisition stores one
example once; replay is disabled.

## Frozen evaluation controls

- Development/calibration observations must come from independent memory
  instances; no development fitting may access evaluation payloads.
- Identifiability is audited for every positive/negative cohort using exact
  membership or the declared fixed-count corruption channel. Candidate
  identities remain evaluator-only. Ambiguous and unstored queries have no
  unique target.
- Complete, masked, and corrupted negative cohorts mirror corresponding
  positive observation channels; corruption is applied to observable context
  when present.
- Neural recall has no stored candidate list, target argument, or episode ID.
- Evaluator-only controls include direct multiview sequential RLS, batch kernel
  ridge, and masked nearest-neighbor lookup. Their distinct acquisition and
  inference assumptions and memory are reported; candidate-store lookup is
  never used by neural inference.
- The synthetic runner evaluates paired rate and LIF DG modes and paired
  recurrence-off/on interventions with unchanged learned CA3 synapses. It
  reports representation nearest-neighbor Recall@1 separately from direct
  payload reconstruction and separates complete acquisition from held-out cue
  cohorts. Controls include CA3-space exact lookup, cosine nearest-neighbor,
  modern Hopfield, raw-observation Hamming, a declared corruption oracle,
  NLMS, sequential RLS, batch ridge, and kernel ridge.
- On the ten-seed load-24 evaluation, the reference load passes complete
  acquisition NRE (0.0) and rate-DG complete representation Recall@1 (0.975),
  but fails final-model payload NRE (0.659), identifying partial/corrupted
  representation recall (0.725/0.567), and calibrated selective verification
  (0.088 coverage; maximum negative false acceptance 0.308). LIF-DG is also
  below the proposed gates. Therefore loads 64/128/256 are not advanced.
- DG view training is active on independent development groups and frozen
  before evaluation-memory acquisition. CA3's feedforward map remains an
  invertible permutation reference fit on a spanning basis; it demonstrates
  preservation, not learned associative computation. The current load-24
  run fails payload and selective-coverage gates, so larger-load confirmation
  remains blocked.
- Exact lookup, modern-Hopfield, and Hamming/oracle baselines are appropriate only when their
  inference-time storage and observation assumptions are declared; this
  prototype does not claim a resource-matched comparison to the legacy model.

## Corruption-completion investigation (development only)

On the independently generated development seeds 101 and 103, corrupted raw
observations and EC retained 1.00 corruption-compatible identity accuracy.
The same diagnostic measured 0.938 at DG precompetition, 0.854 after sparse
rate competition, and 0.750 for the LIF DG code. Same-episode cosine
alignment/top-k support overlap also fell after competition (rate/LIF overlap
0.455/0.445). This localizes a useful-geometry loss to the competitive DG
representation on this synthetic cohort; it does not prove that all corrupted
retrieval failure is caused by DG.

At load 24, fixed-count random-feature completion plus recurrence produced
corrupted payload NRE 0.446/0.446 (rate/LIF) while complete, identifying
partial, and unseen-mask NRE stayed below 0.09 in this two-seed development
run. Precompetition-DG completion plus recurrence reduced corrupted NRE to
about 0.286/0.336 but missed the 0.20 complete/partial target; EC-mask-aware
completion also missed reconstruction gates. None passed selective-verification
gates. These are development comparisons, not final estimates.

For random-feature completion, load-24 development total model storage was
3,455,111 bytes; the CA3 completion component was 3,082,240 bytes, of which
428,032 were inference state and 2,654,208 were acquisition covariance.
Persistent rate and LIF completion state was allocated only for the requested
mode. Precompetition DG used 65,536 bytes total completion state (32,768
inference / 32,768 acquisition); EC-mask-aware used 78,336 (36,864 / 41,472).
Temporary acquisition-view bytes and peak recall allocations are reported
separately. The much smaller alternatives did not meet the same reconstruction
gates, so this is not an equal-quality memory win. The strongest balanced
development candidate retained for the ten-seed evaluation is the fixed-count
random-feature condition; it still fails the corruption target and is not a
selected production configuration.

## Persistent state and known implementation boundary

Saved model state comprises DG weights, usage and homeostatic bias; CA3
forward and inverse weights, recurrence matrix, observation decoder, and
permutation; bias-free CA1 weights and input covariance; counters; and
serialized configuration. The compressed
`.npz` byte count and raw tensor-plus-metadata count are separate quantities.
There is no replay buffer or episode bank by default. Python interpreter
overhead and transient inference allocations are not included in raw model
bytes and must be measured separately for deployment claims.

The SQL/text/graph output heads reconstruct their fixed encoder-space vectors,
not original arbitrary source objects. No application-specific serializer or
semantic decoder is included. The episodic head reconstructs the independently
provided fixed-width payload vector.

## Bounded final decision study

The frozen `v3-synthetic-16` reference remains unchanged. The final
load-24 intervention is an evaluation-only study in
`benchmarks/scientific_decision.py`; its ten untouched streams (seeds
510–519), per-seed outputs, source hashes, aggregate metrics, resource
accounting, and gate decision are recorded in
[`summary.json`](../outputs/neuro_rag_v3/scientific_decision_final_510_519/summary.json).
The original seed-200–209 reference output is not overwritten. CA1
architecture and acquisition rules are unchanged.

The compatibility oracle is not part of neural inference. It evaluates a
mixture of discrete fixed-count sign-flip stored hypotheses and continuous
Gaussian near-duplicate/novel hypotheses. These distributions have disjoint
support for the exact synthetic floating-point generator, so the oracle
achieves full positive coverage, zero negative acceptance, and zero
positive-payload NRE. This is a property of this generator and its exact
observations, not a general claim that near-duplicates are distinguishable.
The oracle's zero error therefore does not imply the learned V3 verifier can
identify membership.

The complementary inference intervention keeps the frozen CA1 and sparse DG
address. It evaluates sparse-DG, precompetition-DG, and mask-aware EC starts
under the same bounded CA3 evidence objective and selects only by final energy.
The reported projected proximal residual is not a convergence certificate:
with the fixed eight-step budget, residuals remain large. Hard sparsity is
also swept without changing dimensions or training: 5–100% activity reduces
the active downstream-operation proxy, but at low activity it substantially
reduces corruption identity preservation and worsens payload reconstruction.
All reported causal or superiority claims remain limited by the synthetic
benchmark and by resource/protocol differences among the diagnostic controls.

The study stops on its declared gates. Neither rate nor LIF V3 reaches the
conjunctive verification/reconstruction gates; this is a negative decision
for a superior-memory claim, not authorization for another architecture
iteration. No higher-load or temporal-spiking advancement is supported.
