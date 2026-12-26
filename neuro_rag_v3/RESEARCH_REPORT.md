# NEURO-RAG V3 — protected acquisition results

## Status

The latest canonical protocol ran ten paired load-24 seeds (30–39), with
15% fixed-count sign-flip corruption. Full regularized RLS is now the
functional CA1 acquisition mechanism. NLMS remains the control; diagonal,
block-diagonal, and sparse-eligibility covariance approximations are measured
on identical CA3 acquisition states and in the same sequential order.

The functional complete-cue gate passes: mean complete payload NRE is below
0.001 for both rate and LIF-DG modes, and every seed was eligible for the
paired recurrence intervention. Partial and corrupted payload reconstruction
remain poor, verifier coverage is zero at its false-acceptance operating
point, and trained DG failed its independent retention gate. The 64/128/256
load study remains blocked. No scientific advantage or biological locality
claim is made.

## CA1 acquisition

Per-head inverse covariance states are independent because modality and
context targets are unavailable on some writes. Full RLS uses
`P0 = I / lambda`, `k = Pz / (1 + z.T @ Pz)`,
`W += (y - Wz) k.T`, and `P -= k (Pz).T`, followed by symmetry restoration.
The configurable alternatives are NLMS, diagonal RLS, block-diagonal RLS,
and an eligibility-masked diagonal RLS approximation. Full RLS is an
established nonlocal reference, not a biological or novelty claim.

All methods receive the identical sequence of acquired CA3 states and
independent episodic payloads, once and in order. At each write we measure
immediate NRE and change to already acquired predictions; at the end we
measure final retention, persistent readout bytes, and wall-clock acquisition
time. Mean results over ten seeds are:

| Method | Rate final NRE | LIF final NRE | Rate backward interference | LIF backward interference | Persistent bytes |
|---|---:|---:|---:|---:|---:|
| NLMS | 0.6225 | 0.5686 | 0.0698 | 0.0591 | 36,864 |
| Full RLS | <0.0001 | <0.0001 | <0.0001 | <0.0001 | 36,864 |
| Diagonal RLS | 0.5628 | 0.4791 | 0.0620 | 0.0489 | 4,608 |
| Block RLS (block size 8) | 0.4571 | 0.4070 | 0.0476 | 0.0406 | 12,288 |
| Sparse eligibility RLS | 0.5628 | 0.4791 | 0.0620 | 0.0489 | 4,608 |

The approximate methods reduce covariance storage by 66.7% (block) or 87.5%
(diagonal/sparse) relative to this readout's full-RLS state, but show
substantial retention loss. These measurements do not include the shared
weights or the broader model storage in that percentage. Sparse eligibility
is an approximation, not evidence of local biological implementation. Mean
full-RLS acquisition time is roughly 0.009 seconds per 24-write stream on the
measurement host; rates are diagnostic and not matched-compute claims.

The model's per-head covariance and update-count states are serialized and
restored. A typed context head is learned with its own covariance history and
included in the CA3 observation decoder and evidence consistency.

## DG representation

DG training now differentiates through the actual inference-time sparse
ReLU/top-k-normalized code: inactive ReLU and losing competition units receive
zero local derivative. A separate, independently generated held-out stream
compares frozen random and trained-rate encoders on same-episode alignment,
between-episode similarity, corruption ranking, utilization, effective rank,
Gram-matrix collisions/conditioning, and direct payload reconstruction.
Trained DG is retained only if all declared held-out gates improve. In this
protocol no trained encoder passed the entire gate; the evaluation therefore
kept frozen random weights. The paired LIF condition evaluates the spiking
realization but is not spike-aware weight training.

Across seeds the trained candidate sometimes improved individual
representation measures, but it did not improve payload NRE over frozen
random (mean approximately `3.29e-12` versus `2.08e-12`) and failed the
conjunctive gate. This also shows that complete-cue payload fit is saturated
on this small synthetic stream and cannot serve alone as evidence of a useful
DG. Partial/corrupted representation and payload gates remain unmet. A
spike-aware DG gradient and an identical-stream trained-rate versus
spike-trained evaluation remain outstanding.

## CA3 completion and noise

CA3 evidence now includes modalities and temporal context. Its evidence loss
uses an explicit independent Gaussian feature-noise model with configured
variance and an optional symmetric sign-flip mixture. Reliability weights
scale each observed feature's log likelihood. Completion remains bounded,
nonnegative, top-k projected descent with energy backtracking. The sign-flip
mixture distinguishes recovery of the underlying acquired payload from exact
agreement with a corrupted observed feature. A regression verifies its
likelihood and gradient.

Recurrence remains disabled by default. The complete-cue direct reconstruction
gate (<0.20) passed on all load-24 seeds, so paired recurrence-on/off
measurements were allowed with the same stored synaptic state. Mean payload
NRE off→on was 0.000→0.024 complete, 0.780→0.559 identifying-partial, and
0.899→0.662 corrupted for rate; LIF was 0.000→0.024, 0.852→0.464, and
1.002→0.599, respectively. Partial/corrupt reconstruction improves while
complete reconstruction degrades slightly. This does not establish a
generalization or selective-verification benefit, so recurrence remains off
by default.

## Verification and evaluation outcomes

The verifier keeps reliability, support, ambiguity, evidence consistency, and
conditional reconstruction uncertainty separate. Context participates in
the evidence score. Evaluation remains target-free and has no episode-bank
lookup. Despite calibrating on independent memories, the evaluated rule
accepted no identifying queries at the selected operating point, so
accepted-payload NRE is undefined and identifying coverage is 0%. Mean
maximum negative-cohort FAR was 6.7% rate and 6.25% LIF, above the 5% bound;
both the 90% identifying-coverage and false-acceptance gates fail.

Ranking metrics are also reported per negative cohort. Rate/LIF AUROC and
AUPRC:

| Negative cohort | AUROC rate / LIF | AUPRC rate / LIF |
|---|---:|---:|
| Ambiguous | 0.537 / 0.704 | 0.969 / 0.980 |
| Conflicting | 0.870 / 0.845 | 0.900 / 0.881 |
| Corrupted unstored | 0.972 / 0.937 | 0.980 / 0.957 |
| Near-duplicate unstored | 0.002 / 0.001 | 0.317 / 0.317 |
| Partial unstored | 0.959 / 0.931 | 0.970 / 0.952 |
| Unseen-mask unstored | 0.968 / 0.936 | 0.976 / 0.954 |
| Valid unstored | 0.969 / 0.937 | 0.978 / 0.957 |

The near-duplicate cohort remains the decisive failure. The canonical output
contains each seed's full risk-coverage curve and false-acceptance rate at
each point. At the rule's operating threshold, FAR was 0% on all negative
cohorts except near duplicates (6.7% rate / 6.25% LIF); coverage nevertheless
collapsed to zero.

The canonical `v3-synthetic-10` protocol reports complete, identifying
partial, unseen-mask, corrupted, context-resolvable, and negative cohorts.
Rate/LIF means for the actual functional full-RLS model were:

| Payload cohort | Rate NRE | LIF NRE |
|---|---:|---:|
| Complete | <0.0001 | <0.0001 |
| Identifying partial | 0.7801 | 0.8516 |
| Previously unseen mask | 0.7753 | 0.8114 |
| 15% sign-flip corrupted | 0.8993 | 1.0020 |
| Context-resolvable | 0.7800 | 0.8678 |

Complete and corrupted representation Recall@1 were 1.000/0.800 (rate) and
1.000/0.713 (LIF); identifying-partial Recall@1 was 0.946/0.854. These are
representation results, not payload recall.

Mean persistent model size was about 372,004 bytes in both DG modes. Mean
evaluation write time was 0.0166 seconds rate / 0.2823 seconds LIF for the
24 writes per stream on the measurement host. The byte count includes
serialized model arrays and metadata, but excludes Python runtime, temporary
arrays, training workspace, and process overhead. Replay remained disabled.
There were 24 sequential episodic writes per seed.

## Validation and advancement

- Load 24: ten seeds, paired rate/LIF, development streams separate from
  evaluation; protocol and source hashes are in the run manifest.
- Complete-cue NRE <0.20 before recurrence: **pass**.
- Partial/corrupted reconstruction and held-out verification gates:
  **fail**.
- Trained DG retention gate: **fail**; frozen random retained.
- LIF equivalent pathway: **diagnostic only**; no spiking advantage shown.
- Load 64/128/256: **not run**, because load-24 gates remain failed.
- Full repository suite: **193 passed**. V3 focused suite: **30 passed**.

Diagnostic artifacts:

- `outputs/neuro_rag_v3/ca3_load24_random075_v14/summary.json`
- `outputs/neuro_rag_v3/ca3_load24_random075_v14/per_seed.jsonl`
- `outputs/neuro_rag_v3/ca3_load24_random075_v14/manifest.json`
- `outputs/neuro_rag_v3/ca3_load24_linear075_v14/summary.json`
- `outputs/neuro_rag_v3/ca3_load24_sparse075_v14/summary.json`

The V3 regression suite passes: **36 tests**. This is a diagnostic
implementation result only; the overall V3 advancement criteria remain unmet.

## Remaining limitations

- The load-24 protocol is synthetic fixed-width SQL/graph/text feature data,
  not a fixed external dataset or semantic source-object reconstruction.
- The full-RLS reference establishes protected linear acquisition here, not
  biological locality, novelty, or a contribution beyond established
  recursive least squares.
- Sparse and block approximations save covariance bytes but do not preserve
  full-RLS performance.
- DG now has a corrected sparse-code gradient, but a candidate trained by
  rate-code gradients was not retained; spike-aware representation learning
  is unimplemented.
- Verification misses its acceptance gates; AUROC/AUPRC and useful
  accepted-risk curves remain unresolved.
- The worktree had unrelated pre-existing changes, which were preserved.

## CA3 associative state-completion follow-up

The results above describe the preceding full-RLS acquisition protocol. The
current development implementation adds CA3 residual state completion and
compares linear, random-Fourier-feature, and sparse-competitive mappings in
the same canonical load-24 runner. The mapping learns `canonical_state -
cue_state`; therefore a complete cue has a zero residual target. Acquisition
uses three modality-omitted views, two independent fixed-count corruptions per
partial view, and six independent corruptions of the complete view, in
addition to the canonical cue. These temporary views are discarded after
each episode. No episode or payload lookup is part of inference.

The current one-seed paired diagnostic is protocol `v3-synthetic-14`, seed 0,
load 24, at random-feature scale 0.75 and completion regularization `1e-3`.
The independent evaluation queries were generated after acquisition. The
result is not a confirmatory multi-seed estimate:

| Completion method | Mode | Complete NRE | Identifying partial NRE | Unseen mask NRE | Corrupted NRE |
|---|---|---:|---:|---:|---:|
| Linear | Rate | 0.4094 | 0.5302 | 0.5812 | 0.7314 |
| Linear | LIF-DG | 0.3889 | 0.5457 | 0.6137 | 0.7279 |
| Random features | Rate | 0.0716 | 0.0638 | 0.0659 | 0.8872 |
| Random features | LIF-DG | 0.0812 | 0.0658 | 0.0656 | 0.8702 |
| Sparse competitive | Rate | 0.3876 | 0.4395 | 0.4463 | 0.8182 |
| Sparse competitive | LIF-DG | 0.3764 | 0.4923 | 0.4781 | 0.8145 |

Random features fix complete-cue identity and identifying partial/unseen-mask
reconstruction for this diagnostic stream. They do **not** solve corrupted
retrieval: the corrupted payload NRE remains 0.87–0.89 against the `<0.20`
target. The observation-level corruption oracle has NRE 0.003, so the failure
is not explained by the synthetic cohort being information-theoretically
ambiguous. At the same time, CA1 reconstruction from an injected canonical
state is 0.003 NRE, localizing the large corrupted error to the
corruption-to-CA3-state mapping rather than CA1 storage. Completion followed
by recurrence reduces corrupted NRE to 0.39, still failing the gate.

At this load, the random-feature CA3 completion state occupies 6,031,360
bytes, versus 36,864 bytes for the direct multiview CA1 control; the completion
state includes both rate and spiking covariance arrays and the fixed random
basis. The measured rate/LIF acquisition times were 1.12/4.60 seconds per
24-episode stream on the evaluation host. These are single-seed resource
measurements, not matched-compute results. The completion training residual
was 0.157 normalized; the canonical CA3 representation rank was 24/64 and
its Gram condition number was 44.1. Independent evaluation completion
features had rank 24/576 for complete, identifying partial, unseen-mask, and
corrupted queries; the corresponding Gram condition numbers were 87.8, 85.9,
97.9, and 118.6. Thus corrupted cues were not rank-collapsed by the fixed
random-feature mapping; the observed failure is generalization of the learned
cue-to-state map. The independent corruption queries each had one compatible
source observation in the declared corruption audit.

A one-seed regularization sweep exposed a trade-off rather than a verified
solution: increasing completion regularization to 0.1 reduced corrupted NRE
to 0.64–0.67, but raised identifying-partial NRE to about 0.42 and complete
NRE to about 0.28. No single tested setting passed both positive and
corrupted cohorts. At the time of that protocol-14 diagnostic, the configured
method remained the linear reference; random features were selectable for
further development, not a validated default. The later v3-synthetic-16
development comparison supersedes that configuration choice for the bounded
untouched-seed test only; it does not establish a production default.

The load-24 functional reference still fails the integrated gates. Coverage
and false-acceptance conditions also fail in the one-seed random-feature
pilot (identifying coverage 0.375 rate / 0.333 LIF; maximum negative FAR
0.208 / 0.125, driven by near duplicates). Loads 64/128/256 were not run.
The next correction must target corruption-aware CA3 addressing and its
verification, without changing the retained full-RLS CA1 reference or
retrospectively re-encoding DG.

## Evidence-conditioned CA3 completion (protocol v3-synthetic-16)

This follow-up keeps the V3 architecture and protected CA1 acquisition
unchanged. It adds precompetition-DG and typed-EC completion inputs, exact
fixed-count sign-flip likelihood alongside the independent-flip model,
per-mode lazy allocation, stage-wise corruption diagnostics, and explicit
completion storage accounting. The benchmark's per-modality/context
corruption generator flips exactly `round(p*n)` signs without replacement;
fixed-count likelihood models that channel rather than assuming independent
Bernoulli flips. Completion acquisition remains sequential: only the current
episode's temporary views update the completion map, then those views are
discarded.

Development seeds 101 and 103 show that, in this synthetic cohort, raw
observation and EC retain 1.00 corruption-compatible identity accuracy.
Accuracy falls to 0.938 in DG precompetition activity, 0.854 in sparse rate
DG, and 0.750 in LIF DG. Corrupted-view same-episode cosine alignment is
0.763 raw, 0.789 EC, 0.824 precompetition DG, 0.654 sparse rate DG, and
0.634 LIF DG. Sparse rate/LIF top-k support overlap is only 0.455/0.445.
Thus sparse competitive encoding loses useful geometry on these inputs even
though raw/EC nearest identity is preserved; DG is a contributor, but not the
only downstream failure mechanism.

Paired completion alternatives were trained on the same acquired episodes and
CA1 weights:

| Method | Complete / identifying-partial / unseen-mask NRE (rate, approximate) | Corrupted NRE, rate / LIF | Outcome |
|---|---|---:|---|
| Random features, scale 0.75, fixed-count likelihood | 0.074 / 0.061 / 0.073 | 0.446 / 0.446 | Best balanced development candidate; corruption gate fails |
| Precompetition DG | 0.353 / 0.35+ / 0.35+ | 0.286 / 0.336 | Better corrupted error, misses complete/partial gates |
| Mask-aware EC | 0.49–0.58 | 0.515 / 0.476 | Misses complete, partial, and corruption gates |

The random-feature corrupted-stage payload NRE before recurrence was
0.911/0.898 (rate/LIF); completion followed by recurrence reduced it to
0.446/0.446. Precompetition features preserved more corrupted alignment and
lowered final corruption error, but did not preserve complete identity well
enough. Independent-flip versus fixed-count likelihood was nearly
indistinguishable in the two development seeds; matching the generator is
still preferable, but it does not solve generalization. Oracle canonical
payload NRE remained about 0.003, leaving the remaining error upstream of
CA1.

The recurrence energy decreased on corrupted queries, but the optimizer
reached its eight-step limit and the reported gradient norms remained large.
Energy reduction alone therefore does not establish convergence or a valid
stationary point under nonnegative, top-k and norm constraints. The logged
gradient norm is a diagnostic, not a projected KKT certificate. This
implementation has finite-difference coverage for the evidence likelihood,
but convergence and canonical-state stability remain unresolved.

| Completion state at load 24 | Total bytes | Inference state | Acquisition covariance |
|---|---:|---:|---:|
| Random features, per mode | 3,082,240 | 428,032 | 2,654,208 |
| Precompetition DG | 65,536 | 32,768 | 32,768 |
| EC-mask-aware | 78,336 | 36,864 | 41,472 |

The full model with random-feature completion averaged 3,455,111 persistent
bytes, versus 36,864 bytes for the direct multiview sequential-RLS readout,
13,832 bytes for batch kernel ridge, and 13,824 bytes for masked nearest
neighbor. The latter two are evaluator controls with different acquisition
assumptions, not equivalent sequential neural systems. Per-mode completion
state is lazy; the 2.65 MB random-feature acquisition covariance is distinct
from inference-only state. Temporary acquisition views and peak recall memory
are separately present in each run artifact. Smaller alternatives reduce
storage substantially, but none achieved equivalent reconstruction.

The same two-seed diagnostics measured acquisition and recall cost on the
execution host. Across the 24-write stream, end-to-end acquisition averaged
1.58 s rate / 5.48 s LIF for random features, 0.98 s / 8.61 s for
precompetition DG, and 0.43 s / 4.69 s for EC-mask-aware completion. Mean
corrupted-query recall latency was 2.45 ms / 29.24 ms, 4.62 ms / 71.14 ms,
and 4.08 ms / 37.19 ms respectively. Temporary view storage was 14,208
bytes; maximum temporary recall allocation was 3,469,740 bytes for random
features, 453,682 bytes for precompetition DG, and 465,816 bytes for
EC-mask-aware completion. These timing figures are two-seed diagnostics and
are host- and instrumentation-dependent, not matched-compute guarantees.

Verification now reports reliability, evidence compatibility, association
support, conditional ambiguity, and predicted reconstruction risk separately,
including signal-wise AUROC/AUPRC against each negative cohort. The
development results still fail the identifying-coverage and false-acceptance
gates; near-duplicate discrimination is especially weak. Calibration uses
independent development memory instances. No development cohort is treated as
final evaluation.

A preliminary load-24 run on seeds 0–9 completed, but seed 0 overlaps an
earlier diagnostic and the run is excluded from final evidence. The
untouched-seed evaluation on seeds 200–209 used the frozen candidate:
random-feature completion at scale 0.75 with fixed-count likelihood,
identical paired rate/LIF streams, load 24, no replay, and full sequential RLS
CA1. Manifest `dataset_stream_hashes` and protocol/source hashes identify
each stream and implementation.

| Payload cohort, completion then recurrence | Rate NRE | LIF NRE |
|---|---:|---:|
| Complete | 0.0446 | 0.0510 |
| Identifying partial | 0.0502 | 0.0554 |
| Previously unseen mask | 0.0518 | 0.0581 |
| 15% fixed-count corrupted | 0.4585 | 0.4744 |
| Context-resolvable | 0.0504 | 0.0540 |

The complete, partial, unseen-mask and context-resolvable means pass `<0.20`;
corrupted NRE fails despite oracle canonical-payload NRE `0.0031/0.0034`.
Without recurrence, corrupted NRE is `0.9516/0.9912`; recurrence substantially
reduces it but does not meet the gate. The CA1 mechanism remains unchanged.
Raw/EC corruption-compatible identity accuracy is 1.00; it falls to 0.954
after precompetition DG, 0.771 after sparse rate DG, and 0.696 for LIF DG.
Sparse top-k support overlap is 0.420/0.400. This supports a DG geometry-loss
contribution, while the still-large recurrently refined payload error shows
that it is not the only limiting factor.

Recurrent energy fell from 120.6 to 61.3 (rate) and 128.9 to 62.9 (LIF) for
the completion-then-recurrence corrupted queries, but inference used about
7.9 of the eight allowed iterations. The logged raw gradient norms remained
about 108 in both modes and are not projected stationarity certificates.
Energy decrease therefore does not establish convergence. Clean complete
payload NRE after completion-plus-recurrence remained low (`0.0446/0.0510`),
but exact CA3-state stability under recurrence was not separately certified.

The model-only evaluation made 24 sequential writes, with no episode lookup,
future data, replay, or evaluation target passed to recall. The manifest
records `episode_lookup_in_recall=false`, `targets_passed_to_recall=false`,
and replay disabled. Serialization parity and model-only inference tests
pass. Thus the non-verification behavior is not attributable to an episode
bank; however, controls use different resource/inference assumptions.

Evaluator-only reconstruction controls on corrupted cues produced mean
payload NRE `0.760/0.768` for direct multiview RLS and `0.692/0.720` for batch
kernel ridge (rate/LIF); the masked nearest-neighbor control returned 0.0
NRE on these uniquely identifiable positive cohorts by retrieving the
evaluator's stored observation/payload candidate. The latter result is an
explicit lookup upper-bound, not model-only inference. The completion model
plus recurrence is better than the RLS/kernel controls on this cohort but
uses about 3.46 MB versus 36.9/13.8 KB. These controls are not fully
memory/acquisition-budget matched: kernel fitting is batch, nearest neighbor
stores an explicit candidate memory, and the RLS control does not receive the
completion learner's transient view updates. We therefore report the costs
and protocol differences, and make no equal-budget advantage claim. A
matched-budget baseline study remains unestablished.

Verification is not selective enough. The operating-point results are:

| Mode | Identifying coverage | Accepted-payload NRE | Maximum cohort FAR | Near-duplicate AUROC / AUPRC |
|---|---:|---:|---:|---:|
| Rate | 34.2% | 0.0603 | 24.2% | 0.586 / 0.615 |
| LIF | 39.2% | 0.0671 | 24.6% | 0.605 / 0.640 |

The FAR by cohort (ambiguous, conflicting, corrupted-unstored,
near-duplicate-unstored, partial-unstored, unseen-mask-unstored,
valid-unstored) was respectively `0, 0.42, 0, 24.17, 0, 0, 0.42%` for rate
and `0, 0, 0, 24.58, 0, 0, 0%` for LIF. Only near duplicates breach the 5%
limit, but that breach alone fails the conjunctive gate. Both modes also miss
the 90% coverage requirement. Risk-coverage curves and per-signal AUROC/AUPRC
for each negative cohort are stored in the summary; near-duplicate
signal-level AUROC is weak (rate/LIF: ambiguity `0.309/0.417`, evidence
compatibility `0.683/0.694`, familiarity `0.515/0.515`, predicted-risk score
`0.775/0.784`). Calibration is based only on independent development memory
instances.

Random-feature state used 3,082,240 bytes per active mode (428,032 inference,
2,654,208 acquisition); complete model persistent state averaged about
3,455,111 bytes, compared with 36,864 bytes for direct multiview RLS,
13,832 for batch kernel ridge, and 13,824 for masked nearest neighbor.
Temporary acquisition views were 14,208 bytes; maximum temporary recall
allocation was about 3.47 MB. Mean 24-write acquisition took 1.66 s rate /
5.21 s LIF; corrupted-query recall took 2.76 ms / 31.17 ms. Kernel and
nearest-neighbor controls are not sequentially matched models; direct
multiview RLS is a sequential control but does not receive the completion
network's transient view sequence. These measurements establish resource
costs, not equal-budget competitive performance.

Advancement gates therefore fail: complete/partial pass, corruption fails,
identifying coverage fails, and near-duplicate FAR fails. Load 64/128/256
were not run. The strongest verified configuration remains a diagnostic
engineering candidate, not a production selection. Functional improvements
are measured, but no scientific novelty or spiking advantage is demonstrated.
The final untouched-seed output is
`outputs/neuro_rag_v3/final_load24_random075_fixed_count_v16_eval200_209/`.

## Final bounded intervention and scientific decision

### Protocol and integrity

The frozen `v3-synthetic-16` reference and protected CA1 acquisition were not
changed. The authorized load-24 intervention ran on ten untouched evaluation
streams, seeds 510–519; each seed's source/payload stream hash and all
per-seed results are in
[`summary.json`](../outputs/neuro_rag_v3/scientific_decision_final_510_519/summary.json).
Seed 501 had been used for a diagnostic smoke run and was deliberately
excluded from the confirmatory set. No higher loads, new DG training
algorithm, or temporal-spiking experiment was run.

Selection was held fixed from independent development streams. In each rate
and LIF mode, all three CA3 starts used the same acquired memory,
observations, and CA1 weights. The starts were sparse-DG, precompetition-DG,
and direct mask-aware EC. Each was projected to the same nonnegative top-k
feasible set and received the same eight-step evidence-conditioned
optimization. The energy-selected result is evaluator-independent of target
payload and episode identity; payload and identity are used only for scoring.
The sparse-DG address and protected CA1 acquisition were preserved.

### Bayesian verification limit

The evaluation-only oracle used the actual fixed-count sign-flip positives
and the benchmark's 50:50 continuous novel/near-duplicate unstored mixture,
with explicit stored and unstored priors. The stored corruption channel is
discrete under exact observations; both unstored channels are continuous.
Their supports are mutually singular for this synthetic generator.

| Oracle measure | Ten-seed result |
|---|---:|
| Positive identifying coverage at posterior threshold 1 | 100% |
| Near-duplicate FAR | 0% |
| Novel-observation FAR | 0% |
| Positive minimum expected payload NRE | 0 |
| Ambiguous tie rejection | 100% |

This is not evidence that real near duplicates are perfectly identifiable.
It demonstrates that the current synthetic generator's exact finite-valued
sign-flip channel makes stored membership trivial for an oracle. The learned
verifier's failure is not an information-theoretic impossibility under this
generator; it is a model/decision failure on the task.

### Complementary EC-DG inference and stationarity

Direct mask-aware EC initialization was selected by lower objective energy
for every identifying-partial query and for 23.9/24 rate corrupted queries
on average (23.5/24 LIF). On identifying partials, energy-selected payload
NRE was 0.0492 rate / 0.0564 LIF; on corrupted queries it was 0.2487 /
0.2874. For comparison, sparse-DG start NRE was 0.5137 / 0.4345 partial
and 0.6298 / 0.5638 corrupted; precompetition-DG start was 1.3215 / 1.5181
partial and 1.5983 / 1.8194 corrupted. The improvement is substantial, but
the corrupted NRE gate of 0.20 still fails.

The projected proximal stationarity residuals for the energy-selected rate
states were 4.475 complete, 3.590 partial, 3.801 unseen-mask, and 17.253
corrupted; LIF residuals were 5.512, 4.476, 4.455, and 23.399. Every path
used all eight iterations. These residuals are not near zero, so the
intervention did not establish stationary completion states. They are
reported rather than treating energy reduction or a raw gradient norm as
convergence.

| Mode | Complete NRE | Identifying partial NRE | Unseen-mask NRE | Corrupted NRE |
|---|---:|---:|---:|---:|
| Rate DG, energy-selected | 0.0490 | 0.0492 | 0.0490 | 0.2487 |
| LIF DG, energy-selected | 0.0538 | 0.0564 | 0.0567 | 0.2874 |

### Controlled sparsity sweep

The sweep held encoder dimensions, weights, 24-write acquisition stream, and
corrupted queries fixed; only top-k activity changed. No alternative DG
training method was introduced.

| Nominal / observed activity | Same-episode corruption cosine | Between-episode cosine | Corruption identity accuracy | Complete NRE | Corrupted NRE | Backward interference | Active downstream ops |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 5% / 4.7% | 0.481 | 0.076 | 54.2% | 0.0040 | 1.1024 | 0.0002 | 648 |
| 10% / 9.4% | 0.581 | 0.131 | 74.6% | 0.0028 | 0.9549 | 0.0001 | 1,296 |
| 20% / 20.3% | 0.707 | 0.236 | 91.3% | 0.0031 | 0.8275 | 0.0001 | 2,808 |
| 40% / 40.6% | 0.802 | 0.355 | 97.5% | 0.0039 | 0.7658 | 0.0002 | 5,616 |
| 100% / 100% | 0.814 | 0.374 | 97.1% | 0.0041 | 0.7507 | 0.0002 | 13,824 |

The 5% setting reduces the active downstream-operation proxy by about 95%
relative to 100%, but corruption identity accuracy falls by 42.9 percentage
points and corrupted payload NRE worsens by 0.352. This is a sparsity–
robustness trade-off, not a free efficiency improvement. The DG dense encoder
still performs 110,592 multiply-adds per 24-query cohort at every activity
level, and measured persistent inference/acquisition storage is unchanged
(106,496 / 32,768 bytes); hard top-k alone therefore does not reduce dense
encoder compute or stored weights.

### Verification gates and conventional controls

Despite useful reconstruction on accepted queries, verification did not
generalize. Mean identifying coverage and maximum negative FAR were 41.3% /
51.7% for rate and 57.9% / 52.5% for LIF. The false accepts were all
near-duplicate queries; the other measured negative cohorts had zero mean
FAR. Accepted-payload NRE was 0.0480 / 0.0534. Across all ten seeds neither
mode passed the conjunction of coverage ≥90%, maximum cohort FAR ≤5%, and
complete/partial/unseen-mask NRE ≤0.20. The corrupted payload NRE also
exceeded 0.20 for both modes.

| Control | Complete NRE | Identifying partial NRE | Unseen-mask NRE | Corrupted NRE | Inference bytes | Acquisition bytes / protocol |
|---|---:|---:|---:|---:|---:|---|
| Direct mask-aware sequential RLS | 0.0000 | 0.4380 | 0.4393 | 0.5770 | 4,608 | 41,472 covariance; 24 sequential updates |
| Batch kernel associative memory | 0.0019 | 0.3425 | 0.3568 | 0.4250 | 15,368 | Batch fit; no separate acquisition state |
| Masked nearest neighbor | 0.0000 | 0.0000 | 0.0000 | 0.0044 | 15,360 | Explicit stored cue/payload candidate memory |
| V3 rate-DG recurrent arm | 0.0490 | 0.0492 | 0.0490 | 0.2487 | 764,037 inference-only | 2,818,048 continual-acquisition state |
| V3 LIF-DG recurrent arm | 0.0538 | 0.0564 | 0.0567 | 0.2874 | 764,035 inference-only | 2,818,048 continual-acquisition state |

The rate-DG arm is the nonspiking-neuron recurrent V3 comparator; CA3/CA1
remain vector-valued in both V3 modes. V3 performs 24 acquired episode writes
and 384 online transient completion-view updates per stream. Mean measured
acquisition time was 0.752 s rate / 3.153 s LIF; the study's three-hypothesis
plus verification inference calls accumulated 14.111 s / 14.892 s per seed.
Direct RLS performed 24 updates in 0.00072 s on this host; kernel fitting
took 0.00023 s as a batch. These are measurement-host timings, not portable
latency claims.

These are not fully matched budgets. Direct RLS does not receive V3's 384
transient view updates; kernel fitting is batch; nearest neighbor performs
explicit candidate-memory lookup and is not a bank-free neural method. The
memory and acquisition accounting is therefore shown alongside accuracy,
not collapsed into a claim that the methods are equivalent. Nearest neighbor
is a strong upper-control here; no spiking advantage or matched-budget V3
superiority is established.

### Stopping decision

The exact-support oracle passes because of the benchmark's disjoint channel
supports, but both learned verifiers fail badly on near duplicates; the
evidence-conditioned CA3 arm improves partial and corrupted reconstruction,
yet fails the corrupted NRE and verification gates and remains far from
stationarity. Higher sparsity preserves corruption identity better, at a
larger active-operation cost. Conventional controls expose a substantial
resource and protocol disparity, so this experiment does not justify a
matched-budget superiority claim.

**Decision: stop optimizing V3 as a superior verified memory system.** The
authorized intervention did not meet the functional gates; capacity and
temporal-spiking experiments are not authorized by the gate rule. Preserve
the implementation and seed-200–209 reference as experimental artifacts.
The defensible result is the measured sparsity–robustness trade-off,
benchmark-specific oracle limit, and failure of learned near-duplicate
verification—not a new architecture version or an assertion of causal or
polychronous spiking benefit.
