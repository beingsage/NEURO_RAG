# Polychronous Multimodal Spiking Memory

A biologically inspired research project for episodic memory and multimodal binding using spiking neural dynamics, recurrent attractor networks, and polychronous spike timing behavior.

This repository explores how structured data (SQL), relational knowledge (graph), and text can be bound into a unified memory representation using a CA3-like recurrent architecture with delay-based synapses, sparse coding, and STDP-driven consolidation.

## Demo video

https://github.com/user-attachments/assets/df940053-5017-4940-bec4-19834507f77e

## Overview images

![Intro](misc/INTRO.png)

![Tests](misc/TESTS.png)

## Project overview

The system models a spiking-memory pipeline inspired by hippocampal computation:

- SQL records are encoded as sparse spike patterns
- Graph relationships are processed as relational edge events
- Text inputs are converted into semantic activation patterns
- Entorhinal and dentate-like layers perform convergence and sparse separation
- CA3 recurrent dynamics bind the multimodal signals into a shared episodic engram
- CA1-like readout reconstructs or retrieves associated representations

## Research evaluation safeguards

The SQL encoder distinguishes an absent field from an observed zero. Partial
cue evaluation can use `SQLEncoder.encode_masked()` or pass the complete row
and `sql_field_mask` to `MultiModalMemory.retrieve()`; field-specific seeding
keeps retained feature spike trains unchanged when other fields are masked.
Text reconstruction dictionaries use global CA1 output indices, and shared
cosine scoring aligns those indices to each modality's feature slice.

Retrieval defaults to the direct EC pathway. `retrieve(use_dg=True)` adds a
read-only DG pathway for an architectural control: it uses the current cue's
DG activity to generate spike latencies without changing the dictionary,
usage, or adaptation state. Retrieval output also separates cue-present,
early post-cue, and late post-cue CA3 spike windows.

Exact-episode evaluation reports ties and silent responses separately and
uses expected rank metrics instead of awarding an arbitrary candidate-order
winner. The experimental `masked_cue_replay_modality` option is disabled by
default; it enables bounded activity-based EC-to-CA3 correction during
encoding and should be compared against matched controls before any research
claim is made. `benchmark.evaluate_end_to_end_sql_reconstruction()` measures
SQL field recovery through graph/text cue → CA3 → CA1, separately from the
standalone encoder-fidelity diagnostic. `benchmark.evaluate_read_only_dg_control()`
compares EC-only and read-only-DG retrieval on the same held-out queries and
checks that the DG dictionary remains unchanged.

For a reproducible synthetic comparison with independent train/development/test
source groups, development-only selection between CA3 and CA1 candidate
scorers, matched hard distractors, query/group/seed uncertainty, a one-shot
Hebbian associative baseline, EC-only/read-only-DG retrieval, count-preserving
timing shuffles, recurrence ablation, masked-cue replay, interference probes,
per-query operation counts, and CA3/CA1 stage diagnostics, run:

```bash
python tools/run_corrected_research_suite.py
```

The default run uses five seeds, 32 train episodes, 32 development episodes,
and 96 held-out test candidates per seed. The run writes source hashes,
generated split hashes, per-query results, stage diagnostics, summary tables,
and figures under `outputs/corrected_research_runs/`. These are synthetic
diagnostics, not external generalization evidence.
After a run completes, add matched query- and source-group-level comparisons
with:

```bash
python tools/analyze_paired_synthetic_run.py outputs/corrected_research_runs/<run-id>
```

This writes paired confidence intervals without changing the evaluator code or
its recorded source hash.

## Fixed-budget Hopfield-style rewiring study

The research sequence and its advance/stop gates are documented in
[`roadmapcodex.md`](roadmapcodex.md).

The first mechanism experiment for the associative-memory paper is implemented
in `tools/run_hopfield_rewiring_study.py`. It runs eight independent 32-episode
streams and compares the existing graph-only masked replay, 16-cell assembly
readout, random fixed-budget swaps, and margin-selected swaps. Each episode is
stored once with SQL and graph input, then queried with its graph edge alone.
The targeted arm tests up to eight possible rewires for each cue with a
non-positive direct-access margin, keeps at most one, and requires the winners
under the direct cue-to-assembly score for the 16 most recent older cues to
remain unchanged. It reports graph encoder
rank, direct cue-to-assembly access, CA3 rank and margin, direct reach,
intervention counts, and stream-level bootstrap intervals.

On Kaggle with GPU T4 x2 enabled, run from the repository directory:

```bash
python tools/run_hopfield_rewiring_study.py \
  --device cuda:0 \
  --streams 8 \
  --episodes 32 \
  --candidate-swaps 8 \
  --buffer-size 16 \
  --output-root /kaggle/working/hopfield_rewiring_study
```

The script chooses one visible T4 for batched candidate scoring. CA3 event
simulation and final retrieval currently use the project's NumPy/Python model,
so the accelerator does not run those steps. Results are written as
`summary.md`, `summary.json`, `per_query.jsonl`, `adaptations.jsonl`, a PNG, and
a source/environment manifest under a timestamped output folder. Use
`--device auto` for a local CPU fallback. These generated streams are a
development mechanism test and do not establish external generalization.
After a run, validate its protocol and write a go/no-go report with:

```bash
python tools/audit_hopfield_rewiring_study.py outputs/hopfield_rewiring_study/<run-id>
```

`tools/run_hopfield_roadmap.py` is the stage entry point for the rest of the
roadmap. Stages 1 and 2 run the matched-budget sparse sequential-retention and
capacity studies. The synthetic sparse model is explicitly separate from the
spiking CA3 mechanism test in Stage 0. Run Stage 1 with:

```bash
python tools/run_hopfield_roadmap.py stage1 \
  --device auto \
  --development-streams 8 \
  --test-streams 32 \
  --output-root outputs/hopfield_roadmap
```

Run the full Stage 2 surface with:

```bash
python tools/run_hopfield_roadmap.py stage2 \
  --device auto \
  --loads 64 128 256 512 \
  --overlaps 0 0.5 0.75 \
  --erasures 0 0.25 0.5 \
  --fanouts 4 8 11 \
  --capacity-streams 5 \
  --output-root outputs/hopfield_roadmap
```

The default fanouts are 4, 8, and 11. Degree 11 fits the load-64 zero-overlap
feature universe within the key/value byte budget; the runner rejects
infeasible fanout and load combinations.

Stage 3 uses a pinned local inductive test file and local entity text, alias,
and relation-label TSVs. It runs 16 disjoint pools of 64 source entities and
compares BM25, frozen MiniLM, the current spiking retriever, and the sparse
targeted model on 1,024 alias-masked linked-triple queries:

```bash
python tools/run_hopfield_roadmap.py stage3 \
  --triples <wikidata5m-inductive-test.tsv> \
  --entity-text <entity-text.tsv> \
  --entity-aliases <entity-aliases.tsv> \
  --relation-labels <relation-labels.tsv> \
  --output-root outputs/hopfield_roadmap/wikidata5m
```

The alias TSV stores `entity_id<TAB>alias1|alias2|...`. Stage 4 connects
LongMemEval or LoCoMo retrieval contexts to one pinned extractive reader:

```bash
python tools/run_hopfield_roadmap.py stage4 \
  --dataset longmemeval \
  --reader-model deepset/minilm-uncased-squad2 \
  --reader-revision 934656cdda79824eabf503ed56e15c01ddbdbe3f \
  --reader-device 0 \
  --seeds 0 1 2 \
  --output-root outputs/hopfield_roadmap/stage4
```

The cleaned LongMemEval-S and LoCoMo-10 data are already in `data/`. The
reader defaults reuse the pinned model revision recorded by the earlier
reader checkpoint; `--reader-device -1` selects CPU inference.

Each stage writes a timestamped run directory with its summary and provenance
manifest. Stages 3 and 4 require local public-dataset inputs or model weights;
no run is implied by the code being available.

The source-disjoint Wikidata5M linked-record runner compares BM25, frozen
MiniLM, and the spiking memory with identical text-only query/candidate inputs:

```bash
python tools/wikidata5m_linked_retrieval.py \
  --triples <triples.tsv> \
  --entity-text <entity-text.tsv> \
  --seeds 13 29 47
```

Relation labels can optionally be supplied with `--relation-labels`; otherwise
the runner resolves English labels from the Wikidata API. It requires local
triple and entity-text files and does not download the corpus. The runner
records input hashes and source-group uncertainty, but explicitly leaves the
exact Wikidata5M release and bundled-text license verification as a publication
prerequisite. Wikidata structured data is CC0; the aligned Wikipedia text is
generally CC BY-SA 4.0, but the project's package-specific terms remain
unverified. To bound memory and encoder cost, the runner streams the corpus,
samples subject IDs deterministically (seeded CRC32 modulus 8192 by default),
and clips each linked text to its first 1,000 characters. Its query cue is
templated from source text and relation labels, so this is not naturally
authored QA, answer generation, or a multimodal validation claim.

`evals.md` is a generated index of the newest local run in each output family.
After running an experiment or public benchmark, refresh it with:

```bash
python tools/generate_evals_report.py
```

This index only discovers saved local summaries; it does not silently download
datasets or launch expensive jobs. LoCoMo-10 provides natural dialogue text
with annotated evidence links but only ten conversation clusters and no native
SQL/graph triple track. The upstream repository page did not expose a license
file when checked. FB15k-237 is a structured link-prediction benchmark; text
generated from its triples is not an independent text modality. Keep these
external evaluations separate and verify dataset reuse terms before
redistribution or publication.

The implementation is centered around the main model in `spiking_multimodal_memory.py`, with supporting research notes, benchmarks, and evaluation runs in the repository.

## Key capabilities

- Multimodal memory binding across structured, relational, and textual inputs
- Sparse and recurrent attractor dynamics in CA3
- Delay-based synaptic integration and polychronous activation patterns
- Per-episode engram identity, predictor-error novelty modulation, and replay-style memory updates
- Evaluation scripts for stability, reconstruction quality, and binding performance
- Research outputs and result summaries under the `outputs/` directory

The public graph episode adapter preserves FB15k-237 entity and relation IDs
through the role-separated sparse graph encoder. The encoder allocates
collision-checked codes up to declared combinatorial limits and records
codebook occupancy in its manifest; these are fixed sparse codes, not learned
graph embeddings.

<!-- AUTO-GENERATED:START -->
## Latest benchmark results

- Run ID: `20261008T193013_749391Z`
- Date: `2026-10-08T19:30:13.749391+00:00`
- Git SHA: `10c03ed`
- Source SHA-256: `{'benchmark.py': 'f2b721f7fd10e180f031c05fc27acdc848b2ae895ff5f6e4996338e27d558ce1', 'spiking_multimodal_memory.py': '9e751064224058a1e7ff617c1cb4636a9b0eebab97b752219f71c9a5e09e1f57', 'tools/run_novelty_diagnostics.py': 'afb71b6ae2fe958bb34e429662571cbe0f10a5c5fcab235d3483805d383292b0'}`
- Evaluation source SHA-256: `not recorded (legacy run)`

| Evaluation | Key metric | Result |
| --- | --- | --- |
| conductance_synapse | voltage-dependent=True; expected signs/reversals=True | DIAGNOSTIC |
| synaptic_kernel | at-arrival=0.0, peak/weight=0.9999864413289752, inhibitory sign=True | DIAGNOSTIC |


## Latest figures

![summary_bars.png](outputs/novelty_diagnostics/20261008T193013_749391Z/figures/summary_bars.png)


- Latest run directory: `20261008T193013_749391Z`
- Regenerate this section with: `python tools/update_readme_from_latest_run.py`
<!-- AUTO-GENERATED:END -->

The corrected synthetic retrieval run and full-split FB15k-237 run are
summarized in [evals.md](evals.md), which indexes the newest saved local run in
each output family. The latest synthetic result is a near-chance diagnostic,
not evidence of an advantage over associative retrieval. FB15k-237 is a
separate triples-only track and does not validate multimodal retrieval. A
completed LoCoMo pilot sampled ten of 1,986 available questions across ten
conversation groups; it is explicitly insufficient for strong claims. The
full component diagnostics remain in progress and will not be reported until
their run writes a complete summary and manifest. The full evidence boundary
and remaining claims are tracked in [the novelty status
map](NOVELTIES_IMPLEMENTATION_STATUS.md).

## Repository structure

- `spiking_multimodal_memory.py` — core memory model and neural implementation
- `benchmark.py` — benchmark and evaluation utilities
- `run_experiments.py` — experiment orchestration and evaluation pipeline
- `tools/run_full_capacity_scaling.py` — exact-model episode-storage and retrieval scaling experiment
- `tools/run_corrected_research_suite.py` — matched multi-seed research controls and uncertainty reporting
- `tools/generate_evals_report.py` — generated latest-run index in `evals.md`
- `tools/fixed_reader_qa.py` — fixed-reader answer quality and validation-calibrated abstention
- `tools/tune_retrieval_validation.py` — source-disjoint validation tuning for public retrieval JSONL
- `tools/associative_image_benchmarks.py` — local-NPZ MNIST/CIFAR occlusion and capacity controls
- `tools/create_reproducibility_manifest.py` — source, environment, and dataset hash snapshot
- `tools/run_novelty_diagnostics.py` — checkpointed component diagnostics with start-time source hashes
- `tools/run_neural_adapter_smoke.py` — one-record neural adapter wiring/runtime smoke; not a quality benchmark
- `RELATED_WORK.md` — verified related-work references and reproduction boundaries
- `SPIKING_MEMORY_SPEC.md` — engineering specification and design notes
- `misc/` — research documents and video assets
- `outputs/` — experiment summaries, figures, and JSON metrics
- `tools/` — helper scripts for sweeps and visualization
- `web/` — browser-based visualization assets

## Quick start

### 1. Create and activate a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install numpy matplotlib seaborn
```

### 3. Run the benchmark or experiments

```bash
python benchmark.py
python run_experiments.py
```

### 4. Visualize results

```bash
python tools/visualize_latest_run.py
```

### Optional evidence pipelines

Run selected synthetic mechanism diagnostics and save source-hashed JSON/Markdown
artifacts without updating the research site:

```bash
python tools/run_novelty_diagnostics.py --evaluations stdp_causality temporal_relation_decoding rate_matched_delay_jitter retrieval_noise --output-root outputs/novelty_diagnostics
```

Omit `--evaluations` to run every registered component diagnostic. Each
completed check is atomically checkpointed with its source hashes; interruption preserves
already completed checks. Resume an incomplete run with
`python tools/run_novelty_diagnostics.py --resume outputs/novelty_diagnostics/<run-id>`.
The runner verifies that source hashes still match and skips completed checks.
These are diagnostic artifacts; they do not pass the public benchmark evidence
gate.

Run the full LoCoMo split with the fixed-feature associative controls and three
seeds using:

```bash
python tools/public_dataset_runners.py --dataset locomo --eval-limit 0 --seeds 0 1 2 --methods bm25 willshaw_associative storkey_hopfield sparse_distributed_memory kanerva_machine_fixed_feature flyhash_associative --output-root outputs/public_associative_controls_full
```

The associative methods are explicitly labeled partial algorithmic
reproductions; the output gate will remain insufficient for strong claims until
their published implementations and encoders are reproduced.

The same runner can be launched by the large-scale orchestrator with
`--mode diagnostics --diagnostic-evaluations stdp_causality retrieval_noise`;
its parent manifest captures source hashes for the orchestration and child
tools.

Check the neural retrieval adapter wiring without running a public benchmark:

```bash
python tools/run_neural_adapter_smoke.py --ca3-neuron-backend numpy --output-root outputs/neural_adapter_smoke
```

This smoke uses one synthetic candidate, so its rank is trivial. The artifact
records fit/query time and CA3 activity to help detect broken or impractical
execution paths; it is not retrieval-quality evidence.

Apply deterministic corruption to the spiking retriever during a standard
public retrieval run by selecting `spiking_multimodal_memory` and adding
`--neural-spike-dropout`, `--neural-timing-jitter-ms`, and
`--neural-value-noise-std`. For example:

```bash
python tools/public_dataset_runners.py --dataset longmemeval --methods spiking_multimodal_memory bm25 --neural-spike-dropout 0.2 --neural-timing-jitter-ms 1.0 --neural-noise-seed 7
```

The large-scale runner uses the corresponding `--public-neural-*` options.
Each run records the settings; BM25 and MiniLM receive unmodified cues, so
compare against a clean spiking run for a matched robustness result.

Public QA retrieval can retain ranked contexts for a pinned fixed reader:

```bash
python tools/public_dataset_runners.py --dataset longmemeval --include-reader-contexts
python tools/fixed_reader_qa.py --input outputs/public_benchmarks/longmemeval/<run>/fixed_reader_qa.jsonl --output outputs/reader_qa.json --model deepset/roberta-base-squad2 --revision <immutable-model-commit>
```

LongMemEval retrieval metrics continue to follow the official answerable-only
protocol. When reader contexts are requested, the runner also retrieves
contexts for abstention questions and joins their gold labels after retrieval,
so the reader must decide to abstain from the question and retrieved evidence
rather than from an empty-context shortcut.

The large-scale public runner can execute retrieval, context export, and the
same reader in one command. Supplying both a model and immutable revision
enables the QA stage for LoCoMo and LongMemEval and stores its report beside
the retrieval artifacts:

```bash
python tools/large_scale_research_runner.py --mode public --public-dataset longmemeval --public-seeds 0 1 2 --public-qa-reader-model deepset/roberta-base-squad2 --public-qa-reader-revision <immutable-model-commit>
```

For a corrupted hybrid-method condition in the large-scale runner, select the
methods and add corruption controls, for example:

```bash
python tools/large_scale_research_runner.py --mode public --public-dataset longmemeval --public-seeds 0 1 2 --public-methods bm25 spiking_multimodal_memory hybrid_bm25_spiking_rerank --public-neural-spike-dropout 0.2 --public-neural-timing-jitter-ms 1.0 --public-neural-noise-seed 7
```

When corruption is requested without a neural method in `--public-methods`,
the QA runner appends the spiking adapter automatically.

Tune retrieval settings from the public stable-ID JSONL export. The tuner holds
out whole `source_id` groups, selects only on validation groups, and evaluates
the frozen configuration on the remaining groups:

```bash
python tools/tune_retrieval_validation.py --episodes outputs/public_benchmarks/locomo/<run>/episodes.jsonl --queries outputs/public_benchmarks/locomo/<run>/queries.jsonl --search-space configs/public_retrieval_tuning.example.json --output outputs/locomo_tuning.json
```

The large-scale public runner can chain source-disjoint tuning after retrieval
and write `retrieval_tuning.json` into the same run directory:

```bash
python tools/large_scale_research_runner.py --mode public --public-dataset locomo --public-tuning-config configs/public_retrieval_tuning.example.json
```

To choose the CA3 neuron backend on source-disjoint validation groups, use a
matched BM25/spiking search space:

```bash
python tools/large_scale_research_runner.py --mode public --public-dataset longmemeval --public-methods bm25 spiking_multimodal_memory --public-tuning-config configs/public_spiking_backend_tuning.example.json --public-seeds 0 1 2
```

The chosen configuration is evaluated on held-out source groups. This does
not establish a speed or quality advantage on other datasets.

The same source-disjoint tuner can compare the fixed phase gate with an
oscillatory CA3 phase trajectory. The oscillator option advances phase through
simulated time, evaluates each delayed input at arrival phase, and applies the
plasticity/adaptation gate at each CA3 step:

```bash
python tools/large_scale_research_runner.py --mode public --public-dataset longmemeval --public-methods bm25 spiking_multimodal_memory --public-tuning-config configs/public_theta_oscillator_tuning.example.json --public-seeds 0 1 2
```

The result is validation-selected retrieval evidence; it does not establish a
biological theta mechanism.

CA1-to-EC re-entrant refinement is also selectable on validation groups. This
compares one-shot retrieval with one additional CA3 pass driven by the current
CA1 readout, without replaying source records:

```bash
python tools/large_scale_research_runner.py --mode public --public-dataset longmemeval --public-methods bm25 spiking_multimodal_memory --public-tuning-config configs/public_reentrant_refinement_tuning.example.json --public-seeds 0 1 2
```

This setting is capped at four additional passes; the example compares zero
and one. No quality benefit is claimed before held-out runs.

The CA3 adapter also has an opt-in voltage-dependent conductance path with
separate excitatory and inhibitory reversal potentials. Its public tuning
example compares the existing current-based path with this simplified
single-compartment conductance variant:

```bash
python tools/large_scale_research_runner.py --mode public --public-dataset longmemeval --public-methods bm25 spiking_multimodal_memory --public-tuning-config configs/public_conductance_synapse_tuning.example.json --public-seeds 0 1 2
```

This does not implement a full AMPA/NMDA/GABA channel model or establish a
biological conductance claim.

The same validation tuner can isolate three other opt-in neural mechanisms:
learned sparse text coding, DG recruitment, and CA3 synaptic scaling. For
example:

```bash
python tools/large_scale_research_runner.py --mode public --public-dataset longmemeval --public-methods bm25 spiking_multimodal_memory --public-tuning-config configs/public_sparse_text_code_tuning.example.json --public-seeds 0 1 2
python tools/large_scale_research_runner.py --mode public --public-dataset longmemeval --public-methods bm25 spiking_multimodal_memory --public-tuning-config configs/public_dg_recruitment_tuning.example.json --public-seeds 0 1 2
python tools/large_scale_research_runner.py --mode public --public-dataset longmemeval --public-methods bm25 spiking_multimodal_memory --public-tuning-config configs/public_synaptic_scaling_tuning.example.json --public-seeds 0 1 2
```

Each config compares the option on and off on the same source-disjoint
validation/test partition. These are run instructions, not measured results.

Bounded EC→CA3 delay learning can be selected through the same pipeline:

```bash
python tools/large_scale_research_runner.py --mode public --public-dataset longmemeval --public-methods bm25 spiking_multimodal_memory --public-tuning-config configs/public_ec_delay_learning_tuning.example.json --public-seeds 0 1 2
```

This tuner covers LoCoMo/LongMemEval retrieval adapters. FB15k-237 KGE uses
the separate filtered-validation selection path described below.

Run image completion on a locally prepared NPZ containing `train_images` and
`test_images`:

```bash
python tools/associative_image_benchmarks.py --images data/images/mnist.npz --dataset mnist --capacities 1000 5000 --output outputs/mnist_completion.json
```

By default this runs seeds 0, 1, and 2 and reports bootstrap intervals across
seed-level means. Use `--seeds 0 1 2 3 4` for a larger run or `--seed 0` for a
single-seed diagnostic. Intervals describe variation across runs on the fixed
NPZ split, not variation across benchmark datasets.

The image runner records and exposes Hopfield, SDM-address, and FlyHash memory
dimensions; the SDM defaults use 128-bit addresses and 256 hard locations to
keep local runs tractable. Increase them explicitly for a larger study.

Capture source, registered dataset, and installed-package hashes for a run.
Supply a JSON provenance mapping with `source`, `revision`, and `license` for
each present data file to make the audit complete. `--dataset-artifact` adds
local files such as an MNIST/CIFAR NPZ; strict mode stops when any present
registered artifact is missing those fields.

```bash
python tools/create_reproducibility_manifest.py --output outputs/run_manifest.json --write-environment-lock
```

For a strict audit, add `--dataset-artifact PATH` for each extra local file,
`--dataset-provenance FILE` for the authored metadata mapping, and
`--require-complete-dataset-provenance`. The mapping must use the same relative
or resolved path printed in `dataset_artifacts` and provide truthful source,
revision, and license values; the tool checks presence, not legal validity.

These commands define repeatable evaluation paths; generated results are not
present until the user runs them with the chosen model and datasets.

## Research notes

A set of technical and conceptual notes are available in the `misc/` folder, including:

- `misc/research.md`
- `misc/polychronous_multimodal_memory_extracted_methodology.md`
- `misc/NOVEL_RESEARCH_REFRAMING.md`
- `misc/NOVELTY_CAUSALITY.md`
- `misc/COMMANDS.MD`
- `CLAIM_LADDER.md`

These documents explain the design rationale, experimental framing, and method-level details behind the spiking memory model.

## Outputs

The `outputs/` directory contains experiment run summaries, JSON metrics, manifest files, and generated figures. These are useful for comparing runs, validating engram stability, and exploring the memory system’s behavioral trends.

## Evaluation status against faculty feedback

The repository separates component checks, synthetic retrieval comparisons, and public benchmark evidence retrieval. End-to-end retrieval adapters now cover LoCoMo-10, LongMemEval-S, and filtered FB15k-237 link prediction.

### Review reality check: what exists vs what still needs proof

| Review item | What exists in the codebase | What remains to be established |
| --- | --- | --- |
| Infrastructure | benchmark harness, baseline suite, public dataset adapters, large-scale runner, and retrieval schema | broader proof across seeds and benchmark settings |
| Large memory scaling | current-source three-seed 512-neuron frozen-DG/zero-recurrence ablation to 500 records, plus a one-seed extension to 1,000, are available | the three-seed 500-record run retains a mean 383.7 distinct patterns; the one-seed 1,000-record run retains 608 and reports full-cue R@1 .844 / MRR .866 over 32 queries. Partial cues are weak. Default-recurrent and multi-seed 1,000-record evidence remain open |
| Baseline comparison | Okapi BM25, pinned MiniLM sentence retrieval, fixed-feature associative controls, BM25→CA3 and MiniLM→CA3 two-stage adapters with CA1-readout reranking, and explicitly labeled graph/SNN controls are implemented | the hybrid adapters have no matched benchmark result yet; unigram cosine is a lexical control; full GraphRAG and published graph-SNN reproductions remain open |
| Retrieval metrics and statistics | Recall@K, Precision@K, MRR, retrieval accuracy, query-cluster intervals, seed-level summaries, and paired significance logic are implemented | evidence still needs broader public runs; new gates require full split, query/cluster counts, seeds, and method-fidelity checks |
| Plasticity attribution | STDP, assembly reinforcement, and DG-bridge learning have separate toggles and separate ablation conditions; reports record each condition definition | the corrected mechanistic ablations have not been rerun, so no new attribution claim is supported yet |
| Simulator activity and energy | Retrieval exports CA3 spike counts, population sparsity, synaptic-current evaluations, recurrent propagations, and simulated duration. `tools/measure_rapl_energy.py` records whole-domain RAPL energy when readable counters exist. | This host denies RAPL reads (`perf_event_paranoid=4` and no noninteractive sudo); device joules and Loihi/SpiNNaker comparisons remain pending |
| Real benchmark evidence | Full-split LongMemEval, current-source three-seed FB15k-237 DistMult/ComplEx, and a full-split LoCoMo BM25 plus fixed-feature associative-control comparison exist | LoCoMo control methods are not a production-spiking result; KGE training remains partial reproduction and relation frequency leads on MRR/R@1 |
| Image and answer evaluation | Three-seed MNIST completion controls are archived; full-split LoCoMo/LongMemEval top-five QA contexts are exported for one pinned reader | The current spiking model still has no image encoder; pinned-reader scores are pending, and image controls are fixed-pixel algorithms |

The public-benchmark gate now rejects partial-split runs, including earlier 25-question QA subsets. Query-cluster uncertainty and seed-to-seed variation are reported separately.

The large-scale synthetic baseline matrix can include matched pinned-MiniLM
and MiniLM→CA1 reranking controls with `--baseline-semantic`; these run on the
same seed-specific corpus and query IDs as the other methods, and aggregate
the requested seeds together per corpus size. The hybrids decode CA1 readouts
only for the generated shortlist. Set `--baseline-hybrid-candidate-top-k` to
control its size; per-query output records the readout count and fraction.

```bash
python tools/large_scale_research_runner.py --mode baseline --seeds 0 1 2 --corpus-sizes 64 128 --baseline-semantic --baseline-hybrid-candidate-top-k 50
```

This is a diagnostic comparison path; a new run is still required before using
its results as evidence.

The project’s claim order and evidence gates are recorded in
[CLAIM_LADDER.md](CLAIM_LADDER.md). The primary target is a mechanistic
DG–CA3 capacity and robustness study; hybrid retrieval and device-energy
claims have independent requirements.

This distinction is important: the codebase implements a real end-to-end benchmark framework, but it does not yet prove every headline research claim at publication-grade strength. The milestone document tracks the remaining evidence gaps explicitly so the system remains honest and reviewable.

| Concern | What is present now | What is still needed |
| --- | --- | --- |
| Scale beyond a few episodes | `tools/run_full_capacity_scaling.py` evaluates sampled queries against unique CA3 patterns and supports either retained provenance or streaming without source records. The large-scale orchestrator and Kaggle script call this exact-model runner; proxy scaling remains separate. | A [current-source three-seed ablation](outputs/full_capacity_current_512_ablation/20261003T153801_654588Z/summary.md) retained 349–408 distinct nonempty CA3 patterns (mean 383.7) at 500 records; full-cue R@1/MRR averaged .812/.848 over 32 queries per seed, while partial SQL R@1 averaged .010. A [current-source one-seed 1,000-record extension](outputs/full_capacity_current_512_ablation_1000/20261003T180538_780865Z/summary.md) retained 608 patterns/625 engrams and achieved full-cue R@1 .844/MRR .866, but partial-SQL R@1 was .031 and graph-only R@1 was zero. Both runs disable CA3 recurrence and freeze DG dictionary learning. This supports thousand-record storage with hundreds of full-cue-retrievable candidates in that constrained ablation, not default recurrent capacity or multi-seed 1,000-record capacity. Historical capacity artifacts have older source hashes. |
| Compare against established methods | Shared retrieval interfaces cover BM25, unigram-cosine lexical control, modern Hopfield, cubic dense associative memory, HippoRAG-style PPR, and pinned MiniLM over the same candidate IDs. Full-split LongMemEval-S artifacts now cover Hopfield/DAM and HippoRAG-style PPR. | GraphRAG's community-report pipeline and the published graph-SNN reproduction remain open. HippoRAG uses lexical entity extraction in place of the paper's LLM OpenIE and is labeled as an algorithmic adaptation. |
| Report retrieval quality and uncertainty | QA and KG evaluators save per-query ranks and top-10 IDs/scores, retrieval metrics, confidence intervals, and paired tests with multiple-comparison correction. KG query results use compact `rankings.jsonl` exports; LoCoMo resamples conversations, LongMemEval resamples questions, and KG comparisons cluster head and tail queries by source triple. | LoCoMo has only 10 independent conversations. LongMemEval retrieval does not evaluate generated answers or abstention decisions. Capacity results still rank against consolidated engrams rather than episode IDs. |
| Use established datasets | Official LoCoMo-10, cleaned LongMemEval-S, and filtered FB15k-237 adapters are implemented. Current-source full-split LongMemEval BM25/MiniLM and three-seed FB15k-237 DistMult/ComplEx results exist; the full-split LoCoMo report is from an older source snapshot. | A current-source three-seed LoCoMo rerun was stopped after its first conversation took about seven CPU minutes; raw audiovisual retrieval is also absent. Relation frequency remains stronger than DistMult and ComplEx on MRR and R@1. |

Treat proxy capacity figures as exploratory, and keep component PASS/FAIL checks separate from end-to-end retrieval evidence. The current input path supports structured fields, graph edges, and text; it does not yet encode raw images, audio, or video.

Large-compute tooling is available in `tools/large_scale_research_runner.py` and `run_kaggle_experiments.sh`, but larger-scale runs on stronger compute are still pending. The [milestone status document](README_END_TO_END_STATUS.md) tracks these evidence gaps; documenting them does not complete the experiments.

### Explicitly incomplete

- **Large-memory evidence:** a [current-source 512-neuron, three-seed ablation](outputs/full_capacity_current_512_ablation/20261003T153801_654588Z/summary.md) retained 349–408 distinct nonempty patterns (mean 383.7) at 500 stored records, with full-cue R@1/MRR .812/.848 across 32 queries per seed. A [current-source one-seed extension](outputs/full_capacity_current_512_ablation_1000/20261003T180538_780865Z/summary.md) stored 1,000 records and retained 608 distinct nonempty patterns (625 engrams); full-cue R@1/MRR was .844/.866 over 32 queries, while partial-SQL R@1 was .031 and graph-only R@1 was zero. Both ablations disable CA3 recurrence and freeze DG dictionary learning. A [default-recurrent attempt](outputs/full_capacity_current_default_recurrent/20261003T173527_113525Z/ATTEMPT_STATUS.md) stopped before the first 100-record checkpoint after about 13 minutes of CPU-bound execution and produced no metrics. Default-recurrent capacity, multi-seed 1,000-record capacity, and robust partial-cue retrieval remain open.
- **Published baseline reproductions:** the full-split LongMemEval-S matrix now includes fixed-feature Hopfield and cubic dense associative-memory ranking algorithms, plus a HippoRAG-style PPR adaptation. These are partial algorithmic implementations; the Hopfield/DAM rankings reduce to monotonic transforms of the same unigram cosine scores on this fixed representation. The full GraphRAG pipeline, HippoRAG's LLM OpenIE stage, and a published graph-SNN reproduction remain open. Unigram cosine is a lexical control, not neural dense retrieval.
- **Knowledge-graph model quality:** current-source [three-seed full-split DistMult](outputs/public_benchmarks/fb15k237_current_source/fb15k237/20261003T165301_951268Z/summary.md) and [ComplEx](outputs/public_benchmarks/fb15k237_current_source/fb15k237/20261003T181548_291491Z/summary.md) reports each evaluate all 20,466 test triples as 40,932 filtered head/tail ranks. DistMult MRR is .2143 ± .0024; ComplEx MRR is .2132 ± .0030; the relation-frequency control is .2334. For ComplEx, the paired triple-cluster MRR delta is +.0202 in favor of frequency (95% CI [.0166, .0239], BH-adjusted p=.0010); ComplEx has higher Hits@10 (.4002 vs .3541). Both model reports have the current evaluator hash and full split coverage, but the strict gates mark them insufficient for strong claims because the score functions use a local training protocol and relation frequency is a weak control. Filtered-validation epoch and hyperparameter-grid selection are implemented but unrun; stronger published comparisons remain open. The historical five-seed DistMult report has an older source hash.
- **Current-source LoCoMo repeat:** the full three-seed run with the spiking retriever and three controls was stopped before metrics export after the first 199-query conversation took about seven minutes on the local CPU. Its partial log is at `outputs/locomo_current_source_3seed.log`; it is not a result. The earlier full-split LoCoMo artifact remains linked below and should be read with its recorded older source hash.
- **Energy evidence:** the current simulator exposes spike, synaptic-current, propagation, and sparsity counters in new retrieval/capacity reports. Existing reports predate this instrumentation; device-energy measurements and hardware/model comparisons remain open.
- **Image and QA evidence:** fixed-pixel MNIST controls now cover the full 60,000/10,000 split with three seeds. Full-split QA contexts are exported for LoCoMo and LongMemEval; pinned reader scoring is being completed with a validation-only abstention threshold. These results do not add raw-image support to the spiking model.
- **Energy evidence:** `tools/measure_rapl_energy.py` is integrated, but RAPL access is denied on this host. The blocked probe is recorded at `outputs/hardware_measurements/rapl_access_probe.json`; calibrated device joules remain pending.

Run the full public QA retrieval benchmark with:

```bash
python tools/public_dataset_runners.py --dataset locomo --seeds 0 1 2
```

The runner writes a versioned `summary.json`, stable-ID `episodes.jsonl` and `queries.jsonl`, per-query rankings, and `summary.md` under `outputs/public_benchmarks/locomo/`. LongMemEval uses the same record format. Neither QA runner performs answer generation; evidence retrieval and generated answer accuracy are separate outcomes.

Select the vectorized CA3 membrane backend for neural public retrieval with
`--ca3-neuron-backend numpy`; if no neural method is selected, the runner adds
the spiking method. The large-scale orchestrator exposes the same setting as
`--public-ca3-neuron-backend numpy`. Synthetic hard-negative runs accept
`--hard-negative-ca3-neuron-backend numpy`. Each path records its backend in
run metadata. The backend changes membrane/adaptation stepping only; synapse
events and routing remain in Python, and no speedup is claimed without a
matched run.

Recompute a saved result's evidence gate with:

```bash
python tools/evidence_gate.py outputs/public_benchmarks/longmemeval/<run-id>/summary.json
```

Add `--write-back` to persist the recomputed status to the summary, manifest, and report. Older saved gate labels are not trusted by this command; it checks split coverage, query and cluster counts, seed coverage, and method fidelity from the result metadata.

Run the synthetic hard-negative diagnostic with:

```bash
python tools/run_hard_negative_suite.py --episodes 192 --seeds 0 1 2 --methods bm25 dense_vector_rag
```

It compares entity, edge-direction, relation, event-time, and SQL-field counterfactuals over a shared candidate set (1,152 candidates at the default size). Its results remain synthetic and cannot pass the public-evidence gate.

The [192-source, three-seed report](outputs/hard_negative_runs/20261002T183535_940317Z/summary.md) evaluates 1,143 queries. Unigram cosine's MRR is 0.826 versus BM25's 0.819 (paired source-cluster delta +0.0074, 95% CI [0.0025, 0.0121], BH-adjusted p=0.002). Treat this only as synthetic counterfactual evidence.

Run cleaned LongMemEval-S evidence retrieval with:

```bash
python tools/public_dataset_runners.py --dataset longmemeval --seeds 0 --methods bm25 dense_vector_rag semantic_vector_rag
```

The default methods are BM25, unigram cosine (a lexical control, not a neural dense retriever), and frozen `sentence-transformers/all-MiniLM-L6-v2` embeddings (revision pinned in `benchmark.py`). LongMemEval no-evidence questions are excluded from retrieval metrics as specified by its [official retrieval protocol](https://github.com/xiaowu0162/LongMemEval). Filtered FB15k-237 DistMult evaluation is available with `--dataset fb15k237`; it fits on train triples and filters other known positives during test ranking. The runner also implements ComplEx's complex-valued scoring function under the same all-entity protocol. Its current optimizer, negative sampling, and loss are a local training protocol, so the adapter is not a reproduction of every training detail in the original paper.

Run filtered FB15k-237 head and tail ranking with:

```bash
python tools/public_dataset_runners.py --dataset fb15k237 --seeds 0 1 2
```

Train both KGE scoring models over the same official split and filtered ranks:

```bash
python tools/public_dataset_runners.py --dataset fb15k237 --kg-models distmult complex --seeds 0 1 2
```

For validation-only early stopping, add `--select-best-epoch`. This ranks the
full validation split after every epoch and evaluates the selected checkpoint
on test. To select model size and training settings as well, pass a JSON list
of candidate configurations. Each candidate may override `dimension`,
`negative_samples`, `batch_size`, `learning_rate`, and `epochs`; the highest
filtered validation MRR across candidate checkpoints is selected before test
ranks are computed. The sample grid contains four configurations:

```bash
python tools/public_dataset_runners.py --dataset fb15k237 --kg-models distmult complex --seeds 0 1 2 --kge-validation-grid configs/fb15k237_kge_validation_grid.json
```

The grid multiplies training and validation-ranking cost by its number of
configurations. Results record every candidate's validation history and the
selected settings for each seed. Test ranks never participate in selection.
The same search is available through the large-scale orchestrator with
`--public-kge-validation-grid configs/fb15k237_kge_validation_grid.json`.

Install optional model dependencies with `pip install -r requirements-benchmarks.txt`. The MiniLM weights download from Hugging Face on the first semantic retrieval run.

### Retained-history full-model capacity pilot

The exact-model runner retained 100, 500, and 1,000 episode records across three seeds, with 32 stratified queries per checkpoint and five cue conditions. The [full report](outputs/full_capacity_runs/20261002T100341_257507Z/summary.md) includes per-query rankings, resource use, and per-seed results. Spike traces were disabled, while episode inputs and provenance records were retained.

At 1,000 episode records, the model had 26, 29, and 47 unique CA3 engrams across the three seeds (34 on average, or 3.4% of records). Those engram counts were already present at the 100-record checkpoint and did not grow at 500 or 1,000. Full-multimodal Recall@1 was 0.958 ± 0.018, but queries were ranked against about 34 engrams, not 1,000 independent neural memories. Mean cumulative encoding time was about 710 seconds, mean query latency was about 153 ms, and process peak RSS was about 275 MB on this machine. The cue conditions produced nearly identical rankings in this pilot, so cue-path sensitivity also needs investigation. Treat this as evidence of a storage/consolidation bottleneck, not proof of 1,000 distinct retrievable neural memories. The experiment uses one synthetic generator and three seeds, so broader robustness claims still need more runs and external data.

Historical capacity-run instrumentation added distinct CA3 pattern counts and an explicit `--ca3-capacity-only` mode. Those runs predate the current source integration. The historical corrected three-seed default-path curve retained 12–17 nonempty patterns per seed. A [three-seed 512-neuron ablation](outputs/full_capacity_current_512_ablation/20261003T153801_654588Z/summary.md) retained a mean 383.7 nonempty patterns (402.3 engrams) at 500 records, with full-cue R@1 .812/MRR .848 over 32 queries per seed; partial-SQL R@1 was .010 and graph-only R@1 .021. A [one-seed extension](outputs/full_capacity_current_512_ablation_1000/20261003T180538_780865Z/summary.md) stored 1,000 records, retained 608 nonempty patterns (625 engrams), and reached full-cue R@1 .844/MRR .866 on 32 queries; partial-SQL R@1 was .031 and graph-only R@1 zero. Both use zero CA3 recurrence and frozen DG dictionary learning. This is thousand-record evidence for a constrained single-seed ablation; default recurrent capacity, multi-seed 1,000-record capacity, and partial-cue robustness remain open. The 2026-10-08 source changes have not been rerun.

Earlier single-seed diagnostics are historical: gain 150 with the old `.4/8` OR familiarity rule merged 30 inputs into 3 patterns, while gain 90 with merging disabled produced 25 distinct nonempty patterns and weak retrieval. Current encoding assigns a separate engram ID per episode and uses EC prediction error for novelty modulation; the old Jaccard thresholds are removed.

### LoCoMo public QA retrieval run

The [full report](outputs/public_benchmarks/locomo/20261002T114010_796122Z/summary.md) evaluates 1,986 questions over 10 conversations using session candidates, including released image captions but no raw images. It uses three memory seeds and the published evidence dialog IDs; the nine questions without evidence are counted as top-1 retrieval errors. Metrics below are means across seeds with 95% conversation-cluster bootstrap intervals.

| Method | R@1 | R@5 | R@10 | P@1 | P@5 | P@10 | MRR | Retrieval accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Spiking multimodal memory | 0.043 [0.030, 0.065] | 0.201 [0.163, 0.249] | 0.368 [0.312, 0.438] | 0.061 [0.045, 0.085] | 0.056 [0.047, 0.067] | 0.050 [0.042, 0.060] | 0.178 [0.154, 0.207] | 0.061 [0.044, 0.085] |
| BM25 | 0.626 [0.591, 0.657] | 0.865 [0.844, 0.885] | 0.929 [0.914, 0.941] | 0.673 [0.640, 0.706] | 0.200 [0.196, 0.204] | 0.112 [0.108, 0.117] | 0.778 [0.755, 0.801] | 0.670 [0.635, 0.704] |
| Unigram cosine | 0.248 [0.219, 0.280] | 0.573 [0.534, 0.606] | 0.736 [0.702, 0.768] | 0.273 [0.245, 0.302] | 0.134 [0.124, 0.141] | 0.089 [0.084, 0.094] | 0.433 [0.407, 0.459] | 0.271 [0.244, 0.303] |

In paired conversation-cluster tests versus the spiking model, BM25's MRR gain was 0.591 (95% CI [0.543, 0.630], BH-adjusted p=0.0022), and unigram cosine's MRR gain was 0.242 (95% CI [0.188, 0.288], BH-adjusted p=0.0022). The independent sample is 10 conversations, not 1,977 independent questions. These retrieval results show a substantial gap for the spiking model on this text-heavy session-retrieval task; they do not evaluate answer generation or raw visual understanding.

### LongMemEval-S evidence retrieval

The current-source [BM25/MiniLM matrix](outputs/public_benchmarks/longmemeval/20261003T153702_285288Z/summary.md), [expanded associative/PPR matrix](outputs/public_benchmarks/longmemeval_current_baselines/longmemeval/20261003T171933_191278Z/summary.md), and [GraphRAG/SNN control matrix](outputs/public_benchmarks/longmemeval_current_controls/longmemeval/20261003T172710_746721Z/summary.md) evaluate all 470 answerable questions from the official cleaned 500-question split, skip its 30 `_abs` questions, and preserve repeated session IDs as separate timestamped candidates. The adapters share the same question IDs and timestamped candidate sessions. All methods are deterministic: repeated-seed scores are identical, and confidence intervals and paired tests quantify question-level uncertainty rather than learned-model seed variability. These reports evaluate retrieval only, not answer generation.

On these current-source matrices, BM25 reaches R@1 0.532, R@5 0.875, P@5 0.315, MRR 0.879, and retrieval accuracy 0.828. Unigram cosine, Hopfield, and cubic DAM each reach R@1 0.156, R@5 0.376, P@5 0.123, MRR 0.362, and retrieval accuracy 0.234. BM25's MRR advantage over each has a 95% paired question-cluster CI of about [0.48, 0.55], BH-adjusted p=0.00005. Their identical score ordering shows that the fixed-feature associative implementations act as controls here, not as distinct learned retrieval methods.

The PPR adapter reaches MRR 0.494 (95% question-bootstrap CI [0.455, 0.532]), R@1 0.260, and R@5 0.486, versus BM25 MRR 0.879 and R@1 0.532. Its paired MRR delta is -0.385 (95% CI [-0.425, -0.344], BH-adjusted p=0.00005); mean query latency is 319 ms vs. 0.48 ms for BM25. This is an algorithmic PPR adaptation, not a full HippoRAG reproduction: entity extraction is lexical rather than the paper's LLM OpenIE. The expanded report's strict evidence gate is `insufficient_for_strong_claims` because several methods are partial algorithms or local controls.

The current-source GraphRAG-style heuristic reaches MRR 0.126 [0.109, 0.144], and the SNN overlap control reaches MRR 0.206 [0.184, 0.229]. Both are significantly below BM25 by paired question-cluster tests (BH-adjusted p=0.00005); their mean query latencies are 61.78 ms and 6.24 ms. They are local prototypes, not reproductions of GraphRAG community reports or a published graph-SNN architecture/training procedure.

| Method | R@1 | R@5 | R@10 | P@1 | P@5 | P@10 | MRR | Retrieval accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25 | 0.532 [0.501, 0.563] | 0.875 [0.851, 0.899] | 0.924 [0.904, 0.944] | 0.828 [0.794, 0.862] | 0.315 [0.302, 0.329] | 0.171 [0.163, 0.179] | 0.879 [0.854, 0.903] | 0.828 [0.794, 0.862] |
| Unigram cosine | 0.156 [0.129, 0.184] | 0.376 [0.338, 0.416] | 0.520 [0.480, 0.560] | 0.234 [0.198, 0.272] | 0.123 [0.110, 0.137] | 0.090 [0.083, 0.097] | 0.362 [0.329, 0.397] | 0.234 [0.196, 0.272] |
| MiniLM semantic cosine | 0.422 [0.388, 0.455] | 0.810 [0.780, 0.839] | 0.893 [0.868, 0.916] | 0.672 [0.630, 0.715] | 0.298 [0.283, 0.314] | 0.169 [0.160, 0.177] | 0.770 [0.738, 0.801] | 0.672 [0.630, 0.715] |
| HippoRAG-style PPR | 0.260 [0.227, 0.292] | 0.486 [0.445, 0.527] | 0.610 [0.571, 0.650] | 0.396 [0.351, 0.440] | 0.174 [0.157, 0.190] | 0.112 [0.103, 0.120] | 0.494 [0.455, 0.532] | 0.396 [0.351, 0.440] |
| GraphRAG-style heuristic | 0.031 [0.017, 0.047] | 0.126 [0.098, 0.155] | 0.210 [0.177, 0.243] | 0.034 [0.019, 0.051] | 0.030 [0.023, 0.037] | 0.030 [0.025, 0.034] | 0.126 [0.109, 0.144] | 0.034 [0.019, 0.051] |
| SNN overlap control | 0.059 [0.040, 0.080] | 0.223 [0.189, 0.258] | 0.416 [0.377, 0.455] | 0.070 [0.047, 0.094] | 0.063 [0.054, 0.072] | 0.068 [0.061, 0.074] | 0.206 [0.184, 0.229] | 0.070 [0.049, 0.094] |

BM25 exceeds MiniLM semantic cosine by 0.109 MRR (95% paired CI [0.078, 0.140], BH-adjusted p=0.0001). Paired tests and 95% bootstrap intervals use the 470 question IDs as clusters. MiniLM reaches R@1 0.422, R@5 0.810, P@5 0.298, and retrieval accuracy 0.672. The pinned encoder's first shared candidate-embedding pass took 1,517.65 seconds; query-embedding preparation took 6.34 seconds, and mean exact-ranking latency was 0.04 ms. Later reported passes reused the in-process cache, so their per-seed fit times are not independent cold starts. The [BM25/MiniLM report](outputs/public_benchmarks/longmemeval/20261003T153702_285288Z/summary.md) passed the full-split evidence gate for its standard BM25 and pinned MiniLM methods; the [expanded matrix](outputs/public_benchmarks/longmemeval_current_baselines/longmemeval/20261003T171933_191278Z/summary.md) is marked insufficient for strong claims because several methods are partial algorithms or controls. All rankers are deterministic, so three repeated runs do not establish training-seed robustness. Both artifacts record the dataset checksum, evaluation-source hash, per-query rankings, and JSONL inputs.

### FB15k-237 filtered link prediction

The [five-seed full test-split report](outputs/public_benchmarks/fb15k237_five_seed_extension/fb15k237/20261002T171556_498724Z/summary.md) evaluates all 20,466 test triples as 40,932 head/tail queries over 14,541 entities and 237 relations. DistMult is fitted only on the 272,115 train triples (100 dimensions, 20 epochs) for seeds 0–4; known true triples from train, validation, and test are filtered except for each target. Intervals resample test triples, and paired tests cluster both directions from each triple. The original [three-seed report](outputs/public_benchmarks/fb15k237/20261002T150841_972011Z/summary.md) is retained as an earlier run.

| Method | MRR | R@1 | R@5 | R@10 | P@1 | P@5 | P@10 | Retrieval accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DistMult | 0.214 [0.211, 0.217] | 0.128 [0.125, 0.131] | 0.300 [0.296, 0.304] | 0.391 [0.386, 0.395] | 0.128 [0.125, 0.131] | 0.060 [0.059, 0.061] | 0.039 [0.039, 0.039] | 0.128 [0.125, 0.131] |
| Relation frequency | 0.233 [0.230, 0.237] | 0.170 [0.166, 0.174] | 0.293 [0.289, 0.297] | 0.354 [0.350, 0.358] | 0.170 [0.166, 0.174] | 0.059 [0.058, 0.059] | 0.035 [0.035, 0.036] | 0.170 [0.166, 0.174] |

A historical five-seed DistMult result showed relation frequency's MRR 0.0191 higher than DistMult, while DistMult had higher Recall@10. The current-source three-seed DistMult and ComplEx full-split reports are linked above. ComplEx MRR is 0.2132 ± 0.0030 versus 0.2334 for relation frequency; its paired triple-cluster MRR delta is +0.0202 for frequency (95% CI [.0166, .0239], BH-adjusted p=0.0010), while ComplEx has higher Hits@10 (.4002 vs. .3541). Both current model recipes remain partial reproductions; tune and select using validation only before performance claims.

The [current-source three-seed rerun](outputs/public_benchmarks/fb15k237_current_source/fb15k237/20261003T165301_951268Z/summary.md) evaluates the same 20,466 test triples and 40,932 filtered ranks with the current evaluator snapshot (`512e3da2...`). DistMult MRR is 0.2143 ± 0.0024 across seeds 0–2; the train-split relation-frequency control is 0.2334. The paired triple-cluster MRR delta is +0.0191 in favor of frequency (95% CI [0.0158, 0.0224], BH-adjusted p=0.00133). DistMult is stronger on R@10 (0.3893 vs. 0.3541). The strict evidence gate remains `insufficient_for_strong_claims`: the candidate split coverage and seed count pass, but this DistMult training recipe is a partial published-method reproduction and relation frequency is a weak control. The earlier five-seed artifact remains historical and has a different evaluator hash.

## Stepwise implementation plan

This plan extends the current scripts into a reproducible memory-retrieval evaluation. Keep each run's configuration, dataset version or checksum, code revision, seed, and per-query scores with its summary.

### Step 1 — Define a shared episode and query format

Implemented as schema v1 in `tools/retrieval_schema.py`. Public QA and KG runs save versioned `episodes.jsonl` and `queries.jsonl` with stable IDs, split, modalities, cues, relevance labels, and source metadata. Exact-model capacity runs now save the same schema for each seed/checkpoint, with consolidated CA3 engrams as candidate records. The writer validates IDs and evidence references. A hand-checkable fixture is at `data/retrieval_schema_v1_fixture.jsonl`.

**Deliverable:** implemented for public adapters and exact-model capacity exports; `benchmark.evaluate_baseline` resolves evidence by stable candidate IDs. The hard-negative runner generates and evaluates entity, direction, relation, event-time, and SQL-field counterfactuals as synthetic engineering diagnostics.

### Step 2 — Add ranking metrics and per-query output (implemented)

The common evaluator returns ranked candidates and reports macro Recall@1/5/10, Precision@1/5/10, MRR, top-1 retrieval accuracy, and false-retrieval rate. Precision@K divides by K. Per-query output includes top-10 candidate IDs, scores and relevance labels, evidence IDs and ranks, and latency. Keep CA3 assembly overlap, reconstruction quality, and relation prediction as secondary mechanism metrics.

**Deliverable:** implemented in `benchmark.evaluate_baseline`; public runs save machine-readable JSON and a Markdown summary.

### Step 3 — Measure capacity with the full model

Use the full `MultiModalMemory` path, not `FastCapacityProxy`, for the primary capacity result. `tools/run_full_capacity_scaling.py` retains each episode's provenance record, samples stratified queries at each checkpoint, and ranks each CA3 retrieval against every stored episode assembly. It reports Recall@K, Precision@K, MRR, top-1 retrieval accuracy, full/partial cue conditions, distinct pattern counts, latency, and resource metrics. For these single-target queries, Precision@K equals Recall@K divided by K. The earlier 100/500/1,000-record, three-seed run retained only 26–47 unique patterns per seed and did not add patterns beyond the 100-record checkpoint. Current source uses EC prediction error instead of an engram scan, preserves episode identity, and has distinct DG storage and EC→CA3 recall routes. Existing capacity artifacts predate these changes and cannot validate the current model. New runs must report distinct nonempty assemblies separately from engram IDs. Keep proxy runs separate and labeled.

Example pilot command for a full-model run (repeat with additional seeds):

```bash
python tools/run_full_capacity_scaling.py --sizes 100,500,1000 --seeds 0,1,2,3,4 --sample-size 64 --corpus diverse_entities --ca3-capacity-only
```

The exact capacity runner can also execute explicit record-cued or
noise-driven CA3 replay at checkpoints. The latter is a mechanism probe, not a
validated sharp-wave/ripple model:

```bash
python tools/run_full_capacity_scaling.py --sizes 100,500 --seeds 0,1,2 --sample-size 32 --replay-mode spontaneous --replay-passes 1
```

For a streaming CA3 capacity run, add `--ca3-capacity-only
--discard-source-history`. All processed inputs still create CA3 candidates;
the runner retains raw source inputs only for its bounded sampled query anchors
and reports processed inputs separately from retained `EpisodeRecord`s. This
mode cannot use record-cued replay; use spontaneous replay or keep history.

The synthetic CERA/binding diagnostic can be aggregated across independent
seeds with `python tools/run_cera_multiseed.py --seeds 42,43,44`. Its intervals
describe variation across those seeds and remain diagnostic evidence, not a
public benchmark result.

Run the paired explicit-replay ablation conditions with:

```bash
python run_experiments.py ablation --conditions no_replay record_replay spontaneous_replay --seeds 0 1 2
```

These three replay arms disable per-episode consolidation and share the same
stored corpus. Record and spontaneous replay each use one pass per stored
episode, with replay events, elapsed time, and activity budget recorded.

The matched frozen-DG/zero-recurrence ablation can be reproduced with:

```bash
python tools/run_full_capacity_scaling.py \
  --sizes 100,500 --seeds 0,1,2 --sample-size 8 --preset fast \
  --corpus diverse_entities --ca3-capacity-only \
  --override ca3_exc=512 --override ca3_inh=128 \
  --override dg_output_dim=2400 --override dg_target_sparsity=0.005 \
  --override dg_bridge_fanout=8 --override dg_bridge_random_probability=0.001 \
  --override dg_bridge_gain=60 --override ca3_recurrent_scale=0.0 \
  --override learn_dg_dictionary=false
```

This reproduction command matches the three-seed 500-record report. It is an explicit capacity ablation: CA3 recurrence is disabled and online DG dictionary learning is frozen.

The optional novelty-triggered DG recruitment mode can be selected in the same runner with `--override dg_neurogenesis=true` and tuned with `--override dg_recruitment_similarity_threshold=0.55`. Only newly recruited prototypes are anchored; regular winners keep adapting. The manifest reports used, recruited, and unused units separately. The mode is disabled by default, and existing capacity artifacts do not evaluate it.

**Deliverable:** a capacity curve with full-model evidence at 1,000+ episodes, uncertainty intervals, resource measurements, and proxy results visibly separated.

Each exact-model capacity checkpoint also records identity entropy, a sampled
Fano lower bound, identity bits per CA3 synapse, and a sparse Willshaw
mean-field reference at several expected false-positive thresholds. The
Willshaw calculation assumes independent uniformly random fixed-sparsity
patterns, pairwise OR storage, and a complete cue; it is a theory reference,
not a capacity bound for this simulator or a payload-bit measurement.

### Step 4 — Implement comparable retrieval baselines (partial)

The local adapters share candidate episodes, queries, and target IDs. They provide reproducible controls, but several are lightweight prototypes and should not be described as reproductions of published systems.

| Baseline family | Present local comparator | Remaining fair-comparison work |
| --- | --- | --- |
| Lexical retrieval | BM25 over episode/session text | Tune only on validation queries and keep normalization and candidates fixed. |
| Dense/vector retrieval | Unigram-count cosine is a lexical control; pinned MiniLM mean-pooled sentence embeddings (`semantic_vector_rag`) provide the learned dense-vector path | Tune only on validation queries and record model revision, index cost, and query time for each full public run. |
| GraphRAG | Lightweight relation/field-overlap scorer; explicitly marked as a prototype | Reproduce GraphRAG's graph/community-report and query synthesis pipeline with a matched answer protocol. |
| HippoRAG | Entity–passage graph with personalized PageRank; lexical entity extraction replaces LLM OpenIE | Compare against the full published extraction/indexing pipeline and report extraction fidelity. Reference: [HippoRAG (NeurIPS 2024)](https://arxiv.org/abs/2405.14831). |
| Modern Hopfield | One-step beta-scaled softmax update over L2-normalized candidate patterns (`beta=8`) | Current full-split report is an algorithmic reproduction on fixed features; evaluate convergence/capacity variants and learned representations. Reference: [Hopfield Networks is All You Need (ICLR 2021)](https://openreview.net/forum?id=tL89RnzIiCD). |
| Dense associative memory | Cubic (`p=3`) similarity-energy ranking over the same normalized patterns | Current full-split report is an algorithmic reproduction on fixed features; add published training/energy variants and cue-noise sweeps. Reference: [Krotov & Hopfield (2016)](https://arxiv.org/abs/1606.01164). |
| Recent SNN-based memory models | The repository's own spiking model and a binary-overlap SNN control; neither is a published reproduction | Reproduce a published graph SNN such as [Brain-inspired Graph SNN](https://arxiv.org/abs/2207.05561) under its stated symbol-population, sequence, and STDP/R-STDP protocol. |

**Deliverable:** full-split LongMemEval-S artifacts now include BM25, unigram cosine, Modern Hopfield, and dense associative memory on the same candidates; method configuration and paper links are recorded in the report. The current Hopfield and cubic DAM rankings match cosine ordering on this feature space. HippoRAG-style PPR is implemented as a separate adapter; GraphRAG and full SNN reproductions remain open.

### Step 5 — Add public benchmark adapters

LoCoMo-10 and LongMemEval-S adapters load official data, use published evidence IDs, withhold gold answers from retrievers, and export shared versioned records with checksums. LoCoMo supports session and turn candidates. LongMemEval uses cleaned timestamped session histories and skips no-evidence questions under the [official retrieval protocol](https://github.com/xiaowu0162/LongMemEval). LoCoMo provides image captions but not raw images.

1. **Knowledge graph:** filtered FB15k-237 head/tail completion supports DistMult and ComplEx scoring with all-entity ranks, removal of other known train/valid/test truths, MRR, Hits@1/3/10, shared Recall@K/Precision@K, bootstrap intervals, and paired comparisons with a relation-frequency control. Current-source full-split DistMult and ComplEx reports each cover three seeds, and an older DistMult report covers five seeds. Both current-source learned models use local negative-sampling training recipes and trail relation frequency on MRR/R@1; ComplEx leads on Hits@10. Filtered-validation epoch and hyperparameter-grid selection are implemented but unrun; stronger published KGE training baselines remain open. Query-level output is saved in compact `rankings.jsonl` form separately from seed-level `summary.json`.
2. **Long-memory QA:** LoCoMo evidence retrieval and LongMemEval-S evidence-session retrieval are implemented. An optional pinned extractive reader evaluates answer quality and validation-calibrated abstention end to end; that reader stage still needs a current-source run before reporting results.
3. **Audiovisual memory (later milestone):** evaluate [HippoVlog/HippoMM](https://arxiv.org/abs/2504.10739) only after raw audio/video encoders and a modality-matched adapter exist. A transcript-only run is a text track and must be labeled as such, not as audiovisual multimodal evaluation.

**Deliverable:** LoCoMo and LongMemEval text/session retrieval and filtered FB15k-237 link prediction are implemented. Raw audiovisual evaluation remains future work.

### Step 6 — Add robustness and statistical reporting

Run methods on identical candidates and evidence labels. LoCoMo reports 95% conversation-cluster bootstrap intervals and paired sign-flip tests; LongMemEval uses question clusters and excludes its 30 `_abs` examples from evidence retrieval; FB15k-237 filters every other known true triple and reports MRR/Hits with paired triple-cluster comparisons. Multiple comparisons use Benjamini–Hochberg correction. Broader robustness work still includes cue dropout/noise, duplicate and near-duplicate episodes, temporal updates, distractor growth, and calibrated no-answer decisions. Report quality with latency and fit cost.

**Deliverable:** a reproducible report that states the tested split, sample counts, seeds, confidence intervals, statistical test, and resource settings for each result.

### Step 7 — Update research claims from the evidence

Only describe scalability based on full-model runs, and only describe a method as a baseline reproduction when the version, settings, and evaluation protocol are recorded. Keep synthetic mechanism tests, public benchmark results, and proxy scaling results in separate tables. Update the autogenerated benchmark section only with component-test outputs; link the retrieval benchmark report separately so a component PASS is not mistaken for end-to-end retrieval quality.

**Completion criteria:** at least 1,000 distinct CA3 engrams stored and queried by the full model (not merely 1,000 episode events); retrieval metrics reported with uncertainty on public QA and KG benchmarks; stronger matched semantic, lexical, graph, associative-memory, and SNN comparisons.

## NEURO-RAG V3 (isolated prototype)

Iteration 020 is stopped as a research direction. A separate, NumPy-only
`neuro_rag_v3/` implementation has been added without replacing the legacy
simulator. Start with the [V3 architecture specification](neuro_rag_v3/ARCHITECTURE.md),
[fault register](neuro_rag_v3/FAULT_REGISTER.md), and
[research report](neuro_rag_v3/RESEARCH_REPORT.md).

Run the focused V3 regressions with:

```bash
python -m pytest -q neuro_rag_v3/tests/test_v3_core.py
```

Run the ten-seed paired synthetic evaluation with:

```bash
python -m neuro_rag_v3.benchmarks.run \
  --seeds 30 31 32 33 34 35 36 37 38 39 \
  --load 24 --corruption 0.15 \
  --output-root outputs/neuro_rag_v3/repair_load24_eval_30_39
```

This is not a passed advancement gate: immediate acquisition error is zero,
but final direct payload NRE, partial/corrupted identification, and
selective-verification coverage/risk remain outside the targets. See the
research report and per-seed artifacts for measured values. The package has
no pretrained inference dependency, no episode lookup bank, and no hidden
replay. Recurrence remains disabled by default because its end-to-end effects
are mixed despite the CA3 feedforward-preservation check passing.

## Notes

This project is primarily a research prototype and an experimental architecture for multimodal episodic memory. It is intended for exploration, evaluation, and extension rather than as a production-grade application system.

## License

This repository does not currently declare a license file. Please check with the project owner before reusing or redistributing the code or research artifacts for external publication or commercial use.
