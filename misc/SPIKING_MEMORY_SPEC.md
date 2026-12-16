# Polychronous Multi-Modal Spiking Memory
## Current Implementation and Research Specification

**Document lineage:** v1.1 planning spec, 2026-08-11
**Current implementation audit:** 2026-11-03
🔴 − ~~Purpose: specify a proven system that binds arbitrary modalities into unified episodic memory.~~
🟢 + **Purpose:** document the present implementation, mark unverified research claims, and identify the evidence still needed for multimodal episodic-memory claims.

---

🟢 + **Redline key:** additions use **🟢 +**; superseded claims use **🔴 − ~~strikethrough~~**. This file now records the checked Python implementation as well as the remaining research plan. A proposed threshold is not a passed test, and a mechanism in code is not evidence of benefit.

🟢 + **Source of truth:** spiking_multimodal_memory.py. The defaults below describe the standard MultiModalMemory configuration unless a row says optional. Historical planning text is struck where it conflicts with current behavior.

## Table of Contents

1. [System Overview](#1-system-overview)
2. [Neural Primitives](#2-neural-primitives)
3. [Synapse Model](#3-synapse-model)
4. [Layer 1: Modality Encoders](#4-layer-1-modality-encoders)
5. [Layer 2: Entorhinal Convergence](#5-layer-2-entorhinal-convergence)
6. [Layer 3: DG Sparse Separator](#6-layer-3-dg-sparse-separator)
7. [Layer 4: CA3 Recurrent Attractor](#7-layer-4-ca3-recurrent-attractor)
8. [Layer 5: CA1 Readout](#8-layer-5-ca1-readout)
9. [Two-Stage Encoding Protocol](#9-two-stage-encoding-protocol)
10. [Retrieval Protocol](#10-retrieval-protocol)
11. [Test Specifications](#11-test-specifications)
12. [Parameters Reference](#12-parameters-reference)
13. [Risk Register](#13-risk-register)
14. [Implementation Checklist](#14-implementation-checklist)
15. [Version Roadmap and Open Issues](#15-version-roadmap-and-open-issues)

---

## 1. System Overview

### 1.1 Research claim and system boundary
🔴 − ~~The implementation demonstrates that a spiking network can bind arbitrarily heterogeneous modalities without synchronization, shared embeddings, or backpropagation.~~
🟢 + This is a research hypothesis, not an established result. The current code provides SQL, graph, and optional text encoders connected to EC/DG/CA3 dynamics and CA1 readout; binding quality, capacity, and generalization require controlled evaluation.

🟢 + Exact SQL and graph stores remain authoritative for scalar facts and canonical records. When episode history is enabled, records can retain source fields and temporal provenance. The history layer is configurable and is not guaranteed when history is disabled.

### 1.2 Current architecture stack

🟢 + **Current implementation:**

🔴 − ~~The old stack description treats DG as the only feed-forward path, EC energy/support features as the novelty oracle, and a 180/280-unit CA1 as the readout.~~  
🟢 + The standard system uses:

| Component | Current default | Current role |
|---|---|---|
| SQL encoder | 100 features: five fields × 20 units | Numeric population rates and deterministic sparse categorical codes |
| Graph encoder | 80 features | Role-separated sparse node/relation codes with relation timing |
| Text encoder | Optional 100 features | Semantic embedding when available, deterministic fallback otherwise |
| EC | 180 without text; 280 with text | Rate concatenation, predictor state, energy diagnostics, novelty gate |
| DG | 1200 units; 2% target sparsity (~24 winners) | Learned online sparse separator on the encoding path |
| CA3 | 240 excitatory + 60 inhibitory | Delayed recurrent spiking network and engram activity |
| CA1 | 220 without text; 320 with text | Numerical supervised reconstruction and relation readout |
| Episode history | Enabled by default | Optional exact provenance, temporal links, and spike traces |

🟢 + Direct EC/modality input pathways also feed CA3. The DG bridge is enabled by default for encoding, but cue retrieval excludes DG by default.

### 1.3 Current data flow

🟢 + **Current implementation:**

**Encoding:** SQL / graph / optional text → encoders → EC predictor and M gate → normalized EC vector → DG sparse code plus direct EC/modality input → CA3 cue phase → blank plasticity phase → optional blank replay → CA1 training and optional episode record.

**Retrieval:** partial cue → encoders / read-only EC preparation → direct CA3 cue once → blank CA3 recurrent completion → CA1 reconstruction. STDP is disabled with M=0. Optional CA1-to-EC reentrant retrieval may run up to four iterations.

🔴 − ~~Novelty directly triggers a modeled acetylcholine signal and a 5 mV CA3 threshold shift.~~  
🟢 + No ACh variable or novelty-driven threshold shift is implemented in this path. The novelty gate selects M=1 or M=2; homeostatic threshold adaptation is a separate CA3 mechanism.

## 2. Neural Primitives

🟢 + **Current implementation:**

### 2.1 Leaky Integrate-and-Fire (LIF)

🟢 + CA3 uses a discrete Euler LIF step with adaptation current and a homeostatic threshold offset:

$$
\Delta v =
\frac{-(v-v_{\mathrm{rest}})+I_{\mathrm{syn}}-a}
{\tau_m}\Delta t.
$$

A spike occurs when $v\ge v_{\mathrm{thresh}}+\theta_{\mathrm{homeo}}$; the cell resets and enters its refractory interval. Exact cell parameters are defined in the implementation.

🔴 − ~~An unadapted continuous equation with a fixed threshold fully specifies current neuron behavior.~~ 🟢 + That equation is only a simplified description; adaptation and homeostatic threshold state affect the implemented step.

### 2.2 Neuron models outside the current path

🔴 − ~~Izhikevich bursting, intrinsically bursting, and fast-spiking upgrades are implemented alternatives.~~  
🟢 + The current CA3 path uses the LIF implementation. The Izhikevich equations and cell-type table in the older planning draft are not implemented options in this system.

## 3. Synapse Model

🟢 + **Current implementation:**

### 3.1 Current postsynaptic response

🔴 − ~~The alpha-function PSC is the default implemented kernel.~~  
🟢 + The default is a delayed, peak-normalized difference of exponentials. Each arrival increments rise and decay traces:

$$
I_{\mathrm{syn}}(t)=g\,w\,c\left(s_{\mathrm{decay}}(t)-s_{\mathrm{rise}}(t)\right),
$$

where $c$ normalizes the peak, $\tau_{\mathrm{rise}}=0.8$ ms by default, and $\tau_{\mathrm{decay}}=3$ ms. The response is zero at arrival and has a finite rise. Optional conductance mode multiplies the response by a reversal-potential driving force; it is off by default.

### 3.2 Signed weights and STDP

Excitatory and inhibitory weights preserve their Dale sign when clipped. The default STDP uses delayed-arrival eligibility traces. The pre- and post-traces decay with 20 ms constants; at pre-arrival, LTD is proportional to $M A_- y$ and the pre-trace increments; at a postsynaptic spike, LTP is proportional to $M A_+ x$ and the post-trace increments. Defaults are $A_+=0.5$, $A_-=0.48$.

🔴 − ~~Pairwise timing-window STDP is the default update for every synapse.~~  
🟢 + The pairwise exponential rule is available only when eligibility traces are explicitly disabled. Learnable delays, iSTDP, synaptic scaling, conductance mode, and theta gating are configurable options, not all-on defaults.

## 4. Layer 1: Modality Encoders

🟢 + **Current implementation:**

### 4.1 SQL encoder

The current SQL encoder uses five fields (age, salary, city, role, department), with 20 neurons per field. Age uses Gaussian population rates. Salary uses a dense low-value band and a log-scale tail band. Categorical fields use field-specific deterministic sparse codebooks with three active neurons by default, collision-aware assignment, and a fallback code.

🔴 − ~~Categorical values are represented by one winner neuron from a fixed hash lookup.~~  
🟢 + The current code uses a sparse code per category; it is still a fixed-size codebook, not a learned embedding space.

### 4.2 Graph encoder

Graph edges use separate sparse codes for source, relation, and target roles. Node codes contain five active positions in a 20-neuron role population; relation codes use three active positions. Relation identity is also represented by a timed relation burst and a relation-specific source-to-target timing interval.

| Relation | Timing interval |
|---|---:|
| WORKS_AT | 3 ms |
| FRIENDS_WITH | 7 ms |
| MANAGES | 5 ms |
| REPORTS_TO | 2 ms |

🟢 + Entity IDs beyond the initial example nodes receive deterministic sparse codes with collision checks. This does not establish unbounded entity capacity or eliminate collisions across all possible IDs.

🔴 − ~~Relation identity is carried only by the delay between source and target spikes.~~  
🟢 + Relation identity uses both role-separated activity and timing.

### 4.3 Text encoder

Text is optional and contributes 100 features. The encoder requests all-MiniLM-L6-v2 when pretrained text is enabled; if loading fails, it reports a deterministic character n-gram/token fallback. The internal semantic dimension is 48 and the default word code activates five units. A learned sparse text code is optional and disabled by default. Text use itself is disabled by default in MultiModalMemory.

🟢 + The active encoder variant and fallback reason are available from the encoder manifest and should be recorded in experiment metadata.

## 5. Layer 2: Entorhinal Convergence

🟢 + **Current implementation:**

EC concatenates modality rate vectors and computes $E=\|x\|_2^2$. It keeps a running prediction updated as an EWMA with default learning rate 0.15. On the first observation or a feature-dimension change, normalized error is $\|x\|/(1+\|x\|)$; otherwise it is:

$$
e_{\mathrm{pred}}=
\frac{\|x-\hat{x}\|_2}
{\|x\|_2+\|\hat{x}\|_2+10^{-6}}.
$$

With optional salience $s$, the current gate is:

$$
S=0.90\,\operatorname{clip}(e_{\mathrm{pred}},0,1)
+0.10\,\operatorname{clip}(s,0,1),\qquad
M=\begin{cases}2,&S\ge0.5,\\1,&S<0.5.\end{cases}
$$

🔴 − ~~Support-hash novelty and energy z-score determine the active score; high novelty lowers the CA3 threshold to simulate an ACh boost.~~  
🟢 + Energy history/z-score are diagnostic only; hashes are not used as an EC novelty oracle. There is no ACh signal or novelty-triggered CA3 threshold shift. Retrieval can request a read-only predictor pass and does not update predictor state.

## 6. Layer 3: DG Sparse Separator

🟢 + **Current implementation:**

The complete system defaults to $D=180$ EC features without text or $D=280$ with text, $K=1200$ DG units, and target sparsity $0.02$, giving $k=24$ winners. Input is L2-normalized before DG encoding.

The current encoding step projects with a row-normalized dictionary, applies ReLU, performs four rounds of lateral inhibition by default, subtracts winner adaptation, and selects top-$k$ units. Online dictionary updates move active prototypes along the tangent component of the normalized input and renormalize rows; the default learning rate is 0.02. Recruitment of unseen units is optional and disabled by default.

🔴 − ~~DG training minimizes the listed joint reconstruction, L1, and pairwise-orthogonality objective.~~  
🟢 + That objective is not implemented. Current code uses projection, competition, top-$k$, and online prototype updates; the objective remains a research proposal only if separately implemented and evaluated.

## 7. Layer 4: CA3 Recurrent Attractor

🟢 + **Current implementation:**

The current network has 240 excitatory and 60 inhibitory LIF units. It uses delayed synapses, homeostatic threshold adaptation, and configurable recurrent STDP. Assembly reinforcement is enabled by default; iSTDP is enabled by default. Multiplicative synaptic scaling, theta gating/oscillator, temporal context, learnable delays, conductance synapses, and reduced recurrent scale are independent configuration options.

🟢 + The encoder and DG pathways are built in the current source. Direct EC/modality pathways and the DG bridge can both contribute during encoding. The exact pathway weights and random connectivity are seeded implementation details; record the seed and configuration for reproducibility.

🔴 − ~~A fixed SQL-vs-graph delay offset is guaranteed to make every input arrive simultaneously and establish polychronous binding.~~  
🟢 + Timing contributes to the representation, but successful binding and capacity require empirical tests; the code topology alone does not prove either.

## 8. Layer 5: CA1 Readout

🟢 + **Current implementation:**

CA1 is a numerical supervised readout, not a population of spiking neurons. Its default size is 220 without text and 320 with text, derived as active modality dimension plus 40. It learns to reconstruct SQL, graph, and optional text support from CA3 activity. A separate relation head uses temporal CA3 features and graph reconstruction.

🔴 − ~~CA1 back-projections are always active baseline connections to the modality encoders.~~  
🟢 + CA1-to-EC cue reinstatement is used only by the optional reentrant retrieval path. The ordinary decoder is numerical and is not itself a spiking recurrent circuit.

## 9. Two-Stage Encoding Protocol

🟢 + **Current implementation:**

### Stage 1: cue phase

The system prepares the current modalities using the encoder window and runs the full cue once through CA3 with $M=0$. The simulation window is extended when needed so delayed events arrive. CA3 pre-activation is recorded.

🔴 − ~~Familiarity is decided by scanning stored engrams for Jaccard overlap or a fixed active-cell count.~~  
🟢 + Familiarity is M_base < 2, where M_base is the EC prediction-error/salience gate.

### Stage 2: plasticity phase

CA3 then runs a blank 50 ms interval. STDP uses $M=M_{\mathrm{base}}$, unless disabled. The input is not presented a second time. Optional assembly and DG-bridge reinforcement run under their own flags.

🔴 − ~~Familiar episodes merge into an existing engram; novel episodes create a new identity based on overlap thresholds.~~  
🟢 + Each encode_episode call appends a distinct engram ID, even when its active set overlaps another. If consolidate=True, the standard path adds a 5 ms blank replay at $M=0$.

## 10. Retrieval Protocol

🟢 + **Current implementation:**

Retrieval encodes the supplied SQL, graph, and/or text cue without DG and without updating EC novelty state. It drives CA3 once with the cue, then runs a blank interval with $M=0$, and decodes with CA1. A requested duration of 50 ms is standard, but cue timing and delays may extend the simulation.

Optional reentrant retrieval feeds selected reconstructed SQL/graph/text features back into CA3 for zero to four iterations. It remains read-only with $M=0$.

🔴 − ~~The default retrieval route is cue → DG → CA3.~~  
🟢 + The DG bridge is omitted from cue retrieval by default; direct EC/modality pathways drive CA3.

### 10.1 Provenance and exact lookup

Episode history is retained by default and can be disabled; neural_only=True disables it. Exact lookup returns retained source records and is not neural recall. Event-stream deduplication is a separate optional ingestion API using temporary exact-content hashes per call; it is not the EC novelty mechanism and is not persistent memory.

## 11. Test Specifications

🔴 − ~~The pass thresholds below indicate that the current system has passed these tests.~~ 🟢 + These are proposed/legacy acceptance criteria from the planning spec. They are not results. Report only test runs tied to a source revision, configuration, seed, and recorded output.

### Test 1: Encoder Reconstructibility

**Objective:** Verify that SQL and Graph encoders preserve information.

**Procedure:**
1. Encode sample SQL row: `{'age': 30, 'salary': 85000, 'city': 'NYC', ...}`
2. Decode age and salary fields from spike counts
3. Encode graph edge: `(0, 'WORKS_AT', 1)`
4. Measure delay between source and target spikes

**Pass criteria:**
- Age decode error $< 10$ years
- Salary decode error $< 5000$
- Category decode exact match
- Graph delay within $\pm 1$ ms of target

### Test 2: CA3 Pattern Completion

**Objective:** Verify CA3 acts as an auto-associative memory.

**Procedure:**
1. Store 10 random sparse patterns (15 neurons each, 6% sparsity)
2. For each pattern, present 50% cue (8 neurons)
3. Measure which stored pattern has highest overlap with retrieved activity

**Pass criteria:**
- Retrieval accuracy $\geq 70\%$ (7/10 patterns correctly identified)
- Mean overlap with target pattern $\geq 0.5$

### Test 3: Multi-Modal Binding

**Objective:** Verify SQL + Graph presentation creates retrievable cross-modal association.

**Procedure:**
1. Learn episode: SQL(Alice) + Graph(WORKS_AT → Google)
2. Retrieve with SQL cue only
3. Compare active CA3 neurons to control (random SQL row)

**Pass criteria:**
- Learned cue activates $> 2$ more CA3 neurons than control
- Indicates attractor completion beyond cue-driven activity

### Test 4: Engram Stability

**Objective:** Verify same episode recruits consistent CA3 neurons across presentations.

**Procedure:**
1. Present identical episode 10 times
2. Record CA3 engram (set of active neurons) each time
3. Compute Jaccard overlap: $J(A, B) = \frac{|A \cap B|}{|A \cup B|}$

**Pass criteria:**
- Mean Jaccard overlap $\geq 0.80$ (vs. first engram)

---

## 12. Parameters Reference

🟢 + **Current defaults:**

🟢 + These are current MultiModalMemory defaults where a value is known from the constructor. Other values remain neuron/encoder class parameters; configure and record them in experiment manifests.

| Area | Current default |
|---|---|
| SQL encoder | 100 units; five fields × 20; encoding window 10 ms; categorical active code $k=3$ |
| Graph encoder | 80 units; 20 per role population; five active node units; relation timing 2, 3, 5, or 7 ms |
| Text | Disabled; if enabled, 100 units, 48-dimensional semantic projection, five active units per word; pretrained request with fallback |
| EC | 180 dimensions without text / 280 with text; history window 10; predictor learning rate 0.15 |
| EC gate | 0.90 prediction error + 0.10 salience; M threshold 0.5; energy z-score not in score |
| DG | 1200 units; 2% sparsity; 24 winners; dictionary learning rate 0.02; recruitment disabled |
| CA3 | 240 excitatory + 60 inhibitory units; integration dt 0.1 ms |
| CA1 | 220 units without text / 320 with text; 12 supervised epochs; readout learning rate 0.03; relation learning rate 0.05; 12 relation bins |
| Synapse | Decay 3 ms; rise 0.8 ms; peak-normalized response; conductance mode disabled |
| STDP | $A_+=0.5$, $A_-=0.48$; trace time constants 20 ms; M is 0/1/2 |
| Encoding schedule | Full cue once, blank plasticity interval 50 ms, optional blank replay 5 ms |
| Retrieval | Default requested duration 50 ms; cue once then blank completion; M=0; 0–4 optional reentrant iterations |
| History | Retained by default; spike traces recorded by default; disabled under neural-only mode |

🔴 − ~~ACh threshold shift, 10 ms fixed pre-activation, 8% generic input connectivity, and the old alpha-PSC bounds are baseline parameters.~~ 🟢 + These values either do not describe the current path or depend on the configured seeded topology.

## 13. Risk Register

🟢 + **Open questions:**

🟢 + The following are open engineering/evaluation questions; no probability estimates are claimed.

| Open question | Current status / next evidence |
|---|---|
| Does CA3 complete a partial cross-modal cue reliably? | Measure on held-out episodes and report retrieval, false retrieval, and cue coverage. |
| Does DG improve separation at current defaults? | Compare against DG-disabled and shuffled controls. |
| Does familiarity generalize beyond repeated or similar inputs? | Evaluate predictive gate calibration and false-familiarity rate. |
| Are graph codes robust as entity/relation counts grow? | Stress collision rate and unseen-node behavior at target scale. |
| Does optional pretrained text load in the target environment? | Record encoder manifest and fallback reason per run. |
| How stable is continual memory? | Evaluate long sequences, forgetting, interference, and consolidation controls. |
| What is the usable capacity and throughput? | Measure under fixed memory/query protocol; do not infer from combinatorics. |
| Are numerical reconstructions exact enough for decisions? | Keep exact source stores authoritative; quantify readout error. |

🔴 − ~~The old percentage risks and mitigation probabilities are measured likelihoods.~~ 🟢 + Those percentages were planning guesses and are withdrawn as empirical risk estimates.

## 14. Implementation Checklist

🟢 + **Status as of 2026-11-03:**

| Capability | Current implementation status |
|---|---|
| LIF CA3 with refractory state and homeostatic adaptation | Implemented |
| Delayed finite-rise synapses and default eligibility STDP | Implemented |
| SQL, graph, and optional text encoders | Implemented; text model may fall back |
| EC prediction-error/salience novelty gate | Implemented |
| DG sparse competition and online prototype updates | Implemented |
| DG→CA3 encoding bridge and direct cue pathways | Implemented/configurable |
| CA3 to numerical CA1 reconstruction and relation head | Implemented |
| Distinct episode IDs and optional provenance/history | Implemented/configurable |
| Blank 50 ms plasticity phase and optional 5 ms replay | Implemented |
| Read-only retrieval and optional reentrant cycles | Implemented |
| ACh threshold shift, Jaccard familiarity scan, engram merge, L1/orthogonality DG objective | Not implemented in current path |
| Proposed test thresholds and capacity claims | Not verified by this document |

🔴 − ~~Week-based build phases and unchecked boxes are a description of current implementation status.~~ 🟢 + The list above separates present capabilities from unsupported or unverified claims.

## 15. Version Roadmap and Open Issues

🟢 + **Current roadmap:**

🟢 + This table replaces the previous version-target checklist with current status.

| Area | Current status | Remaining work |
|---|---|---|
| Text semantics | Optional pretrained encoder with deterministic fallback | Validate load rates and semantic retrieval per deployment |
| Categorical SQL codes | Deterministic sparse codebook with collision handling | Evaluate large vocabularies and code exhaustion |
| Numeric SQL codes | Gaussian age rates; two-band salary code | Validate against real distributions and numeric decoding error |
| Graph codes | Role-separated entity/relation codes and timed bursts | Scale evaluation; collision and relation generalization |
| DG | Online prototype updates and sparse competition | Controlled evidence of separation benefit |
| CA3/STDP | Recurrent dynamics, eligibility STDP, homeostasis | Stability and capacity under controlled workload |
| CA1 | Numerical supervised readout and relation head | Calibrated errors and held-out generalization |
| Retrieval | Direct EC/modality cue, blank completion, optional reentry | False retrieval and cue-coverage evaluation |
| Provenance | Optional retained source and temporal records | Persistence/storage integration if required |
| Throughput | In-process implementation; optional per-call dedup ingestion | No Kafka or production stream integration is claimed |
| Exactness boundary | Exact lookup uses retained records/source store | Keep canonical values out of neural approximation claims |

🟢 + Record current config, encoder manifest, seed, input corpus, source revision, and run artifacts for each new evaluation.

## Appendix A: Mathematical Derivations and claims

🔴 − ~~The stated combinatorial expression establishes capacity $\gg 2^{240}$, and this implementation has an exponential capacity advantage over Hopfield memory.~~  
🟢 + Withdraw those quantitative capacity claims. The listed combinatorial count is not an implemented capacity measurement and ignores weight constraints, correlated patterns, noise, retrieval errors, and the task distribution. Capacity must be measured empirically under a specified storage/retrieval protocol.

🔴 − ~~The unbounded pairwise STDP convergence formula describes the default trace-based plasticity.~~  
🟢 + Default plasticity uses bounded weights and decaying eligibility traces; its effective learning trajectory depends on event timing, delays, traces, modulation, and clipping. Analyze or measure that trajectory for the specific protocol before making convergence claims.

## Appendix B: Biological analogy and validation limits

🟢 + LIF neurons, delayed synapses, sparse DG-like competition, and recurrent CA3-like connectivity are engineering analogies. Their presence does not establish biological fidelity, sharp-wave ripple behavior, acetylcholine dynamics, or neuroscience-level validation.

🔴 − ~~The old high/medium plausibility labels establish biological validation of the implemented system.~~ 🟢 + Treat such labels as informal analogy only; the current code does not implement a biological ACh signal or explicit theta-cycle gating by default.

## Appendix C: Current source layout

🟢 + The current implementation is organized in the repository's spiking_multimodal_memory.py source, which contains the encoders, synapses, EC, DG, CA3, CA1, memory orchestration, episode history, and retrieval logic.

🔴 − ~~The separate neurons.py, synapses.py, encoders.py, networks.py, tests.py, benchmark.py, and config.yaml tree describes the current repository layout.~~ 🟢 + That tree was a proposed modular layout, not the present source organization.

## References

1. Izhikevich, E.M. (2003). Simple model of spiking neurons. *IEEE Trans. Neural Networks*, 14(6), 1569-1572.
2. Izhikevich, E.M. (2006). Polychronization: Computation with spikes. *Neural Computation*, 18, 245-282.
3. O'Reilly, R.C., et al. (2014). Complementary Learning Systems. *Cognitive Science*, 38(6), 1229-1248.
4. Rolls, E.T. (2013). Mechanisms for pattern completion and separation. *Front. Systems Neuroscience*, 7, 74.
5. Caporale, N. & Dan, Y. (2008). Spike timing-dependent plasticity. *Annual Review of Neuroscience*, 31, 25-46.
6. Ferdaoussi, A.E., et al. (2024). Maximizing information in neuron populations. *Neuromorphic Computing and Engineering*.
7. Garg, N., et al. (2022). Voltage-dependent synaptic plasticity. *Frontiers in Neuroscience*, 16, 983950.

---

**End of Specification**
