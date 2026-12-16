# Polychronous Multi-Modal Spiking Memory — Extracted Methodology, LaTeX Equations, Tables, and Experimental Results

## 0. Source scope

This extraction is based on the uploaded notebook `spiking_multimodal_memory(3).ipynb` and implementation `spiking_multimodal_memory.py`.

Important distinction:

- The notebook itself contains only a small amount of explicit research prose; it mainly demonstrates versions v2–v6 of the implementation.
- The source files contain **very little literal LaTeX**. The equations below are therefore **LaTeX renderings reconstructed directly from the mathematical operations implemented in the Python source**, not equations that were already written as LaTeX in the notebook.
- Experimental values below are copied from the notebook execution outputs.

---


## Current implementation audit — 2026-11-03

🟢 + **Redline key:** additions use **🟢 +**; superseded statements use **🔴 − ~~strikethrough~~**. This document is an implementation-derived extraction, not a claim that every notebook result was reproduced against the present source.

| Area | Current source behavior |
|---|---|
| Main path | Encoders → EC novelty/prediction → DG (encoding path, enabled by default) → CA3; direct EC/modality inputs also feed CA3. Retrieval bypasses DG by default and drives CA3 from the cue; CA1 decodes. |
| Default dimensions | SQL 100, graph 80, optional text 100; DG 1200 units at 2% target sparsity (about 24 winners); CA3 240 E + 60 I; CA1 220 without text / 320 with text. |
| EC plasticity gate | Normalized predictor error with optional salience: 0.90 × clipped prediction error + 0.10 × clipped salience; M=2 at score ≥0.5, otherwise M=1. Energy and its running z-score are diagnostics, not score terms. |
| Synapse / STDP | Peak-normalized rise/decay PSC (tau-rise 0.8 ms, tau-decay 3 ms); eligibility-trace STDP is the default. Simple pairwise STDP is an opt-in legacy mode. Signed inhibitory weights are retained. |
| Episode handling | A cue is presented once, followed by a blank 50 ms plasticity interval; optional 5 ms blank replay. Each call appends a distinct engram identity. Familiarity is the EC gate result, not an overlap scan or merge. |
| Retrieval | One-shot cue followed by blank recurrent completion, M=0; optional 0–4 reentrant readout cycles. The cue preparation excludes DG and does not update EC novelty state. |
| History | Episode provenance and spike traces are retained by default, but can be disabled; neural_only disables them. Exact record lookup is a history API, not a neural decoder. |

🟢 + Source of truth for this audit: spiking_multimodal_memory.py. Notebook outputs preserved later in this file remain historical, run-specific observations and should not be read as current-source benchmark results unless their source revision and run manifest match.

# 1. System title and high-level methodology

## 1.1 Title

**Polychronous Multi-Modal Spiking Memory**

🔴 − ~~The single serial pathway below applies to both storage and recall.~~
🟢 + The compact component order is useful for naming the stages, but the actual routing differs by operation: during encoding, EC/modality signals and the enabled DG bridge both feed CA3; default retrieval uses direct EC/modality inputs to CA3 and skips DG. CA1 is the numerical readout.

The notebook describes the development roadmap as:

- **v2:** pure neural retrieval without symbolic shortcuts
- **v3:** multimodal association, semantic text encoding, and CA1 readout
- **v4:** episodic sequencing and provenance
- **v5:** continual memory, consolidation, and false-retrieval checks
- **v6:** research harness with dropout, separation, continuity, and exactness metrics

---

# 2. Architectural table

| Component | Role | Dimension / configuration | Main mechanism |
|---|---|---:|---|
| SQL encoder | Encode structured records | 100 neurons | 5 fields × 20-neuron population codes |
| Graph encoder | Encode graph edges | 80 neurons | 4 nodes × 20-neuron sparse ensembles + temporal relation delays |
| Text encoder | Encode natural-language text | 100 neurons | 5% sparse semantic code + phase-of-firing |
| Entorhinal Cortex (EC) | Multimodal convergence + prediction-error gate | 180 without text; 280 with text | Rate vectors, running predictor, energy diagnostics, optional salience |
| Dentate Gyrus (DG) | Encoding-path pattern separation | 1200 in main system default; configurable | Online-updated prototypes + lateral inhibition + top-k sparse code |
| CA3 | Recurrent attractor / engram | 240 excitatory + 60 inhibitory by default | LIF neurons, delayed synapses, recurrent connectivity, STDP |
| CA1 | Reconstruction / readout | 220 without text; 320 with text by default | Linear readout + ReLU + relation classifier |
| DG→CA3 bridge | Encoding input pathway | Configurable fan-out | Enabled by default; retrieval preparation excludes DG |
| Episode store | Provenance / replay / temporal queries | One record per episode | SQL, graph, text, energy, neuromodulator, assemblies, spikes, predecessor/successor |

---

# 3. Core neural primitive: LIF neuron

The implementation uses a discrete-time Leaky Integrate-and-Fire update with adaptation and a homeostatic threshold offset.

## 3.1 Continuous-form interpretation

$$
\tau_m \frac{dv}{dt}
=
-(v-v_{\mathrm{rest}})+I_{\mathrm{syn}}(t)-a(t).
$$

## 3.2 Euler update used by the implementation

$$
v_{t+\Delta t}
=
v_t+
\frac{-(v_t-v_{\mathrm{rest}})+I_{\mathrm{syn}}(t)-a(t)}
{\tau_m}\Delta t.
$$

## 3.3 Spike condition

A spike occurs when:

$$
v\ge v_{\mathrm{thresh}}+\theta_{\mathrm{homeo}}.
$$

The voltage resets to $v_{\mathrm{reset}}$ and is clamped during the refractory interval. $a(t)$ denotes the adaptive current; $\theta_{\mathrm{homeo}}$ is the homeostatic threshold offset.

## 3.4 Default LIF parameters

| Parameter | RS (Excitatory) | FS (Inhibitory) | Unit |
|---|---:|---:|---|
| $\tau_m$ | 20.0 | 15.0 | ms |
| $v_{\mathrm{rest}}$ | -70.0 | -70.0 | mV |
| $v_{\mathrm{thresh}}$ | -55.0 | -50.0 | mV |
| $v_{\mathrm{reset}}$ | -75.0 | -75.0 | mV |
| $\tau_{\mathrm{ref}}$ | 2.0 | 1.0 | ms |

🟢 + These base parameters coexist with adaptive current and a homeostatic threshold offset; the fixed-threshold equation alone is incomplete.

# 4. Delayed synapse and postsynaptic current

A synapse stores its presynaptic identity, postsynaptic neuron, signed weight, delay, rise and decay constants, gain, and weight bounds.

## 4.1 Current default: peak-normalized difference of exponentials

🔴 − ~~The cached single exponential below is the current synaptic kernel.~~
🟢 + The default current-mode kernel uses rise and decay traces. For an arrival at time $t_a=t_{\mathrm{pre}}+d$, its unnormalized response is:

$$
k(t-t_a)=
\begin{cases}
0, & t<t_a,\\
\exp\!\left(-\dfrac{t-t_a}{\tau_{\mathrm{decay}}}\right)
-\exp\!\left(-\dfrac{t-t_a}{\tau_{\mathrm{rise}}}\right), & t\ge t_a.
\end{cases}
$$

The implementation peak-normalizes this kernel and sums event responses:

$$
I_{\mathrm{syn}}(t)=g\,w\sum_a k_{\mathrm{norm}}(t-t_a).
$$

Defaults are $\tau_{\mathrm{rise}}=0.8$ ms and $\tau_{\mathrm{decay}}=3$ ms. The kernel is zero at arrival and rises afterward. In optional conductance mode, the response is also multiplied by a driving-force term based on the excitatory or inhibitory reversal potential.

## 4.2 Weight bounds and optional modes

🟢 + Excitatory weights are clipped to their configured nonnegative range. Inhibitory weights preserve their negative sign and are clipped to signed bounds; they are not silently forced to zero. Optional conductance mode and learnable delays are disabled by default.

🔴 − ~~A single $\tau_{\mathrm{syn}}$ exponential trace describes all current implementations.~~ 🟢 + A single exponential trace is not the default current kernel.

# 5. STDP methodology

🟢 + The default is arrival-time eligibility-trace STDP. Presynaptic eligibility advances when the delayed input arrives, so the axonal delay participates in the timing relationship. Pre- and post-traces each decay with a 20 ms time constant.

Let $x$ be the pre-trace and $y$ the post-trace. At delayed presynaptic arrival:

$$
x \leftarrow x e^{-\Delta t/20\text{ ms}},\qquad
y \leftarrow y e^{-\Delta t/20\text{ ms}},
$$

$$
w \leftarrow \operatorname{clip}(w-MA_-y,w_{\min},w_{\max}),
\qquad x\leftarrow x+1.
$$

At a postsynaptic spike:

$$
w \leftarrow \operatorname{clip}(w+MA_+x,w_{\min},w_{\max}),
\qquad y\leftarrow y+1.
$$

The defaults are $A_+=0.5$, $A_-=0.48$, and $M\in\{0,1,2\}$. $M=0$ suppresses plasticity; $M=1$ and $M=2$ scale depression and potentiation.

🔴 − ~~The delay-adjusted pairwise exponential equation is the default implemented update.~~
🟢 + The pairwise equation is available only when use_eligibility_traces=False; it is not the default path. Delay learning, inhibitory STDP, assembly reinforcement, and synaptic scaling are separate options and should not be conflated with the default eligibility update.

# 6. SQL / structured-data encoder

## 6.1 Input fields

The structured encoder uses five fields:

$$
\{\text{age},\text{salary},\text{city},\text{role},\text{dept}\}.
$$

Each field receives 20 neurons:

$$
5\times20=100.
$$

## 6.2 Numeric population rate coding

For a numeric variable $x$, neuron $i$ centered at $c_i$ uses a Gaussian tuning curve:

$$
r_i(x)
=
r_{\mathrm{base}}
\exp\left(
-\frac{(x-c_i)^2}{2\sigma^2}
\right).
$$

Expected spike count over an encoding duration $T$ is:

$$
\lambda_i
=
r_i(x)\frac{T}{1000}.
$$

The implementation rounds and clips the spike count:

$$
N_i
=
\operatorname{clip}
\left(
\operatorname{round}(\lambda_i),
0,
N_{\max}
\right),
$$

with $N_{\max}=5$.

Spike times are sampled uniformly within the encoding interval.

## 6.3 Age profile

- centers: 20 to 80, 20 neurons
- $\sigma=8$
- base rate $=240$ Hz
- clipping interval: $[0,120]$

## 6.4 Salary: multi-resolution / two-band encoding

Salary uses two bands.

### Low band

$$
x_{\mathrm{low}}
=
\operatorname{clip}(x,0,10^6).
$$

- 10 neurons
- centers uniformly spanning $0$ to $10^5$
- $\sigma=15000$
- base rate $=280$ Hz

### High / tail band

$$
x_{\mathrm{high}}
=
\log(1+x).
$$

- 10 neurons
- centers spanning $\log(1+10^5)$ to $\log(1+10^{10})$
- $\sigma=0.9$
- base rate $=220$ Hz

The inverse transform is:

$$
x=\exp(z)-1.
$$

The full salary range is clipped to:

$$
0\le x\le 10^{10}.
$$

## 6.5 Categorical sparse code

Categorical values are mapped through a deterministic sparse codebook.

A candidate code is generated from a deterministic hash seed and selects $k$ distinct neurons from a field-specific 20-neuron population.

For code $C_y\subset\{1,\ldots,20\}$:

$$
|C_y|=k,
$$

with the configured default:

$$
k=3
$$

for categorical fields.

Collision-aware retries are attempted up to a bounded number of attempts; a reserved OOV code is used as fallback.

## 6.6 Numeric decoding

For numeric fields, the reconstructed value is a weighted average of neuron centers:

$$
\hat{x}
=
\frac{\sum_i n_i c_i}
{\sum_i n_i+\epsilon},
$$

followed by the corresponding inverse transform.

For salary, the low and high bands are decoded separately and the high-band estimate is selected when its total support is sufficiently larger than the low-band support.

---

# 7. Graph encoder

The graph encoder represents an edge:

$$
e=(u,r,v),
$$

where $u$ is the source node, $r$ is the relation, and $v$ is the target node.

## 7.1 Architecture

| Item | Value |
|---|---:|
| Number of nodes | 4 |
| Neurons per node | 20 |
| Active neurons per node | 5 |
| Total graph neurons | 80 |
| Relation-code neurons | 3 per relation |

## 7.2 Relation delays

| Relation | Delay (ms) |
|---|---:|
| WORKS_AT | 3 |
| FRIENDS_WITH | 7 |
| MANAGES | 5 |
| REPORTS_TO | 2 |

## 7.3 Temporal code

Let the base time be:

$$
t_0=1\text{ ms}.
$$

Source node activity:

$$
t_{\mathrm{src}}=t_0.
$$

Relation burst:

$$
t_{\mathrm{rel}}
=
t_0+\frac{d_r}{2}.
$$

Target node activity:

$$
t_{\mathrm{tgt}}
=
t_0+d_r.
$$

Thus the graph relation is represented explicitly in spike timing, not solely by the final target delay.

---

# 8. Text encoder

The text encoder is a 100-neuron semantic spiking encoder with phase-of-firing.

## 8.1 Sparsity

$$
\text{SPARSITY}=0.05.
$$

Therefore the number of active neurons per word is:

$$
k=\max(1,\lfloor100\times0.05\rfloor)=5.
$$

## 8.2 Semantic representation

The semantic space is:

$$
d_{\mathrm{semantic}}=48.
$$

When a pretrained embedding model is enabled, the implementation uses:

**`all-MiniLM-L6-v2`**

and projects its embedding into the 48-dimensional internal semantic space.

Without the pretrained model, the fallback representation uses deterministic character $n$-grams and token identity hashing.

## 8.3 Phase-of-firing

For word position $p$, with four phase bins and gamma-cycle duration $G$:

$$
\phi_p
=
(p\bmod4)\frac{G}{4}.
$$

The implementation uses:

$$
G=25\text{ ms}.
$$

The emitted spike time is:

$$
t=\phi_p+1\text{ ms}.
$$

---

# 9. Entorhinal Cortex (EC): multimodal convergence

The EC converts modality-specific spikes into rate vectors.

## 9.1 Spike-to-rate conversion

For neuron $i$:

$$
x_i
=
\frac{N_i}{T/1000},
$$

where $N_i$ is the number of spikes in duration $T$ ms.

Thus $x_i$ is in Hz.

## 9.2 Multimodal concatenation

Without text:

$$
x=
[x_{\mathrm{SQL}};x_{\mathrm{Graph}}],
$$

with dimension:

$$
100+80=180.
$$

With text:

$$
x=
[x_{\mathrm{SQL}};x_{\mathrm{Graph}};x_{\mathrm{Text}}],
$$

with dimension:

$$
100+80+100=280.
$$

## 9.3 Energy

The implemented multimodal energy is:

$$
E
=
\|x\|_2^2
=
\sum_i x_i^2.
$$

## 9.4–9.6 Current prediction-error novelty gate

🔴 − ~~Support hashing and energy z-score are direct novelty-score terms, with the previously listed 0.45/0.35/0.10/0.10 weights.~~
🟢 + The active implementation does not use support hashes as a novelty oracle. It forms the rate vector $x$, records energy $E=\|x\|_2^2$, and compares $x$ with the current EC prediction $\hat{x}$.

For the first observation (or a changed feature dimension):

$$
e_{\mathrm{pred}}=\frac{\|x\|_2}{1+\|x\|_2}.
$$

Otherwise:

$$
e_{\mathrm{pred}}=
\frac{\|x-\hat{x}\|_2}
{\|x\|_2+\|\hat{x}\|_2+10^{-6}},
\qquad
\hat{x}_{t+1}=(1-\alpha)\hat{x}_t+\alpha x_t,
$$

with default $\alpha=0.15$. Optional externally supplied prediction error replaces the calculated error; salience defaults to zero. The plasticity gate is:

$$
S_{\mathrm{novel}}
=0.90\,\operatorname{clip}(e_{\mathrm{pred}},0,1)
+0.10\,\operatorname{clip}(s,0,1),
$$

$$
M=
\begin{cases}
2,&S_{\mathrm{novel}}\ge0.5,\\
1,&S_{\mathrm{novel}}<0.5.
\end{cases}
$$

🟢 + Energy history and its z-score are maintained for diagnostics but are not used in this score. Read-only retrieval does not advance predictor state.

# 10. Dentate Gyrus (DG): pattern separation

The complete system defaults to $D=180$ EC inputs without text and $D=280$ with text. The system-level constructor configures $K=1200$ units and target sparsity $s=0.02$, so $k=24$ winners. The DG class's standalone constructor defaults differ (900 units and 3%); system-level values are the appropriate defaults for this specification.

## 10.1 Projection and competitive selection

The system L2-normalizes the EC rate vector before the DG call:

$$
\hat{x}=\frac{x}{\|x\|_2+10^{-9}},\qquad h=W\hat{x}.
$$

The implementation applies ReLU, four rounds of lateral inhibition by default, subtracts winner adaptation, and selects top-$k$:

$$
a=\max(h,0),\qquad
A_{\mathrm{DG}}=\operatorname{TopK}(\mathcal{I}(a)-q,k),
$$

where $\mathcal{I}$ denotes the iterative inhibition operation and $q$ is winner adaptation.

## 10.2 Online prototype update

🔴 − ~~The active code applies global decay $\gamma=0.995$ and moves prototypes directly toward every input.~~
🟢 + The default update moves each active prototype along the tangent component of the normalized input and renormalizes it:

$$
W_j\leftarrow
\frac{W_j+\eta\left(\hat{x}-(W_j^\top\hat{x})W_j\right)}
{\left\|W_j+\eta\left(\hat{x}-(W_j^\top\hat{x})W_j\right)\right\|_2},
\qquad \eta=0.02.
$$

Newly recruited units, when recruitment is enabled, are initialized to the input direction and then anchored. Recruitment is disabled by default. The former reconstruction/L1/orthogonality objective and global shrinkage rule are not implemented.

## 10.3 DG spike conversion

Active DG units are ordered by current activity rank and receive rank-dependent latency:

$$
t_j=t_{\mathrm{offset}}+0.5+0.1\,\operatorname{rank}(j)\text{ ms}.
$$

🟢 + This latency mapping is an implementation detail of the encoding bridge; it does not mean that default retrieval traverses DG.

# 11. CA3 recurrent attractor

## 11.1 Population

Default:

$$
N_E=240,\qquad N_I=60,\qquad N=300.
$$

Thus:

$$
N=N_E+N_I=300.
$$

The implementation characterizes the population as:

- 240 RS excitatory neurons
- 60 FS inhibitory neurons

## 11.2 Recurrent connectivity probabilities

| Projection | Probability | Initial weight range | Delay range |
|---|---:|---:|---:|
| E→E | 15% | 0.2–0.4 | 1–3 ms |
| E→I | 20% | 0.3–0.5 | 0.5–2 ms |
| I→E | 30% | -1.2 to -0.8 | 0.5–1.5 ms |

This implements a sign-constrained excitatory/inhibitory recurrent network.

## 11.3 CA3 current integration

For neuron $i$:

$$
I_i(t)
=
\sum_{s\in\mathcal{S}_i} I_s(t)
+
b_i,
$$

where $b_i$ is the learned assembly bias.

The LIF dynamics then use this total input.

---

# 12. Homeostatic threshold adaptation

The firing rate over a duration $T$ is:

$$
r_i
=
\frac{N_i^{\mathrm{spike}}}{T/1000}.
$$

The target firing rate is:

$$
r^*=6\text{ Hz}.
$$

The homeostatic update is:

$$
\Delta b_i
=
\eta_h(r_i-r^*).
$$

The offset is then clipped:

$$
b_i
\leftarrow
\operatorname{clip}
\left(
b_i+\Delta b_i,
-6,
12
\right).
$$

The default homeostatic learning rate is:

$$
\eta_h=0.02.
$$

---

# 13. Assembly reinforcement / consolidation

For an active CA3 excitatory assembly $A$, the code raises intrinsic excitability:

$$
b_i
\leftarrow
\operatorname{clip}
\left(
b_i+
\eta_A\cdot0.5\cdot M,
-2,4
\right),
\qquad i\in A.
$$

where:

$$
\eta_A=0.03.
$$

For co-active recurrent E→E synapses:

$$
w_{ij}
\leftarrow
\operatorname{clip}
\left(
w_{ij}+\eta_A M,
w_{\min},w_{\max}
\right).
$$

For active cue-to-assembly synapses:

$$
w_{ij}
\leftarrow
\operatorname{clip}
\left(
w_{ij}+0.5\eta_A M,
w_{\min},w_{\max}
\right).
$$

---

# 14. DG→CA3 bridge

🔴 − ~~The DG→CA3 bridge is the recall pathway.~~
🟢 + The bridge is an encoding/input pathway and is enabled by default through use_dg_bridge=True. The default cue/retrieval preparation sets include_dg=False; retrieval sends direct EC and modality inputs to CA3. The bridge uses namespaced dg inputs, sparse anchor connections, and configurable random fan-out. Bridge weight reinforcement is separately configurable (enable_dg_bridge_learning=True by default).

The default bridge parameters are fan-out 12, learning rate 0.02, gain 180, and random connection probability 0.008. These are implementation defaults, not evidence that the bridge improves retrieval quality.

# 15. Two-stage episodic encoding protocol

🟢 + Encoding has two phases, but its familiarity gate and cue schedule differ from the earlier notebook description.

### Stage 1: one-shot cue, no plasticity

The encoded input is prepared using the 10 ms encoder window. CA3 receives the full cue once with $M=0$; the simulated cue window is extended as needed to include encoded event times and delays. This phase records pre-activation but does not compare it against stored engram sets.

🔴 − ~~Familiarity is determined by Jaccard overlap or an absolute CA3-cell overlap threshold.~~
🟢 + is_familiar is M_base < 2, where M_base comes from the EC prediction-error/salience gate in Section 9.

### Stage 2: blank plasticity interval

After cue delivery, CA3 runs for 50 ms with no continued external cue. If STDP is enabled, $M=M_{\mathrm{base}}$; otherwise $M=0$. Assembly and DG-bridge reinforcement are separately controlled options.

🔴 − ~~The same cue is presented again during the plasticity interval, and familiar episodes are merged into an existing engram by overlap.~~
🟢 + Each encoding call appends a distinct CA3 engram identity. Similarity is a diagnostic; it does not merge episode identities.

### Optional replay

When consolidate=True, the implementation follows the plasticity interval with a 5 ms blank replay at $M=0$. This is a local replay step, not evidence of a biologically validated sharp-wave ripple mechanism.

# 16. Engram creation / update

🟢 + After CA3 activity is collected, the implementation appends the active set to the engram list and assigns the next engram ID. Two inputs may have overlapping active sets while retaining separate identities.

🔴 − ~~A familiar input unions its active cells into the best-matching stored engram.~~
🟢 + No Jaccard-based engram lookup or set-union merge occurs in encode_episode. When episode history is enabled, an EpisodeRecord links source fields, energy, neuromodulator, CA3/DG assemblies, optional spike traces, and temporal neighbors to that distinct ID.

# 17. CA1 readout

CA1 reconstructs encoder-space activity from CA3.

## 17.1 Rate vector

$$
r_{\mathrm{CA3},i}
=
\frac{N_i}{T/1000}.
$$

## 17.2 Linear projection

$$
r_{\mathrm{CA1}}
=
Wr_{\mathrm{CA3}}+b.
$$

The output is rectified:

$$
\hat{y}
=
\max(r_{\mathrm{CA1}},0).
$$

Thus CA1 behaves as a nonnegative linear readout.

## 17.3 Output partition

Without text, the implementation uses:

- SQL output: first 100 dimensions
- graph output: next 80 dimensions

With text, the final 100 dimensions are text-related.

Typical default CA1 dimension:

$$
220\quad(\text{without text}),
$$

$$
320\quad(\text{with text}).
$$

---

# 18. CA1 online associative learning

The target vector concatenates modality support vectors:

$$
y=
[y_{\mathrm{SQL}};y_{\mathrm{Graph}};y_{\mathrm{Text}}].
$$

Prediction:

$$
\hat{y}=Wr+b.
$$

Error:

$$
e=y-\hat{y}.
$$

The implementation uses normalized CA3 activity:

$$
\tilde{r}
=
\frac{r}
{\max(1,\|r\|_2)}.
$$

Weight update:

$$
W
\leftarrow
W+\eta\,e\tilde{r}^{\top}.
$$

Bias update:

$$
b
\leftarrow
b+\eta e.
$$

Weights and biases are clipped after the update.

---

# 19. Relation classification in CA1

The relation head uses a temporal feature vector.

The temporal feature vector contains:

1. normalized CA3 rate vector
2. neuron onset vector
3. early spike-time histogram
4. seven timing summary statistics
5. optional reconstructed graph features

## 19.1 Cosine similarity

For two feature vectors $a,b$:

$$
\operatorname{cos}(a,b)
=
\frac{a^\top b}
{\|a\|_2\|b\|_2+\epsilon}.
$$

## 19.2 Prototype update

For relation class $r$, prototype $p_r$ is blended toward the current feature vector $f$:

$$
p_r
\leftarrow
(1-\alpha)p_r+\alpha f.
$$

The implementation uses:

$$
\alpha=
\begin{cases}
1.0,&\text{first observation},\\
0.85,&\text{later observations}.
\end{cases}
$$

## 19.3 Linear relation head

Scores are:

$$
z=W_r f+b_r.
$$

With one-hot target $y$:

$$
e=y-z.
$$

Update:

$$
W_r
\leftarrow
W_r+\eta_r e
\left(
\frac{f}{\max(1,\|f\|_2)}
\right)^\top,
$$

$$
b_r\leftarrow b_r+\eta_r e.
$$

## 19.4 Confidence

The implementation converts relation scores into a normalized exponential confidence:

$$
p_k
=
\frac{\exp(z_k)}
{\sum_j \exp(z_j)}.
$$

The returned confidence is:

$$
\max_k p_k.
$$

---

# 20. Retrieval methodology

Retrieval uses $M=0$ and a read-only EC predictor path.

🟢 + The default route is:

$$
\text{partial cue}\rightarrow\text{modality encoders/EC}\rightarrow
\text{direct CA3 input}\rightarrow\text{blank recurrent completion}\rightarrow\text{CA1 readout}.
$$

🔴 − ~~Retrieval routes the cue through DG by default.~~
🟢 + Cue preparation excludes DG (include_dg=False). CA3 receives the encoded cue once, then runs the remaining requested duration with no external input. Optional reentrant readout can reinstate reconstructed cues for 0–4 additional iterations; each run uses $M=0$. Retrieval does not update the EC predictor state.

The API accepts SQL, graph, text, or partial combinations. It returns CA3 activity, CA1 SQL/graph/text reconstruction, relation prediction and confidence, and run diagnostics. Neural reconstruction is approximate; exact source values come from retained provenance/history or the authoritative source store.

# 21. Pattern separation metric

The implementation evaluates a target-vs-impostor comparison using Jaccard overlap.

## Jaccard similarity

$$
J(A,B)
=
\frac{|A\cap B|}
{|A\cup B|}.
$$

For each target episode:

$$
J_{\mathrm{target}}
=
J(A_{\mathrm{retrieved}},E_{\mathrm{target}}).
$$

For all non-target episodes:

$$
J_{\mathrm{impostor},j}
=
J(A_{\mathrm{retrieved}},E_j).
$$

The strongest impostor is:

$$
J_{\mathrm{imp}}^{\max}
=
\max_j J_{\mathrm{impostor},j}.
$$

The separation margin is:

$$
\Delta_{\mathrm{sep}}
=
J_{\mathrm{target}}
-
J_{\mathrm{imp}}^{\max}.
$$

Top-1 separation is counted when:

$$
J_{\mathrm{target}}
\ge
J_{\mathrm{imp}}^{\max}.
$$

The reported false-retrieval rate for this metric is:

$$
\mathrm{FRR}
=
1-\mathrm{Top1Accuracy}.
$$

---

# 22. Temporal continuity metric

Adjacent episodes are compared separately from non-adjacent episodes.

Adjacent mean overlap:

$$
\bar{J}_{\mathrm{adj}}
=
\operatorname{mean}
\left(
J(E_t,E_{t-1}),
J(E_t,E_{t+1})
\right)
$$

over available adjacent pairs.

Non-adjacent mean overlap:

$$
\bar{J}_{\mathrm{nonadj}}
=
\operatorname{mean}
J(E_i,E_j)
$$

over pairs with:

$$
|i-j|>1.
$$

Continuity margin:

$$
\Delta_{\mathrm{cont}}
=
\bar{J}_{\mathrm{adj}}
-
\bar{J}_{\mathrm{nonadj}}.
$$

Link consistency is:

$$
\mathrm{LinkConsistency}
=
\frac{\#\text{consistent predecessor/successor links}}
{\#\text{stored episodes}}.
$$

---

# 23. Completion curve

A SQL cue is progressively reduced.

Default cue fractions:

$$
f\in\{0.2,0.4,0.6,0.8\}.
$$

For each fraction $f$, the implementation retrieves with a partial row and calculates:

$$
C(f)
=
\operatorname{mean}_{n}
J(A_{\mathrm{retrieved},n}(f),E_n).
$$

Mean completion is:

$$
\bar{C}
=
\frac{1}{|F|}
\sum_{f\in F}C(f).
$$

---

# 24. Interference / retention

For every stored episode, the memory retrieves the episode after later learning.

Per-episode retention:

$$
R_i
=
J(A_{\mathrm{retrieved},i},E_i).
$$

Mean retention:

$$
\bar{R}
=
\frac{1}{N}
\sum_{i=1}^N R_i.
$$

The implementation also reports:

- oldest retention
- newest retention
- full retention vector

---

# 25. Offline consolidation

The explicit consolidate method can replay each retained EpisodeRecord DG assembly through the DG→CA3 bridge when episode history and the bridge are enabled. It defaults to one replay pass and a 5 ms replay duration. If no eligible records exist, it reports zero replay events. The optional spontaneous mode runs a noise-driven CA3 probe without episode-record cues; the implementation labels it as a probe and does not validate it as a biological replay event.

🔴 − ~~Every stored DG assembly is always replayed, and the resulting activity establishes sharp-wave ripple consolidation.~~
🟢 + Record replay mode, number of passes, duration, whether episode-record cues were used, and the exact configuration. The optional per-episode 5 ms blank replay during encode_episode is distinct from this explicit offline method.

The notebook experiment values below are historical for the recorded notebook configuration:

$$
\text{replay passes}=2,\qquad
T_{\mathrm{replay}}=5\text{ ms}.
$$

For the 12 stored episodes in that run, 24 replay events were reported. This is not a result for the current source unless the source revision and run manifest match.

# 26. Modality dropout evaluation

The implementation tests all available modality subsets.

For a modality subset $S$, the score is the mean completion / overlap metric for that subset.

The experiment reports:

$$
S_{\max}
=
\max_S \operatorname{score}(S),
$$

$$
S_{\min}
=
\min_S \operatorname{score}(S),
$$

and

$$
\bar{S}
=
\operatorname{mean}_S \operatorname{score}(S).
$$

---

# 27. Exactness and provenance

The system separately supports exact stored lookup.

A stored episode contains:

$$
\{
\text{episode\_id},
\text{engram\_id},
\text{timestamp},
\text{SQL row},
\text{graph edge},
\text{text},
E,
M,
\text{familiarity},
A_{\mathrm{CA3}},
A_{\mathrm{DG}},
\text{spike traces},
\text{predecessor},
\text{successor}
\}.
$$

This enables exact value recovery and provenance inspection in addition to neural reconstruction.

---

# 28. Episode provenance table schema

| Field | Meaning |
|---|---|
| `episode_id` | Sequential episode identifier |
| `engram_id` | Associated persistent CA3 engram |
| `timestamp` | Episode time |
| `sql_row` | Structured source record |
| `graph_edge` | Source graph relation |
| `text` | Optional textual context |
| `energy` | EC multimodal energy |
| `neuromodulator` | $M$ |
| `familiar` | Novel/familiar decision |
| `ca3_assembly` | Stored CA3 active set |
| `dg_assembly` | Stored DG active set |
| `ca3_spikes` | CA3 spike trains |
| `sql_spikes` | SQL encoder spikes |
| `graph_spikes` | Graph encoder spikes |
| `text_spikes` | Text encoder spikes |
| `predecessor_episode_id` | Previous temporal episode |
| `successor_episode_id` | Next temporal episode |

---

# 29. Notebook demonstration results — v3-style multimodal retrieval

🔴 − ~~The following notebook figures describe the current implementation’s benchmark performance.~~ 🟢 + The following are historical notebook outputs for the notebook revisions and seeds recorded in this section. They are not current-source benchmark claims unless an artifact manifest confirms the exact source revision.

## Experiment setup

The notebook creates:

$$
\texttt{MultiModalMemory(use\_text=True, seed=42)}
$$

with pretrained text encoding enabled.

The episode:

- age = 30
- salary = 85000
- city = NYC
- role = Engineer
- dept = AI
- graph edge = `(0, WORKS_AT, 1)`
- text = “Alice works at Google”

is encoded five times.

A partial SQL cue contains only:

- age = 30
- salary = 85000

## Result table

| Metric | Value |
|---|---:|
| Stored CA3 assembly size | 5 |
| Retrieved CA3 size from partial cue | 7 |
| Control CA3 size | 6 |
| Source node accuracy | 0.20 |
| Target node accuracy | 0.40 |
| Source node classification | 0.00 |
| Target node classification | 0.00 |
| Relation accuracy | 1.00 |
| Edge accuracy | 0.00 |
| Temporal-delay accuracy | 1.00 |
| Structure accuracy | 0.5333 |
| CA3 active percentage of 240 excitatory neurons | 2.9167% |
| Graph reconstruction top overlap | 0.00 |
| Relation prediction | `WORKS_AT` |
| Relation confidence | 0.7109 |

## Completion curve

| SQL cue fraction | Mean Jaccard |
|---:|---:|
| 0.20 | 0.6000 |
| 0.40 | 0.6857 |
| 0.60 | 0.8000 |
| 0.80 | 0.6857 |

Mean completion:

$$
\bar{C}=0.692857.
$$

## Exact lookup

The notebook recovered:

| Field | Value |
|---|---|
| age | 30 |
| city | NYC |
| dept | AI |
| role | Engineer |
| salary | 85000 |

## Episode provenance

| Field | Value |
|---|---|
| CA3 assembly size | 5 |
| DG assembly size | 24 |
| Energy | 930000 |
| Engram ID | 0 |
| Episode ID | 4 |
| Familiar | True |
| Graph edge | `(0, WORKS_AT, 1)` |
| Neuromodulator | 1 |
| Predecessor episode | 3 |
| Successor episode | None |
| Timestamp | 4.0 |

Text-only relation retrieval also predicted:

$$
\texttt{WORKS\_AT}
$$

with confidence approximately:

$$
0.7111.
$$

---

# 30. v4 — episodic sequence and temporal provenance

The notebook stores four sequential episodes:

| Episode | Time | Previous | Next | Text |
|---:|---:|---:|---:|---|
| 5 | 0.0 | 4 | 6 | Alice joins Google |
| 6 | 1.0 | 5 | 7 | Alice becomes manager |
| 7 | 2.0 | 6 | 8 | Alice moves to Microsoft |
| 8 | 3.0 | 7 | — | Alice becomes CTO |

The notebook explicitly demonstrates predecessor retrieval:

**Current:** Alice becomes CTO

**Previous:** Alice moves to Microsoft

---

# 31. v5 — continual memory experiment

A second memory instance uses:

$$
\texttt{use\_text=False},\quad seed=7.
$$

There are six semantic episodes, each encoded twice, giving:

$$
N=12
$$

stored episode records.

## Retention before consolidation

$$
\bar{R}=0.7355769.
$$

Oldest retention:

$$
0.3333333.
$$

Newest retention:

$$
1.0.
$$

## Retention after consolidation

The reported result is unchanged:

$$
\bar{R}=0.7355769.
$$

This is an important empirical observation from the current implementation: in this particular run, the replay pass did not change the reported retention metric.

## Consolidation

| Parameter | Value |
|---|---:|
| Replay duration | 5 ms |
| Replay passes | 2 |
| Replayed episodes/events | 24 |

## Completion after consolidation

| Cue fraction | Mean Jaccard |
|---:|---:|
| 0.20 | 0.73485 |
| 0.40 | 0.73752 |
| 0.60 | 0.74733 |
| 0.80 | 0.74733 |

Mean:

$$
\bar{C}=0.7417565.
$$

---

# 32. v5 separation results

| Metric | Value |
|---|---:|
| Target overlap mean | 0.73558 |
| Best impostor overlap mean | 0.97436 |
| Separation margin mean | -0.23878 |
| Top-1 separation accuracy | 0.16667 |
| False-retrieval rate | 0.83333 |
| Mean pairwise assembly overlap | 0.72465 |
| Max pairwise assembly overlap | 1.00000 |
| Number of records | 12 |

Interpretation from the raw implementation metrics: the current configuration shows **high interference / poor pattern separation** in this experiment because impostor overlap is greater than target overlap on average.

---

# 33. v5 continuity results

| Metric | Value |
|---|---:|
| Adjacent overlap mean | 0.91270 |
| Non-adjacent overlap mean | 0.68704 |
| Continuity margin | 0.22566 |
| Link consistency | 0.91667 |

Thus the observed continuity margin is positive:

$$
\Delta_{\mathrm{cont}}
=
0.9126951-0.6870386
=
0.2256566.
$$

---

# 34. Modality dropout result

For the same `mem2` continual-memory experiment:

| Modality subset | Score |
|---|---:|
| Graph | 0.61261 |
| SQL | 0.72550 |
| SQL + Graph | 0.73558 |

Summary:

| Metric | Value |
|---|---:|
| Best subset | SQL + Graph |
| Best score | 0.73558 |
| Worst subset | Graph |
| Worst score | 0.61261 |
| Mean score | 0.69123 |

---

# 35. False-retrieval result

The notebook reports:

| Metric | Value |
|---|---:|
| False retrieval count | 12 |
| False retrieval rate | 1.00000 |
| Mean best-impostor overlap | 0.97436 |
| Mean margin | -0.23878 |
| Mean target overlap | 0.73558 |
| Number of records | 12 |

This is a stricter false-retrieval criterion than the simpler separation top-1 metric, and the two reported values should not be conflated.

---

# 36. Exact lookup and provenance for first continual-memory episode

## Exact lookup

| Field | Value |
|---|---|
| age | 28 |
| city | SF |
| dept | Core |
| role | Engineer |
| salary | 70000 |

## Provenance

| Field | Value |
|---|---|
| CA3 assembly size | 4 |
| DG assembly size | 24 |
| Energy | 670000 |
| Engram ID | 0 |
| Episode ID | 0 |
| Familiar | False |
| Graph edge | `(0, WORKS_AT, 1)` |
| Neuromodulator | 2 |
| Predecessor | None |
| Successor | 1 |
| Timestamp | 0.0 |

---

# 37. v6 micro-benchmark table

The notebook evaluates four configurations.

| Config | Text | CA3 exc. | Consolidation | Mean completion | Mean retention | Separation margin | Separation top-1 | False retrieval | Dropout mean | Best dropout subset | Continuity margin | Link consistency | Final CA3 assembly |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| A | Yes | 240 | Yes | 0.52173 | 0.93333 | 0.04444 | 0.66667 | 0.33333 | 0.59359 | SQL+Graph+Text | 0.15000 | 0.66667 | 6 |
| B | No | 240 | Yes | 0.58590 | 0.74643 | 0.08717 | 0.33333 | 0.66667 | 0.62050 | SQL | 0.09206 | 0.66667 | 9 |
| C | Yes | 480 | Yes | 0.36254 | 0.77778 | -0.03175 | 0.33333 | 0.66667 | 0.48997 | SQL+Graph+Text | 0.22857 | 0.66667 | 7 |
| D | Yes | 240 | No | 0.52173 | 0.93333 | 0.04444 | 0.66667 | 0.33333 | 0.59359 | SQL+Graph+Text | 0.15000 | 0.66667 | 6 |

Additional recorded values:

| Config | DG→CA3 bridge weight delta | Homeostatic offset mean |
|---|---:|---:|
| A | 0.01414 | -0.32833 |
| B | 0.02147 | -0.32333 |
| C | 0.00991 | -0.34583 |
| D | 0.01414 | -0.32833 |

---

# 38. Main algorithmic pipeline in compact mathematical form

For structured input $q$, graph input $g$, and optional text $z$:

### Modality encoding and EC prediction

$$
s_q=\mathcal{E}_{\mathrm{SQL}}(q),\quad
s_g=\mathcal{E}_{\mathrm{graph}}(g),\quad
s_z=\mathcal{E}_{\mathrm{text}}(z),
$$

$$
x=[\mathcal{R}(s_q);\mathcal{R}(s_g);\mathcal{R}(s_z)],
\qquad E=\|x\|_2^2.
$$

The first normalized prediction error is $e=\|x\|/(1+\|x\|)$. Later:

$$
e=
\frac{\|x-\hat{x}\|_2}{\|x\|_2+\|\hat{x}\|_2+10^{-6}},
\qquad
\hat{x}_{t+1}=0.85\hat{x}_t+0.15x_t.
$$

### Plasticity gate

🔴 − ~~Support novelty and energy z-score contribute to the active score.~~
🟢 + With optional salience $s$:

$$
S=0.90\operatorname{clip}(e,0,1)+0.10\operatorname{clip}(s,0,1),
\qquad
M=\begin{cases}2,&S\ge0.5,\\1,&S<0.5.\end{cases}
$$

Energy and its running z-score are diagnostics only.

### DG separation and online update

$$
\hat{x}=\frac{x}{\|x\|_2+10^{-9}},\quad
h=W\hat{x},\quad
A_{\mathrm{DG}}=\operatorname{TopK}(\mathcal{I}(\max(h,0))-q,24).
$$

Active DG prototypes receive the tangent-direction update in Section 10.2.

### Encoding, engram identity, and retrieval

🟢 + Encoding presents the cue once with $M=0$, then runs a blank 50 ms plasticity interval with the EC-selected $M$, optionally followed by 5 ms blank replay. Every call appends a distinct engram ID.

🔴 − ~~Retrieval uses the DG bridge and engram-overlap match to select/merge a stored assembly.~~
🟢 + Default retrieval bypasses DG, presents a partial cue once, runs blank CA3 completion with $M=0$, and applies numerical CA1 reconstruction. Optional reentrant readout runs 0–4 additional cue reinstatements without learning.

# 39. Research-methodology summary

The implemented methodology can be organized into the following research stages:

1. **Multimodal sparse encoding**
   - structured population-rate and sparse categorical coding
   - graph role codes and relation timing
   - optional semantic text encoding with fallback
   - temporal spike phases

2. **Convergent EC representation**
   - spike-rate conversion and modality concatenation
   - energy diagnostics
   - running prediction and normalized prediction error
   - prediction-error/salience plasticity gate

🔴 − ~~Support novelty and energy z-score drive neuromodulation.~~
🟢 + The active gate selects $M=1$ or $M=2$; no ACh signal or novelty-triggered threshold shift is implemented.

3. **Pattern separation**
   - normalized DG input
   - projection, lateral inhibition, winner adaptation, and top-$k$
   - online tangent-prototype updates
   - optional unseen-unit recruitment

4. **CA3 recurrent dynamics**
   - excitatory/inhibitory populations
   - delayed finite-rise synapses
   - default eligibility-trace STDP
   - homeostasis and optional assembly reinforcement

5. **Readout and episode history**
   - numerical CA1 reconstruction and relation head
   - distinct engram IDs per encoding call
   - optional source provenance, spike traces, and temporal links
   - exact history lookup remains distinct from neural reconstruction

6. **Evaluation**
   - completion, retention, separation, false retrieval, dropout, continuity, graph reconstruction, relation classification, and provenance checks

🟢 + These are implemented mechanisms and available evaluation pathways; the historical results below do not establish that every pathway improves performance.

# 40. Paper-ready table: default hyperparameters

| Category | Parameter | Value |
|---|---|---:|
| Simulation | $\Delta t$ | 0.1 ms |
| Simulation | Encoding duration | 10 ms |
| Encoding | SQL neurons | 100 |
| Encoding | Graph neurons | 80 |
| Encoding | Text neurons | 100 |
| Text | Sparsity | 5% |
| Text | Gamma cycle | 25 ms |
| Text | Semantic dimension | 48 |
| EC | History window / predictor rate | 10 / 0.15 |
| EC | Novelty gate | 0.90 prediction error + 0.10 salience; M threshold 0.5 |
| DG | Output dimension | 1200 |
| DG | Target sparsity | 2% |
| DG | Dictionary update | Online prototype/tangent update; configured in class |
| DG | Recruitment | Off by default; optional unseen-unit recruitment |
| CA3 | Excitatory neurons | 240 |
| CA3 | Inhibitory neurons | 60 |
| CA3 | Homeostatic target rate | 6 Hz |
| CA3 | Homeostatic learning rate | 0.02 |
| CA3 | Assembly learning rate | 0.03 |
| STDP | $A_+$ | 0.5 |
| STDP | $A_-$ | 0.48 |
| STDP | Eligibility trace constants | 20 ms pre / 20 ms post |
| STDP | Pairwise fallback constants | 12 ms (opt-in only) |
| STDP | Neuromodulation | 0 / 1 / 2 |
| CA1 | Train epochs | 12 |
| CA1 | Readout LR | 0.03 |
| CA1 | Relation LR | 0.05 |
| CA1 | Relation bins | 12 |
| Consolidation | Replay duration | 5 ms |
| Consolidation | Default replay passes | 1 |
| Retrieval | Standard duration | 50 ms |

---

# 41. Important source-derived implementation notes

## 41.1 Literal LaTeX status

The uploaded source is primarily executable Python plus notebook prose. It does **not** contain a full pre-written LaTeX methodology section.

Therefore, this document converts the mathematical operations that are actually implemented into publication-style LaTeX.

## 41.2 EC dimension naming

The `EntorhinalCortex` class contains a docstring describing it as “180 neurons,” while its instantiated dimension is:

$$
180\quad\text{without text},
$$

and

$$
280\quad\text{with text}.
$$

The actual system initialization uses:

$$
n_{\mathrm{SQL}}=100,\quad
n_{\mathrm{graph}}=80,\quad
n_{\mathrm{text}}=100.
$$

## 41.3 DG dimension

The DG class default constructor shown in isolation uses 900 neurons, but the complete `MultiModalMemory` system configures:

$$
\text{DG output dimension}=1200,
$$

with 2% target sparsity, yielding approximately 24 active DG neurons.


## 41.4 Current defaults and optional switches

🟢 + The complete-system defaults also include an enabled learned DG dictionary, enabled DG bridge and bridge learning, enabled STDP and assembly reinforcement, retained episode history and spike traces, disabled DG recruitment, disabled conductance synapses, disabled learned text sparse coding, disabled theta gating/oscillator, disabled temporal context, and disabled delay learning. These switches are independent; a paper or experiment report should record the active configuration.

## 41.5 Preview-safe math delimiters

🟢 + Display mathematics in this file uses $$ ... $$ and inline mathematics uses $ ... $ so common Markdown math previews recognize the delimiters. The delimiters were checked for balance after conversion. Rendering still depends on the preview supporting KaTeX/MathJax.

## 41.6 Evidence boundary

🟢 + Sections 29–37 retain notebook-specific historical results. The extraction does not assert that they match the current code. A current performance claim requires a run manifest tying the output to the current source revision, configuration, seed, and benchmark inputs.

---

# 42. Suggested paper section mapping

A research manuscript based directly on this implementation can map the extracted material as:

### 3. Method
3.1 Problem formulation
3.2 Multimodal spike encoders
3.3 Entorhinal multimodal convergence
3.4 Prediction-error plasticity gate
3.5 DG sparse pattern separation
3.6 CA3 recurrent attractor memory
3.7 STDP and homeostasis
3.8 CA1 reconstruction and relation decoding
3.9 Episodic storage and provenance
3.10 Continual consolidation and replay

### 4. Experimental Protocol
4.1 Partial-cue retrieval
4.2 Modality dropout
4.3 Completion curves
4.4 Pattern separation
4.5 Temporal continuity
4.6 Interference / retention
4.7 False retrieval
4.8 Micro-benchmarks

### 5. Results
🟢 + The benchmark and continual-memory tables below are historical notebook outputs. Attribute them only to their recorded notebook revision, configuration, and seed.

---

# 43. Source-to-math traceability

The equations in this extraction correspond to implemented operations including:

- LIF Euler dynamics
- spike threshold/reset/refractory logic
- peak-normalized bi-exponential synaptic kernel
- arrival-time eligibility-trace STDP (pairwise fallback optional)
- Gaussian population coding
- salary log-tail coding
- graph temporal delay coding
- phase-of-firing text coding
- EC rate conversion and energy
- prediction-error/salience novelty gate
- DG projection, lateral inhibition, winner adaptation, and top-k
- DG online tangent-prototype update
- CA3 homeostasis
- assembly reinforcement
- CA1 linear readout
- CA1 associative update
- cosine relation features
- relation classifier update
- Jaccard overlap as an evaluation metric (not a familiarity gate)
- separation margin
- continuity margin
- completion curve
- retention / interference
- replay consolidation
