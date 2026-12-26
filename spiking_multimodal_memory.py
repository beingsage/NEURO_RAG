"""
Polychronous Multi-Modal Spiking Memory
Unified implementation fixing all prototype gaps.
"""

import numpy as np
from typing import Dict, List, Tuple, Set, Optional, Any, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from collections import defaultdict
from itertools import combinations
from bisect import bisect_right
import hashlib
import random
import re
import math

from tools.cue_protocols import partial_mapping_cue

# =============================================================================
# 1. NEURAL PRIMITIVES
# =============================================================================


def _spike_value(value: Any) -> float:
    """Best-effort conversion from spike list / scalar / array to a count."""
    if value is None:
        return 0.0
    if isinstance(value, (list, tuple, set)):
        return float(len(value))
    if isinstance(value, np.ndarray):
        return float(np.sum(value))
    return float(value)


class SparseCodebook:
    """Deterministic sparse code allocator with collision-aware fallbacks."""

    def __init__(self, size: int, active_k: int, seed: int = 0,
                 max_attempts: int = 256, oov_label: str = "__OOV__"):
        self.size = size
        self.active_k = max(1, min(active_k, size))
        self.seed = seed
        self.max_attempts = max_attempts
        self.oov_label = oov_label
        self.label_to_code: Dict[str, Tuple[int, ...]] = {}
        self.code_to_label: Dict[Tuple[int, ...], str] = {}
        self.collision_count = 0
        self._oov_code = tuple(range(self.active_k))

    def _candidate_code(self, label: str, attempt: int) -> Tuple[int, ...]:
        payload = f"{self.seed}|{label}|{attempt}"
        digest = hashlib.sha256(payload.encode()).hexdigest()
        rng = random.Random(int(digest[:16], 16))
        return tuple(sorted(rng.sample(range(self.size), self.active_k)))

    def assign(self, label: Optional[str]) -> Set[int]:
        key = self.oov_label if label is None or str(label).strip() == "" else str(label)
        if key in self.label_to_code:
            return set(self.label_to_code[key])

        for attempt in range(self.max_attempts):
            code = self._candidate_code(key, attempt)
            if code not in self.code_to_label:
                self.label_to_code[key] = code
                self.code_to_label[code] = key
                return set(code)

        self.collision_count += 1
        self.label_to_code[key] = self._oov_code
        self.code_to_label.setdefault(self._oov_code, self.oov_label)
        return set(self._oov_code)

    def decode(self, counts: np.ndarray, min_score: float = 1.0) -> str:
        if not self.label_to_code:
            return self.oov_label

        best_label = self.oov_label
        best_score = -np.inf
        for label, code in self.label_to_code.items():
            if label == self.oov_label:
                continue
            score = float(np.sum(counts[list(code)]))
            if score > best_score:
                best_score = score
                best_label = label
        if best_score < min_score:
            return self.oov_label
        return best_label


@dataclass
class EpisodeRecord:
    """Stored episode metadata for replay, consolidation, and temporal queries."""

    episode_id: int
    engram_id: Optional[int]
    timestamp: float
    sql_row: Dict[str, Any]
    graph_edge: Tuple[int, str, int]
    text: Optional[str]
    energy: float
    neuromodulator: float
    familiar: bool
    ca3_assembly: Set[int] = field(default_factory=set)
    dg_assembly: Set[int] = field(default_factory=set)
    ca3_spikes: Dict[int, List[float]] = field(default_factory=dict)
    sql_spikes: Dict[int, List[float]] = field(default_factory=dict)
    graph_spikes: Dict[int, List[float]] = field(default_factory=dict)
    text_spikes: Dict[int, List[float]] = field(default_factory=dict)
    predecessor_episode_id: Optional[int] = None
    successor_episode_id: Optional[int] = None
    temporal_context_before: Optional[np.ndarray] = None
    temporal_context_after: Optional[np.ndarray] = None

@dataclass
class LIFNeuron:
    """Adaptive point LIF neuron with a simple after-spike current."""
    nid: int
    tau_m: float = 20.0      # ms
    v_rest: float = -70.0    # mV
    v_thresh: float = -55.0  # mV
    v_reset: float = -75.0   # mV
    tau_ref: float = 2.0     # ms
    dt: float = 0.1          # ms
    tau_adapt: float = 100.0 # ms
    adaptation_increment: float = 0.0
    
    def __post_init__(self):
        self.v = self.v_rest
        self.refractory_until = -1.0
        self.spike_times: List[float] = []
        self._last_I = 0.0
        self.homeostatic_offset = 0.0
        self.adaptation = 0.0
        
    def step(self, t: float, I_syn: float, adaptation_scale: float = 1.0) -> bool:
        """Euler step. Returns True if spike emitted."""
        if t < self.refractory_until:
            self.v = self.v_reset
            return False
        
        self.adaptation *= math.exp(-self.dt / max(self.tau_adapt, self.dt))
        dv = (-(self.v - self.v_rest) + I_syn - self.adaptation) / self.tau_m * self.dt
        self.v += dv
        
        if self.v >= self.v_thresh + self.homeostatic_offset:
            self.v = self.v_reset
            self.refractory_until = t + self.tau_ref
            self.adaptation += self.adaptation_increment * max(0.0, float(adaptation_scale))
            self.spike_times.append(t)
            return True
        return False
    
    def reset(self):
        self.v = self.v_rest
        self.refractory_until = -1.0
        self.spike_times.clear()
        self.adaptation = 0.0


# =============================================================================
# 2. SYNAPSE MODEL
# =============================================================================

class DelayedSynapse:
    """Delayed synapse with rise/decay state and eligibility-trace STDP."""
    
    def __init__(self, pre: str, post: int, weight: float, delay: float,
                 tau_syn: float = 3.0, w_max: float = 10.0, w_min: float = 0.0,
                 gain: float = 1.0, tau_rise: float = 0.8,
                 use_eligibility_traces: bool = True,
                 learnable_delay: bool = False, delay_learning_rate: float = 0.002,
                 target_pre_lead_ms: float = 2.0,
                 delay_min: float = 0.0, delay_max: float = 20.0,
                 conductance_based: bool = False,
                 excitatory_reversal_mv: float = 0.0,
                 inhibitory_reversal_mv: float = -80.0,
                 reference_voltage_mv: float = -70.0):
        self.pre = pre           # Pre-synaptic neuron ID (string for input, int for recurrent)
        self.post = post         # Post-synaptic neuron index
        self.dale_sign = 1 if weight >= 0 else -1
        self.w_max = float(w_max)
        self.w_min = float(w_min)
        if self.dale_sign < 0:
            # Preserve negative inhibitory weights through plasticity.  The
            # historical non-negative default bounds silently clipped iSTDP
            # updates to zero and could erase inhibition.
            self.w_min = min(self.w_min, float(weight), -abs(self.w_max))
            self.w_max = min(self.w_max, 0.0)
        self.weight_update_count = 0
        self._w = float(np.clip(weight, self.w_min, self.w_max))
        self.delay = delay       # ms
        self.learnable_delay = bool(learnable_delay)
        self.delay_learning_rate = max(0.0, float(delay_learning_rate))
        self.target_pre_lead_ms = max(0.0, float(target_pre_lead_ms))
        self.delay_min = float(delay_min)
        self.delay_max = max(self.delay_min, float(delay_max))
        self.initial_delay = float(delay)
        self.delay_update_count = 0
        self.tau_rise = max(float(tau_rise), 1e-3)
        # A difference-of-exponentials PSC requires a slower decay than rise.
        self.tau_syn = max(float(tau_syn), self.tau_rise + 1e-3)
        peak_time = (
            self.tau_rise * self.tau_syn
            / (self.tau_syn - self.tau_rise)
            * float(np.log(self.tau_syn / self.tau_rise))
        )
        peak_value = (
            math.exp(-peak_time / self.tau_syn)
            - math.exp(-peak_time / self.tau_rise)
        )
        self._kernel_scale = 1.0 / max(peak_value, 1e-12)
        self.gain = gain
        self.conductance_based = bool(conductance_based)
        self.excitatory_reversal_mv = float(excitatory_reversal_mv)
        self.inhibitory_reversal_mv = float(inhibitory_reversal_mv)
        self.reference_voltage_mv = float(reference_voltage_mv)
        if not all(np.isfinite(value) for value in (
            self.excitatory_reversal_mv,
            self.inhibitory_reversal_mv,
            self.reference_voltage_mv,
        )):
            raise ValueError("synaptic reversal and reference voltages must be finite")
        
        # STDP parameters
        self.A_plus = 0.5
        self.A_minus = 0.48
        self.tau_plus = 12.0
        self.tau_minus = 12.0
        
        # Spike tracking for PSC
        self.pre_spike_times: List[float] = []
        self._arrival_times: List[float] = []
        self._arrival_gains: List[float] = []
        self._arrival_index = 0
        self._trace = 0.0
        self._rise_trace = 0.0
        self._last_current_t: Optional[float] = None
        self.use_eligibility_traces = bool(use_eligibility_traces)
        self.pre_trace = 0.0
        self.post_trace = 0.0
        self.tau_pre = 20.0
        self.tau_post = 20.0
        self._last_trace_t: Optional[float] = None
        self._arrival_stdp_index = 0

    @property
    def w(self) -> float:
        return self._w

    @w.setter
    def w(self, value: float) -> None:
        updated = float(value)
        if updated != self._w:
            self.weight_update_count += 1
        self._w = updated
        
    def current(self, t: float, membrane_voltage_mv: Optional[float] = None) -> float:
        """Compute a peak-normalized bi-exponential synaptic response in O(1).

        Each arrival increments equal decay and rise traces, so the current is
        zero at arrival and then follows the difference of their exponentials.
        The peak response is normalized to the signed synaptic event weight.
        In optional conductance mode, the event trace is nonnegative and the
        current also depends on the postsynaptic driving force.
        """
        if self._last_current_t is None:
            self._last_current_t = t

        dt = t - self._last_current_t
        if dt > 0:
            self._trace *= math.exp(-dt / self.tau_syn)
            self._rise_trace *= math.exp(-dt / self.tau_rise)
            self._last_current_t = t

        while self._arrival_index < len(self._arrival_times) and self._arrival_times[self._arrival_index] <= t:
            event_gain = self._arrival_gains[self._arrival_index]
            event_weight = abs(self.w) if self.conductance_based else self.w
            self._rise_trace += event_weight * event_gain
            self._trace += event_weight * event_gain
            self._arrival_index += 1

        # Difference-of-exponentials gives the PSC a finite rise time while
        # preserving the inexpensive event-driven state representation.
        response = self.gain * self._kernel_scale * (self._trace - self._rise_trace)
        if not self.conductance_based:
            return response
        reversal = (
            self.excitatory_reversal_mv if self.dale_sign > 0
            else self.inhibitory_reversal_mv
        )
        voltage = (
            self.reference_voltage_mv if membrane_voltage_mv is None
            else float(membrane_voltage_mv)
        )
        reference_drive = max(abs(reversal - self.reference_voltage_mv), 1.0)
        return float(response * (reversal - voltage) / reference_drive)

    def _decay_eligibility(self, t: float) -> None:
        if self._last_trace_t is None:
            self._last_trace_t = t
            return
        dt = max(0.0, t - self._last_trace_t)
        self.pre_trace *= math.exp(-dt / self.tau_pre)
        self.post_trace *= math.exp(-dt / self.tau_post)
        self._last_trace_t = max(self._last_trace_t, t)

    def _advance_eligibility(self, t: float, M: float = 1.0) -> None:
        """Advance trace plasticity at delayed presynaptic arrival times.

        Eligibility changes at presynaptic arrival time, so axonal delay is
        part of the plasticity window. Process arrivals in temporal order so a
        postsynaptic trace can depress a later arriving input, and an arriving
        input can potentiate a later postsynaptic spike.
        """
        while (self._arrival_stdp_index < len(self._arrival_times)
               and self._arrival_times[self._arrival_stdp_index] <= t):
            arrival_t = self._arrival_times[self._arrival_stdp_index]
            self._decay_eligibility(arrival_t)
            if M > 0.0 and self.w > 0.0:
                self.w = float(np.clip(
                    self.w - M * self.A_minus * self.post_trace,
                    self.w_min,
                    self.w_max,
                ))
            self.pre_trace += 1.0
            self._arrival_stdp_index += 1
        self._decay_eligibility(t)
    
    def add_spike(self, t: float, M: float = 1.0, gain: float = 1.0):
        self.pre_spike_times.append(t)
        # Inputs can have stochastic encoder times and learnable delays can
        # reorder future arrivals. Both current integration and eligibility
        # traces consume this list chronologically.
        arrival_time = float(t) + self.delay
        index = bisect_right(self._arrival_times, arrival_time)
        self._arrival_times.insert(index, arrival_time)
        self._arrival_gains.insert(index, max(0.0, float(gain)))
        
    def stdp_update(self, t_post: float, pre_spike_times: List[float], M: float):
        """
        STDP update when post-synaptic neuron fires.
        M: neuromodulatory gain (0=no plasticity, 1=normal, 2=boosted)
        """
        if M == 0 or self.w <= 0:
            return
        if self.use_eligibility_traces:
            self._advance_eligibility(t_post, M=M)
            self.w = float(np.clip(
                self.w + M * self.A_plus * self.pre_trace,
                self.w_min,
                self.w_max,
            ))
            self.post_trace += 1.0
            self._update_delay(t_post, self.pre_spike_times, M)
            return
        for t_pre in pre_spike_times:
            dt = t_post - (t_pre + self.delay)
            if dt >= 0:
                dw = M * self.A_plus * math.exp(-dt / self.tau_plus)
            else:
                dw = -M * self.A_minus * math.exp(dt / self.tau_minus)
            self.w = np.clip(self.w + dw, self.w_min, self.w_max)
        self._update_delay(t_post, pre_spike_times, M)

    def _update_delay(self, t_post: float, pre_spike_times: Sequence[float], M: float) -> None:
        if not self.learnable_delay or M <= 0.0 or self.delay_learning_rate <= 0.0:
            return
        arrived = [float(t_pre) + self.delay for t_pre in pre_spike_times
                   if float(t_pre) + self.delay <= t_post]
        if not arrived:
            return
        latest_arrival = max(arrived)
        observed_lead = float(t_post - latest_arrival)
        self.delay = float(np.clip(
            self.delay + self.delay_learning_rate * (observed_lead - self.target_pre_lead_ms),
            self.delay_min,
            self.delay_max,
        ))
        self.delay_update_count += 1

    def inhibitory_homeostatic_update(self, post_rate_hz: float, target_rate_hz: float,
                                      M: float = 1.0, learning_rate: float = 0.002) -> None:
        """Rate-homeostatic iSTDP update for Dale-negative synapses."""
        if self.dale_sign >= 0 or M <= 0.0 or learning_rate <= 0.0:
            return
        target = max(float(target_rate_hz), 1e-3)
        rate_error = (float(post_rate_hz) - target) / target
        # Excess firing strengthens inhibition (more negative); underactivity
        # relaxes it toward zero while preserving Dale's law.
        self.w = float(np.clip(
            self.w - learning_rate * M * rate_error,
            self.w_min,
            self.w_max,
        ))
            
    def reset(self):
        self.pre_spike_times.clear()
        self._arrival_times.clear()
        self._arrival_gains.clear()
        self._arrival_index = 0
        self._trace = 0.0
        self._rise_trace = 0.0
        self._last_current_t = None
        self.pre_trace = 0.0
        self.post_trace = 0.0
        self._last_trace_t = None
        self._arrival_stdp_index = 0

    def is_quiet(self, t: float, threshold: float = 1e-5) -> bool:
        """Return whether this event-driven synapse can leave the active set."""
        decay_bound = abs(self.gain * self._kernel_scale * self._trace)
        rise_bound = abs(self.gain * self._kernel_scale * self._rise_trace)
        return (
            self._arrival_index >= len(self._arrival_times)
            and decay_bound < threshold
            and rise_bound < threshold
        )


# =============================================================================
# 3. MODALITY ENCODERS
# =============================================================================

class SQLEncoder:
    """100 neurons: 5 fields × 20 population code."""
    
    FIELDS = ['age', 'salary', 'city', 'role', 'dept']
    N_PER_FIELD = 20
    TOTAL = 100
    SALARY_CODE_BITS = 10
    SALARY_CODE_MIN = 1e5
    SALARY_CODE_MAX = 1e10
    SALARY_RELATIVE_ERROR_TOLERANCE = 0.02
    
    def __init__(self, duration: float = 10.0, dt: float = 0.1, seed: int = 0,
                 categorical_active_k: int = 3):
        self.duration = duration
        self.dt = dt
        self.seed = seed
        self.categorical_active_k = max(2, min(categorical_active_k, self.N_PER_FIELD))
        salary_low_centers = np.linspace(0.0, 1e5, 10)
        salary_high_centers = np.linspace(np.log1p(1e5), np.log1p(1e10), 10)
        self.numeric_profiles = {
            'age': {
                'centers': np.linspace(20, 80, self.N_PER_FIELD),
                'sigma': 8.0,
                'base_rate': 240.0,
                'transform': lambda value: float(value),
                'inverse': lambda value: float(value),
                'clip': (0.0, 120.0),
            },
            # Salary uses a two-band code: a dense low-range band for common
            # enterprise values and a log-scale tail band for outliers.
            'salary': {
                'bands': [
                    {
                        'name': 'low',
                        'start': 0,
                        'centers': salary_low_centers,
                        'sigma': 15000.0,
                        'base_rate': 280.0,
                        'transform': lambda value: float(np.clip(float(value), 0.0, 1e6)),
                        'inverse': lambda value: float(value),
                    },
                    {
                        'name': 'high',
                        'start': 10,
                        'centers': salary_high_centers,
                        'sigma': 0.9,
                        'base_rate': 220.0,
                        'transform': lambda value: float(np.log1p(max(float(value), 0.0))),
                        'inverse': lambda value: float(np.expm1(max(float(value), 0.0))),
                    },
                ],
                'clip': (0.0, 1e10),
            },
        }
        # Backward-compatible attributes used by some notebook cells and tests.
        self.centers = {
            'age': self.numeric_profiles['age']['centers'],
            'salary': np.concatenate([salary_low_centers, np.expm1(salary_high_centers)]),
        }
        self.sigma = {
            'age': self.numeric_profiles['age']['sigma'],
            'salary': 15000.0,
        }
        self._base_rate = {'age': 240.0, 'salary': 260.0}
        self._cat_codebooks: Dict[str, SparseCodebook] = {
            field: SparseCodebook(
                size=self.N_PER_FIELD,
                active_k=min(self.categorical_active_k, self.N_PER_FIELD),
                seed=self.seed + (idx + 1) * 7919,
            )
            for idx, field in enumerate(f for f in self.FIELDS if f not in self.numeric_profiles)
        }
        self._max_spikes_per_neuron = 5
    
    def _row_seed(self, row: Dict, field: str, trial_seed: int = 0) -> int:
        """Seed each field independently so masking other fields preserves its spikes."""
        value_field = field.split(":", 1)[0]
        payload = f"{self.seed}|{field}|{row[value_field]!r}|{int(trial_seed)}|{self.duration:.3f}"
        return int(hashlib.sha1(payload.encode()).hexdigest()[:8], 16)

    def _numeric_value(self, field: str, value: Any) -> float:
        profile = self.numeric_profiles[field]
        transformed = profile['transform'](value)
        low, high = profile['clip']
        if field == 'salary':
            transformed = float(np.clip(transformed, profile['transform'](low), profile['transform'](high)))
        else:
            transformed = float(np.clip(transformed, low, high))
        return transformed

    def _categorical_codebook(self, field: str) -> SparseCodebook:
        if field not in self._cat_codebooks:
            self._cat_codebooks[field] = SparseCodebook(
                size=self.N_PER_FIELD,
                active_k=min(self.categorical_active_k, self.N_PER_FIELD),
                seed=self.seed + (len(self._cat_codebooks) + 1) * 7919,
            )
        return self._cat_codebooks[field]
    
    def encode(self, row: Dict, trial_seed: int = 0) -> Dict[int, List[float]]:
        """Encode present fields; absent fields emit no spikes."""
        spikes = defaultdict(list)
        base = 0
        for field in self.FIELDS:
            if field not in row:
                base += self.N_PER_FIELD
                continue
            val = row[field]
            if field in self.numeric_profiles:
                if field == 'salary':
                    # Preserve a population-rate code for common salaries and
                    # use a deterministic log-quantized code above its range.
                    profile = self.numeric_profiles[field]
                    value_raw = float(val)
                    if value_raw > self.SALARY_CODE_MIN:
                        low_log = math.log1p(self.SALARY_CODE_MIN)
                        high_log = math.log1p(self.SALARY_CODE_MAX)
                        bounded_log = float(np.clip(
                            math.log1p(value_raw), low_log, high_log
                        ))
                        code = max(1, int(round(
                            (bounded_log - low_log)
                            / (high_log - low_log)
                            * ((1 << self.SALARY_CODE_BITS) - 1)
                        )))
                        for bit in range(self.SALARY_CODE_BITS):
                            if code & (1 << bit):
                                spikes[base + 10 + bit].append(0.0)
                        base += self.N_PER_FIELD
                        continue
                    for band in profile['bands']:
                        if band['name'] == 'high':
                            continue
                        rng = np.random.RandomState(
                            self._row_seed(row, f"{field}:{band['name']}", trial_seed)
                        )
                        encoded_value = band['transform'](value_raw)
                        for i, c in enumerate(band['centers']):
                            rate = band['base_rate'] * math.exp(-(encoded_value - c)**2 / (2 * band['sigma']**2))
                            expected_spikes = rate * self.duration / 1000.0
                            n_spikes = int(np.clip(np.round(expected_spikes), 0, self._max_spikes_per_neuron))
                            if n_spikes > 0:
                                for _ in range(n_spikes):
                                    t = float(rng.uniform(0, self.duration))
                                    spikes[base + band['start'] + i].append(t)
                    base += self.N_PER_FIELD
                    continue
                # Numeric: population rate coding
                rng = np.random.RandomState(self._row_seed(row, field, trial_seed))
                profile = self.numeric_profiles[field]
                encoded_value = self._numeric_value(field, val)
                for i, c in enumerate(profile['centers']):
                    rate = profile['base_rate'] * math.exp(-(encoded_value - c)**2 / (2 * profile['sigma']**2))
                    expected_spikes = rate * self.duration / 1000.0
                    n_spikes = int(np.clip(np.round(expected_spikes), 0, self._max_spikes_per_neuron))
                    if n_spikes > 0:
                        for _ in range(n_spikes):
                            t = float(rng.uniform(0, self.duration))
                            spikes[base + i].append(t)
            else:
                # Categorical: learned sparse code with collision-aware fallback.
                codebook = self._categorical_codebook(field)
                for idx in codebook.assign(str(val)):
                    spikes[base + idx].append(0.0)
            base += self.N_PER_FIELD
        return dict(spikes)

    def encode_masked(
        self,
        row: Dict,
        observed_fields: Sequence[str],
        trial_seed: int = 0,
    ) -> Dict[int, List[float]]:
        """Encode the complete available row once, then delete unobserved fields."""
        unknown = set(observed_fields).difference(self.FIELDS)
        if unknown:
            raise ValueError(f"unknown SQL cue fields: {sorted(unknown)}")
        observed = set(observed_fields)
        full_spikes = self.encode(row, trial_seed=trial_seed)
        return {
            neuron: times
            for neuron, times in full_spikes.items()
            if self.FIELDS[neuron // self.N_PER_FIELD] in observed
        }
    
    def decode_numeric(self, spikes: Dict[int, List[float]], field: str) -> float:
        """Decode numeric field from spike counts."""
        if field not in self.numeric_profiles:
            return 0.0
        base = self.FIELDS.index(field) * self.N_PER_FIELD
        counts = np.zeros(self.N_PER_FIELD)
        for nid, times in spikes.items():
            if base <= nid < base + self.N_PER_FIELD:
                counts[nid - base] = _spike_value(times)
        if counts.sum() == 0:
            return 0.0
        if field == 'salary':
            binary_code = sum(
                (1 << bit)
                for bit in range(self.SALARY_CODE_BITS)
                if counts[10 + bit] > 0.0
            )
            if binary_code:
                low_log = math.log1p(self.SALARY_CODE_MIN)
                high_log = math.log1p(self.SALARY_CODE_MAX)
                log_value = low_log + (
                    binary_code / ((1 << self.SALARY_CODE_BITS) - 1)
                ) * (high_log - low_log)
                return float(np.expm1(log_value))
            profile = self.numeric_profiles[field]
            low_band = profile['bands'][0]
            low_counts = counts[:10]
            low_total = float(low_counts.sum())
            low_est = float(np.average(low_band['centers'], weights=low_counts + 1e-6)) if low_total > 0 else 0.0
            return low_est
        profile = self.numeric_profiles[field]
        transformed = float(np.average(profile['centers'], weights=counts + 1e-6))
        return float(profile['inverse'](transformed))
    
    def decode_category(self, spikes: Dict[int, List[float]], field: str) -> str:
        """Decode categorical field (best effort)."""
        base = self.FIELDS.index(field) * self.N_PER_FIELD
        counts = np.zeros(self.N_PER_FIELD)
        for nid, times in spikes.items():
            if base <= nid < base + self.N_PER_FIELD:
                counts[nid - base] = _spike_value(times)
        if counts.sum() == 0:
            return ""
        codebook = self._categorical_codebook(field)
        decoded = codebook.decode(counts, min_score=1.0 if counts.max() >= 1.0 else 0.5)
        return "" if decoded == codebook.oov_label else decoded

    def decode_row(self, support: Dict[int, Any]) -> Dict[str, Any]:
        """Reconstruct a best-effort SQL row from a support vector."""
        row: Dict[str, Any] = {}
        for field in self.FIELDS:
            if field in self.numeric_profiles:
                row[field] = self.decode_numeric(support, field)
            else:
                row[field] = self.decode_category(support, field)
        return row

    def decode_row_from_features(self, features: Dict[int, float]) -> Dict[str, Any]:
        """Decode a CA1 feature-rate vector without converting rates into fake spikes."""
        row: Dict[str, Any] = {}
        for field_index, field in enumerate(self.FIELDS):
            base = field_index * self.N_PER_FIELD
            weights = np.asarray(
                [max(0.0, float(features.get(base + index, 0.0)))
                 for index in range(self.N_PER_FIELD)],
                dtype=float,
            )
            total = float(weights.sum())
            if total <= 1e-12:
                row[field] = 0.0 if field in self.numeric_profiles else ""
            elif field in self.numeric_profiles:
                profile = self.numeric_profiles[field]
                if field == "salary":
                    low_weights = weights[:10]
                    high_weights = weights[10:10 + self.SALARY_CODE_BITS]
                    low_total = float(low_weights.sum())
                    bit_threshold = max(
                        0.5,
                        float(np.max(high_weights, initial=0.0)) * 0.5,
                    )
                    binary_code = sum(
                        (1 << bit)
                        for bit, value in enumerate(high_weights)
                        if float(value) >= bit_threshold
                    )
                    if binary_code:
                        low_log = math.log1p(self.SALARY_CODE_MIN)
                        high_log = math.log1p(self.SALARY_CODE_MAX)
                        log_value = low_log + (
                            binary_code / ((1 << self.SALARY_CODE_BITS) - 1)
                        ) * (high_log - low_log)
                        row[field] = float(np.expm1(log_value))
                    elif low_total > 0.0:
                        low_band = profile["bands"][0]
                        row[field] = float(np.average(
                            low_band["centers"], weights=low_weights + 1e-6
                        ))
                    else:
                        row[field] = 0.0
                else:
                    transformed = float(np.average(
                        profile["centers"], weights=weights + 1e-6
                    ))
                    row[field] = float(profile["inverse"](transformed))
            else:
                codebook = self._categorical_codebook(field)
                scored_labels = [
                    (
                        float(np.sum(weights[list(code)])),
                        label,
                    )
                    for label, code in codebook.label_to_code.items()
                    if label != codebook.oov_label
                ]
                row[field] = max(scored_labels)[1] if scored_labels else ""
        return row


class GraphEncoder:
    """Role-separated sparse graph codes with delay-coded relation events."""
    
    N_NODES = 4
    N_PER_NODE = 20
    K_ACTIVE = 5
    TOTAL = 80
    SOURCE_OFFSET = 0
    RELATION_OFFSET = 20
    TARGET_OFFSET = 40
    
    RELATION_DELAYS = {
        'WORKS_AT': 3.0,
        'FRIENDS_WITH': 7.0,
        'MANAGES': 5.0,
        'REPORTS_TO': 2.0,
    }
    
    def __init__(self, duration: float = 8.0, dt: float = 0.1, seed: int = 42):
        self.duration = duration
        self.dt = dt
        self.seed = int(seed)
        rng = np.random.RandomState(seed)
        # Fixed random binary codes for each node
        self.node_codes: Dict[Any, Set[int]] = {}
        for node in range(self.N_NODES):
            code = tuple(sorted(int(value) for value in rng.choice(
                self.N_PER_NODE, self.K_ACTIVE, replace=False
            )))
            while code in {tuple(sorted(existing)) for existing in self.node_codes.values()}:
                code = tuple(sorted(int(value) for value in rng.choice(
                    self.N_PER_NODE, self.K_ACTIVE, replace=False
                )))
            self.node_codes[node] = set(code)
        self._node_code_owners = {tuple(sorted(code)): node for node, code in self.node_codes.items()}
        self.relation_codes: Dict[str, Set[int]] = {}
        for relation in self.RELATION_DELAYS:
            code = tuple(sorted(int(value) for value in rng.choice(self.N_PER_NODE, 3, replace=False)))
            while code in {tuple(sorted(existing)) for existing in self.relation_codes.values()}:
                code = tuple(sorted(int(value) for value in rng.choice(self.N_PER_NODE, 3, replace=False)))
            self.relation_codes[relation] = set(code)
        self._relation_code_owners = {tuple(sorted(code)): rel for rel, code in self.relation_codes.items()}
        self.relation_delays: Dict[str, float] = dict(self.RELATION_DELAYS)

    def _node_code(self, node_id: Any) -> Set[int]:
        """Return a stable sparse code for familiar and unseen entities.

        The original fixed codebook only covered node IDs 0–3. Preserve those
        codes and derive deterministic codes for additional entities so larger
        corpora do not silently collapse to four graph nodes.
        """
        if node_id not in self.node_codes:
            for attempt in range(15504):  # C(20, 5), the complete sparse-code space.
                payload = f"{self.seed}|{type(node_id).__name__}|{node_id!r}|{attempt}".encode("utf-8")
                digest = hashlib.sha1(payload).digest()
                code_seed = int.from_bytes(digest[:4], "big")
                code_rng = np.random.RandomState(code_seed)
                code = tuple(sorted(int(value) for value in code_rng.choice(
                    self.N_PER_NODE, self.K_ACTIVE, replace=False
                )))
                if code not in self._node_code_owners:
                    self.node_codes[node_id] = set(code)
                    self._node_code_owners[code] = node_id
                    break
            else:
                raise ValueError("Graph entity sparse-code space exhausted")
        return self.node_codes[node_id]

    def _relation_code(self, relation: str) -> Set[int]:
        """Return a deterministic sparse code for relations outside the seed set."""
        relation = str(relation)
        if relation not in self.relation_codes:
            for attempt in range(1140):  # C(20, 3), the complete relation-code space.
                payload = f"{self.seed}|relation|{relation}|{attempt}".encode("utf-8")
                code_seed = int.from_bytes(hashlib.sha1(payload).digest()[:4], "big")
                code_rng = np.random.RandomState(code_seed)
                code = tuple(sorted(int(value) for value in code_rng.choice(
                    self.N_PER_NODE, 3, replace=False
                )))
                if code not in self._relation_code_owners:
                    self.relation_codes[relation] = set(code)
                    self._relation_code_owners[code] = relation
                    break
            else:
                raise ValueError("Graph relation sparse-code space exhausted")
        return self.relation_codes[relation]

    def _relation_delay(self, relation: str) -> float:
        relation = str(relation)
        if relation not in self.relation_delays:
            digest = hashlib.sha256(f"{self.seed}|relation-delay|{relation}".encode("utf-8")).digest()
            fraction = int.from_bytes(digest[:8], "big") / float(2**64 - 1)
            self.relation_delays[relation] = 2.0 + 12.0 * fraction
        return float(self.relation_delays[relation])
        
    def encode(self, edge: Tuple[Any, str, Any]) -> Dict[int, List[float]]:
        """Edge as (node_a, relation, node_b). Returns spike dict."""
        src, rel, tgt = edge
        delay = self._relation_delay(rel)
        spikes = defaultdict(list)
        t_base = 1.0  # ms offset
        
        # Source, relation, and target have disjoint EC populations. This
        # prevents a relation burst from being mistaken for the source entity.
        for i in self._node_code(src):
            spikes[self.SOURCE_OFFSET + i].append(t_base)

        # Relation-specific burst on the source population creates an explicit
        # temporal code rather than relying on the final target delay alone.
        relation_burst = t_base + delay * 0.5
        for i in self._relation_code(rel):
            spikes[self.RELATION_OFFSET + i].append(relation_burst)
            
        # Target node fires at t_base + delay
        offset = self.TARGET_OFFSET
        for i in self._node_code(tgt):
            spikes[offset + i].append(t_base + delay)
            
        return dict(spikes)
    
    def get_active_neurons(self, node_id: Any, side: str = 'source') -> Set[int]:
        """Get neuron IDs for a node."""
        if side == 'source':
            return {self.SOURCE_OFFSET + i for i in self._node_code(node_id)}
        elif side == 'target':
            return {self.TARGET_OFFSET + i for i in self._node_code(node_id)}
        else:
            raise ValueError(f"Unknown graph node role: {side}")

    def get_relation_code(self, relation: str) -> Set[int]:
        """Return the sparse relation burst code."""
        return {self.RELATION_OFFSET + i for i in self._relation_code(relation)}


class TextEncoder:
    """Semantic spiking encoder with oscillator-referenced phase-of-firing."""
    
    TOTAL = 100
    SPARSITY = 0.05  # 5% active = 5 neurons per word
    _PHRASE_MAP = {
        "works at": "works_at",
        "works for": "works_at",
        "employed by": "works_at",
        "is employed by": "works_at",
        "friends with": "friends_with",
        "friend with": "friends_with",
        "manages": "manages",
        "reports to": "reports_to",
    }
    
    def __init__(self, duration_per_word: float = 5.0, gamma_cycle: float = 25.0,
                 seed: int = 99, use_pretrained: bool = True,
                 pretrained_model_name: str = "all-MiniLM-L6-v2",
                 theta_frequency_hz: float = 8.0,
                 learned_sparse_code: bool = False,
                 sparse_code_lr: float = 0.02):
        self.duration_per_word = duration_per_word
        self.gamma_cycle = gamma_cycle
        self.theta_frequency_hz = max(float(theta_frequency_hz), 0.1)
        self.theta_period = 1000.0 / self.theta_frequency_hz
        self.semantic_dim = 48
        self.learned_sparse_code = bool(learned_sparse_code)
        self.sparse_code_lr = float(np.clip(sparse_code_lr, 0.0, 1.0))
        self.rng = np.random.RandomState(seed)
        self.semantic_projection = self.rng.randn(self.TOTAL, self.semantic_dim) * 0.35
        self.semantic_projection /= np.maximum(
            np.linalg.norm(self.semantic_projection, axis=1, keepdims=True), 1e-8
        )
        self.use_pretrained = use_pretrained
        self.pretrained_model_name = pretrained_model_name
        self._pretrained_model = None
        self._pretrained_projection = None
        self.pretrained_load_error: Optional[str] = None
        if self.use_pretrained:
            try:
                from sentence_transformers import SentenceTransformer  # type: ignore

                self._pretrained_model = SentenceTransformer(self.pretrained_model_name)
            except Exception as exc:
                self._pretrained_model = None
                self.pretrained_load_error = f"{type(exc).__name__}: {exc}"
        base_variant = (
            f"sentence-transformer:{self.pretrained_model_name}+token-phase-v2"
            if self._pretrained_model is not None else "pooled-char-ngram+token-phase-v2"
        )
        self.encoder_variant = (
            f"{base_variant}+online-kWTA-codebook"
            if self.learned_sparse_code else base_variant
        )
        # Semantic word/token codes are cached for repeatability.
        self.word_codes: Dict[str, Set[int]] = {}

    def _normalize(self, sentence: str) -> str:
        text = sentence.lower().strip()
        for phrase, token in sorted(self._PHRASE_MAP.items(), key=lambda item: len(item[0]), reverse=True):
            text = re.sub(rf"\b{re.escape(phrase)}\b", token, text)
        text = re.sub(r"[^a-z0-9_ ]+", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text

    def _token_vector(self, token: str) -> np.ndarray:
        vec = np.zeros(self.semantic_dim)
        token = token.strip("_")
        if not token:
            return vec

        # Character n-grams give the encoder a small amount of compositionality
        # without introducing heavyweight dependencies.
        padded = f"^{token}$"
        ngrams: List[str] = []
        for n in (2, 3, 4):
            if len(padded) < n:
                continue
            ngrams.extend(padded[i:i + n] for i in range(len(padded) - n + 1))
        if not ngrams:
            ngrams = [token]

        for gram in ngrams:
            payload = gram.encode()
            idx = int(hashlib.sha1(payload).hexdigest()[:8], 16) % self.semantic_dim
            sign = 1.0 if (int(hashlib.md5(payload).hexdigest()[:8], 16) % 2 == 0) else -1.0
            vec[idx] += sign / max(1, len(ngrams))

        # A small token identity term stabilizes repeated words.
        token_idx = int(hashlib.sha256(token.encode()).hexdigest()[:8], 16) % self.semantic_dim
        vec[token_idx] += 1.0
        norm = np.linalg.norm(vec)
        return vec / (norm + 1e-6)

    def _get_code(self, token: str) -> Set[int]:
        token = token.strip().lower()
        if token not in self.word_codes:
            # Token-phase subcodes are a deterministic compositional scaffold;
            # pretrained inference is performed once on the complete sentence.
            vec = self._token_vector(token)
            scores = self.semantic_projection @ vec
            active = max(1, int(self.TOTAL * self.SPARSITY))
            top = np.argsort(scores)[-active:]
            self.word_codes[token] = set(int(i) for i in top)
        return self.word_codes[token]

    def _sentence_vector(self, sentence: str, words: Sequence[str]) -> np.ndarray:
        if self._pretrained_model is not None:
            embedding = np.asarray(
                self._pretrained_model.encode(sentence, normalize_embeddings=True), dtype=float,
            ).ravel()
            if self._pretrained_projection is None or self._pretrained_projection.shape[1] != embedding.size:
                self._pretrained_projection = self.rng.randn(self.semantic_dim, embedding.size) * 0.25
            vector = self._pretrained_projection @ embedding
        elif words:
            token_vectors = [self._token_vector(word) for word in words]
            # Mean pooling plus ordered adjacent-token features gives the
            # dependency-free path sentence context without exact token hashes.
            pooled = np.mean(token_vectors, axis=0)
            bigrams = [self._token_vector(f"{left}_{right}") for left, right in zip(words, words[1:])]
            vector = pooled + (0.5 * np.mean(bigrams, axis=0) if bigrams else 0.0)
        else:
            vector = np.zeros(self.semantic_dim)
        return np.asarray(vector, dtype=float)
    
    def encode(self, sentence: str, update_state: bool = False) -> Dict[int, List[float]]:
        """Encode sentence as bursts referenced to a theta/gamma clock."""
        normalized = self._normalize(sentence)
        words = normalized.split()
        spikes = defaultdict(list)
        if not words:
            return {}
        # Sentence-level semantic population is active alongside token-phase
        # events, so the encoder uses the sentence embedding rather than
        # independently embedding each token as its only semantic signal.
        sentence_vec = self._sentence_vector(normalized, words)
        sentence_norm = float(np.linalg.norm(sentence_vec))
        if sentence_norm > 1e-8:
            sentence_vec = sentence_vec / sentence_norm
        sentence_scores = self.semantic_projection @ sentence_vec
        active = max(1, int(self.TOTAL * self.SPARSITY))
        sentence_code = np.argsort(sentence_scores)[-active:]
        for nid in sentence_code:
            spikes[int(nid)].append(1.0)
        if self.learned_sparse_code and update_state and sentence_norm > 1e-8 and self.sparse_code_lr > 0.0:
            for nid in sentence_code:
                updated = self.semantic_projection[int(nid)] + self.sparse_code_lr * (
                    sentence_vec - self.semantic_projection[int(nid)]
                )
                self.semantic_projection[int(nid)] = updated / max(float(np.linalg.norm(updated)), 1e-8)
        for pos, word in enumerate(words):
            token_time = pos * self.duration_per_word
            theta_phase = token_time % self.theta_period
            gamma_phase = (theta_phase / self.theta_period) * self.gamma_cycle
            phase = gamma_phase % self.gamma_cycle
            code = self._get_code(word)
            for nid in code:
                spikes[nid].append(phase + 1.0)  # +1ms offset
        return dict(spikes)


class TemporalContextModel:
    """Leaky, distributed context state inspired by temporal-context models.

    This is an explicit low-dimensional context population, not a paper-level
    implementation of TCM. It binds the context preceding an episode to the
    episode's CA3 response; after storage, the event updates the context used
    by the next event.
    """

    def __init__(self, input_dim: int, context_dim: int = 64, active_k: int = 8,
                 decay: float = 0.85, seed: int = 0):
        self.input_dim = int(input_dim)
        self.context_dim = max(4, int(context_dim))
        self.active_k = max(1, min(int(active_k), self.context_dim))
        self.decay = float(np.clip(decay, 0.0, 0.9999))
        rng = np.random.RandomState(seed)
        self.projection = rng.normal(0.0, 1.0, (self.context_dim, self.input_dim))
        self.state = np.zeros(self.context_dim, dtype=float)
        self.update_count = 0

    def encode(self, state: Optional[np.ndarray] = None,
               t_offset: float = 0.5) -> Dict[int, List[float]]:
        context = self.state if state is None else np.asarray(state, dtype=float)
        if context.size != self.context_dim or np.linalg.norm(context) <= 1e-8:
            return {}
        order = np.argsort(np.abs(context), kind="stable")[-self.active_k:][::-1]
        spikes: Dict[int, List[float]] = {}
        for rank, neuron in enumerate(order):
            # Sign is represented by a phase offset; rank carries strength.
            sign_phase = 1.0 if context[neuron] < 0.0 else 0.0
            spikes[int(neuron)] = [float(t_offset + 0.1 * rank + sign_phase)]
        return spikes

    def advance(self, event_vector: np.ndarray) -> np.ndarray:
        vector = np.asarray(event_vector, dtype=float).reshape(-1)
        if vector.size != self.input_dim:
            raise ValueError(
                f"temporal context expected {self.input_dim} event features, got {vector.size}"
            )
        norm = float(np.linalg.norm(vector))
        if norm > 1e-8:
            drive = np.tanh(self.projection @ (vector / norm))
            self.state = self.decay * self.state + (1.0 - self.decay) * drive
            self.update_count += 1
        return self.state.copy()


# =============================================================================
# 4. LAYER 2: ENTORHINAL CONVERGENCE (EC)
# =============================================================================

class EntorhinalCortex:
    """Multimodal convergence with online predictive novelty."""
    
    def __init__(self, n_sql: int = 100, n_graph: int = 80, n_text: int = 100,
                 history_window: int = 10,
                 prediction_lr: float = 0.15):
        self.n_sql = n_sql
        self.n_graph = n_graph
        self.n_text = n_text
        self.dim = n_sql + n_graph + n_text  # 280 with text, 180 without
        self.history_window = history_window
        
        # Running statistics for novelty
        self.energy_history: List[float] = []
        self.mean_energy = 0.0
        self.std_energy = 1.0
        self.last_novelty_score = 0.0
        self.last_prediction_error = 0.0
        self.prediction_lr = float(np.clip(prediction_lr, 0.0, 1.0))
        self.prediction: Optional[np.ndarray] = None
        
    def _spikes_to_rate_vector(self, spikes: Dict[int, List[float]], dim: int, duration: float) -> np.ndarray:
        x = np.zeros(dim)
        for nid, times in spikes.items():
            if 0 <= nid < dim:
                x[nid] = len(times) / (duration / 1000.0)  # Hz
        return x
    
    def compute_novelty(self, sql_spikes: Dict[int, List[float]], 
                       graph_spikes: Dict[int, List[float]],
                       text_spikes: Optional[Dict[int, List[float]]] = None,
                       duration: float = 10.0,
                       salience: float = 0.0,
                       prediction_error: Optional[float] = None,
                       update_state: bool = True) -> Tuple[float, int]:
        """
        Returns (energy, M) where M is neuromodulatory state.
        M is driven by a simple novelty estimate that combines support novelty,
        energy deviation, and optional salience / prediction error terms.
        """
        x_sql = self._spikes_to_rate_vector(sql_spikes, self.n_sql, duration)
        x_graph = self._spikes_to_rate_vector(graph_spikes, self.n_graph, duration)
        
        if text_spikes is not None:
            x_text = self._spikes_to_rate_vector(text_spikes, self.n_text, duration)
        else:
            x_text = np.zeros(self.n_text)

        if self.n_text > 0:
            x = np.concatenate([x_sql, x_graph, x_text])
        else:
            x = np.concatenate([x_sql, x_graph])
            
        energy = np.linalg.norm(x) ** 2

        # Novelty is a learned prediction error. Exact input hashes are not
        # used as an oracle and read-only probes do not update predictor state.
        if self.prediction is None or self.prediction.shape != x.shape:
            predictive_error = float(np.linalg.norm(x) / (1.0 + np.linalg.norm(x)))
            next_prediction = x.copy()
        else:
            scale = np.linalg.norm(x) + np.linalg.norm(self.prediction) + 1e-6
            predictive_error = float(np.linalg.norm(x - self.prediction) / scale)
            next_prediction = (
                (1.0 - self.prediction_lr) * self.prediction
                + self.prediction_lr * x
            )

        if self.energy_history:
            baseline_mean = float(np.mean(self.energy_history))
            baseline_std = float(np.std(self.energy_history) + 1e-6)
            z_energy = (energy - baseline_mean) / baseline_std
        else:
            z_energy = 0.0
        if prediction_error is None:
            prediction_error = predictive_error
        # Keep the plasticity gate tied to predictive mismatch, with optional
        # task salience.  Raw energy is exposed separately and must not act as
        # a second support-count novelty shortcut.
        novelty_score = (
            0.90 * float(np.clip(prediction_error, 0.0, 1.0))
            + 0.10 * float(np.clip(salience, 0.0, 1.0))
        )
        M = 2 if novelty_score >= 0.5 else 1

        if update_state:
            self.prediction = next_prediction
            self.energy_history.append(float(energy))
            if len(self.energy_history) > self.history_window:
                self.energy_history.pop(0)
            self.mean_energy = float(np.mean(self.energy_history))
            self.std_energy = float(np.std(self.energy_history) + 1e-6)
            self.last_prediction_error = float(prediction_error)
            self.last_novelty_score = float(novelty_score)
        
        return energy, M


# =============================================================================
# 5. LAYER 3: DENTATE GYRUS (DG)
# =============================================================================

class DentateGyrus:
    """Sparse separator with learned dictionary and lateral inhibition."""
    
    def __init__(self, input_dim: int = 180, output_dim: int = 900,
                 target_sparsity: float = 0.03, seed: int = 123,
                 weight_scale: float = 0.08, competition_steps: int = 4,
                 inhibition_strength: float = 0.35,
                 recruit_unseen: bool = False,
                 recruitment_similarity_threshold: float = 0.55):
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.target_sparsity = float(np.clip(target_sparsity, 0.001, 0.5))
        self.k = max(1, min(output_dim, int(round(output_dim * self.target_sparsity))))
        rng = np.random.RandomState(seed)
        # Random dictionary (could be learned via sparse coding in Phase 2)
        self.W = rng.randn(output_dim, input_dim) * weight_scale
        row_norms = np.linalg.norm(self.W, axis=1, keepdims=True) + 1e-6
        self.W = self.W / row_norms
        self.seed = seed
        self.lr = 0.02
        self.competition_steps = max(1, int(competition_steps))
        self.inhibition_strength = float(np.clip(inhibition_strength, 0.0, 1.0))
        self.last_activity = np.zeros(output_dim)
        self.winner_adaptation = np.zeros(output_dim, dtype=float)
        self.adaptation_decay = 0.95
        self.adaptation_strength = 0.05
        self.recruit_unseen = bool(recruit_unseen)
        self.recruitment_similarity_threshold = float(
            np.clip(recruitment_similarity_threshold, -1.0, 1.0)
        )
        self.allocated_units = np.zeros(output_dim, dtype=bool)
        self.recruited_units = np.zeros(output_dim, dtype=bool)
        self.unit_usage = np.zeros(output_dim, dtype=np.int64)
        self._recently_recruited: Set[int] = set()
        
    def encode_with_activity(
        self, x: np.ndarray, update_state: bool = True
    ) -> Tuple[Set[int], np.ndarray]:
        """Project input and return cue-local activity without requiring state mutation."""
        input_vector = np.asarray(x, dtype=float).reshape(-1)
        if input_vector.size != self.input_dim:
            raise ValueError(f"DG expected {self.input_dim} input features, got {input_vector.size}")
        input_norm = float(np.linalg.norm(input_vector))
        if input_norm <= 1e-8:
            activity = np.zeros(self.output_dim, dtype=float)
            if update_state:
                self.last_activity = activity.copy()
                self._recently_recruited.clear()
            return set(), activity
        h = self.W @ input_vector
        activity = np.maximum(h, 0.0)
        for _ in range(self.competition_steps):
            threshold = float(np.mean(activity) + np.std(activity))
            inhibited = np.maximum(activity - threshold, 0.0)
            activity = (1.0 - self.inhibition_strength) * activity + self.inhibition_strength * inhibited
        activity = np.maximum(activity - self.winner_adaptation, 0.0)
        top_k = np.argsort(activity)[-self.k:]
        winners = set(int(nid) for nid in top_k)
        if update_state:
            self._recently_recruited = set()
            if self.recruit_unseen and input_norm > 1e-8:
                input_direction = input_vector / input_norm
                nearest_similarity = float(np.max(self.W @ input_direction))
                unused = np.flatnonzero(~self.allocated_units)
                if (nearest_similarity < self.recruitment_similarity_threshold
                        and unused.size > 0):
                    recruited_count = min(self.k, int(unused.size))
                    recruited = set(int(nid) for nid in unused[:recruited_count])
                    retained = sorted(
                        winners - recruited,
                        key=lambda nid: (-float(activity[nid]), nid),
                    )
                    winners = recruited | set(retained[:self.k - recruited_count])
                    self._recently_recruited = recruited
                    self.recruited_units[list(recruited)] = True
                    activity[list(recruited)] = float(np.max(activity) + 1.0)
            if winners:
                winner_ids = list(winners)
                self.allocated_units[winner_ids] = True
                self.unit_usage[winner_ids] += 1
            self.last_activity = activity
            self.winner_adaptation *= self.adaptation_decay
            if winners:
                self.winner_adaptation[list(winners)] += self.adaptation_strength
        return winners, activity.copy()

    def encode(self, x: np.ndarray, update_state: bool = True) -> Set[int]:
        """Project input and compete; retrieval can request a read-only pass."""
        winners, _activity = self.encode_with_activity(x, update_state=update_state)
        return winners

    def update(self, x: np.ndarray, active: Set[int]):
        """Update active prototypes on the unit sphere.

        Newly recruited units are assigned once and then stay anchored. Other
        winners continue to adapt along the tangent component of the input
        direction, including in recruitment mode. Global shrinkage is omitted
        because row normalization would cancel it.
        """
        norm = np.linalg.norm(x)
        if norm <= 1e-8:
            self._recently_recruited.clear()
            return
        x_hat = x / norm
        if not active:
            self._recently_recruited.clear()
            return
        for nid in active:
            if nid in self._recently_recruited:
                self.W[nid] = x_hat
                continue
            if self.recruit_unseen and self.recruited_units[nid]:
                continue
            current = self.W[nid]
            tangent = x_hat - float(np.dot(current, x_hat)) * current
            updated = current + self.lr * tangent
            updated_norm = float(np.linalg.norm(updated))
            if updated_norm > 1e-8:
                self.W[nid] = updated / updated_norm
        self._recently_recruited.clear()
    
    def to_spikes(
        self,
        active: Set[int],
        t_offset: float = 0.0,
        activity: Optional[np.ndarray] = None,
    ) -> Dict[int, List[float]]:
        """Encode DG activity rank as input-dependent latency."""
        spikes = {}
        scores = self.last_activity if activity is None else np.asarray(activity, dtype=float)
        if scores.shape != (self.output_dim,):
            raise ValueError(f"DG activity must have shape ({self.output_dim},)")
        ordered = sorted(active, key=lambda nid: (-float(scores[nid]), int(nid)))
        for rank, nid in enumerate(ordered):
            spikes[int(nid)] = [t_offset + 0.5 + 0.1 * rank]
        return spikes


# =============================================================================
# 6. LAYER 4: CA3 RECURRENT ATTRACTOR
# =============================================================================

class CA3Attractor:
    """
    300 neurons: 240 RS excitatory + 60 FS inhibitory.
    Recurrent connectivity with STDP.
    """
    
    def __init__(self, n_e: int = 240, n_i: int = 60, dt: float = 0.1, seed: int = 42,
                 recurrent_scale: float = 1.0, enable_istdp: bool = True,
                 enable_synaptic_scaling: bool = False,
                 synaptic_scaling_rate: float = 0.01,
                 neuron_backend: str = "python",
                 conductance_based_synapses: bool = False):
        self.n_e = n_e
        self.n_i = n_i
        self.N = n_e + n_i
        self.dt = dt
        self.rng = np.random.RandomState(seed)
        self.recurrent_scale = max(0.0, float(recurrent_scale))
        self.enable_istdp = bool(enable_istdp)
        self.istdp_lr = 0.002
        self.enable_synaptic_scaling = bool(enable_synaptic_scaling)
        self.synaptic_scaling_rate = float(np.clip(synaptic_scaling_rate, 0.0, 1.0))
        self.conductance_based_synapses = bool(conductance_based_synapses)
        if neuron_backend not in {"python", "numpy"}:
            raise ValueError("neuron_backend must be 'python' or 'numpy'")
        self.neuron_backend = neuron_backend
        
        # Create neurons
        self.neurons: List[LIFNeuron] = []
        for i in range(n_e):
            self.neurons.append(LIFNeuron(nid=i, tau_m=20.0, v_thresh=-55.0,
                                          v_reset=-75.0, tau_ref=2.0, dt=dt,
                                          adaptation_increment=0.35))
        for i in range(n_i):
            self.neurons.append(LIFNeuron(nid=n_e+i, tau_m=15.0, v_thresh=-50.0,
                                          v_reset=-75.0, tau_ref=1.0, dt=dt,
                                          adaptation_increment=0.15))
            
        # Synapses
        self.synapses: List[DelayedSynapse] = []
        self.incoming: Dict[int, List[DelayedSynapse]] = defaultdict(list)
        self.outgoing: Dict[int, List[DelayedSynapse]] = defaultdict(list)
        self.input_synapses: Dict[str, List[DelayedSynapse]] = defaultdict(list)
        self._active_synapses: Set[DelayedSynapse] = set()
        self.assembly_bias = np.zeros(self.N)
        # A sparse CA3 code should not push every silent neuron toward a lower
        # threshold in an attempt to reach a dense 6 Hz target.
        self.homeostasis_target_rate = 0.5
        self.homeostasis_lr = 0.005
        self.last_homeostasis_rates_hz = np.zeros(self.n_e, dtype=float)
        self.assembly_lr = 0.03
        self.last_input_delivery: Dict[str, Dict[str, int]] = {}
        self.last_run_stats: Dict[str, Any] = {
            "ca3_spike_events": 0,
            "synaptic_current_evaluations": 0,
            "synaptic_spike_propagations": 0,
        }
        
        # Recurrent connectivity
        self._connect_recurrent()
        self.synaptic_scaling_targets = np.zeros(self.N, dtype=float)
        self.capture_synaptic_scaling_targets()
        
        # State tracking for continuous simulation
        self.time = 0.0

    def _numpy_neuron_step(self, t: float, currents: np.ndarray,
                           adaptation_scale: float) -> np.ndarray:
        """Advance LIF state in one vector operation; return spike mask.

        Synapses remain event-driven Python objects. This backend vectorizes
        only the independent membrane/adaptation equations and preserves the
        existing ordered spike-propagation and STDP bookkeeping in ``run``.
        """
        # ``reset`` deliberately initializes ``_numpy_state`` to None before
        # the first simulated window.  Cache immutable neuron parameters
        # independently of that transient membrane state so a fresh model or
        # a reset model can both enter the NumPy backend safely.
        if getattr(self, "_numpy_params", None) is None:
            neurons = self.neurons
            self._numpy_params = {
                "tau_m": np.asarray([n.tau_m for n in neurons], dtype=float),
                "tau_adapt": np.asarray([max(n.tau_adapt, self.dt) for n in neurons], dtype=float),
                "v_rest": np.asarray([n.v_rest for n in neurons], dtype=float),
                "v_thresh": np.asarray([n.v_thresh for n in neurons], dtype=float),
                "v_reset": np.asarray([n.v_reset for n in neurons], dtype=float),
                "tau_ref": np.asarray([n.tau_ref for n in neurons], dtype=float),
                "adaptation_increment": np.asarray([n.adaptation_increment for n in neurons], dtype=float),
            }
        params = self._numpy_params
        if not hasattr(self, "_numpy_state") or self._numpy_state is None:
            self._numpy_state = {
                "v": np.asarray([n.v for n in self.neurons], dtype=float),
                "refractory_until": np.asarray([n.refractory_until for n in self.neurons], dtype=float),
                "adaptation": np.asarray([n.adaptation for n in self.neurons], dtype=float),
            }
        state = self._numpy_state
        refractory = t < state["refractory_until"]
        state["v"][refractory] = params["v_reset"][refractory]
        active = ~refractory
        state["adaptation"][active] *= np.exp(-self.dt / params["tau_adapt"][active])
        dv = (
            -(state["v"][active] - params["v_rest"][active])
            + np.asarray(currents, dtype=float)[active]
            - state["adaptation"][active]
        ) / params["tau_m"][active] * self.dt
        state["v"][active] += dv
        thresholds = params["v_thresh"] + np.asarray(
            [neuron.homeostatic_offset for neuron in self.neurons], dtype=float
        )
        spiked = active & (state["v"] >= thresholds)
        state["v"][spiked] = params["v_reset"][spiked]
        state["refractory_until"][spiked] = t + params["tau_ref"][spiked]
        state["adaptation"][spiked] += (
            params["adaptation_increment"][spiked] * max(0.0, float(adaptation_scale))
        )
        return spiked

    def _sync_numpy_neuron_state(self) -> None:
        """Copy vector backend state back to public LIFNeuron records."""
        if self.neuron_backend != "numpy" or getattr(self, "_numpy_state", None) is None:
            return
        for index, neuron in enumerate(self.neurons):
            neuron.v = float(self._numpy_state["v"][index])
            neuron.refractory_until = float(self._numpy_state["refractory_until"][index])
            neuron.adaptation = float(self._numpy_state["adaptation"][index])
        self._numpy_state = None
        
    def _connect_recurrent(self):
        """Build recurrent E→E, E→I, I→E connectivity."""
        if self.recurrent_scale <= 0.0:
            return

        # E→E (15%)
        for i in range(self.n_e):
            for j in range(self.n_e):
                if i != j and self.rng.random() < 0.15 * self.recurrent_scale:
                    w = self.rng.uniform(0.2, 0.4) * self.recurrent_scale
                    d = self.rng.uniform(1.0, 3.0)
                    syn = DelayedSynapse(
                        pre=str(i), post=j, weight=w, delay=d, gain=12.0,
                        conductance_based=self.conductance_based_synapses,
                    )
                    self.synapses.append(syn)
                    self.incoming[j].append(syn)
                    self.outgoing[i].append(syn)
                    
        # E→I (20%)
        for i in range(self.n_e):
            for j in range(self.n_i):
                if self.rng.random() < 0.20 * self.recurrent_scale:
                    w = self.rng.uniform(0.3, 0.5) * self.recurrent_scale
                    d = self.rng.uniform(0.5, 2.0)
                    syn = DelayedSynapse(
                        pre=str(i), post=self.n_e+j, weight=w, delay=d, gain=9.0,
                        conductance_based=self.conductance_based_synapses,
                    )
                    self.synapses.append(syn)
                    self.incoming[self.n_e+j].append(syn)
                    self.outgoing[i].append(syn)
                    
        # I→E (30%)
        for i in range(self.n_i):
            for j in range(self.n_e):
                if self.rng.random() < 0.30 * self.recurrent_scale:
                    w = self.rng.uniform(-1.2, -0.8) * self.recurrent_scale
                    d = self.rng.uniform(0.5, 1.5)
                    syn = DelayedSynapse(pre=str(self.n_e+i), post=j, weight=w, delay=d,
                                         gain=8.0, w_min=-10.0, w_max=0.0,
                                         conductance_based=self.conductance_based_synapses)
                    self.synapses.append(syn)
                    self.incoming[j].append(syn)
                    self.outgoing[self.n_e+i].append(syn)
    
    def add_input_synapse(self, pre_id: str, post: int, weight: float, delay: float,
                          gain: float = 60.0, learnable_delay: bool = False):
        """Add feedforward input synapse. pre_id must be string matching spike routing."""
        syn = DelayedSynapse(
            pre=pre_id, post=post, weight=weight, delay=delay, gain=gain,
            learnable_delay=learnable_delay,
            conductance_based=self.conductance_based_synapses,
        )
        self.synapses.append(syn)
        self.incoming[post].append(syn)
        self.input_synapses[pre_id].append(syn)
        if syn.w > 0.0:
            self.synaptic_scaling_targets[post] += syn.w

    def capture_synaptic_scaling_targets(self) -> None:
        """Record initial total excitatory input per postsynaptic neuron."""
        targets = np.zeros(self.N, dtype=float)
        for post, synapses in self.incoming.items():
            targets[int(post)] = float(sum(max(0.0, syn.w) for syn in synapses))
        self.synaptic_scaling_targets = targets

    def apply_synaptic_scaling(self) -> None:
        """Slowly restore each cell's initial excitatory input sum.

        The multiplicative rule preserves relative weights until individual
        synapse bounds are reached. Inhibitory synapses are never scaled.
        """
        if not self.enable_synaptic_scaling or self.synaptic_scaling_rate <= 0.0:
            return
        rate = self.synaptic_scaling_rate
        for post in range(self.n_e):
            target = float(self.synaptic_scaling_targets[post])
            excitatory = [syn for syn in self.incoming[post] if syn.dale_sign > 0 and syn.w > 0.0]
            current = float(sum(syn.w for syn in excitatory))
            if target <= 1e-12 or current <= 1e-12 or not excitatory:
                continue
            factor = math.exp(rate * math.log(target / current))
            for syn in excitatory:
                syn.w = float(np.clip(syn.w * factor, syn.w_min, syn.w_max))

    def reinforce_assembly(self, active_neurons: Set[int], input_sources: Optional[Dict[str, List[float]]] = None,
                           modulation: float = 1.0):
        """Neural consolidation step for a newly formed assembly.

        This strengthens co-active recurrent synapses and nudges intrinsic
        excitability upward for the active CA3 excitatory cells. The update is
        small and sign-safe; it is meant to stabilize attractor basins rather
        than hard-code a completion path.
        """
        if not active_neurons:
            return

        active_e = {nid for nid in active_neurons if 0 <= nid < self.n_e}
        if not active_e:
            return

        # Intrinsic excitability trace for the assembly.
        for nid in active_e:
            self.assembly_bias[nid] = float(np.clip(
                self.assembly_bias[nid] + self.assembly_lr * 0.5 * modulation,
                -2.0,
                4.0,
            ))

        # Recurrent E->E stabilization.
        for post in active_e:
            for syn in self.incoming[post]:
                if not syn.pre.isdigit():
                    continue
                pre_nid = int(syn.pre)
                if 0 <= pre_nid < self.n_e and pre_nid in active_e and syn.w > 0:
                    syn.w = float(np.clip(syn.w + self.assembly_lr * modulation, syn.w_min, syn.w_max))

        # Input-to-assembly reinforcement for the currently presented cue.
        if input_sources:
            active_inputs = set(input_sources.keys())
            for post in active_e:
                for syn in self.incoming[post]:
                    if syn.pre in active_inputs and syn.w > 0:
                        syn.w = float(np.clip(syn.w + self.assembly_lr * 0.5 * modulation, syn.w_min, syn.w_max))

    def apply_homeostasis(self, duration: float,
                          spike_counts: Optional[Sequence[int]] = None):
        """Adapt thresholds from rates measured over the specified run window."""
        window_s = max(duration / 1000.0, 1e-6)
        if spike_counts is None:
            counts = np.asarray(
                [len(neuron.spike_times) for neuron in self.neurons[:self.n_e]],
                dtype=float,
            )
        else:
            counts = np.asarray(spike_counts, dtype=float).reshape(-1)
            if counts.size != self.n_e:
                raise ValueError(
                    f"Homeostasis expected {self.n_e} excitatory spike counts, got {counts.size}"
                )
        rates = counts / window_s
        self.last_homeostasis_rates_hz = rates.copy()
        for i, neuron in enumerate(self.neurons[:self.n_e]):
            rate = float(rates[i])
            delta = self.homeostasis_lr * (rate - self.homeostasis_target_rate)
            neuron.homeostatic_offset = float(np.clip(neuron.homeostatic_offset + delta, -6.0, 12.0))
            self.assembly_bias[i] = float(np.clip(self.assembly_bias[i] * (0.995 if rate > self.homeostasis_target_rate else 0.999), -2.0, 4.0))

    def _schedule_inputs(self, input_spikes: Dict[str, List[float]], M: float = 0.0,
                         input_gain: float = 1.0,
                         input_gain_at: Optional[Any] = None) -> Dict[int, List[float]]:
        """
        Schedule local input spikes for this run.

        If an ID has explicit feedforward synapses, the spike is routed through
        all of them. Other keys are ignored.
        """
        t_start = self.time
        delivery: Dict[str, Dict[str, int]] = defaultdict(lambda: {"spike_events": 0, "synapse_events": 0})
        for pre_id, times in input_spikes.items():
            abs_times = sorted(t_start + float(t_spike) for t_spike in times)
            if pre_id in self.input_synapses:
                if not abs_times:
                    continue
                if pre_id.startswith("dg:"):
                    pathway = "dg"
                elif pre_id.startswith("ec_sql:"):
                    pathway = "ec_sql"
                elif pre_id.startswith("ec_graph:"):
                    pathway = "ec_graph"
                elif pre_id.startswith("ec_text:"):
                    pathway = "ec_text"
                elif pre_id.startswith("ec_context:"):
                    pathway = "ec_context"
                else:
                    pathway = "other"
                delivery[pathway]["spike_events"] += len(abs_times)
                delivery[pathway]["synapse_events"] += len(abs_times) * len(self.input_synapses[pre_id])
                for syn in self.input_synapses[pre_id]:
                    for abs_t in abs_times:
                        # For oscillatory gating, evaluate phase when the
                        # presynaptic event reaches this synapse, so axonal
                        # delay remains part of the phase relationship.
                        event_gain = (
                            float(input_gain_at(abs_t + syn.delay))
                            if input_gain_at is not None else float(input_gain)
                        )
                        syn.add_spike(abs_t, M=M, gain=event_gain)
                        self._active_synapses.add(syn)
                continue
        self.last_input_delivery = {key: dict(value) for key, value in delivery.items()}
        return {}
        
    def run(self, duration: float, input_spikes: Dict[str, List[float]], 
            M: float = 0.0, record: bool = True, apply_homeostasis: bool = False,
            phase: Optional[float] = None, phase_mode: Optional[str] = None,
            background_current_std: float = 0.0,
            theta_frequency_hz: Optional[float] = None,
            record_pathway_currents: bool = False) -> Dict[int, List[float]]:
        """
        Run simulation for duration ms.
        input_spikes: {pre_neuron_id: [spike_times]} where pre_id matches synapse.pre
        M: STDP modulation (0=none, 1=normal, 2=boosted)
        phase: starting/caller-supplied phase in radians; encode and retrieval
            use complementary cosine gates. With ``theta_frequency_hz`` set,
            the phase advances continuously from this value across the run.
            Omitting phase preserves the ungated model.
        """
        oscillator_enabled = (
            phase is not None
            and phase_mode in {"encode", "retrieve"}
            and theta_frequency_hz is not None
        )
        frequency = None
        if oscillator_enabled:
            frequency = float(theta_frequency_hz)
            if not np.isfinite(frequency) or frequency <= 0.0:
                raise ValueError("theta_frequency_hz must be finite and positive")

        def phase_at(time_ms: float) -> float:
            start_phase = float(phase or 0.0)
            if oscillator_enabled and frequency is not None:
                # ``time_ms`` is the CA3 clock, which resets once per query
                # and is shared across that query's cue and completion runs.
                return float(start_phase + 2.0 * np.pi * frequency * float(time_ms) / 1000.0)
            return start_phase

        def phase_gains(time_ms: float) -> Tuple[float, float]:
            """Return (input, plasticity) gains at an absolute simulation time."""
            if phase is None or phase_mode not in {"encode", "retrieve"}:
                return 1.0, 1.0
            cosine = float(np.cos(phase_at(time_ms)))
            if phase_mode == "encode":
                gain = float(np.clip(0.5 * (1.0 + cosine), 0.0, 1.0))
                return gain, gain
            return float(np.clip(0.5 * (1.0 - cosine), 0.0, 1.0)), 0.0

        input_gain, plasticity_gain = phase_gains(self.time)
        effective_M = float(M) * plasticity_gain
        t_start = self.time
        t_end = self.time + duration
        steps = int(duration / self.dt)
        spike_counts_before = np.asarray(
            [len(neuron.spike_times) for neuron in self.neurons[:self.n_e]],
            dtype=np.int64,
        )
        
        # Schedule local spikes for this run window.
        input_gain_at = (
            (lambda time_ms: phase_gains(time_ms)[0]) if oscillator_enabled else None
        )
        self._schedule_inputs(
            input_spikes,
            M=effective_M,
            input_gain=input_gain,
            input_gain_at=input_gain_at,
        )
        spike_events = 0
        synaptic_current_evaluations = 0
        synaptic_spike_propagations = 0
        pathway_current_time_integral: Optional[Dict[str, Dict[str, float]]] = (
            defaultdict(lambda: {"signed": 0.0, "absolute": 0.0})
            if record_pathway_currents else None
        )
                        
        # Simulation loop
        for step in range(steps):
            t = t_start + step * self.dt
            _instant_input_gain, instant_plasticity_gain = phase_gains(t)
            instant_M = float(M) * instant_plasticity_gain
            instant_adaptation_scale = (
                0.5 + 0.5 * instant_plasticity_gain if phase is not None else 1.0
            )
            
            # 1. Compute synaptic currents
            I_syn = np.zeros(self.N)
            for syn in tuple(self._active_synapses):
                synaptic_current_evaluations += 1
                # With zero plasticity, trace advancement cannot change a
                # weight. Arrival timestamps stay ordered on the synapse, so
                # a later plastic window can reconstruct the same traces from
                # those events when it first advances them. Avoid this work
                # during non-plastic recall and the storage pre-activation
                # stage.
                if syn.use_eligibility_traces and instant_M > 0.0:
                    syn._advance_eligibility(t, M=instant_M)
                membrane_voltage = (
                    float(self._numpy_state["v"][syn.post])
                    if self.neuron_backend == "numpy"
                    and getattr(self, "_numpy_state", None) is not None
                    else float(self.neurons[syn.post].v)
                )
                current = syn.current(t, membrane_voltage_mv=membrane_voltage)
                I_syn[syn.post] += current
                if pathway_current_time_integral is not None and not syn.pre.isdigit():
                    if syn.pre.startswith("ec_graph:"):
                        pathway = "ec_graph"
                    elif syn.pre.startswith("ec_sql:"):
                        pathway = "ec_sql"
                    elif syn.pre.startswith("ec_text:"):
                        pathway = "ec_text"
                    elif syn.pre.startswith("ec_context:"):
                        pathway = "ec_context"
                    elif syn.pre.startswith("dg:"):
                        pathway = "dg"
                    else:
                        pathway = "other"
                    pathway_current_time_integral[pathway]["signed"] += float(current) * self.dt
                    pathway_current_time_integral[pathway]["absolute"] += abs(float(current)) * self.dt
                if syn.is_quiet(t):
                    self._active_synapses.discard(syn)
            if background_current_std > 0.0:
                I_syn += self.rng.normal(0.0, float(background_current_std), size=self.N)
            
            # 2. Step neuron membranes. Vector mode computes all independent
            # states together, then commits spikes in the original neuron
            # order so same-step STDP/event scheduling semantics are retained.
            if self.neuron_backend == "numpy":
                spike_mask = self._numpy_neuron_step(
                    t, I_syn + self.assembly_bias, instant_adaptation_scale
                )
            else:
                spike_mask = np.zeros(self.N, dtype=bool)
                for i, neuron in enumerate(self.neurons):
                    I_total = I_syn[i] + self.assembly_bias[i]
                    spike_mask[i] = neuron.step(t, I_total, adaptation_scale=instant_adaptation_scale)

            for i, spiked in enumerate(spike_mask):
                if spiked:
                    neuron = self.neurons[i]
                    if self.neuron_backend == "numpy":
                        neuron.spike_times.append(t)
                    spike_events += 1
                    # Propagate to outgoing synapses
                    nid_str = str(i)
                    for syn in self.outgoing[i]:
                        synaptic_spike_propagations += 1
                        syn.add_spike(t, M=instant_M)
                        self._active_synapses.add(syn)
                    # STDP on incoming synapses
                    for syn in self.incoming[i]:
                        # Get pre neuron spike times
                        pre_nid = int(syn.pre) if syn.pre.isdigit() else None
                        if pre_nid is not None and 0 <= pre_nid < self.N:
                            pre_spikes = self.neurons[pre_nid].spike_times
                        else:
                            # Input synapse: use scheduled spikes
                            pre_spikes = syn.pre_spike_times
                        if (self.enable_istdp and i < self.n_e and syn.dale_sign < 0
                                and any(t - 20.0 <= arrival <= t for arrival in syn._arrival_times)):
                            elapsed_s = max(t / 1000.0, 0.05)
                            post_rate_hz = len(neuron.spike_times) / elapsed_s
                            syn.inhibitory_homeostatic_update(
                                post_rate_hz,
                                self.homeostasis_target_rate,
                                M=instant_M,
                                learning_rate=self.istdp_lr,
                            )
                        else:
                            syn.stdp_update(t, pre_spikes, instant_M)

            # Assembly bias represents a short-lived excitability trace, not
            # a permanent tonic current that locks early winners in place.
            self.assembly_bias *= math.exp(-self.dt / 100.0)

        self._sync_numpy_neuron_state()
                        
        self.time = t_end
        self.last_run_stats = {
            "ca3_spike_events": int(spike_events),
            "synaptic_current_evaluations": int(synaptic_current_evaluations),
            "synaptic_spike_propagations": int(synaptic_spike_propagations),
            "input_pathway_current_time_integral": (
                {
                    pathway: dict(values)
                    for pathway, values in pathway_current_time_integral.items()
                }
                if pathway_current_time_integral is not None else {}
            ),
        }
        if apply_homeostasis:
            spike_counts_after = np.asarray(
                [len(neuron.spike_times) for neuron in self.neurons[:self.n_e]],
                dtype=np.int64,
            )
            self.apply_homeostasis(duration, spike_counts_after - spike_counts_before)
            self.apply_synaptic_scaling()
        
        if record:
            return {i: n.spike_times.copy() for i, n in enumerate(self.neurons)}
        return {}
    
    def get_active_neurons(self, threshold: int = 1, excitatory_only: bool = True) -> Set[int]:
        """Return firing CA3 cells, excluding interneurons by default."""
        population = self.neurons[:self.n_e] if excitatory_only else self.neurons
        return {i for i, n in enumerate(population) if len(n.spike_times) >= threshold}

    def detect_polychronous_groups(self, coincidence_window: float = 2.0,
                                   min_presynaptic_cells: int = 2) -> List[Dict[str, Any]]:
        """Find observed recurrent presynaptic sets whose delayed arrivals
        precede a recorded CA3 spike within a coincidence window.

        This is an event-trace diagnostic, not proof of causal contribution;
        matched delay-jitter and rate-preserving controls are still required.
        """
        groups: List[Dict[str, Any]] = []
        window = max(0.0, float(coincidence_window))
        minimum = max(2, int(min_presynaptic_cells))
        for post in range(self.n_e):
            for post_time in self.neurons[post].spike_times:
                contributors: Dict[int, List[float]] = defaultdict(list)
                for syn in self.incoming[post]:
                    if not syn.pre.isdigit():
                        continue
                    pre = int(syn.pre)
                    if pre >= self.n_e or pre == post:
                        continue
                    arrivals = [float(t_pre) + float(syn.delay) for t_pre in syn.pre_spike_times
                                if post_time - window <= float(t_pre) + float(syn.delay) <= post_time]
                    if arrivals:
                        contributors[pre].extend(arrivals)
                if len(contributors) < minimum:
                    continue
                groups.append({
                    "post_neuron": int(post),
                    "post_spike_time_ms": float(post_time),
                    "presynaptic_neurons": sorted(contributors),
                    "presynaptic_cell_count": len(contributors),
                    "arrival_times_ms": sorted(
                        arrival for values in contributors.values() for arrival in values
                    ),
                    "coincidence_window_ms": window,
                })
        return groups
    
    def reset(self):
        """Reset neural state (use only for fresh episodes, not between stages)."""
        for n in self.neurons:
            n.reset()
        for syn in self.synapses:
            syn.reset()
        self._active_synapses.clear()
        self._numpy_state = None
        self.assembly_bias[:] = 0.0
        self.time = 0.0
        
# =============================================================================
# 7. LAYER 5: CA1 READOUT
# =============================================================================

class CA1Readout:
    """Map CA3 activity back to the configured SQL/graph/text feature layout."""

    def __init__(self, n_ca3: int = 240, n_ca1: int = 180, seed: int = 77,
                 relation_bins: int = 12, relation_graph_dim: int = 80,
                 relation_lr: float = 0.05, sql_dim: int = 100,
                 graph_dim: int = 80, text_dim: int = 100):
        self.n_ca3 = int(n_ca3)
        self.n_ca1 = int(n_ca1)
        self.sql_dim = max(0, int(sql_dim))
        self.graph_dim = max(0, int(graph_dim))
        self.text_dim = max(0, int(text_dim))
        self.graph_offset = self.sql_dim
        self.text_offset = self.sql_dim + self.graph_dim
        self.feature_dim = self.text_offset + self.text_dim
        rng = np.random.RandomState(seed)
        # Random back-projection weights
        self.W = rng.randn(n_ca1, n_ca3) * 0.05
        self.bias = rng.randn(n_ca1) * 0.01
        self.relation_labels = ['WORKS_AT', 'FRIENDS_WITH', 'MANAGES', 'REPORTS_TO']
        self.relation_bins = max(4, int(relation_bins))
        self.relation_graph_dim = max(0, int(relation_graph_dim))
        self.relation_lr = float(relation_lr)
        # Temporal features = rate vector + onset vector + histogram + 7 summary stats.
        self.relation_feature_dim = self.n_ca3 * 2 + self.relation_bins + 7 + self.relation_graph_dim
        self.relation_prototypes: Dict[str, np.ndarray] = {
            rel: np.zeros(self.relation_feature_dim) for rel in self.relation_labels
        }
        self.relation_W = rng.randn(len(self.relation_labels), self.relation_feature_dim) * 0.01
        self.relation_bias = np.zeros(len(self.relation_labels))
        self.relation_counts = defaultdict(int)

    def _rate_vector(self, ca3_spikes: Dict[int, List[float]], duration: float) -> np.ndarray:
        r_ca3 = np.zeros(self.n_ca3)
        window = max(duration / 1000.0, 1e-6)
        for nid, times in ca3_spikes.items():
            if nid < self.n_ca3:
                r_ca3[nid] = len(times) / window
        return r_ca3

    def _normalized_rate_vector(self, ca3_spikes: Dict[int, List[float]], duration: float) -> np.ndarray:
        rates = self._rate_vector(ca3_spikes, duration)
        return rates / max(1.0, float(np.linalg.norm(rates)))

    def _normalized_rate_vector(self, ca3_spikes: Dict[int, List[float]], duration: float) -> np.ndarray:
        rates = self._rate_vector(ca3_spikes, duration)
        return rates / max(1.0, float(np.linalg.norm(rates)))

    def _temporal_features(self, ca3_spikes: Dict[int, List[float]], duration: float) -> np.ndarray:
        r_ca3 = self._rate_vector(ca3_spikes, duration)
        onset = np.ones(self.n_ca3)
        # Relation timing lives in the early milliseconds, so keep a short
        # normalization window instead of smearing everything across the full
        # retrieval duration.
        window = max(min(duration, 15.0), 1e-6)
        all_times: List[float] = []
        active_count = 0
        for nid, times in ca3_spikes.items():
            if nid < self.n_ca3 and times:
                onset[nid] = min(times) / window
                active_count += 1
                all_times.extend(float(t) for t in times)
        hist = np.zeros(self.relation_bins)
        if all_times:
            hist, _ = np.histogram(all_times, bins=self.relation_bins, range=(0.0, window))
            hist = hist.astype(float) / (float(hist.sum()) + 1e-6)
            mean_time = float(np.mean(all_times) / window)
            std_time = float(np.std(all_times) / window) if len(all_times) > 1 else 0.0
            min_time = float(np.min(all_times) / window)
            max_time = float(np.max(all_times) / window)
            early_fraction = float(np.mean(np.asarray(all_times) <= (0.25 * window)))
            late_fraction = float(np.mean(np.asarray(all_times) >= (0.75 * window)))
        else:
            mean_time = 0.0
            std_time = 0.0
            min_time = 0.0
            max_time = 0.0
            early_fraction = 0.0
            late_fraction = 0.0
        active_fraction = float(active_count / max(1, self.n_ca3))
        spike_density = float(len(all_times) / max(1, self.n_ca3))
        base = np.concatenate([r_ca3 / (np.linalg.norm(r_ca3) + 1e-6), onset, hist])
        extras = np.array([
            active_fraction,
            spike_density,
            mean_time,
            std_time,
            min_time,
            max_time,
            early_fraction - late_fraction,
        ], dtype=float)
        return np.concatenate([base, extras])

    def _relation_feature_vector(self, ca3_spikes: Dict[int, List[float]], duration: float,
                                 graph_recon: Optional[Dict[int, float]] = None) -> np.ndarray:
        return np.concatenate([
            self._temporal_features(ca3_spikes, duration),
            self._graph_features(graph_recon),
        ])

    def _graph_features(self, graph_recon: Optional[Dict[int, float]]) -> np.ndarray:
        if self.relation_graph_dim <= 0:
            return np.zeros(0, dtype=float)
        vec = np.zeros(self.relation_graph_dim, dtype=float)
        if graph_recon:
            for i in range(self.relation_graph_dim):
                vec[i] = float(graph_recon.get(self.graph_offset + i, 0.0))
        norm = np.linalg.norm(vec)
        if norm > 1e-9:
            vec = vec / norm
        return vec

    def _cosine(self, a: np.ndarray, b: np.ndarray) -> float:
        denom = (np.linalg.norm(a) * np.linalg.norm(b)) + 1e-6
        if denom <= 0:
            return 0.0
        return float(np.dot(a, b) / denom)

    def decode(self, ca3_spikes: Dict[int, List[float]], duration: float) -> np.ndarray:
        """Reconstruct rate vector from CA3 activity."""
        r_ca3 = self._normalized_rate_vector(ca3_spikes, duration)
        r_ca1 = self.W @ r_ca3 + self.bias
        return np.maximum(r_ca1, 0)  # ReLU
    
    def decode_sql(self, ca3_spikes: Dict[int, List[float]], duration: float) -> Dict[int, float]:
        """Decode the configured SQL feature slice."""
        r = self.decode(ca3_spikes, duration)
        return {i: r[i] for i in range(min(self.sql_dim, len(r)))}
    
    def decode_graph(self, ca3_spikes: Dict[int, List[float]], duration: float) -> Dict[int, float]:
        """Decode the configured graph feature slice using CA1 output indices."""
        r = self.decode(ca3_spikes, duration)
        end = min(self.graph_offset + self.graph_dim, len(r))
        return {i: r[i] for i in range(self.graph_offset, end)}

    def decode_text(self, ca3_spikes: Dict[int, List[float]], duration: float) -> Dict[int, float]:
        """Decode the configured text feature slice using CA1 output indices."""
        r = self.decode(ca3_spikes, duration)
        end = min(self.text_offset + self.text_dim, len(r))
        return {i: r[i] for i in range(self.text_offset, end)}

    def train(self, ca3_spikes: Dict[int, List[float]], target_sql: np.ndarray,
              target_graph: np.ndarray, duration: float, lr: float = 0.01,
              target_text: Optional[np.ndarray] = None):
        """Online associative learning for CA1 back-projection."""
        r_ca3 = self._normalized_rate_vector(ca3_spikes, duration)

        # Train against support vectors rather than raw counts to keep the
        # readout stable under stochastic spike counts.
        target = np.zeros(self.n_ca1)
        sql_len = min(self.sql_dim, len(target_sql), len(target))
        graph_len = min(
            self.graph_dim,
            len(target_graph),
            max(0, len(target) - self.graph_offset),
        )
        target[:sql_len] = np.asarray(target_sql[:sql_len], dtype=float)
        target[self.graph_offset:self.graph_offset + graph_len] = np.asarray(
            target_graph[:graph_len], dtype=float
        )
        if target_text is not None:
            text_len = min(
                self.text_dim,
                len(target_text),
                max(0, len(target) - self.text_offset),
            )
            target[self.text_offset:self.text_offset + text_len] = np.asarray(
                target_text[:text_len], dtype=float
            )

        pred = self.W @ r_ca3 + self.bias
        error = target - pred
        self.W += lr * np.outer(error, r_ca3)
        self.bias += lr * error
        self.W = np.clip(self.W, -2.0, 2.0)
        self.bias = np.clip(self.bias, -1.0, 1.0)

    def update_relation_head(self, ca3_spikes: Dict[int, List[float]], duration: float,
                             relation_label: Optional[str],
                             graph_recon: Optional[Dict[int, float]] = None,
                             lr: Optional[float] = None) -> None:
        """Update the focused relation classifier from retrieval-style features."""
        if relation_label is None:
            return
        relation_label = str(relation_label)
        if relation_label not in self.relation_prototypes:
            self.relation_labels.append(relation_label)
            self.relation_prototypes[relation_label] = np.zeros(self.relation_feature_dim)
            self.relation_W = np.vstack([self.relation_W, np.zeros((1, self.relation_feature_dim))])
            self.relation_bias = np.append(self.relation_bias, 0.0)
            self.relation_counts[relation_label] = 0

        features = self._relation_feature_vector(ca3_spikes, duration, graph_recon)
        count = self.relation_counts[relation_label]
        proto = self.relation_prototypes[relation_label]
        self.relation_prototypes[relation_label] = (count * proto + features) / float(count + 1)
        self.relation_counts[relation_label] = count + 1

        rel_idx = self.relation_labels.index(relation_label)
        target = np.zeros(len(self.relation_labels), dtype=float)
        target[rel_idx] = 1.0
        scores = self.relation_W @ features + self.relation_bias
        error = target - scores
        norm = max(1.0, np.linalg.norm(features))
        rel_lr = self.relation_lr if lr is None else float(lr)
        self.relation_W += rel_lr * np.outer(error, features / norm)
        self.relation_bias += rel_lr * error
        self.relation_W = np.clip(self.relation_W, -3.0, 3.0)
        self.relation_bias = np.clip(self.relation_bias, -3.0, 3.0)

    def decode_relation(self, ca3_spikes: Dict[int, List[float]], duration: float,
                        graph_recon: Optional[Dict[int, float]] = None,
                        timing_only: bool = False) -> Tuple[Optional[str], float]:
        """Classify the temporal relation using learned CA3 spike features."""
        features = self._relation_feature_vector(ca3_spikes, duration, graph_recon)
        temporal_dim = self.n_ca3 * 2 + self.relation_bins + 7
        if timing_only:
            features = features[:temporal_dim]
        proto_scores = np.array([
            self._cosine(features, proto[:temporal_dim] if timing_only else proto)
            for label, proto in self.relation_prototypes.items()
        ], dtype=float)
        weights = self.relation_W[:, :temporal_dim] if timing_only else self.relation_W
        linear_scores = np.tanh(weights @ features + self.relation_bias)
        scores = 0.5 * proto_scores + 0.5 * linear_scores
        trained = np.asarray([self.relation_counts[label] > 0 for label in self.relation_labels])
        scores = np.where(trained, scores, -np.inf)
        best_label: Optional[str] = None
        best_score = -np.inf
        for idx, label in enumerate(self.relation_labels):
            score = float(scores[idx]) if idx < len(scores) else -np.inf
            if score > best_score:
                best_score = score
                best_label = label
        if best_label is None:
            return None, 0.0
        logits = scores - np.max(scores)
        exp = np.exp(logits - np.max(logits))
        denom = float(np.sum(exp)) + 1e-9
        confidence = float(np.max(exp) / denom) if denom > 0 else float(max(best_score, 0.0))
        return best_label, confidence


# =============================================================================
# 8. MULTI-MODAL MEMORY SYSTEM
# =============================================================================

class MultiModalMemory:
    """
    Complete system: Encoders → EC → DG → CA3 → CA1.
    Implements continuous two-stage encoding protocol.
    """
    
    def __init__(self, use_text: bool = False, seed: int = 42,
                 ca3_exc: int = 240, ca3_inh: int = 60,
                 dg_bridge_fanout: int = 12, dg_bridge_lr: float = 0.02,
                 dg_bridge_gain: float = 180.0,
                 dg_bridge_random_probability: float = 0.008,
                 text_use_pretrained: bool = True,
                 dg_output_dim: int = 1200, dg_target_sparsity: float = 0.02,
                 dg_weight_scale: float = 0.08,
                 ca1_n: Optional[int] = None, ca1_train_epochs: int = 12,
                 ca1_train_lr: float = 0.03, ca1_relation_lr: float = 0.05,
                 ca1_relation_bins: int = 12,
                 ca1_relation_train_cue_fraction: float = 0.4,
                 ca1_relation_probe_fractions: Tuple[float, ...] = (1.0, 0.4),
                 ca3_recurrent_scale: float = 1.0,
                 enable_istdp: bool = True,
                 enable_synaptic_scaling: bool = False,
                 synaptic_scaling_rate: float = 0.01,
                 enable_theta_gating: bool = False,
                 enable_theta_oscillator: bool = False,
                 theta_frequency_hz: float = 8.0,
                 encode_theta_phase: float = 0.0,
                 retrieve_theta_phase: float = 3.141592653589793,
                 ec_ca3_gain: float = 120.0,
                 ec_ca3_fanout: int = 4,
                 enable_temporal_context: bool = False,
                 temporal_context_dim: int = 64,
                 enable_delay_learning: bool = False,
                 enable_stdp: bool = True,
                 enable_assembly_reinforcement: bool = True,
                 enable_dg_bridge_learning: bool = True,
                 use_dg_bridge: bool = True,
                 learn_dg_dictionary: bool = True,
                 keep_episode_history: bool = True,
                 neural_only: bool = False,
                 record_spike_traces: bool = True,
                 dg_neurogenesis: bool = False,
                 dg_recruitment_similarity_threshold: float = 0.55,
                 masked_cue_replay_modality: Optional[str] = None,
                 masked_cue_replay_fraction: float = 0.4,
                 masked_cue_replay_lr: float = 0.01,
                 ca3_neuron_backend: str = "python",
                 learned_text_sparse_code: bool = False,
                 text_sparse_code_lr: float = 0.02,
                 conductance_based_synapses: bool = False):
        self.use_text = use_text
        self.seed = seed
        self.dg_bridge_fanout = dg_bridge_fanout
        self.dg_bridge_lr = max(0.0, float(dg_bridge_lr))
        self.dg_bridge_gain = max(0.0, float(dg_bridge_gain))
        self.dg_bridge_random_probability = float(np.clip(dg_bridge_random_probability, 0.0, 1.0))
        self.text_use_pretrained = text_use_pretrained
        self.learned_text_sparse_code = bool(learned_text_sparse_code)
        self.ca3_recurrent_scale = max(0.0, float(ca3_recurrent_scale))
        self.conductance_based_synapses = bool(conductance_based_synapses)
        self.enable_theta_oscillator = bool(enable_theta_oscillator)
        self.enable_theta_gating = bool(enable_theta_gating or self.enable_theta_oscillator)
        self.theta_frequency_hz = float(theta_frequency_hz)
        if not np.isfinite(self.theta_frequency_hz) or self.theta_frequency_hz <= 0.0:
            raise ValueError("theta_frequency_hz must be finite and positive")
        self.encode_theta_phase = float(encode_theta_phase)
        self.retrieve_theta_phase = float(retrieve_theta_phase)
        self.ec_ca3_gain = max(0.0, float(ec_ca3_gain))
        self.ec_ca3_fanout = max(1, int(ec_ca3_fanout))
        self.enable_temporal_context = bool(enable_temporal_context)
        self.enable_delay_learning = bool(enable_delay_learning)
        self.enable_stdp = bool(enable_stdp)
        self.enable_assembly_reinforcement = bool(enable_assembly_reinforcement)
        self.enable_dg_bridge_learning = bool(enable_dg_bridge_learning)
        self.use_dg_bridge = bool(use_dg_bridge)
        self.learn_dg_dictionary = bool(learn_dg_dictionary)
        self.dg_neurogenesis = bool(dg_neurogenesis)
        self.ca3_neuron_backend = str(ca3_neuron_backend)
        self.dg_recruitment_similarity_threshold = float(
            np.clip(dg_recruitment_similarity_threshold, -1.0, 1.0)
        )
        if masked_cue_replay_modality not in {None, "sql", "graph", "text"}:
            raise ValueError("masked_cue_replay_modality must be None, 'sql', 'graph', or 'text'")
        if masked_cue_replay_modality == "text" and not use_text:
            raise ValueError("text masked-cue replay requires use_text=True")
        self.masked_cue_replay_modality = masked_cue_replay_modality
        self.masked_cue_replay_fraction = float(
            np.clip(masked_cue_replay_fraction, 0.0, 1.0)
        )
        self.masked_cue_replay_lr = max(0.0, float(masked_cue_replay_lr))
        self.masked_cue_replay_presentations = 0
        self.masked_cue_replay_synaptic_updates = 0
        self.masked_cue_replay_history: List[Dict[str, int]] = []
        self.neural_only = bool(neural_only)
        self.keep_episode_history = bool(keep_episode_history) and not self.neural_only
        self.record_spike_traces = bool(record_spike_traces) and not self.neural_only
        self.ca1_train_epochs = max(1, int(ca1_train_epochs))
        self.ca1_train_lr = float(ca1_train_lr)
        self.ca1_relation_lr = float(ca1_relation_lr)
        self.ca1_relation_train_cue_fraction = float(np.clip(ca1_relation_train_cue_fraction, 0.0, 1.0))
        self.ca1_relation_probe_fractions = tuple(
            float(np.clip(frac, 0.0, 1.0)) for frac in (ca1_relation_probe_fractions or (1.0, 0.4))
        )
        self.sql_enc = SQLEncoder(seed=seed)
        self.graph_enc = GraphEncoder(seed=seed)
        self.text_enc = TextEncoder(
            seed=seed + 17,
            use_pretrained=text_use_pretrained,
            learned_sparse_code=self.learned_text_sparse_code,
            sparse_code_lr=text_sparse_code_lr,
        ) if use_text else None
        
        # Derive shared EC dimensions from the encoder layouts so the cue and
        # storage paths cannot silently drift when a modality size changes.
        text_dim = self.text_enc.TOTAL if self.text_enc is not None else 0
        ec_dim = self.sql_enc.TOTAL + self.graph_enc.TOTAL + text_dim
        self.ec = EntorhinalCortex(n_sql=self.sql_enc.TOTAL,
                                   n_graph=self.graph_enc.TOTAL,
                                   n_text=text_dim)
        self.temporal_context = TemporalContextModel(
            input_dim=ec_dim,
            context_dim=temporal_context_dim,
            seed=seed + 73,
        )
        
        # DG
        self.dg = DentateGyrus(
            input_dim=ec_dim,
            output_dim=dg_output_dim,
            target_sparsity=dg_target_sparsity,
            seed=seed + 31,
            weight_scale=dg_weight_scale,
            recruit_unseen=self.dg_neurogenesis,
            recruitment_similarity_threshold=self.dg_recruitment_similarity_threshold,
        )
        
        # CA3
        self.ca3 = CA3Attractor(
            n_e=ca3_exc,
            n_i=ca3_inh,
            seed=seed + 47,
            recurrent_scale=self.ca3_recurrent_scale,
            enable_istdp=enable_istdp,
            enable_synaptic_scaling=enable_synaptic_scaling,
            synaptic_scaling_rate=synaptic_scaling_rate,
            neuron_backend=self.ca3_neuron_backend,
            conductance_based_synapses=self.conductance_based_synapses,
        )
        
        # CA1
        ca1_feature_dim = self.sql_enc.TOTAL + self.graph_enc.TOTAL + text_dim
        # Preserve the historical 40-unit reserve while deriving all actual
        # modality boundaries from the active encoder layouts.
        ca1_total = int(ca1_n if ca1_n is not None else ca1_feature_dim + 40)
        self.ca1 = CA1Readout(
            n_ca3=self.ca3.n_e,
            n_ca1=ca1_total,
            seed=seed + 59,
            relation_bins=ca1_relation_bins,
            relation_graph_dim=self.graph_enc.TOTAL,
            relation_lr=ca1_relation_lr,
            sql_dim=self.sql_enc.TOTAL,
            graph_dim=self.graph_enc.TOTAL,
            text_dim=text_dim,
        )
        
        # Build the DG bridge used by recall.
        self._build_input_pathways()

        # Engram storage
        self.engrams: List[Set[int]] = []  # List of active CA3 neuron sets
        self.episode_targets: Dict[int, Dict[str, np.ndarray]] = {}
        self.episode_records: List[EpisodeRecord] = []
        self._records_by_id: Dict[int, EpisodeRecord] = {}
        self.temporal_links: Dict[int, Dict[str, Optional[int]]] = {}
        self.episode_count = 0

    def encoder_manifest(self) -> Dict[str, Any]:
        """Describe active encoder variants for reproducible experiment manifests."""
        text = None
        if self.text_enc is not None:
            text = {
                "variant": self.text_enc.encoder_variant,
                "requested_model": self.text_enc.pretrained_model_name,
                "pretrained_loaded": self.text_enc._pretrained_model is not None,
                "fallback_reason": self.text_enc.pretrained_load_error,
                "learned_sparse_code": bool(self.text_enc.learned_sparse_code),
                "sparse_code_lr": float(self.text_enc.sparse_code_lr),
            }
        return {
            "sql": "field-specific population rates + deterministic sparse categorical codebook",
            "sql_numeric_contract": {
                "salary_above": float(self.sql_enc.SALARY_CODE_MIN),
                "salary_code_max": float(self.sql_enc.SALARY_CODE_MAX),
                "salary_code_bits": int(self.sql_enc.SALARY_CODE_BITS),
                "salary_relative_error_tolerance": float(
                    self.sql_enc.SALARY_RELATIVE_ERROR_TOLERANCE
                ),
                "salary_tolerance_scope": "direct encode/decode of the quantized high-range code, not trained CA1 readout",
            },
            "graph": "role-separated sparse entity/relation codes + relation timing",
            "text": text,
            "feature_dimensions": {
                "sql": int(self.sql_enc.TOTAL),
                "graph": int(self.graph_enc.TOTAL),
                "text": int(self.text_enc.TOTAL if self.text_enc is not None else 0),
                "ec": int(self.ec.dim),
                "dg": int(self.dg.output_dim),
                "ca3_total": int(self.ca3.N),
                "ca1_output": int(self.ca1.n_ca1),
            },
            "ca1_feature_offsets": {
                "sql": 0,
                "graph": int(self.ca1.graph_offset),
                "text": int(self.ca1.text_offset),
                "feature_end": int(self.ca1.feature_dim),
            },
            "graph_population_offsets": {
                "source": int(self.graph_enc.SOURCE_OFFSET),
                "relation": int(self.graph_enc.RELATION_OFFSET),
                "target": int(self.graph_enc.TARGET_OFFSET),
                "neurons_per_role": int(self.graph_enc.N_PER_NODE),
            },
            "graph_codebook": {
                "entity_codes_allocated": int(len(self.graph_enc.node_codes)),
                "entity_code_capacity": int(math.comb(self.graph_enc.N_PER_NODE, self.graph_enc.K_ACTIVE)),
                "relation_codes_allocated": int(len(self.graph_enc.relation_codes)),
                "relation_code_capacity": int(math.comb(self.graph_enc.N_PER_NODE, 3)),
                "collision_checked": True,
                "learned_embeddings": False,
            },
            "dg_neurogenesis": {
                "enabled": bool(self.dg.recruit_unseen),
                "similarity_threshold": float(self.dg.recruitment_similarity_threshold),
                "allocated_units": int(np.count_nonzero(self.dg.allocated_units)),
                "recruited_units": int(np.count_nonzero(self.dg.recruited_units)),
                "unused_units": int(np.count_nonzero(~self.dg.allocated_units)),
            },
            "dg": "random normalized projection + lateral inhibition + winner adaptation",
            "masked_cue_replay": {
                "enabled": self.masked_cue_replay_modality is not None,
                "modality": self.masked_cue_replay_modality,
                "sql_field_fraction": self.masked_cue_replay_fraction,
                "learning_rate": self.masked_cue_replay_lr,
                "update_rule": "bounded activity-based correction; no spike-arrival eligibility",
                "internal_presentations": int(self.masked_cue_replay_presentations),
                "synaptic_updates": int(self.masked_cue_replay_synaptic_updates),
            },
            "temporal_context": {
                "enabled": self.enable_temporal_context,
                "variant": "leaky distributed context; preceding-event state is associated with CA3",
                "context_dim": self.temporal_context.context_dim,
                "decay": self.temporal_context.decay,
            },
            "theta_gating": {
                "enabled": self.enable_theta_gating,
                "oscillator_enabled": self.enable_theta_oscillator,
                "frequency_hz": float(self.theta_frequency_hz),
                "encode_phase_rad": self.encode_theta_phase,
                "retrieve_phase_rad": self.retrieve_theta_phase,
                "phase_source": (
                    "continuous CA3 theta oscillator from role phase; retrieval phase can be overridden per query"
                    if self.enable_theta_oscillator else
                    "fixed role phase; retrieval phase can be overridden per query"
                ),
            },
            "synaptic_scaling": {
                "enabled": self.ca3.enable_synaptic_scaling,
                "rate": self.ca3.synaptic_scaling_rate,
                "target": "initial total excitatory input per CA3 excitatory neuron",
            },
            "simulation_backend": {
                "ca3_neuron_backend": self.ca3.neuron_backend,
                "synapse_backend": "event_driven_python_objects",
                "conductance_based_synapses": self.ca3.conductance_based_synapses,
                "synapse_dynamics": (
                    "voltage-dependent single-compartment conductance with excitatory/inhibitory reversal potentials and a difference-of-exponentials kernel"
                    if self.ca3.conductance_based_synapses else
                    "current-based difference-of-exponentials"
                ),
                "accelerated_csr_backend": False,
            },
        }

    def _spikes_to_counts(self, spikes: Dict[int, List[float]], dim: int) -> np.ndarray:
        counts = np.zeros(dim)
        for nid, times in spikes.items():
            if 0 <= nid < dim:
                counts[nid] = len(times)
        return counts

    def _prepare_encoded_inputs(
        self,
        sql_spikes: Dict[int, List[float]],
        graph_spikes: Dict[int, List[float]],
        text_spikes: Dict[int, List[float]],
        *,
        duration: float,
        update_novelty: bool,
        include_dg: bool,
        update_dg_state: Optional[bool] = None,
        temporal_context_state: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """Build common EC/DG/CA3 features from already encoded modalities."""
        x_sql = self._spikes_to_counts(sql_spikes, self.sql_enc.TOTAL)
        x_graph = self._spikes_to_counts(graph_spikes, self.graph_enc.TOTAL)
        text_dim = self.text_enc.TOTAL if self.text_enc is not None else self.ec.n_text
        x_text = self._spikes_to_counts(text_spikes, text_dim) if text_spikes else np.zeros(text_dim)
        x_ec = np.concatenate([x_sql, x_graph, x_text])

        energy, M_base = self.ec.compute_novelty(
            sql_spikes,
            graph_spikes,
            text_spikes if text_spikes else None,
            duration=duration,
            update_state=update_novelty,
        )
        dg_input = x_ec / (float(np.linalg.norm(x_ec)) + 1e-9)
        if update_dg_state is None:
            update_dg_state = include_dg
        dg_active, dg_activity = self.dg.encode_with_activity(
            dg_input, update_state=bool(update_dg_state)
        )
        dg_spikes = (
            self.dg.to_spikes(dg_active, t_offset=0.5, activity=dg_activity)
            if include_dg else {}
        )
        context_state = (
            self.temporal_context.state.copy()
            if temporal_context_state is None
            else np.asarray(temporal_context_state, dtype=float).copy()
        )
        context_spikes = (
            self.temporal_context.encode(context_state)
            if self.enable_temporal_context else {}
        )
        ca3_inputs = self._build_ca3_inputs(
            sql_spikes, graph_spikes, text_spikes, dg_spikes,
            include_ec=True, include_dg=include_dg,
            context_spikes=context_spikes,
        )
        return {
            "sql_spikes": sql_spikes,
            "graph_spikes": graph_spikes,
            "text_spikes": text_spikes,
            "x_sql": x_sql,
            "x_graph": x_graph,
            "x_text": x_text,
            "x_ec": x_ec,
            "energy": energy,
            "M_base": M_base,
            "dg_active": dg_active,
            "dg_activity": dg_activity,
            "dg_spikes": dg_spikes,
            "temporal_context_before": context_state,
            "temporal_context_spikes": context_spikes,
            **ca3_inputs,
        }

    def _prepare_modalities(self, sql_row: Dict, graph_edge: Optional[Tuple], text: Optional[str],
                            duration: float = 10.0,
                            update_novelty: bool = False) -> Dict[str, Any]:
        sql_spikes = self.sql_enc.encode(sql_row)
        graph_spikes = self.graph_enc.encode(graph_edge) if graph_edge else {}
        text_spikes: Dict[int, List[float]] = {}
        if text and self.text_enc:
            text_spikes = self.text_enc.encode(text, update_state=bool(update_novelty))
        return self._prepare_encoded_inputs(
            sql_spikes, graph_spikes, text_spikes,
            duration=duration,
            update_novelty=update_novelty,
            include_dg=True,
            temporal_context_state=self.temporal_context.state,
        )

    def _prepare_cues(self, sql_cue: Optional[Dict] = None,
                      graph_cue: Optional[Tuple] = None,
                      text_cue: Optional[str] = None,
                      duration: float = 10.0,
                      sql_field_mask: Optional[Sequence[str]] = None,
                      include_dg: bool = False,
                      temporal_context_state: Optional[np.ndarray] = None) -> Dict[str, Any]:
        sql_spikes = (
            self.sql_enc.encode_masked(sql_cue, sql_field_mask)
            if sql_cue and sql_field_mask is not None
            else self.sql_enc.encode(sql_cue) if sql_cue else {}
        )
        graph_spikes = self.graph_enc.encode(graph_cue) if graph_cue else {}
        text_spikes: Dict[int, List[float]] = {}
        if text_cue and self.text_enc:
            text_spikes = self.text_enc.encode(text_cue, update_state=False)
        return self._prepare_encoded_inputs(
            sql_spikes, graph_spikes, text_spikes,
            duration=duration,
            update_novelty=False,
            include_dg=include_dg,
            update_dg_state=False,
            temporal_context_state=temporal_context_state,
        )

    def _build_ca3_inputs(self, sql_spikes: Dict[int, List[float]],
                          graph_spikes: Dict[int, List[float]],
                          text_spikes: Dict[int, List[float]],
                          dg_spikes: Dict[int, List[float]],
                          include_ec: bool = False,
                          include_dg: Optional[bool] = None,
                          context_spikes: Optional[Dict[int, List[float]]] = None) -> Dict[str, Any]:
        """Build the CA3 stream from DG encoding and/or direct EC recall input."""
        dg_inputs = {f"dg:{nid}": times for nid, times in dg_spikes.items()}
        ca3_inputs: Dict[str, List[float]] = {}
        if include_dg is None:
            include_dg = self.use_dg_bridge
        if self.use_dg_bridge and include_dg:
            ca3_inputs.update(dg_inputs)
        if include_ec:
            ca3_inputs.update({f"ec_sql:{nid}": times for nid, times in sql_spikes.items()})
            ca3_inputs.update({f"ec_graph:{nid}": times for nid, times in graph_spikes.items()})
            ca3_inputs.update({f"ec_text:{nid}": times for nid, times in text_spikes.items()})
            ca3_inputs.update({f"ec_context:{nid}": times for nid, times in (context_spikes or {}).items()})
        raw_modality_sources = [
            name for name, spikes in (
                ("sql", sql_spikes),
                ("graph", graph_spikes),
                ("text", text_spikes),
            )
            if spikes
        ]

        pathways = sorted({
            "dg" if key.startswith("dg:") else
            "ec_context" if key.startswith("ec_context:") else
            "ec_sql" if key.startswith("ec_sql:") else
            "ec_graph" if key.startswith("ec_graph:") else
            "ec_text" if key.startswith("ec_text:") else "other"
            for key in ca3_inputs
        })
        allowed_pathways = {"dg", "ec_sql", "ec_graph", "ec_text", "ec_context"}
        return {
            "ca3_inputs": ca3_inputs,
            "ca3_input_sources": pathways,
            "ca3_input_count": len(ca3_inputs),
            "dg_inputs": dg_inputs,
            "dg_input_count": len(dg_inputs),
            "raw_modality_sources": raw_modality_sources,
            "raw_modality_source_count": len(raw_modality_sources),
            "pure_ec_dg_ca3": bool(ca3_inputs) and set(pathways).issubset(allowed_pathways),
        }

    def _cue_window_ms(self, inputs: Dict[str, List[float]], minimum: float = 10.0) -> float:
        """Return a cue-present window long enough for encoded timing and axonal delays."""
        latest_arrival = 0.0
        for pre_id, times in inputs.items():
            synapses = self.ca3.input_synapses.get(pre_id, ())
            if times and synapses:
                latest_arrival = max(
                    latest_arrival,
                    max(float(value) for value in times) + max(float(syn.delay) for syn in synapses),
                )
        return max(float(minimum), latest_arrival + 1.0)

    def _readout_to_ec_inputs(self, sql_recon: Dict[int, float],
                              graph_recon: Dict[int, float],
                              text_recon: Dict[int, float],
                              top_k: int = 16) -> Dict[str, List[float]]:
        """Turn CA1 readout activity into sparse EC reinstatement events."""
        reinstated: Dict[str, List[float]] = {}
        limit = max(1, int(top_k))
        modality_rows = (
            ("ec_sql:", sql_recon, 0),
            ("ec_graph:", graph_recon, self.ca1.graph_offset),
            ("ec_text:", text_recon, self.ca1.text_offset),
        )
        for prefix, values, offset in modality_rows:
            active = [
                (int(neuron) - offset, float(value))
                for neuron, value in values.items()
                if float(value) > 0.0
            ]
            active.sort(key=lambda pair: (-pair[1], pair[0]))
            for rank, (neuron, _score) in enumerate(active[:limit]):
                reinstated[f"{prefix}{neuron}"] = [0.5 + 0.1 * rank]
        return reinstated

    def _update_temporal_links(self, episode_id: int):
        if episode_id < 0:
            return
        prev_id = episode_id - 1 if episode_id > 0 else None
        next_id = None
        if prev_id is not None and prev_id in self.temporal_links:
            self.temporal_links[prev_id]["next"] = episode_id
        self.temporal_links[episode_id] = {
            "prev": prev_id,
            "next": next_id,
        }

    def _get_episode_record(self, episode_id: int) -> EpisodeRecord:
        try:
            return self._records_by_id[int(episode_id)]
        except KeyError:
            raise KeyError(f"Unknown episode_id: {episode_id}") from None

    def _event_key(self, sql_row: Dict[str, Any], graph_edge: Tuple[int, str, int],
                   text: Optional[str]) -> str:
        normalized_sql = tuple(sorted((sql_row or {}).items()))
        normalized_graph = tuple(graph_edge) if graph_edge is not None else tuple()
        normalized_text = text or ""
        payload = repr((normalized_sql, normalized_graph, normalized_text))
        return hashlib.sha1(payload.encode()).hexdigest()

    def get_episode_provenance(self, episode_id: int) -> Dict[str, Any]:
        """Return exact source provenance for a stored episode."""
        record = self._get_episode_record(episode_id)
        return {
            'episode_id': record.episode_id,
            'engram_id': record.engram_id,
            'timestamp': record.timestamp,
            'sql_row': dict(record.sql_row),
            'graph_edge': tuple(record.graph_edge),
            'text': record.text,
            'energy': float(record.energy),
            'neuromodulator': float(record.neuromodulator),
            'familiar': bool(record.familiar),
            'ca3_assembly_size': len(record.ca3_assembly),
            'dg_assembly_size': len(record.dg_assembly),
            'predecessor_episode_id': record.predecessor_episode_id,
            'successor_episode_id': record.successor_episode_id,
        }

    def exact_lookup(self, episode_id: int, field: Optional[str] = None,
                     default: Any = None) -> Any:
        """Return the exact stored value for an episode or one of its source fields."""
        record = self._get_episode_record(episode_id)
        if field is None:
            return dict(record.sql_row)
        if field == 'graph_edge':
            return tuple(record.graph_edge)
        if field == 'text':
            return record.text if record.text is not None else default
        if field == 'provenance':
            return self.get_episode_provenance(episode_id)
        return record.sql_row.get(field, default)

    def ingest_event_stream(self, events: Iterable[Any], dedupe: bool = True,
                            only_novel: bool = False, consolidate: bool = True) -> Dict[str, Any]:
        """Ingest a stream of events after deduplication and novelty filtering."""
        stats = {
            'received': 0,
            'unique': 0,
            'deduplicated': 0,
            'stored': 0,
            'filtered': 0,
        }
        seen: Set[str] = set()

        for event in events:
            stats['received'] += 1
            if isinstance(event, dict):
                sql_row = dict(event.get('sql_row', {}))
                graph_edge = tuple(event.get('graph_edge', (0, 'WORKS_AT', 0)))  # type: ignore[arg-type]
                text = event.get('text')
                episode_time = event.get('episode_time')
                event_consolidate = bool(event.get('consolidate', consolidate))
            else:
                try:
                    sql_row, graph_edge, text = event[:3]
                except Exception:
                    continue
                episode_time = event[3] if len(event) > 3 else None
                event_consolidate = consolidate

            key = self._event_key(sql_row, graph_edge, text)
            if dedupe and key in seen:
                stats['deduplicated'] += 1
                continue
            seen.add(key)
            stats['unique'] += 1

            prepared = self._prepare_modalities(
                sql_row, graph_edge, text, duration=10.0, update_novelty=True,
            )
            if only_novel and prepared['M_base'] < 2:
                stats['filtered'] += 1
                continue

            self.encode_episode(
                sql_row,
                graph_edge,
                text=text,
                episode_time=episode_time,
                consolidate=event_consolidate,
                _prepared=prepared,
            )
            stats['stored'] += 1

        return stats

    def evaluate_modality_dropout(self, duration: float = 50.0) -> Dict[str, Any]:
        """Measure retrieval quality under every available modality subset."""
        if not self.episode_records:
            return {'subset_scores': {}, 'mean_score': 0.0}

        modalities = ['sql', 'graph']
        if self.use_text:
            modalities.append('text')

        subset_scores: Dict[str, float] = {}
        for size in range(1, len(modalities) + 1):
            for subset in combinations(modalities, size):
                scores: List[float] = []
                for record in self.episode_records:
                    sql_cue = record.sql_row if 'sql' in subset else None
                    graph_cue = record.graph_edge if 'graph' in subset else None
                    text_cue = record.text if ('text' in subset and self.use_text) else None
                    retrieved = self.retrieve(
                        sql_cue=sql_cue,
                        graph_cue=graph_cue,
                        text_cue=text_cue,
                        duration=duration,
                    )
                    scores.append(self._jaccard(retrieved['ca3_active'], record.ca3_assembly))
                subset_scores['+'.join(subset)] = float(np.mean(scores)) if scores else 0.0

        best_subset = max(subset_scores, key=subset_scores.get) if subset_scores else ''
        worst_subset = min(subset_scores, key=subset_scores.get) if subset_scores else ''
        return {
            'subset_scores': subset_scores,
            'mean_score': float(np.mean(list(subset_scores.values()))) if subset_scores else 0.0,
            'best_subset': best_subset,
            'best_score': float(subset_scores.get(best_subset, 0.0)) if best_subset else 0.0,
            'worst_subset': worst_subset,
            'worst_score': float(subset_scores.get(worst_subset, 0.0)) if worst_subset else 0.0,
        }

    def evaluate_false_retrieval_rate(self, duration: float = 50.0,
                                      margin: float = 0.0) -> Dict[str, Any]:
        """Measure how often an impostor assembly competes with the target."""
        if not self.episode_records:
            return {'false_retrieval_rate': 0.0, 'false_retrieval_count': 0, 'num_records': 0}

        false_retrievals = 0
        target_overlaps: List[float] = []
        impostor_overlaps: List[float] = []
        margins: List[float] = []

        for idx, record in enumerate(self.episode_records):
            retrieved = self.retrieve(
                sql_cue=record.sql_row,
                graph_cue=record.graph_edge,
                text_cue=record.text,
                duration=duration,
            )
            target_overlap = self._jaccard(retrieved['ca3_active'], record.ca3_assembly)
            impostor_scores = [
                self._jaccard(retrieved['ca3_active'], other.ca3_assembly)
                for other_idx, other in enumerate(self.episode_records)
                if other_idx != idx
            ]
            best_impostor = max(impostor_scores) if impostor_scores else 0.0
            target_overlaps.append(target_overlap)
            impostor_overlaps.append(best_impostor)
            margins.append(target_overlap - best_impostor)
            if best_impostor >= target_overlap - margin:
                false_retrievals += 1

        return {
            'false_retrieval_rate': float(false_retrievals / len(self.episode_records)),
            'false_retrieval_count': false_retrievals,
            'mean_target_overlap': float(np.mean(target_overlaps)),
            'mean_best_impostor_overlap': float(np.mean(impostor_overlaps)),
            'mean_margin': float(np.mean(margins)),
            'num_records': len(self.episode_records),
        }

    def _reinforce_dg_bridge(self, dg_active: Set[int], ca3_active: Set[int], modulation: float = 1.0):
        """Hebbian reinforcement for the learned DG→CA3 bridge."""
        if not dg_active or not ca3_active:
            return

        active_pre_ids = {f"dg:{nid}" for nid in dg_active}
        for post in ca3_active:
            if post >= self.ca3.n_e:
                continue
            for syn in self.ca3.incoming[post]:
                if syn.pre in active_pre_ids and syn.w > 0:
                    syn.w = float(np.clip(syn.w + self.dg_bridge_lr * modulation, syn.w_min, syn.w_max))

    def _masked_cue_replay(
        self,
        target_assembly: Set[int],
        sql_row: Dict[str, Any],
        graph_edge: Optional[Tuple],
        text: Optional[str],
    ) -> Dict[str, int]:
        """Train direct EC→CA3 weights from one internally replayed partial cue."""
        modality = self.masked_cue_replay_modality
        if modality is None:
            return {"presentations": 0, "synaptic_updates": 0, "recruited_cells": 0}

        if modality == "sql":
            selected_fields = self._partial_sql_fields(
                sql_row, self.masked_cue_replay_fraction
            )
            sql_spikes = self.sql_enc.encode_masked(sql_row, selected_fields)
            graph_spikes: Dict[int, List[float]] = {}
            text_spikes: Dict[int, List[float]] = {}
        elif modality == "graph":
            sql_spikes = {}
            graph_spikes = self.graph_enc.encode(graph_edge) if graph_edge else {}
            text_spikes = {}
        else:
            sql_spikes = {}
            graph_spikes = {}
            text_spikes = (
                self.text_enc.encode(text, update_state=False)
                if self.text_enc is not None and text
                else {}
            )

        cue_inputs = self._build_ca3_inputs(
            sql_spikes,
            graph_spikes,
            text_spikes,
            {},
            include_ec=True,
            include_dg=False,
        )["ca3_inputs"]
        if not cue_inputs:
            return {"presentations": 0, "synaptic_updates": 0, "recruited_cells": 0}

        self.ca3.reset()
        cue_duration = self._cue_window_ms(cue_inputs)
        self.ca3.run(cue_duration, cue_inputs, M=0.0)
        replay_duration = max(0.0, 50.0 - cue_duration)
        if replay_duration > 0.0:
            self.ca3.run(replay_duration, {}, M=0.0)
        recruited = self.ca3.get_active_neurons(threshold=1)

        target = set(int(neuron) for neuron in target_assembly)
        missed = target - recruited
        incorrect = recruited - target
        updates = 0
        for pre_id in cue_inputs:
            for synapse in self.ca3.input_synapses.get(pre_id, ()):
                if synapse.post in missed:
                    updated_weight = min(synapse.w_max, synapse.w + self.masked_cue_replay_lr)
                elif synapse.post in incorrect:
                    updated_weight = max(synapse.w_min, synapse.w - self.masked_cue_replay_lr)
                else:
                    continue
                if updated_weight != synapse.w:
                    synapse.w = float(updated_weight)
                    updates += 1

        self.masked_cue_replay_presentations += 1
        self.masked_cue_replay_synaptic_updates += updates
        return {
            "presentations": 1,
            "synaptic_updates": int(updates),
            "recruited_cells": int(len(recruited)),
        }

    def input_pathway_profile(
        self, input_spikes: Mapping[str, Sequence[float]]
    ) -> Dict[str, Dict[str, float]]:
        """Report realized fan-out and effective drive for active input sources."""
        profile: Dict[str, Dict[str, float]] = {}
        for source, times in input_spikes.items():
            if not times:
                continue
            synapses = self.ca3.input_synapses.get(str(source), ())
            profile[str(source)] = {
                "source_spike_events": int(len(times)),
                "realized_edge_count": int(len(synapses)),
                "weight_sum": float(sum(synapse.w for synapse in synapses)),
                "effective_weight_sum": float(sum(
                    synapse.w * synapse.gain for synapse in synapses
                )),
                "absolute_effective_weight_sum": float(sum(
                    abs(synapse.w * synapse.gain) for synapse in synapses
                )),
            }
        return profile

    def _build_input_pathways(self):
        """Create DG storage and direct EC perforant-path synapses."""
        rng = np.random.RandomState(self.seed)

        def connect_group(offset: int, count: int, delay_low: float, delay_high: float,
                          gain: float, base_weight: float, random_p: float,
                          anchor_count: int, prefix: str = "",
                          learnable_delay: bool = False):
            """
            Give every source neuron at least a few CA3 targets and then add a
            sparse random fan-out. This keeps the prototype sparse while making
            it much less likely that the active part of CA3 is never stimulated.
            """
            # Spread guaranteed DG fan-out across the full CA3 population.
            # Capping this at 16 made every sparse DG code excite combinations
            # of the same small set of CA3 cells. Randomized fixed targets avoid
            # adjacent, highly correlated CA3 target pairs while staying
            # deterministic for a given network seed.
            anchor_limit = self.ca3.n_e
            for src in range(count):
                pre_id = f"{prefix}{offset + src}" if prefix else str(offset + src)
                effective_anchor_count = min(anchor_limit, anchor_count)
                anchor_posts = [
                    int(post) for post in rng.choice(anchor_limit, effective_anchor_count, replace=False)
                ]
                for rank, post in enumerate(anchor_posts):
                    weight = base_weight + 0.08 * (anchor_count - rank)
                    delay = rng.uniform(delay_low, delay_high)
                    self.ca3.add_input_synapse(
                        pre_id, post, weight, delay, gain=gain,
                        learnable_delay=learnable_delay,
                    )

                for post in range(self.ca3.n_e):
                    if post in anchor_posts:
                        continue
                    if rng.random() < random_p:
                        weight = rng.uniform(base_weight - 0.05, base_weight + 0.05)
                        delay = rng.uniform(delay_low, delay_high)
                        self.ca3.add_input_synapse(
                            pre_id, post, weight, delay, gain=gain,
                            learnable_delay=learnable_delay,
                        )

        # DG inputs: explicit "dg:<nid>" bridge with plastic feedforward synapses.
        connect_group(offset=0, count=self.dg.output_dim, delay_low=2.0, delay_high=5.0,
                      gain=self.dg_bridge_gain, base_weight=0.58,
                      random_p=self.dg_bridge_random_probability,
                      anchor_count=max(2, self.dg_bridge_fanout // 4), prefix="dg:")

        # Sparse, plastic EC→CA3 perforant paths carry partial cues directly
        # during recall. DG remains the strong, sparse storage route.
        ec_routes = (
            ("ec_sql:", self.sql_enc.TOTAL),
            ("ec_graph:", self.graph_enc.TOTAL),
            ("ec_text:", self.text_enc.TOTAL if self.text_enc is not None else 0),
        )
        if self.enable_temporal_context:
            ec_routes += (("ec_context:", self.temporal_context.context_dim),)
        for prefix, count in ec_routes:
            connect_group(
                offset=0,
                count=count,
                delay_low=0.5,
                delay_high=2.5,
                gain=self.ec_ca3_gain,
                base_weight=0.34,
                random_p=0.002,
                anchor_count=self.ec_ca3_fanout,
                prefix=prefix,
                learnable_delay=self.enable_delay_learning,
            )
    
    def encode_episode(self, sql_row: Dict, graph_edge: Optional[Tuple],
                       text: Optional[str] = None,
                       episode_time: Optional[float] = None,
                       consolidate: bool = True,
                       _prepared: Optional[Dict[str, Any]] = None,
                       train_ca1: bool = True) -> Dict:
        """
        Two-stage encoding with CONTINUOUS state.
        Stage 1 (10ms): Pre-activation, M=0
        Stage 2 (50ms): Plasticity, M=1 or 2
        """
        prepared = _prepared or self._prepare_modalities(
            sql_row, graph_edge, text, duration=10.0, update_novelty=True,
        )
        sql_spikes = prepared["sql_spikes"]
        graph_spikes = prepared["graph_spikes"]
        text_spikes = prepared["text_spikes"]
        x_sql = prepared["x_sql"]
        x_graph = prepared["x_graph"]
        x_text = prepared["x_text"]
        x_ec = prepared["x_ec"]
        energy = prepared["energy"]
        M_base = prepared["M_base"]
        dg_active = prepared["dg_active"]
        dg_spikes = prepared["dg_spikes"]
        ca3_inputs = prepared["ca3_inputs"]
        temporal_context_before = prepared.get(
            "temporal_context_before", self.temporal_context.state.copy()
        )

        # Let DG adapt its dictionary online so sparse codes become episode-
        # specific rather than remaining a fixed random projection.
        if self.learn_dg_dictionary or self.dg.recruit_unseen:
            self.dg.update(x_ec, dg_active)

        # 2. Stage 1: present the full temporally encoded cue without plasticity.
        cue_duration = self._cue_window_ms(ca3_inputs)
        self.ca3.reset()
        encode_phase = self.encode_theta_phase if self.enable_theta_gating else None
        theta_frequency = self.theta_frequency_hz if self.enable_theta_oscillator else None
        self.ca3.run(cue_duration, ca3_inputs, M=0.0,
                     phase=encode_phase, phase_mode="encode",
                     theta_frequency_hz=theta_frequency)
        ca3_pre_activation = self.ca3.get_active_neurons(threshold=1)
        
        # Familiarity comes from the learned EC prediction error. Do not scan
        # the engram table and merge distinct episodes by set overlap.
        is_familiar = bool(M_base < 2)
        
        # Determine M for plasticity
        M = float(M_base) if self.enable_stdp else 0.0
        replay_duration = 5.0 if consolidate else 0.0
        total_duration = cue_duration + 50.0 + replay_duration

        # 3. Stage 2 follows a one-shot cue with a blank interval. Re-presenting
        # the cue here would measure driven firing, not recurrent completion.
        ca3_spikes = self.ca3.run(
            50.0, {}, M=M, apply_homeostasis=True,
            phase=encode_phase, phase_mode="encode",
            theta_frequency_hz=theta_frequency,
        )
        ca3_active = self.ca3.get_active_neurons(threshold=1)
        ca3_plasticity_active = set(ca3_active)
        if self.enable_assembly_reinforcement:
            self.ca3.reinforce_assembly(ca3_active, ca3_inputs, modulation=float(M_base))
        if self.use_dg_bridge and self.enable_dg_bridge_learning:
            self._reinforce_dg_bridge(dg_active, ca3_active, modulation=float(M_base))
        if consolidate:
            ca3_spikes = self.ca3.run(replay_duration, {}, M=0.0, apply_homeostasis=False)
            ca3_active = self.ca3.get_active_neurons(threshold=1)
        
        # Keep episode identity even when two episodes recruit overlapping
        # CA3 cells. Pattern similarity is evaluated separately from storage.
        self.engrams.append(set(ca3_active))
        engram_id = len(self.engrams) - 1

        # Train CA1 to associate CA3 engrams with the SQL and Graph support.
        sql_support = (x_sql > 0).astype(float)
        graph_support = (x_graph > 0).astype(float)
        text_support = (x_text > 0).astype(float) if x_text.size else None
        if train_ca1:
            for _ in range(self.ca1_train_epochs):
                self.ca1.train(
                    ca3_spikes,
                    sql_support,
                    graph_support,
                    duration=total_duration,
                    lr=self.ca1_train_lr,
                    target_text=text_support,
                )

        if train_ca1 and graph_edge and self.ca1_relation_lr > 0.0 and self.ca1_relation_train_cue_fraction > 0.0:
            relation_label = graph_edge[1] if len(graph_edge) > 1 else None
            relation_probes = []
            for frac in self.ca1_relation_probe_fractions:
                if frac >= 0.999:
                    relation_probes.append({
                        "sql_cue": sql_row,
                        "graph_cue": graph_edge,
                        "text_cue": text,
                    })
                else:
                    relation_probes.append({
                        "sql_cue": self._partial_sql_row(sql_row, self.ca1_relation_train_cue_fraction if frac <= 0.0 else frac),
                        "graph_cue": graph_edge if frac >= 0.5 else None,
                        "text_cue": text if (self.use_text and frac >= 0.5) else None,
                    })

            if not relation_probes:
                relation_probes = [{"sql_cue": self._partial_sql_row(sql_row, self.ca1_relation_train_cue_fraction)}]

            for probe in relation_probes:
                relation_probe = self.retrieve(
                    sql_cue=probe.get("sql_cue"),
                    graph_cue=probe.get("graph_cue"),
                    text_cue=probe.get("text_cue"),
                    duration=50.0,
                )
                self.ca1.update_relation_head(
                    relation_probe["ca3_spikes"],
                    duration=float(relation_probe.get("duration", 50.0)),
                    relation_label=relation_label,
                    graph_recon=relation_probe.get("graph_reconstruction"),
                    lr=self.ca1_relation_lr,
                )

            if self.keep_episode_history and len(self.episode_records) <= 8:
                # Early-corpus rehearsal keeps the relation prototypes aligned
                # with the current memory state while the dataset is still tiny.
                for record in self.episode_records:
                    for frac in self.ca1_relation_probe_fractions:
                        if frac >= 0.999:
                            rel_probe = self.retrieve(sql_cue=record.sql_row, graph_cue=record.graph_edge, text_cue=record.text, duration=50.0)
                        else:
                            rel_cue = self._partial_sql_row(record.sql_row, min(self.ca1_relation_train_cue_fraction, frac))
                            rel_probe = self.retrieve(
                                sql_cue=rel_cue,
                                graph_cue=record.graph_edge if frac >= 0.5 else None,
                                text_cue=record.text if (self.use_text and frac >= 0.5) else None,
                                duration=50.0,
                            )
                        self.ca1.update_relation_head(
                            rel_probe["ca3_spikes"],
                            duration=float(rel_probe.get("duration", 50.0)),
                            relation_label=record.graph_edge[1] if len(record.graph_edge) > 1 else None,
                            graph_recon=rel_probe.get("graph_reconstruction"),
                            lr=self.ca1_relation_lr,
                        )

        episode_id = self.episode_count
        if self.keep_episode_history:
            self.episode_targets[engram_id] = {
                'sql_support': sql_support,
                'graph_support': graph_support,
                'text_support': text_support if text_support is not None else np.zeros(0),
            }

            record = EpisodeRecord(
                episode_id=episode_id,
                engram_id=engram_id,
                timestamp=float(episode_time if episode_time is not None else episode_id),
                sql_row=dict(sql_row),
                graph_edge=tuple(graph_edge or ()),
                text=text,
                energy=float(energy),
                neuromodulator=float(M),
                familiar=bool(is_familiar),
                ca3_assembly=set(ca3_active),
                dg_assembly=set(dg_active),
                ca3_spikes=({nid: spikes.copy() for nid, spikes in ca3_spikes.items()}
                            if self.record_spike_traces else {}),
                sql_spikes=({nid: times.copy() for nid, times in sql_spikes.items()}
                            if self.record_spike_traces else {}),
                graph_spikes=({nid: times.copy() for nid, times in graph_spikes.items()}
                              if self.record_spike_traces else {}),
                text_spikes=({nid: times.copy() for nid, times in text_spikes.items()}
                             if self.record_spike_traces else {}),
                predecessor_episode_id=episode_id - 1 if episode_id > 0 else None,
                temporal_context_before=(
                    np.asarray(temporal_context_before, dtype=float).copy()
                    if self.enable_temporal_context else None
                ),
            )
            self.episode_records.append(record)
            self._records_by_id[episode_id] = record
            if len(self.episode_records) > 1:
                self.episode_records[-2].successor_episode_id = episode_id
            self._update_temporal_links(episode_id)

        if self.enable_temporal_context:
            context_after = self.temporal_context.advance(x_ec)
            if self.keep_episode_history and self.episode_records:
                self.episode_records[-1].temporal_context_after = context_after
            
        self.episode_count += 1
        masked_replay = self._masked_cue_replay(
            ca3_active, sql_row, graph_edge, text
        )
        if masked_replay["presentations"]:
            history_row = {
                "episode_id": int(episode_id),
                **masked_replay,
            }
            self.masked_cue_replay_history.append(history_row)
        
        return {
            'energy': float(energy),
            'M_base': M_base,
            'M': M,
            'familiar': is_familiar,
            'ca3_active': ca3_active,
            'ca3_spikes': ca3_spikes,
            'ca3_pre_activation': ca3_pre_activation,
            'ca3_plasticity_active': ca3_plasticity_active,
            'dg_active': dg_active,
            'engram_id': engram_id,
            'episode_id': episode_id,
            'masked_cue_replay': masked_replay,
        }
    
    def retrieve(self, sql_cue: Optional[Dict] = None, 
                 graph_cue: Optional[Tuple] = None,
                 text_cue: Optional[str] = None,
                 duration: float = 50.0,
                 temporal_context_state: Optional[np.ndarray] = None,
                 sql_field_mask: Optional[Sequence[str]] = None,
                 use_dg: bool = False,
                 theta_phase: Optional[float] = None,
                 input_spike_dropout: float = 0.0,
                 input_spike_jitter_ms: float = 0.0,
                 input_value_noise_std: float = 0.0,
                 noise_seed: Optional[int] = None,
                 reentrant_iterations: int = 0,
                 reentrant_top_k: int = 16) -> Dict:
        """
        Retrieval with partial cue. No learning (M=0).
        Returns CA3 activity and CA1 reconstruction.
        """
        dropout = float(input_spike_dropout)
        jitter_ms = float(input_spike_jitter_ms)
        value_noise_std = float(input_value_noise_std)
        if not np.isfinite(dropout) or not 0.0 <= dropout <= 1.0:
            raise ValueError("input_spike_dropout must be finite and in [0, 1]")
        if (not np.isfinite(jitter_ms) or not np.isfinite(value_noise_std)
                or jitter_ms < 0.0 or value_noise_std < 0.0):
            raise ValueError("input timing jitter and value noise must be finite and nonnegative")
        noise_rng = np.random.RandomState(self.seed if noise_seed is None else int(noise_seed))
        perturbed_sql = dict(sql_cue or {})
        if value_noise_std > 0.0:
            for key, value in tuple(perturbed_sql.items()):
                if isinstance(value, (int, float, np.number)) and not isinstance(value, (bool, np.bool_)):
                    scale = max(abs(float(value)), 1.0)
                    perturbed_sql[key] = float(value) + float(noise_rng.normal(0.0, value_noise_std * scale))

        prepared = self._prepare_cues(
            perturbed_sql or None, graph_cue, text_cue, duration=duration,
            sql_field_mask=sql_field_mask,
            include_dg=bool(use_dg),
            temporal_context_state=temporal_context_state,
        )
        inputs: Dict[str, List[float]] = {}
        for pre_id, times in prepared["ca3_inputs"].items():
            kept_times = [
                float(t) for t in times
                if dropout <= 0.0 or float(noise_rng.random_sample()) >= dropout
            ]
            if jitter_ms > 0.0 and kept_times:
                kept_times = [
                    max(0.0, float(t + noise_rng.normal(0.0, jitter_ms)))
                    for t in kept_times
                ]
            if kept_times:
                inputs[pre_id] = sorted(kept_times)
        dg_active = prepared["dg_active"]
        energy = prepared["energy"]
        M_base = prepared["M_base"]

        self.ca3.reset()
        requested_duration = max(0.0, float(duration))
        pre_duration = self._cue_window_ms(inputs)
        effective_theta_phase = (
            self.retrieve_theta_phase if theta_phase is None else float(theta_phase)
        )
        phase_argument = effective_theta_phase if self.enable_theta_gating else None
        theta_frequency = self.theta_frequency_hz if self.enable_theta_oscillator else None

        def decode_current(spikes: Dict[int, List[float]], duration_ms: float) -> Dict[str, Any]:
            sql = self.ca1.decode_sql(spikes, duration_ms)
            graph = self.ca1.decode_graph(spikes, duration_ms)
            text = self.ca1.decode_text(spikes, duration_ms) if self.use_text else {}
            relation, confidence = self.ca1.decode_relation(
                spikes, duration_ms, graph_recon=graph
            )
            return {
                "sql_reconstruction": sql,
                "graph_reconstruction": graph,
                "text_reconstruction": text,
                "relation_prediction": relation,
                "relation_confidence": confidence,
            }

        input_delivery: Dict[str, Dict[str, int]] = {}

        def accumulate_delivery(delivery: Dict[str, Dict[str, int]]) -> None:
            for pathway, counts in delivery.items():
                target = input_delivery.setdefault(pathway, {"spike_events": 0, "synapse_events": 0})
                target["spike_events"] += int(counts.get("spike_events", 0))
                target["synapse_events"] += int(counts.get("synapse_events", 0))

        ca3_spikes = self.ca3.run(
            pre_duration, inputs, M=0.0,
            phase=phase_argument, phase_mode="retrieve",
            theta_frequency_hz=theta_frequency,
        )
        cue_window_spikes = {
            neuron: [time for time in times if 0.0 <= time < pre_duration]
            for neuron, times in ca3_spikes.items()
        }
        activity_runs = [dict(self.ca3.last_run_stats)]
        accumulate_delivery(self.ca3.last_input_delivery)
        # Duration is the requested total simulation time. Extend it when
        # needed so every encoded spike and delayed axonal event reaches CA3.
        effective_duration = max(requested_duration, pre_duration)
        completion_duration = effective_duration - pre_duration
        simulated_duration_total = effective_duration
        early_post_cue_spikes: Dict[int, List[float]] = {}
        late_post_cue_spikes: Dict[int, List[float]] = {}
        if completion_duration > 0:
            # Cue once, then separate early and late blank periods so their
            # activity cannot be mistaken for cue-driven firing.
            early_duration = completion_duration / 2.0
            ca3_spikes = self.ca3.run(
                early_duration, {}, M=0.0,
                phase=phase_argument, phase_mode="retrieve",
                theta_frequency_hz=theta_frequency,
            )
            activity_runs.append(dict(self.ca3.last_run_stats))
            early_end = pre_duration + early_duration
            early_post_cue_spikes = {
                neuron: [time for time in times if pre_duration <= time < early_end]
                for neuron, times in ca3_spikes.items()
            }
            late_duration = completion_duration - early_duration
            if late_duration > 0.0:
                ca3_spikes = self.ca3.run(
                    late_duration, {}, M=0.0,
                    phase=phase_argument, phase_mode="retrieve",
                    theta_frequency_hz=theta_frequency,
                )
                activity_runs.append(dict(self.ca3.last_run_stats))
                late_post_cue_spikes = {
                    neuron: [time for time in times if early_end <= time < effective_duration]
                    for neuron, times in ca3_spikes.items()
                }

        reconstruction = decode_current(ca3_spikes, effective_duration)
        iterations_completed = 0
        for _iteration in range(max(0, min(4, int(reentrant_iterations)))):
            reinstated = self._readout_to_ec_inputs(
                reconstruction["sql_reconstruction"],
                reconstruction["graph_reconstruction"],
                reconstruction["text_reconstruction"],
                top_k=reentrant_top_k,
            )
            if not reinstated:
                break
            combined_inputs = {key: list(times) for key, times in inputs.items()}
            for pre_id, times in reinstated.items():
                combined_inputs.setdefault(pre_id, []).extend(times)
                combined_inputs[pre_id].sort()

            self.ca3.reset()
            reentrant_pre_duration = self._cue_window_ms(combined_inputs)
            ca3_spikes = self.ca3.run(
                reentrant_pre_duration, combined_inputs, M=0.0,
                phase=phase_argument, phase_mode="retrieve",
                theta_frequency_hz=theta_frequency,
            )
            activity_runs.append(dict(self.ca3.last_run_stats))
            accumulate_delivery(self.ca3.last_input_delivery)
            effective_duration = max(requested_duration, reentrant_pre_duration)
            simulated_duration_total += effective_duration
            reentrant_completion_duration = effective_duration - reentrant_pre_duration
            if reentrant_completion_duration > 0.0:
                ca3_spikes = self.ca3.run(
                    reentrant_completion_duration, {}, M=0.0,
                    phase=phase_argument, phase_mode="retrieve",
                    theta_frequency_hz=theta_frequency,
                )
                activity_runs.append(dict(self.ca3.last_run_stats))
            reconstruction = decode_current(ca3_spikes, effective_duration)
            iterations_completed += 1

        activity_stats = {
            key: int(sum(run.get(key, 0) for run in activity_runs))
            for key in (
                "ca3_spike_events",
                "synaptic_current_evaluations",
                "synaptic_spike_propagations",
            )
        }
        active_neuron_count = len(self.ca3.get_active_neurons(threshold=1))
        activity_stats.update({
            "simulated_duration_ms": float(simulated_duration_total),
            "reentrant_iterations_completed": int(iterations_completed),
            "theta_gating_enabled": bool(self.enable_theta_gating),
            "conductance_based_synapses": bool(self.ca3.conductance_based_synapses),
            "theta_oscillator_enabled": bool(self.enable_theta_oscillator),
            "theta_frequency_hz": (
                float(self.theta_frequency_hz) if self.enable_theta_oscillator else None
            ),
            "theta_cycles_simulated": (
                float(self.theta_frequency_hz * simulated_duration_total / 1000.0)
                if self.enable_theta_oscillator else None
            ),
            "theta_phase_rad": (float(effective_theta_phase) if self.enable_theta_gating else None),
            "theta_cue_gain": (
                float(np.clip(0.5 * (1.0 - np.cos(effective_theta_phase)), 0.0, 1.0))
                if self.enable_theta_gating else 1.0
            ),
            "input_spike_dropout_probability": dropout,
            "input_spike_jitter_ms": jitter_ms,
            "input_value_noise_std_relative": value_noise_std,
            "noise_seed": int(self.seed if noise_seed is None else noise_seed),
            "ca3_active_neuron_count": int(active_neuron_count),
            "ca3_population_size": int(self.ca3.n_e),
            "ca3_active_fraction": float(active_neuron_count / max(1, self.ca3.n_e)),
            "ca3_population_sparsity": float(1.0 - active_neuron_count / max(1, self.ca3.n_e)),
            "input_spike_events": int(sum(row.get("spike_events", 0) for row in input_delivery.values())),
            "input_synapse_deliveries": int(sum(row.get("synapse_events", 0) for row in input_delivery.values())),
            "device_energy_measured": False,
            "device_energy_estimate_joules": None,
            "energy_status": "not_measured",
        })
        
        return {
            'ca3_active': self.ca3.get_active_neurons(threshold=1),
            'ca3_spikes': ca3_spikes,
            'ca3_cue_spikes': cue_window_spikes,
            'ca3_early_post_cue_spikes': early_post_cue_spikes,
            'ca3_late_post_cue_spikes': late_post_cue_spikes,
            'retrieval_stage_windows_ms': {
                'cue': [0.0, float(pre_duration)],
                'early_post_cue': [
                    float(pre_duration),
                    float(pre_duration + completion_duration / 2.0),
                ],
                'late_post_cue': [
                    float(pre_duration + completion_duration / 2.0),
                    float(effective_duration),
                ],
            },
            **reconstruction,
            'dg_active': dg_active,
            'energy': float(energy),
            'M_base': M_base,
            'duration': effective_duration,
            'ca3_input_delivery': input_delivery,
            'ca3_input_sources': sorted(input_delivery),
            'activity_stats': activity_stats,
            'reentrant_iterations_completed': iterations_completed,
        }

    def evaluate_architecture_purity(self, sample_index: int = 0) -> Dict[str, Any]:
        """Summarize whether recall uses only routed EC/DG→CA3 pathways."""
        sample: Dict[str, Any] = {}
        if self.episode_records:
            idx = max(0, min(int(sample_index), len(self.episode_records) - 1))
            record = self.episode_records[idx]
            sample = self.retrieve(
                sql_cue=record.sql_row,
                graph_cue=record.graph_edge,
                text_cue=record.text,
                duration=50.0,
            )

        delivery = sample.get("ca3_input_delivery", {})
        ca3_input_sources = sorted(delivery)
        allowed_pathways = {"dg", "ec_sql", "ec_graph", "ec_text", "ec_context"}
        pure_path = bool(delivery) and set(ca3_input_sources).issubset(allowed_pathways)
        delivered_events = int(sum(row.get("spike_events", 0) for row in delivery.values()))
        delivered_synapse_events = int(sum(row.get("synapse_events", 0) for row in delivery.values()))
        raw_modalities = sorted({
            key.removeprefix("ec_").split(":", 1)[0]
            for key in ca3_input_sources if key.startswith("ec_")
        })
        return {
            "pure_ec_dg_ca3": pure_path,
            "path_valid": pure_path,
            "ca3_input_sources": ca3_input_sources,
            "ca3_input_source_count": len(ca3_input_sources),
            "ca3_input_count": delivered_events,
            "ca3_synapse_event_count": delivered_synapse_events,
            "dg_input_count": int(delivery.get("dg", {}).get("spike_events", 0)),
            "raw_modality_sources": raw_modalities,
            "raw_modality_source_count": len(raw_modalities),
            "evaluation_status": "measured" if delivery else "not_measured",
        }
    
    def compute_graph_retrieval_accuracy(self, retrieved: Dict, 
                                          target_edge: Tuple[int, str, int]) -> Dict:
        """
        Measure actual graph reconstruction quality.
        target_edge: (node_a, relation, node_b)
        """
        node_a, rel, node_b = target_edge
        duration = float(retrieved.get('duration', 50.0))
        graph_recon = retrieved.get('graph_reconstruction', {})
        graph_offset = self.ca1.graph_offset
        source_slice = np.array([graph_recon.get(graph_offset + i, 0.0) for i in range(self.graph_enc.N_PER_NODE)])
        target_slice = np.array([graph_recon.get(graph_offset + self.graph_enc.TARGET_OFFSET + i, 0.0)
                                 for i in range(self.graph_enc.N_PER_NODE)])

        expected_source = self.graph_enc.get_active_neurons(node_a, 'source')
        expected_target = self.graph_enc.get_active_neurons(node_b, 'target')

        def top_k_overlap(slice_vec: np.ndarray, expected: Set[int]) -> float:
            if not expected:
                return 0.0
            k = min(len(expected), len(slice_vec))
            if k <= 0 or not np.any(slice_vec > 0.0):
                return 0.0
            expected_local = set(int(i % self.graph_enc.N_PER_NODE) for i in expected)
            threshold = float(np.partition(slice_vec, -k)[-k])
            above = {
                int(index) for index, value in enumerate(slice_vec)
                if float(value) > threshold
            }
            tied = {
                int(index) for index, value in enumerate(slice_vec)
                if np.isclose(float(value), threshold, rtol=0.0, atol=1e-12)
            }
            slots = max(0, k - len(above))
            expected_hits = len(above & expected_local)
            if tied:
                expected_hits += slots * len(tied & expected_local) / len(tied)
            return expected_hits / max(1, len(expected_local))

        source_node_accuracy = top_k_overlap(source_slice, expected_source)
        target_node_accuracy = top_k_overlap(target_slice, expected_target)

        source_scores = {
            node: float(np.sum(source_slice[list(code)]))
            for node, code in self.graph_enc.node_codes.items()
        }
        target_scores = {
            node: float(np.sum(target_slice[list(code)]))
            for node, code in self.graph_enc.node_codes.items()
        }
        def classify_node(
            scores: Dict[Any, float], expected_node: Any
        ) -> Tuple[Optional[Any], float, int]:
            if not scores:
                return None, 0.0, 0
            best_score = max(scores.values())
            if best_score <= 0.0:
                return None, 0.0, 0
            winners = [node for node, score in scores.items()
                       if np.isclose(score, best_score, rtol=0.0, atol=1e-12)]
            accuracy = 1.0 / len(winners) if expected_node in winners else 0.0
            winner = min(winners, key=lambda node: (type(node).__name__, repr(node)))
            return winner, accuracy, len(winners)

        predicted_source_node, source_node_classification, source_node_tie_count = classify_node(
            source_scores, node_a
        )
        predicted_target_node, target_node_classification, target_node_tie_count = classify_node(
            target_scores, node_b
        )

        # Timing score is relation decoding from CA3 spike features alone. It
        # no longer compares arbitrary numeric relation labels or delays.
        relation_pred, relation_conf = self.ca1.decode_relation(
            retrieved.get('ca3_spikes', {}), duration, timing_only=True
        )

        relation_accuracy = float(relation_pred == rel)
        edge_accuracy = source_node_classification * target_node_classification * relation_accuracy
        structure_accuracy = float(np.mean([source_node_accuracy, target_node_accuracy, relation_accuracy]))

        target_graph_outputs = {graph_offset + nid for nid in expected_target}
        graph_values = np.asarray([
            float(graph_recon.get(index, 0.0))
            for index in range(graph_offset, graph_offset + self.graph_enc.TOTAL)
        ])
        graph_k = min(10, len(graph_values))
        if graph_k and np.any(graph_values > 0.0):
            threshold = float(np.partition(graph_values, -graph_k)[-graph_k])
            above = {
                graph_offset + int(index)
                for index, value in enumerate(graph_values)
                if float(value) > threshold
            }
            tied = {
                graph_offset + int(index)
                for index, value in enumerate(graph_values)
                if np.isclose(float(value), threshold, rtol=0.0, atol=1e-12)
            }
            slots = max(0, graph_k - len(above))
            overlap_count = len(above & target_graph_outputs)
            overlap_count += (
                slots * len(tied & target_graph_outputs) / len(tied)
                if tied else 0.0
            )
            graph_top_overlap = overlap_count / max(1, len(target_graph_outputs))
        else:
            graph_top_overlap = 0.0
        matching_records = [record for record in self.episode_records
                            if record.graph_edge == target_edge]
        ca3_active = {
            int(neuron) for neuron in retrieved.get('ca3_active', set())
            if 0 <= int(neuron) < self.ca3.n_e
        }
        target_assembly_overlap: Optional[float] = None
        target_assembly_precision: Optional[float] = None
        target_assembly_jaccard: Optional[float] = None
        if len(matching_records) == 1 and matching_records[0].ca3_assembly:
            assembly = matching_records[0].ca3_assembly
            shared = len(ca3_active & assembly)
            target_assembly_overlap = shared / len(assembly)
            target_assembly_precision = shared / len(ca3_active) if ca3_active else 0.0
            target_assembly_jaccard = shared / len(ca3_active | assembly)
        
        return {
            'src_neurons_active': int(round(source_node_accuracy * max(1, len(expected_source)))),
            'tgt_neurons_active': int(round(target_node_accuracy * max(1, len(expected_target)))),
            'source_node_accuracy': float(source_node_accuracy),
            'target_node_accuracy': float(target_node_accuracy),
            'source_node_classification': source_node_classification,
            'target_node_classification': target_node_classification,
            'predicted_source_node': predicted_source_node,
            'predicted_target_node': predicted_target_node,
            'source_node_top_tie_count': source_node_tie_count,
            'target_node_top_tie_count': target_node_tie_count,
            'source_node_silent': predicted_source_node is None,
            'target_node_silent': predicted_target_node is None,
            'relation_accuracy': relation_accuracy,
            'edge_accuracy': float(edge_accuracy),
            'temporal_delay_accuracy': float(relation_accuracy),
            'temporal_relation_accuracy': float(relation_accuracy),
            'temporal_metric_definition': 'exact relation decoding from CA3 temporal/rate features; graph reconstruction excluded',
            'structure_accuracy': structure_accuracy,
            'ca3_population_activity_pct': len(ca3_active) / self.ca3.n_e * 100,
            'ca3_target_assembly_recall': target_assembly_overlap,
            'ca3_target_assembly_precision': target_assembly_precision,
            'ca3_target_assembly_jaccard': target_assembly_jaccard,
            'graph_recon_top_overlap': float(graph_top_overlap),
            'relation_prediction': relation_pred,
            'relation_confidence': relation_conf,
        }

    def evaluate_separation(self, duration: float = 50.0) -> Dict[str, Any]:
        """Measure CA3 separation against all stored impostor episodes."""
        if not self.episode_records:
            return {
                'target_overlap_mean': 0.0,
                'best_impostor_overlap_mean': 0.0,
                'separation_margin_mean': 0.0,
                'separation_top1_accuracy': 0.0,
                'separation_strict_top1_accuracy': 0.0,
                'top_tie_count': 0,
                'silent_query_count': 0,
                'retrieval_stage_metrics': {},
                'mean_pairwise_assembly_overlap': 0.0,
                'max_pairwise_assembly_overlap': 0.0,
                'num_records': 0,
            }

        target_overlaps: List[float] = []
        best_impostor_overlaps: List[float] = []
        margins: List[float] = []
        expected_top1: List[float] = []
        strict_wins = 0
        top_tie_count = 0
        silent_query_count = 0
        pairwise_overlaps: List[float] = []
        stage_metrics: Dict[str, Dict[str, List[float]]] = {
            stage: {"margins": [], "recall": [], "strict_wins": [], "ties": [], "silent": []}
            for stage in ("cue", "early_post_cue", "late_post_cue")
        }

        for idx, record in enumerate(self.episode_records):
            retrieved = self.retrieve(
                sql_cue=record.sql_row,
                graph_cue=record.graph_edge,
                text_cue=record.text,
                duration=duration,
            )
            target_overlap = self._jaccard(retrieved['ca3_active'], record.ca3_assembly)

            impostor_scores: List[float] = []
            for other_idx, other in enumerate(self.episode_records):
                if other_idx == idx:
                    continue
                impostor_scores.append(self._jaccard(retrieved['ca3_active'], other.ca3_assembly))

            best_impostor = max(impostor_scores) if impostor_scores else 0.0
            target_overlaps.append(target_overlap)
            best_impostor_overlaps.append(best_impostor)
            margins.append(target_overlap - best_impostor)
            silent = not retrieved['ca3_active']
            tied_top_count = 1 + sum(
                np.isclose(score, target_overlap, rtol=0.0, atol=1e-12)
                for score in impostor_scores
            )
            target_is_top = target_overlap >= best_impostor - 1e-12
            expected_top1.append(
                (1.0 / tied_top_count) if target_is_top and not silent else 0.0
            )
            strict_wins += int(target_overlap > best_impostor + 1e-12 and not silent)
            top_tie_count += int(target_is_top and tied_top_count > 1)
            silent_query_count += int(silent)
            for stage, spikes_key in (
                ("cue", "ca3_cue_spikes"),
                ("early_post_cue", "ca3_early_post_cue_spikes"),
                ("late_post_cue", "ca3_late_post_cue_spikes"),
            ):
                stage_spikes = retrieved.get(spikes_key, {})
                stage_active = {
                    int(neuron)
                    for neuron, times in stage_spikes.items()
                    if 0 <= int(neuron) < self.ca3.n_e and times
                }
                stage_target = self._jaccard(stage_active, record.ca3_assembly)
                stage_impostors = [
                    self._jaccard(stage_active, other.ca3_assembly)
                    for other_index, other in enumerate(self.episode_records)
                    if other_index != idx
                ]
                stage_best = max(stage_impostors) if stage_impostors else 0.0
                stage_is_silent = not stage_active
                stage_tied = 1 + sum(
                    np.isclose(score, stage_target, rtol=0.0, atol=1e-12)
                    for score in stage_impostors
                )
                stage_is_top = stage_target >= stage_best - 1e-12
                stage_metrics[stage]["margins"].append(stage_target - stage_best)
                stage_metrics[stage]["recall"].append(
                    (1.0 / stage_tied) if stage_is_top and not stage_is_silent else 0.0
                )
                stage_metrics[stage]["strict_wins"].append(
                    float(stage_target > stage_best + 1e-12 and not stage_is_silent)
                )
                stage_metrics[stage]["ties"].append(
                    float(stage_is_top and stage_tied > 1)
                )
                stage_metrics[stage]["silent"].append(float(stage_is_silent))

        for i, record_i in enumerate(self.episode_records):
            for j in range(i + 1, len(self.episode_records)):
                pairwise_overlaps.append(self._jaccard(record_i.ca3_assembly, self.episode_records[j].ca3_assembly))

        stage_summary = {
            stage: {
                "mean_target_margin": float(np.mean(values["margins"])) if values["margins"] else 0.0,
                "expected_recall_at_1": float(np.mean(values["recall"])) if values["recall"] else 0.0,
                "strict_top1_accuracy": float(np.mean(values["strict_wins"])) if values["strict_wins"] else 0.0,
                "top_tie_count": int(sum(values["ties"])),
                "silent_query_count": int(sum(values["silent"])),
                "query_count": int(len(values["recall"])),
            }
            for stage, values in stage_metrics.items()
        }
        return {
            'target_overlap_mean': float(np.mean(target_overlaps)),
            'best_impostor_overlap_mean': float(np.mean(best_impostor_overlaps)),
            'separation_margin_mean': float(np.mean(margins)),
            'separation_top1_accuracy': float(np.mean(expected_top1)),
            'separation_strict_top1_accuracy': float(strict_wins / len(self.episode_records)),
            'false_retrieval_rate': float(1.0 - np.mean(expected_top1)),
            'top_tie_count': int(top_tie_count),
            'silent_query_count': int(silent_query_count),
            'retrieval_stage_metrics': stage_summary,
            'mean_pairwise_assembly_overlap': float(np.mean(pairwise_overlaps)) if pairwise_overlaps else 0.0,
            'max_pairwise_assembly_overlap': float(np.max(pairwise_overlaps)) if pairwise_overlaps else 0.0,
            'num_records': len(self.episode_records),
        }

    def evaluate_continuity(self) -> Dict[str, Any]:
        """Return assembly overlap diagnostics; link consistency is metadata-only.

        Episode predecessor/successor pointers are assigned by insertion order,
        so their consistency is not evidence of neural sequence recall.
        """
        if len(self.episode_records) < 2:
            return {
                'adjacent_overlap_mean': 0.0,
                'non_adjacent_overlap_mean': 0.0,
                'continuity_margin_mean': 0.0,
                'link_consistency': 0.0,
                'status': 'DIAGNOSTIC_ONLY',
                'metric_definition': 'metadata adjacency and assembly-overlap summary; no temporal-context mechanism',
            }

        adjacent: List[float] = []
        non_adjacent: List[float] = []
        consistent_links = 0

        for idx, record in enumerate(self.episode_records):
            if record.predecessor_episode_id is not None:
                pred = self.episode_records[record.predecessor_episode_id]
                adjacent.append(self._jaccard(record.ca3_assembly, pred.ca3_assembly))
                if pred.successor_episode_id == record.episode_id:
                    consistent_links += 1
            if record.successor_episode_id is not None:
                succ = self.episode_records[record.successor_episode_id]
                adjacent.append(self._jaccard(record.ca3_assembly, succ.ca3_assembly))

            for jdx, other in enumerate(self.episode_records):
                if jdx == idx or abs(jdx - idx) == 1:
                    continue
                non_adjacent.append(self._jaccard(record.ca3_assembly, other.ca3_assembly))

        adjacent_mean = float(np.mean(adjacent)) if adjacent else 0.0
        non_adjacent_mean = float(np.mean(non_adjacent)) if non_adjacent else 0.0
        return {
            'adjacent_overlap_mean': adjacent_mean,
            'non_adjacent_overlap_mean': non_adjacent_mean,
            'continuity_margin_mean': adjacent_mean - non_adjacent_mean,
            'link_consistency': float(consistent_links / len(self.episode_records)),
            'status': 'DIAGNOSTIC_ONLY',
            'metric_definition': 'metadata adjacency and assembly-overlap summary; no temporal-context mechanism',
        }

    def _jaccard(self, a: Set[int], b: Set[int]) -> float:
        union = len(a | b)
        if union == 0:
            return 0.0
        return len(a & b) / union

    def _partial_sql_row(self, sql_row: Dict[str, Any], fraction: float,
                         rng: Optional[np.random.RandomState] = None) -> Dict[str, Any]:
        return partial_mapping_cue(
            sql_row,
            fraction,
            key_order=self.sql_enc.FIELDS,
            rng=rng,
        )

    def _partial_sql_fields(self, sql_row: Dict[str, Any], fraction: float,
                            rng: Optional[np.random.RandomState] = None) -> List[str]:
        """Return the deterministic field subset selected by the cue protocol."""
        return list(self._partial_sql_row(sql_row, fraction, rng=rng))

    def evaluate_completion_curve(self, cue_fractions: Tuple[float, ...] = (0.2, 0.4, 0.6, 0.8),
                                  replicates: int = 5, seed: int = 42) -> Dict[str, Any]:
        """Measure completion over repeated random SQL-field subsets."""
        if not self.episode_records:
            return {'curve': {}, 'mean_completion': {}}

        curve: Dict[float, float] = {}
        for frac in cue_fractions:
            scores: List[float] = []
            for record in self.episode_records:
                for replicate in range(max(1, int(replicates))):
                    payload = f"{seed}|{record.episode_id}|{frac}|{replicate}".encode("utf-8")
                    local_seed = int(hashlib.sha256(payload).hexdigest()[:8], 16)
                    rng = np.random.RandomState(local_seed)
                    selected_fields = self._partial_sql_fields(record.sql_row, frac, rng=rng)
                    retrieved = self.retrieve(
                        sql_cue=record.sql_row,
                        sql_field_mask=selected_fields,
                        graph_cue=None,
                        text_cue=None,
                        duration=50.0,
                    )
                    scores.append(self._jaccard(retrieved['ca3_active'], record.ca3_assembly))
            curve[float(frac)] = float(np.mean(scores)) if scores else 0.0
        return {
            'curve': curve,
            'mean_completion': float(np.mean(list(curve.values()))) if curve else 0.0,
            'replicates_per_episode_fraction': max(1, int(replicates)),
            'field_subset_policy': 'uniform random subsets, seeded by seed/episode/fraction/replicate',
        }

    def evaluate_interference(self) -> Dict[str, Any]:
        """Measure how well earlier episodes remain retrievable after later learning."""
        if not self.episode_records:
            return {'retention': [], 'mean_retention': 0.0}

        retention: List[float] = []
        for record in self.episode_records:
            retrieved = self.retrieve(
                sql_cue=record.sql_row,
                graph_cue=record.graph_edge,
                text_cue=record.text,
                duration=50.0,
            )
            retention.append(self._jaccard(retrieved['ca3_active'], record.ca3_assembly))
        return {
            'retention': retention,
            'mean_retention': float(np.mean(retention)) if retention else 0.0,
            'oldest_retention': float(retention[0]) if retention else 0.0,
            'newest_retention': float(retention[-1]) if retention else 0.0,
        }

    def consolidate(self, replay_passes: int = 1, replay_duration: float = 5.0,
                    replay_mode: str = "record", spontaneous_noise_std: float = 0.5) -> Dict[str, Any]:
        """Run explicit-record replay or an opt-in noise-driven CA3 replay probe.

        ``spontaneous`` removes the direct EpisodeRecord cue and uses ongoing
        current noise to seed recurrent activity. It is a mechanistic option,
        not evidence of biological sharp-wave/ripple replay.
        """
        if replay_mode not in {"record", "spontaneous"}:
            raise ValueError("replay_mode must be 'record' or 'spontaneous'")
        if replay_mode == "spontaneous":
            replay_count = 0
            replayed_spike_events = 0
            for _ in range(max(1, int(replay_passes))):
                self.ca3.reset()
                self.ca3.run(
                    replay_duration,
                    {},
                    M=0.0,
                    apply_homeostasis=False,
                    background_current_std=max(0.0, float(spontaneous_noise_std)),
                )
                active = self.ca3.get_active_neurons(threshold=1)
                replayed_spike_events += int(self.ca3.last_run_stats.get("ca3_spike_events", 0))
                if active and self.enable_assembly_reinforcement:
                    self.ca3.reinforce_assembly(active, modulation=0.25)
                replay_count += int(bool(active))
            return {
                "replayed": replay_count,
                "passes": max(1, int(replay_passes)),
                "duration_ms": float(replay_duration),
                "mode": "noise_driven_ca3_probe",
                "spontaneous_noise_std": float(max(0.0, spontaneous_noise_std)),
                "replayed_spike_events": int(replayed_spike_events),
                "episode_record_cues_used": False,
                "biological_swr_validated": False,
            }
        if not self.episode_records or not self.use_dg_bridge:
            return {'replayed': 0, 'passes': 0, 'duration_ms': float(replay_duration)}

        replay_count = 0
        for _ in range(max(1, int(replay_passes))):
            for record in self.episode_records:
                replay_inputs = {f"dg:{nid}": [0.5] for nid in record.dg_assembly}
                self.ca3.reset()
                self.ca3.run(replay_duration, replay_inputs, M=0.0, apply_homeostasis=False)
                replayed_active = self.ca3.get_active_neurons(threshold=1)
                if self.enable_assembly_reinforcement:
                    self.ca3.reinforce_assembly(replayed_active, modulation=0.5)
                if self.enable_dg_bridge_learning:
                    self._reinforce_dg_bridge(record.dg_assembly, replayed_active, modulation=0.5)
                replay_count += 1

        return {
            'replayed': replay_count,
            'passes': max(1, int(replay_passes)),
            'duration_ms': float(replay_duration),
            'mode': 'episode_record_dg_cues',
            'episode_record_cues_used': True,
        }
