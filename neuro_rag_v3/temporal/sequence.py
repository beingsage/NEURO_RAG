from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from neuro_rag_v3.neural.synapse import DelayedSynapse


@dataclass(frozen=True)
class TimingIntervention:
    learned: tuple[float, ...]
    fixed: tuple[float, ...]
    randomized: tuple[float, ...]
    rate_only: tuple[float, ...]
    shuffled: tuple[float, ...]


class SequenceMemory:
    """Context-conditioned sequential synapses and event-timing predictor."""

    def __init__(self, dimension: int, delay_ms: float = 2.0) -> None:
        if dimension < 1 or delay_ms < 0:
            raise ValueError("invalid sequence-memory parameters")
        self.dimension = int(dimension)
        self.transition = np.zeros((dimension, dimension), dtype=np.float64)
        self.delay_ms = float(delay_ms)
        self.synapses = [DelayedSynapse(0.0, delay_ms, trace_size=1) for _ in range(dimension)]
        self.learned_delays = np.full(dimension, delay_ms, dtype=np.float64)
        self.update_count = 0

    def learn(self, context: np.ndarray, following: np.ndarray, learning_rate: float = 0.1) -> None:
        previous = np.asarray(context, dtype=np.float64).reshape(-1)
        next_state = np.asarray(following, dtype=np.float64).reshape(-1)
        if previous.size != self.dimension or next_state.size != self.dimension:
            raise ValueError("sequence state dimension mismatch")
        self.transition += learning_rate * np.outer(previous, next_state)
        self.update_count += 1

    def predict(self, context: np.ndarray) -> np.ndarray:
        previous = np.asarray(context, dtype=np.float64).reshape(-1)
        if previous.size != self.dimension:
            raise ValueError("sequence context dimension mismatch")
        return self.transition.T @ previous

    def learn_timed(
        self,
        context: np.ndarray,
        following: np.ndarray,
        context_times_ms: np.ndarray,
        following_times_ms: np.ndarray,
        *,
        learning_rate: float = 0.1,
    ) -> None:
        previous = np.asarray(context, dtype=np.float64).reshape(-1)
        next_state = np.asarray(following, dtype=np.float64).reshape(-1)
        pre_times = np.asarray(context_times_ms, dtype=np.float64).reshape(-1)
        post_times = np.asarray(following_times_ms, dtype=np.float64).reshape(-1)
        if any(value.size != self.dimension for value in (previous, next_state, pre_times, post_times)):
            raise ValueError("timed sequence vectors must match the configured dimension")
        self.learn(previous, next_state, learning_rate)
        connected = (previous != 0.0) & (next_state != 0.0)
        delays = np.maximum(post_times[connected] - pre_times[connected], 0.0)
        self.learned_delays[connected] = delays
        for index in np.flatnonzero(connected):
            self.synapses[index].delay_ms = float(self.learned_delays[index])

    def timing_intervention(
        self,
        spike_times_ms: np.ndarray,
        *,
        seed: int = 0,
        fixed_delay_ms: float | None = None,
    ) -> TimingIntervention:
        times = np.asarray(spike_times_ms, dtype=np.float64).reshape(-1)
        if times.size != self.dimension or np.any(times < 0.0):
            raise ValueError("spike times must be nonnegative and match sequence width")
        rng = np.random.default_rng(seed)
        fixed = np.full(self.dimension, self.delay_ms if fixed_delay_ms is None else fixed_delay_ms)
        randomized = rng.permutation(self.learned_delays)
        shuffled = rng.permutation(times)
        # Rate-only drops all within-window phase information while preserving
        # each unit's event count (one spike per coordinate in this probe).
        rate_only = np.full(self.dimension, float(np.mean(times)))
        return TimingIntervention(
            tuple(float(value) for value in self.learned_delays),
            tuple(float(value) for value in fixed),
            tuple(float(value) for value in randomized),
            tuple(float(value) for value in rate_only),
            tuple(float(value) for value in shuffled),
        )
