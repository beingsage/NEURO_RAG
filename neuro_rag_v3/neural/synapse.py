from __future__ import annotations

from collections import deque

import numpy as np

from .eligibility import EligibilityTrace


class DelayedSynapse:
    """Signed delayed conductance and explicitly gated eligibility update."""

    def __init__(
        self,
        weight: float,
        delay_ms: float,
        *,
        tau_ms: float = 5.0,
        inhibitory: bool = False,
        trace_size: int = 1,
        trace_tau_ms: float = 100.0,
    ) -> None:
        if delay_ms < 0 or tau_ms <= 0:
            raise ValueError("delay must be nonnegative and tau positive")
        self.inhibitory = bool(inhibitory)
        self.weight = abs(float(weight)) * (-1.0 if inhibitory else 1.0)
        self.delay_ms = float(delay_ms)
        self.tau_ms = float(tau_ms)
        self._events: deque[float] = deque()
        self.conductance = 0.0
        self.eligibility = EligibilityTrace(trace_size, trace_tau_ms)

    def transmit(self, spike_time_ms: float) -> None:
        self._events.append(float(spike_time_ms) + self.delay_ms)

    def step(self, time_ms: float, dt_ms: float = 0.1) -> float:
        while self._events and self._events[0] <= time_ms:
            self.conductance += 1.0
            self._events.popleft()
        self.conductance *= float(np.exp(-dt_ms / self.tau_ms))
        return self.weight * self.conductance

    def apply_teaching_signal(self, signal: float, learning_rate: float) -> float:
        if self.inhibitory:
            delta = float(self.eligibility.teach(signal, learning_rate))
            self.weight = -max(0.0, abs(self.weight) + delta)
        else:
            delta = float(self.eligibility.teach(signal, learning_rate))
            self.weight = max(0.0, self.weight + delta)
        return self.weight
