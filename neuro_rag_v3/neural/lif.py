from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass
class LIFNeuron:
    tau_m: float = 20.0
    v_rest: float = 0.0
    threshold: float = 1.0
    reset: float = 0.0
    refractory_ms: float = 2.0
    dt: float = 0.1
    voltage: float = 0.0
    refractory_until: float = -1.0
    adaptation: float = 0.0

    def step(self, time_ms: float, current: float) -> bool:
        if self.dt <= 0 or self.tau_m <= 0:
            raise ValueError("dt and tau_m must be positive")
        if time_ms < self.refractory_until:
            self.voltage = self.reset
            return False
        self.voltage += (-(self.voltage - self.v_rest) + current - self.adaptation) * self.dt / self.tau_m
        if self.voltage >= self.threshold:
            self.voltage = self.reset
            self.refractory_until = time_ms + self.refractory_ms
            return True
        return False
