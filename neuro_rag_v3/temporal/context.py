from __future__ import annotations

import numpy as np


class TemporalContext:
    def __init__(self, dimension: int, decay: float = 0.8) -> None:
        if dimension < 1 or not 0.0 <= decay < 1.0:
            raise ValueError("invalid temporal context parameters")
        self.state = np.zeros(dimension, dtype=np.float64)
        self.decay = float(decay)

    def update(self, event: np.ndarray) -> np.ndarray:
        value = np.asarray(event, dtype=np.float64).reshape(-1)
        if value.size != self.state.size:
            raise ValueError("event dimension mismatch")
        self.state = self.decay * self.state + (1.0 - self.decay) * value
        return self.state.copy()

    def reset(self) -> None:
        self.state.fill(0.0)
