from __future__ import annotations

import numpy as np


class HomeostaticUsage:
    def __init__(self, size: int, learning_rate: float = 0.01) -> None:
        if size < 1 or learning_rate < 0:
            raise ValueError("size must be positive and learning rate nonnegative")
        self.counts = np.zeros(size, dtype=np.float64)
        self.learning_rate = float(learning_rate)

    def update(self, active: np.ndarray) -> None:
        flags = np.asarray(active, dtype=bool).reshape(-1)
        if flags.size != self.counts.size:
            raise ValueError("activity dimension mismatch")
        self.counts += flags.astype(np.float64)

    def bias(self) -> np.ndarray:
        if not np.any(self.counts):
            return np.zeros_like(self.counts)
        frequency = self.counts / self.counts.sum()
        return self.learning_rate * (frequency - frequency.mean())

    def utilization(self) -> float:
        return float(np.mean(self.counts > 0.0))
