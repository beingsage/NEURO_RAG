from __future__ import annotations

import numpy as np


class EligibilityTrace:
    def __init__(self, size: int, tau_ms: float = 100.0) -> None:
        if size < 1 or tau_ms <= 0:
            raise ValueError("size and tau_ms must be positive")
        self.values = np.zeros(size, dtype=np.float64)
        self.tau_ms = float(tau_ms)

    def decay(self, elapsed_ms: float) -> None:
        if elapsed_ms < 0:
            raise ValueError("elapsed_ms cannot be negative")
        self.values *= np.exp(-elapsed_ms / self.tau_ms)

    def accumulate(self, pre: np.ndarray, post: np.ndarray, learning_rate: float = 1.0) -> None:
        pre_values = np.asarray(pre, dtype=np.float64).reshape(-1)
        post_values = np.asarray(post, dtype=np.float64).reshape(-1)
        if pre_values.size != post_values.size or pre_values.size != self.values.size:
            raise ValueError("pre, post, and trace sizes must match")
        self.values += learning_rate * pre_values * post_values

    def teach(self, signal: float, learning_rate: float) -> np.ndarray:
        update = float(signal) * float(learning_rate) * self.values
        self.values.fill(0.0)
        return update
