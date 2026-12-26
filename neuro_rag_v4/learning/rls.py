from __future__ import annotations

import numpy as np


class SequentialRLS:
    """Fixed-size sequential least-squares synapse matrix."""

    def __init__(self, input_dim: int, output_dim: int, regularization: float) -> None:
        if min(input_dim, output_dim) < 1 or regularization <= 0.0:
            raise ValueError("dimensions and regularization must be positive")
        self.weights = np.zeros((output_dim, input_dim), dtype=np.float64)
        self.covariance = np.eye(input_dim, dtype=np.float64) / regularization
        self.update_count = 0

    def update(self, inputs: np.ndarray, targets: np.ndarray) -> None:
        x = np.asarray(inputs, dtype=np.float64).reshape(-1)
        y = np.asarray(targets, dtype=np.float64).reshape(-1)
        if x.size != self.weights.shape[1] or y.size != self.weights.shape[0]:
            raise ValueError("RLS sample dimensions do not match the synapse matrix")
        if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
            raise ValueError("RLS samples must be finite")
        projected = self.covariance @ x
        denominator = 1.0 + float(x @ projected)
        gain = projected / denominator
        self.weights += np.outer(y - self.weights @ x, gain)
        self.covariance -= np.outer(gain, x @ self.covariance)
        self.covariance = 0.5 * (self.covariance + self.covariance.T)
        self.update_count += 1

    def predict(self, inputs: np.ndarray) -> np.ndarray:
        x = np.asarray(inputs, dtype=np.float64).reshape(-1)
        if x.size != self.weights.shape[1]:
            raise ValueError("RLS input dimension does not match the synapse matrix")
        return self.weights @ x

    def prediction_variance(self, inputs: np.ndarray) -> float:
        x = np.asarray(inputs, dtype=np.float64).reshape(-1)
        if x.size != self.weights.shape[1]:
            raise ValueError("RLS input dimension does not match the synapse matrix")
        return max(float(x @ self.covariance @ x), 0.0)

    @property
    def persistent_bytes(self) -> int:
        return int(self.weights.nbytes + self.covariance.nbytes)
