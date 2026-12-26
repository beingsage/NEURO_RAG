from __future__ import annotations

import numpy as np


def normalized_error(prediction: np.ndarray, target: np.ndarray) -> float:
    predicted = np.asarray(prediction, dtype=np.float64)
    expected = np.asarray(target, dtype=np.float64)
    if predicted.shape != expected.shape:
        raise ValueError("prediction and target shapes differ")
    return float(np.linalg.norm(predicted - expected) / max(np.linalg.norm(expected), 1e-12))


class SequentialRLS:
    """Diagnostic sequential least-squares readout with explicit memory state."""

    def __init__(self, input_dim: int, output_dim: int, regularization: float = 1.0) -> None:
        if min(input_dim, output_dim) < 1 or regularization <= 0:
            raise ValueError("dimensions and regularization must be positive")
        self.weights = np.zeros((output_dim, input_dim), dtype=np.float64)
        self.covariance = np.eye(input_dim, dtype=np.float64) / regularization
        self.update_count = 0

    def update(self, x: np.ndarray, y: np.ndarray, forgetting: float = 1.0) -> None:
        vector = np.asarray(x, dtype=np.float64).reshape(-1)
        target = np.asarray(y, dtype=np.float64).reshape(-1)
        if vector.size != self.weights.shape[1] or target.size != self.weights.shape[0]:
            raise ValueError("RLS sample dimension mismatch")
        if not 0.0 < forgetting <= 1.0:
            raise ValueError("forgetting must be in (0, 1]")
        projected = self.covariance @ vector
        gain = projected / (forgetting + vector @ projected)
        error = target - self.weights @ vector
        self.weights += np.outer(error, gain)
        self.covariance = (self.covariance - np.outer(gain, vector @ self.covariance)) / forgetting
        self.update_count += 1

    def predict(self, x: np.ndarray) -> np.ndarray:
        vector = np.asarray(x, dtype=np.float64).reshape(-1)
        if vector.size != self.weights.shape[1]:
            raise ValueError("RLS input dimension mismatch")
        return self.weights @ vector

    @property
    def persistent_bytes(self) -> int:
        return int(self.weights.nbytes + self.covariance.nbytes)
