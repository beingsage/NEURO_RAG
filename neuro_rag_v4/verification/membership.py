from __future__ import annotations

import numpy as np


class OnlineMembershipVerifier:
    """Fixed-size online discriminator trained on stored and synthetic novel cues."""

    def __init__(self, input_dim: int, learning_rate: float, seed: int) -> None:
        if input_dim < 1 or learning_rate <= 0.0:
            raise ValueError("input dimension and learning rate must be positive")
        self.weights = np.zeros(input_dim, dtype=np.float64)
        self.bias = 0.0
        self.learning_rate = float(learning_rate)
        self.rng = np.random.default_rng(seed)
        self.update_count = 0

    @staticmethod
    def _sigmoid(value: float) -> float:
        if value >= 0.0:
            return 1.0 / (1.0 + np.exp(-min(value, 60.0)))
        exp_value = np.exp(max(value, -60.0))
        return exp_value / (1.0 + exp_value)

    def _update(self, vector: np.ndarray, label: float) -> None:
        prediction = self._sigmoid(float(self.weights @ vector + self.bias))
        error = label - prediction
        self.weights += self.learning_rate * error * vector
        self.bias += self.learning_rate * error
        self.update_count += 1

    def learn(self, positive: np.ndarray, negative: np.ndarray) -> None:
        positive_vector = np.asarray(positive, dtype=np.float64).reshape(-1)
        negative_vector = np.asarray(negative, dtype=np.float64).reshape(-1)
        if (
            positive_vector.shape != self.weights.shape
            or negative_vector.shape != self.weights.shape
            or not np.all(np.isfinite(positive_vector))
            or not np.all(np.isfinite(negative_vector))
        ):
            raise ValueError("verifier examples must be finite and match its input width")
        self._update(positive_vector, 1.0)
        self._update(negative_vector, 0.0)

    def score(self, vector: np.ndarray) -> float:
        value = np.asarray(vector, dtype=np.float64).reshape(-1)
        if value.shape != self.weights.shape or not np.all(np.isfinite(value)):
            raise ValueError("verifier input must be finite and match its input width")
        return self._sigmoid(float(self.weights @ value + self.bias))
