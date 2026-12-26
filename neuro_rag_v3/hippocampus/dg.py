from __future__ import annotations

import numpy as np

from neuro_rag_v3.neural.inhibition import k_winners
from neuro_rag_v3.neural.lif import LIFNeuron


class DentateGyrus:
    """Nonlinear competitive code with view-consistency contrastive updates."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        sparsity: float,
        seed: int = 0,
        balance_strength: float = 0.25,
    ) -> None:
        if input_dim < 1 or output_dim < 1 or not 0 < sparsity <= 1:
            raise ValueError("invalid DG dimensions or sparsity")
        rng = np.random.default_rng(seed)
        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim)
        self.k = max(1, int(round(output_dim * sparsity)))
        self.weights = rng.normal(size=(output_dim, input_dim))
        self.weights /= np.maximum(np.linalg.norm(self.weights, axis=1, keepdims=True), 1e-12)
        self.usage = np.zeros(output_dim, dtype=np.float64)
        self.homeostatic_bias = np.zeros(output_dim, dtype=np.float64)
        self.learning_steps = 0
        self.balance_strength = float(np.clip(balance_strength, 0.0, 1.0))

    def _check(self, value: np.ndarray) -> np.ndarray:
        x = np.asarray(value, dtype=np.float64).reshape(-1)
        if x.size != self.input_dim or not np.all(np.isfinite(x)):
            raise ValueError(f"DG input must be a finite vector of length {self.input_dim}")
        return x

    def _scores(self, x: np.ndarray) -> np.ndarray:
        drive = self.precompetition(x)
        scores = np.maximum(drive, 0.0)
        if not np.any(scores):
            shifted = drive - float(np.max(drive))
            scores = np.exp(np.clip(shifted, -60.0, 0.0))
        return scores

    def precompetition(self, value: np.ndarray) -> np.ndarray:
        """Return nonnegative DG activities before competitive selection."""
        x = self._check(value)
        drive = self.weights @ x - self.homeostatic_bias
        activity = np.maximum(drive, 0.0)
        if not np.any(activity):
            shifted = drive - float(np.max(drive))
            activity = np.exp(np.clip(shifted, -60.0, 0.0))
        return activity

    def _competitive_code_and_jacobian(
        self, x: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return the inference-time top-k code and its piecewise-local Jacobian."""
        drive = self.weights @ x - self.homeostatic_bias
        scores = np.maximum(drive, 0.0)
        if np.any(scores):
            score_jacobian = np.diag(drive > 0.0)
        else:
            scores = np.exp(np.clip(drive - float(np.max(drive)), -60.0, 0.0))
            max_index = int(np.argmax(drive))
            score_jacobian = np.diag(scores)
            score_jacobian[:, max_index] -= scores
        winners = k_winners(scores, min(self.k, self.output_dim))
        active = np.zeros(self.output_dim, dtype=bool)
        active[winners] = True
        scores = scores * active
        score_jacobian[~active] = 0.0
        norm = float(np.linalg.norm(scores))
        if norm <= 1e-12:
            return np.zeros(self.output_dim), np.zeros((self.output_dim, self.output_dim))
        code = scores / norm
        normalization_jacobian = (
            np.eye(self.output_dim) - np.outer(code, code)
        ) / norm
        return code, normalization_jacobian @ score_jacobian

    def encode(self, value: np.ndarray, *, update_usage: bool = True) -> np.ndarray:
        x = self._check(value)
        scores = self._scores(x)
        winners = k_winners(scores, min(self.k, self.output_dim))
        code = np.zeros(self.output_dim, dtype=np.float64)
        code[winners] = scores[winners]
        norm = np.linalg.norm(code)
        if norm:
            code /= norm
        if update_usage:
            self.usage[winners] += 1.0
        return code

    def spiking_encode(
        self,
        value: np.ndarray,
        *,
        duration_ms: float = 20.0,
        dt_ms: float = 0.1,
        update_usage: bool = False,
    ) -> np.ndarray:
        """LIF competition with a spike-driven global inhibitory population."""
        x = self._check(value)
        if duration_ms <= 0.0 or dt_ms <= 0.0:
            raise ValueError("duration_ms and dt_ms must be positive")
        scores = self._scores(x)
        peak_drive = float(np.max(scores))
        if peak_drive > 0.0:
            scores = scores / peak_drive
        neurons = [
            LIFNeuron(tau_m=5.0, threshold=1.0, refractory_ms=2.0, dt=dt_ms)
            for _ in range(self.output_dim)
        ]
        counts = np.zeros(self.output_dim, dtype=np.float64)
        inhibitory_activity = 0.0
        inhibitory_decay = float(np.exp(-dt_ms / 10.0))
        steps = int(np.ceil(duration_ms / dt_ms))
        for step in range(steps):
            emitted = np.zeros(self.output_dim, dtype=bool)
            for index, neuron in enumerate(neurons):
                current = 4.0 * float(scores[index]) - 2.0 * inhibitory_activity
                emitted[index] = neuron.step(step * dt_ms, current)
            count = int(np.count_nonzero(emitted))
            counts += emitted
            inhibitory_activity = inhibitory_decay * inhibitory_activity + count / max(self.k, 1)
        active = counts > 0.0
        if update_usage and np.any(active):
            self.usage[active] += 1.0
        norm = np.linalg.norm(counts)
        return counts / norm if norm else counts

    def train_views(
        self,
        positive_views: np.ndarray,
        negative_views: np.ndarray,
        *,
        learning_rate: float = 0.01,
        separation_margin: float = 0.2,
        balance_rate: float = 0.001,
    ) -> dict[str, float]:
        """Update on paired independent views; no labels are needed at inference."""
        positive = np.asarray(positive_views, dtype=np.float64)
        negative = np.asarray(negative_views, dtype=np.float64)
        if positive.ndim != 2 or positive.shape[1] != self.input_dim or len(positive) < 2:
            raise ValueError("positive_views must contain at least two input-sized rows")
        if negative.ndim != 2 or negative.shape[1] != self.input_dim:
            raise ValueError("negative_views must have input-sized rows")
        if learning_rate <= 0.0 or separation_margin < 0.0 or balance_rate < 0.0:
            raise ValueError("learning_rate must be positive and margins/rates nonnegative")
        positive_results = [
            self._competitive_code_and_jacobian(self._check(row)) for row in positive
        ]
        positive_codes = np.stack([item[0] for item in positive_results])
        positive_jacobians = [item[1] for item in positive_results]
        positive_sim = float(np.mean([
            positive_codes[i] @ positive_codes[j]
            for i in range(len(positive_codes))
            for j in range(i)
        ]))
        positive_winners = [np.flatnonzero(code) for code in positive_codes]
        if positive_winners:
            counts = np.zeros(self.output_dim)
            for winners in positive_winners:
                counts[winners] += 1.0
            self.usage += counts
        if len(negative):
            negative_results = [
                self._competitive_code_and_jacobian(self._check(row))
                for row in negative
            ]
            negative_codes = np.stack([item[0] for item in negative_results])
            negative_jacobians = [item[1] for item in negative_results]
            similarities = positive_codes @ negative_codes.T
            negative_sim = float(np.mean(similarities))
        else:
            negative_codes = np.zeros((0, self.output_dim))
            negative_jacobians = []
            similarities = np.zeros((len(positive_codes), 0))
            negative_sim = 0.0
        for left in range(len(positive)):
            for right in range(left):
                cosine = float(positive_codes[left] @ positive_codes[right])
                grad_left = positive_jacobians[left].T @ (
                    positive_codes[right] - cosine * positive_codes[left]
                )
                grad_right = positive_jacobians[right].T @ (
                    positive_codes[left] - cosine * positive_codes[right]
                )
                self.weights += learning_rate * (
                    np.outer(grad_left, positive[left])
                    + np.outer(grad_right, positive[right])
                )
        for pos_index, neg_index in zip(*np.where(similarities > separation_margin)):
            cosine = float(similarities[pos_index, neg_index])
            grad_positive = positive_jacobians[pos_index].T @ (
                negative_codes[neg_index] - cosine * positive_codes[pos_index]
            )
            grad_negative = negative_jacobians[neg_index].T @ (
                positive_codes[pos_index] - cosine * negative_codes[neg_index]
            )
            self.weights -= learning_rate * (
                np.outer(grad_positive, positive[pos_index])
                + np.outer(grad_negative, negative[neg_index])
            )
        row_norms = np.linalg.norm(self.weights, axis=1, keepdims=True)
        self.weights /= np.maximum(row_norms, 1e-12)
        centroid = np.mean(positive, axis=0)
        if np.any(self.usage):
            frequency = self.usage / self.usage.sum()
            target_frequency = 1.0 / self.output_dim
            self.homeostatic_bias += (
                balance_rate
                * (frequency - target_frequency)
                * max(float(np.std(self.weights @ centroid)), 1e-3)
            )
        self.learning_steps += 1
        return {"positive_similarity": positive_sim, "negative_similarity": negative_sim}
