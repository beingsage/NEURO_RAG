from __future__ import annotations

import numpy as np


ACQUISITION_METHODS = (
    "nlms",
    "rls_full",
    "rls_diagonal",
    "rls_block",
    "rls_sparse_eligibility",
)


class CA1Readout:
    """Bias-free typed associative heads with configurable protected acquisition."""

    def __init__(
        self,
        input_dim: int,
        output_dims: dict[str, int],
        learning_rate: float = 1.0,
        epsilon: float = 1e-12,
        *,
        acquisition: str = "rls_full",
        regularization: float = 1e-12,
        block_size: int = 16,
        eligibility_threshold: float = 1e-12,
    ) -> None:
        if input_dim < 1 or not output_dims or any(size < 1 for size in output_dims.values()):
            raise ValueError("positive input and output dimensions are required")
        if learning_rate <= 0.0 or epsilon <= 0.0 or regularization <= 0.0:
            raise ValueError("learning_rate, epsilon, and regularization must be positive")
        if acquisition not in ACQUISITION_METHODS:
            raise ValueError(f"acquisition must be one of {ACQUISITION_METHODS}")
        if block_size < 1 or eligibility_threshold < 0.0:
            raise ValueError("block_size must be positive and eligibility_threshold nonnegative")
        self.input_dim = int(input_dim)
        self.output_dims = dict(output_dims)
        self.learning_rate = float(learning_rate)
        self.epsilon = float(epsilon)
        self.acquisition = acquisition
        self.regularization = float(regularization)
        self.block_size = int(block_size)
        self.eligibility_threshold = float(eligibility_threshold)
        self.weights = {
            key: np.zeros((size, input_dim), dtype=np.float64)
            for key, size in output_dims.items()
        }
        self.inverse_covariances = {
            key: self._initial_covariance()
            for key in output_dims
        }
        self.update_counts = {key: 0 for key in output_dims}
        self.update_count = 0

    def _initial_covariance(self) -> np.ndarray:
        if self.acquisition in ("nlms", "rls_full"):
            return np.eye(self.input_dim, dtype=np.float64) / self.regularization
        if self.acquisition in ("rls_diagonal", "rls_sparse_eligibility"):
            return np.full(self.input_dim, 1.0 / self.regularization)
        blocks = []
        for start in range(0, self.input_dim, self.block_size):
            width = min(self.block_size, self.input_dim - start)
            blocks.append(np.eye(width, dtype=np.float64) / self.regularization)
        return np.concatenate([block.reshape(-1) for block in blocks])

    def covariance_matrix(self, key: str) -> np.ndarray:
        """Return a dense diagnostic view of a head's regularized inverse covariance."""
        if key not in self.output_dims:
            raise ValueError(f"unknown CA1 head: {key}")
        state = self.inverse_covariances[key]
        matrix = np.zeros((self.input_dim, self.input_dim), dtype=np.float64)
        if self.acquisition in ("nlms", "rls_full"):
            return state.copy()
        if self.acquisition in ("rls_diagonal", "rls_sparse_eligibility"):
            np.fill_diagonal(matrix, state)
            return matrix
        offset = 0
        for start in range(0, self.input_dim, self.block_size):
            width = min(self.block_size, self.input_dim - start)
            size = width * width
            matrix[start:start + width, start:start + width] = state[offset:offset + size].reshape(width, width)
            offset += size
        return matrix

    @property
    def input_covariance(self) -> np.ndarray:
        """Compatibility view of the first typed head's inverse covariance."""
        return self.covariance_matrix(next(iter(self.output_dims)))

    def predict(self, state: np.ndarray) -> dict[str, np.ndarray]:
        x = self._check_input(state)
        return {key: self.weights[key] @ x for key in self.output_dims}

    def train(
        self,
        state: np.ndarray,
        targets: dict[str, np.ndarray],
        learning_rate: float | None = None,
    ) -> None:
        x = self._check_input(state)
        lr = self.learning_rate if learning_rate is None else float(learning_rate)
        if lr <= 0.0 or not np.isfinite(lr):
            raise ValueError("learning_rate must be positive and finite")
        if not targets:
            return
        for key, target in targets.items():
            if key not in self.output_dims:
                raise ValueError(f"unknown CA1 head: {key}")
            y = np.asarray(target, dtype=np.float64).reshape(-1)
            if y.size != self.output_dims[key] or not np.all(np.isfinite(y)):
                raise ValueError(f"target for {key} must be finite with length {self.output_dims[key]}")
            error = y - self.weights[key] @ x
            if self.acquisition == "nlms":
                self.weights[key] += lr * np.outer(error, x) / (
                    self.epsilon + float(x @ x)
                )
            else:
                gain, covariance = self._rls_gain(
                    key,
                    x,
                    eligible=(np.abs(x) > self.eligibility_threshold),
                )
                self.weights[key] += np.outer(error, gain)
                self.inverse_covariances[key] = covariance
            self.update_counts[key] += 1
        if self.acquisition == "nlms":
            for key in targets:
                self._update_nlms_covariance(key, x)
        self.update_count += 1

    def _rls_gain(
        self,
        key: str,
        x: np.ndarray,
        *,
        eligible: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        state = self.inverse_covariances[key].copy()
        gain = np.zeros(self.input_dim, dtype=np.float64)
        if self.acquisition == "rls_full":
            projected = state @ x
            denominator = 1.0 + float(x @ projected)
            gain = projected / denominator
            state -= np.outer(gain, projected)
            state = 0.5 * (state + state.T)
            return gain, state
        if self.acquisition == "rls_diagonal":
            projected = state * x
            denominator = 1.0 + float(x @ projected)
            gain = projected / denominator
            state -= projected * gain
            return gain, np.maximum(state, 0.0)
        if self.acquisition == "rls_sparse_eligibility":
            active = eligible
            projected = state[active] * x[active]
            denominator = 1.0 + float(x[active] @ projected)
            gain[active] = projected / denominator
            state[active] -= projected * gain[active]
            return gain, np.maximum(state, 0.0)

        offset = 0
        projected_full = np.zeros(self.input_dim, dtype=np.float64)
        for start in range(0, self.input_dim, self.block_size):
            width = min(self.block_size, self.input_dim - start)
            size = width * width
            block = state[offset:offset + size].reshape(width, width)
            projected = block @ x[start:start + width]
            projected_full[start:start + width] = projected
            offset += size
        denominator = 1.0 + float(x @ projected_full)
        gain = projected_full / denominator
        offset = 0
        for start in range(0, self.input_dim, self.block_size):
            width = min(self.block_size, self.input_dim - start)
            size = width * width
            block = state[offset:offset + size].reshape(width, width)
            block -= np.outer(gain[start:start + width], projected_full[start:start + width])
            block[:] = 0.5 * (block + block.T)
            offset += size
        return gain, state

    def _update_nlms_covariance(self, key: str, x: np.ndarray) -> None:
        """Track a regularized inverse Gram matrix for NLMS uncertainty only."""
        covariance = self.inverse_covariances[key]
        if covariance.ndim == 2:
            projected = covariance @ x
            denominator = 1.0 + float(x @ projected)
            covariance -= np.outer(projected, projected) / denominator
            covariance[:] = 0.5 * (covariance + covariance.T)
        else:
            projected = covariance * x
            denominator = 1.0 + float(x @ projected)
            covariance -= projected * projected / denominator
            np.maximum(covariance, 0.0, out=covariance)

    def _check_input(self, value: np.ndarray) -> np.ndarray:
        x = np.asarray(value, dtype=np.float64).reshape(-1)
        if x.size != self.input_dim or not np.all(np.isfinite(x)):
            raise ValueError(f"CA1 input must be a finite vector of length {self.input_dim}")
        return x

    def conditional_uncertainty(self, state: np.ndarray, key: str | None = None) -> float:
        """Return query-specific regularized inverse-covariance leverage."""
        x = self._check_input(state)
        keys = self.output_dims if key is None else (key,)
        values = []
        for name in keys:
            if name not in self.output_dims:
                raise ValueError(f"unknown CA1 head: {name}")
            if self.acquisition == "rls_block":
                covariance = self.covariance_matrix(name)
                values.append(float(x @ covariance @ x))
            elif self.acquisition in ("rls_diagonal", "rls_sparse_eligibility"):
                covariance = self.inverse_covariances[name]
                values.append(float(np.sum(x * covariance * x)))
            else:
                covariance = self.inverse_covariances[name]
                values.append(float(x @ covariance @ x))
        return max(0.0, float(np.mean(values)))

    def train_with_eligibility(
        self,
        spike_counts: np.ndarray,
        targets: dict[str, np.ndarray],
        teaching_signals: dict[str, np.ndarray],
        *,
        learning_rate: float | None = None,
    ) -> None:
        """Train from sparse nonnegative eligibility and explicit error teachers."""
        trace = np.asarray(spike_counts, dtype=np.float64).reshape(-1)
        if trace.size != self.input_dim or np.any(trace < 0.0) or not np.all(np.isfinite(trace)):
            raise ValueError("spike_counts must be finite, nonnegative, and match CA1 input width")
        lr = self.learning_rate if learning_rate is None else float(learning_rate)
        if lr <= 0.0 or set(targets) != set(teaching_signals):
            raise ValueError("positive learning rate and matching target/teaching heads required")
        for key, target in targets.items():
            if key not in self.output_dims:
                raise ValueError(f"unknown CA1 head: {key}")
            expected = np.asarray(target, dtype=np.float64).reshape(-1)
            teacher = np.asarray(teaching_signals[key], dtype=np.float64).reshape(-1)
            if expected.size != self.output_dims[key] or teacher.size != expected.size:
                raise ValueError(f"target/teaching dimension mismatch for {key}")
            error = expected - self.weights[key] @ trace
            if not np.allclose(teacher, error, rtol=1e-6, atol=1e-8):
                raise ValueError("teaching signal must equal target minus current prediction")
            if self.acquisition == "nlms":
                self.weights[key] += lr * np.outer(teacher, trace) / (
                    self.epsilon + float(trace @ trace)
                )
            else:
                gain, covariance = self._rls_gain(
                    key,
                    trace,
                    eligible=(np.abs(trace) > self.eligibility_threshold),
                )
                self.weights[key] += np.outer(teacher, gain)
                self.inverse_covariances[key] = covariance
            self.update_counts[key] += 1
        if self.acquisition == "nlms":
            for key in targets:
                self._update_nlms_covariance(key, trace)
        self.update_count += 1

    @property
    def persistent_bytes(self) -> int:
        return int(
            sum(array.nbytes for array in self.weights.values())
            + sum(array.nbytes for array in self.inverse_covariances.values())
        )
