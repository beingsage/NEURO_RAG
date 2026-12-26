from __future__ import annotations

import numpy as np

from neuro_rag_v3.neural.lif import LIFNeuron


class AdaptiveDentateGyrus:
    """Dense-evidence projection with uncertainty-adaptive top-k recruitment."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        k_min: int,
        k_max: int,
        seed: int,
        *,
        duration_ms: float = 20.0,
        dt_ms: float = 0.1,
    ) -> None:
        if min(input_dim, output_dim, k_min) < 1 or k_min > k_max or k_max > output_dim:
            raise ValueError("invalid adaptive DG dimensions or recruitment bounds")
        rng = np.random.default_rng(seed)
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.k_min = k_min
        self.k_max = k_max
        if duration_ms <= 0.0 or dt_ms <= 0.0:
            raise ValueError("spiking duration and time step must be positive")
        self.duration_ms = float(duration_ms)
        self.dt_ms = float(dt_ms)
        self.weights = rng.normal(
            scale=1.0 / np.sqrt(input_dim),
            size=(output_dim, input_dim),
        )
        self.bias = np.zeros(output_dim, dtype=np.float64)
        self.usage = np.zeros(output_dim, dtype=np.float64)

    def encode(
        self,
        evidence: np.ndarray,
        uncertainty: float,
        *,
        spiking: bool = True,
        update_usage: bool = False,
    ) -> tuple[np.ndarray, int]:
        x = np.asarray(evidence, dtype=np.float64).reshape(-1)
        if x.size != self.input_dim or not np.all(np.isfinite(x)):
            raise ValueError("DG evidence must be a finite vector of the configured width")
        if not 0.0 <= uncertainty <= 1.0:
            raise ValueError("uncertainty must be in [0, 1]")
        k = int(round(self.k_min + (self.k_max - self.k_min) * uncertainty))
        k = min(self.k_max, max(self.k_min, k))
        drive = np.maximum(self.weights @ x - self.bias, 0.0)
        if not np.any(drive):
            raw = self.weights @ x - self.bias
            drive = np.exp(np.clip(raw - np.max(raw), -60.0, 0.0))
        if spiking:
            peak = float(np.max(drive))
            currents = drive / peak if peak > 0.0 else drive
            neurons = [
                LIFNeuron(tau_m=5.0, threshold=1.0, refractory_ms=2.0, dt=self.dt_ms)
                for _ in range(self.output_dim)
            ]
            counts = np.zeros(self.output_dim, dtype=np.float64)
            inhibition = 0.0
            decay = float(np.exp(-self.dt_ms / 10.0))
            steps = int(np.ceil(self.duration_ms / self.dt_ms))
            for step in range(steps):
                emitted = np.zeros(self.output_dim, dtype=bool)
                for index, neuron in enumerate(neurons):
                    emitted[index] = neuron.step(
                        step * self.dt_ms,
                        5.0 * float(currents[index]) - 0.5 * inhibition,
                    )
                counts += emitted
                inhibition = decay * inhibition + np.count_nonzero(emitted) / k
            if np.any(counts):
                drive = counts
        winners = np.argpartition(drive, -k)[-k:]
        code = np.zeros(self.output_dim, dtype=np.float64)
        code[winners] = drive[winners]
        norm = float(np.linalg.norm(code))
        if norm <= 1e-12:
            code[winners] = 1.0 / np.sqrt(k)
        else:
            code /= norm
        if update_usage:
            self.usage[winners] += 1.0
        return code, k
