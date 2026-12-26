from __future__ import annotations

import numpy as np


def association_support(state: np.ndarray, recurrent_weights: np.ndarray) -> float:
    vector = np.asarray(state, dtype=np.float64).reshape(-1)
    matrix = np.asarray(recurrent_weights, dtype=np.float64)
    if matrix.shape != (vector.size, vector.size):
        raise ValueError("association matrix dimension mismatch")
    if not np.any(matrix):
        return 0.0
    energy = float(vector @ matrix @ vector)
    norm = float(np.linalg.norm(vector) ** 2)
    return float(np.tanh(max(energy, 0.0) / max(norm, 1e-12)))
