from __future__ import annotations

import numpy as np


def effective_rank(values: np.ndarray, tolerance: float = 1e-10) -> int:
    matrix = np.asarray(values, dtype=np.float64)
    if matrix.ndim != 2:
        raise ValueError("effective_rank expects a matrix")
    singular = np.linalg.svd(matrix, compute_uv=False)
    return int(np.count_nonzero(singular > tolerance * max(float(singular.max(initial=0.0)), 1.0)))


def identifiability_audit(observations: np.ndarray, tolerance: float = 1e-8) -> dict[str, float | int]:
    """Measure exact/tolerance matches before applying any neural encoder."""
    matrix = np.asarray(observations, dtype=np.float64)
    if matrix.ndim != 2:
        raise ValueError("observations must have shape [episodes, features]")
    collision_pairs = 0
    pair_count = 0
    minimum = float("inf")
    for i in range(len(matrix)):
        for j in range(i):
            distance = float(np.linalg.norm(matrix[i] - matrix[j]))
            minimum = min(minimum, distance)
            collision_pairs += int(distance <= tolerance)
            pair_count += 1
    return {
        "episode_count": int(len(matrix)),
        "pair_count": pair_count,
        "collision_pairs": collision_pairs,
        "collision_rate": collision_pairs / max(pair_count, 1),
        "minimum_pair_distance": 0.0 if not np.isfinite(minimum) else minimum,
        "effective_rank": effective_rank(matrix),
    }
