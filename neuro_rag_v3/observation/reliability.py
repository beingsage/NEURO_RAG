from __future__ import annotations

import numpy as np


def estimate_reliability(
    values: np.ndarray,
    *,
    expected_range: tuple[float, float] | None = None,
    corruption_probability: float = 0.0,
) -> float:
    """Declared-channel reliability, independent of memory contents or targets."""
    vector = np.asarray(values, dtype=np.float64).reshape(-1)
    if not np.all(np.isfinite(vector)):
        return 0.0
    if not 0.0 <= corruption_probability <= 1.0:
        raise ValueError("corruption_probability must be in [0, 1]")
    range_score = 1.0
    if expected_range is not None:
        low, high = expected_range
        if high <= low:
            raise ValueError("expected_range must have high > low")
        outside = np.mean((vector < low) | (vector > high)) if vector.size else 0.0
        range_score = float(1.0 - outside)
    return float(range_score * (1.0 - corruption_probability))


def repetition_encode(bits: np.ndarray, repetitions: int = 3) -> np.ndarray:
    values = np.asarray(bits, dtype=np.int8).reshape(-1)
    if repetitions < 1 or np.any((values != 0) & (values != 1)):
        raise ValueError("bits must be binary and repetitions positive")
    return np.repeat(values, repetitions)


def repetition_decode(codeword: np.ndarray, repetitions: int = 3) -> np.ndarray:
    values = np.asarray(codeword, dtype=np.int8).reshape(-1)
    if repetitions < 1 or values.size % repetitions:
        raise ValueError("codeword length must be divisible by positive repetitions")
    groups = values.reshape(-1, repetitions)
    if np.any((groups != 0) & (groups != 1)):
        raise ValueError("codeword must be binary")
    return (groups.sum(axis=1) > repetitions / 2).astype(np.int8)
