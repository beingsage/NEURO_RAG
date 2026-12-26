"""Shared feature-space metrics for reconstruction evaluators."""
from __future__ import annotations

from typing import Mapping

import numpy as np


def aligned_cosine_similarity(
    reconstruction: Mapping[int, float],
    target: np.ndarray,
    *,
    offset: int = 0,
) -> float:
    """Compare local target features with reconstruction values at global indices."""
    target_vector = np.asarray(target, dtype=float).reshape(-1)
    if target_vector.size == 0:
        return 0.0
    predicted = np.asarray(
        [float(reconstruction.get(offset + index, 0.0)) for index in range(target_vector.size)],
        dtype=float,
    )
    if not np.all(np.isfinite(predicted)) or not np.all(np.isfinite(target_vector)):
        raise ValueError("feature vectors must contain only finite values")
    denominator = float(np.linalg.norm(predicted) * np.linalg.norm(target_vector))
    if denominator <= 1e-12:
        return 0.0
    return float(np.dot(predicted, target_vector) / denominator)


def expected_target_ranking(
    scores: np.ndarray,
    target_index: int,
    *,
    silent: bool = False,
    tolerance: float = 1e-12,
) -> dict[str, float | int | bool]:
    """Return order-independent target ranking with uniform tie-breaking."""
    values = np.asarray(scores, dtype=float).reshape(-1)
    target = int(target_index)
    if target < 0 or target >= values.size:
        raise IndexError("target_index is outside the candidate score vector")
    if not np.all(np.isfinite(values)):
        raise ValueError("candidate scores must contain only finite values")

    target_score = float(values[target])
    strictly_better = int(np.count_nonzero(values > target_score + tolerance))
    tied = int(np.count_nonzero(np.abs(values - target_score) <= tolerance))
    first_rank = strictly_better + 1
    expected_rank = strictly_better + (tied + 1) / 2.0
    reciprocal_rank = (
        0.0
        if silent
        else float(np.mean([1.0 / rank for rank in range(first_rank, first_rank + tied)]))
    )
    is_top_tie = strictly_better == 0 and tied > 1
    expected_recall_at_1 = (
        0.0
        if silent or strictly_better > 0
        else 1.0 / tied
    )
    return {
        "first_rank": first_rank,
        "expected_rank": float(expected_rank),
        "expected_reciprocal_rank": reciprocal_rank,
        "expected_recall_at_1": float(expected_recall_at_1),
        "strict_win": bool(strictly_better == 0 and tied == 1 and not silent),
        "top_tie": bool(is_top_tie),
        "tie_count": tied,
        "silent": bool(silent),
    }
