from __future__ import annotations

import numpy as np


def k_winners(values: np.ndarray, k: int) -> np.ndarray:
    scores = np.asarray(values, dtype=np.float64).reshape(-1)
    if not 0 <= k <= scores.size:
        raise ValueError("k must be between zero and the population size")
    result = np.zeros(scores.size, dtype=bool)
    if k:
        indices = np.argpartition(scores, -k)[-k:]
        order = indices[np.lexsort((indices, -scores[indices]))]
        result[order] = True
    return result
