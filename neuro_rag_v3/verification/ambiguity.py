from __future__ import annotations

import numpy as np


def ambiguity_score(activation: np.ndarray) -> float:
    values = np.maximum(np.asarray(activation, dtype=np.float64).reshape(-1), 0.0)
    total = float(values.sum())
    if total <= 1e-12 or values.size <= 1:
        return 1.0
    probabilities = values / total
    entropy = -float(np.sum(probabilities[probabilities > 0.0] * np.log(probabilities[probabilities > 0.0])))
    return float(np.clip(entropy / np.log(values.size), 0.0, 1.0))
