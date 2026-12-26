from __future__ import annotations

import numpy as np

from neuro_rag_v3.hippocampus.ec import ECState
from neuro_rag_v3.observation.schema import MODALITIES, MultimodalObservation


def evidence_consistency(state: ECState, reconstruction: np.ndarray) -> float:
    prediction = np.asarray(reconstruction, dtype=np.float64).reshape(-1)
    if prediction.size != state.vector.size:
        raise ValueError("reconstruction dimension does not match EC state")
    mask = state.reliable
    if not np.any(mask):
        return 0.0
    residual = np.linalg.norm((prediction - state.vector)[mask])
    scale = max(np.linalg.norm(state.vector[mask]), 1e-12)
    return float(np.exp(-residual / scale))


def observed_evidence_consistency(
    observation: MultimodalObservation,
    reconstructions: dict[str, np.ndarray],
) -> float:
    """Score only observed modality and context values."""
    targets = []
    predictions = []
    reliability = []
    for name in MODALITIES:
        observed = observation.values[name]
        prediction = np.asarray(reconstructions[name], dtype=np.float64).reshape(-1)
        if observed is None:
            continue
        target = np.asarray(observed, dtype=np.float64).reshape(-1)
        if prediction.size != target.size:
            raise ValueError(f"{name} reconstruction has the wrong dimension")
        targets.append(target)
        predictions.append(prediction)
        reliability.append(np.full(target.size, observation.reliability[name]))
    if observation.context is not None:
        if "context" not in reconstructions:
            raise ValueError("observed context requires a context reconstruction")
        target = np.asarray(observation.context, dtype=np.float64).reshape(-1)
        prediction = np.asarray(reconstructions["context"], dtype=np.float64).reshape(-1)
        if prediction.size != target.size:
            raise ValueError("context reconstruction has the wrong dimension")
        targets.append(target)
        predictions.append(prediction)
        reliability.append(np.full(target.size, observation.context_reliability))
    if not targets:
        return 0.0
    target_vector = np.concatenate(targets)
    prediction_vector = np.concatenate(predictions)
    weights = np.concatenate(reliability)
    residual = np.linalg.norm(np.sqrt(weights) * (prediction_vector - target_vector))
    scale = max(np.linalg.norm(np.sqrt(weights) * target_vector), 1e-12)
    return float(np.exp(-residual / scale))
