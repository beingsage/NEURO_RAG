from __future__ import annotations

import numpy as np

from neuro_rag_v3.learning.associative import SequentialRLS


def exact_lookup(query: np.ndarray, keys: np.ndarray, tolerance: float = 1e-10) -> int | None:
    cue = np.asarray(query, dtype=np.float64).reshape(-1)
    matrix = np.asarray(keys, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[1] != cue.size:
        raise ValueError("lookup keys must have shape [n, query_features]")
    matches = np.flatnonzero(np.linalg.norm(matrix - cue[None, :], axis=1) <= tolerance)
    return int(matches[0]) if len(matches) == 1 else None


def modern_hopfield_scores(query: np.ndarray, keys: np.ndarray, beta: float = 10.0) -> np.ndarray:
    cue = np.asarray(query, dtype=np.float64).reshape(-1)
    matrix = np.asarray(keys, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[1] != cue.size or beta <= 0:
        raise ValueError("incompatible Hopfield keys or nonpositive beta")
    qnorm = np.linalg.norm(cue)
    knorms = np.linalg.norm(matrix, axis=1)
    similarity = matrix @ cue / np.maximum(knorms * qnorm, 1e-12)
    logits = beta * similarity
    maximum = float(np.max(logits, initial=0.0))
    return logits - maximum


def _kernel_scale(inputs: np.ndarray) -> float:
    x = np.asarray(inputs, dtype=np.float64)
    squared = np.maximum(
        np.sum(x * x, axis=1)[:, None]
        + np.sum(x * x, axis=1)[None, :]
        - 2.0 * x @ x.T,
        0.0,
    )
    positive = squared[squared > 0.0]
    return max(float(np.median(positive)) if positive.size else 1.0, 1e-12)


def kernel_ridge_fit(inputs: np.ndarray, targets: np.ndarray, ridge: float = 1e-3) -> tuple[np.ndarray, np.ndarray, float]:
    x = np.asarray(inputs, dtype=np.float64)
    y = np.asarray(targets, dtype=np.float64)
    if x.ndim != 2 or y.ndim != 2 or len(x) != len(y) or ridge <= 0:
        raise ValueError("kernel ridge expects aligned matrices and positive regularization")
    scale = _kernel_scale(x)
    squared = np.maximum(
        np.sum(x * x, axis=1)[:, None]
        + np.sum(x * x, axis=1)[None, :]
        - 2.0 * x @ x.T,
        0.0,
    )
    gram = np.exp(-squared / scale)
    alpha = np.linalg.solve(gram + ridge * np.eye(len(x)), y)
    return x.copy(), alpha, scale


def kernel_ridge_predict(model: tuple[np.ndarray, np.ndarray, float], queries: np.ndarray) -> np.ndarray:
    x, alpha, scale = model
    query = np.asarray(queries, dtype=np.float64)
    squared = np.maximum(
        np.sum(query * query, axis=1)[:, None]
        + np.sum(x * x, axis=1)[None, :]
        - 2.0 * query @ x.T,
        0.0,
    )
    kernel = np.exp(-squared / scale)
    return kernel @ alpha


def batch_ridge_fit(inputs: np.ndarray, targets: np.ndarray, ridge: float = 1e-3) -> np.ndarray:
    x = np.asarray(inputs, dtype=np.float64)
    y = np.asarray(targets, dtype=np.float64)
    if x.ndim != 2 or y.ndim != 2 or len(x) != len(y) or ridge <= 0:
        raise ValueError("batch ridge expects aligned matrices and positive regularization")
    return np.linalg.solve(x.T @ x + ridge * np.eye(x.shape[1]), x.T @ y)


def sequential_rls_fit(inputs: np.ndarray, targets: np.ndarray, ridge: float = 1.0) -> SequentialRLS:
    x = np.asarray(inputs, dtype=np.float64)
    y = np.asarray(targets, dtype=np.float64)
    if x.ndim != 2 or y.ndim != 2 or len(x) != len(y):
        raise ValueError("RLS expects aligned matrices")
    model = SequentialRLS(x.shape[1], y.shape[1], regularization=ridge)
    for vector, target in zip(x, y):
        model.update(vector, target)
    return model
