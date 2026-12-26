#!/usr/bin/env python3
"""Measure CA1 learning, retention and retrieval on frozen CA3 representations."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.run_recurrence_identity_study import _make_rows, _new_memory  # noqa: E402

REPRESENTATIONS = (
    "binary_support",
    "normalized_rate",
    "temporal_features",
    "temporal_active_only",
)
METHODS = (
    "online_1_update",
    "online_12_updates",
    "online_bias_free",
    "batch_ridge",
    "recursive_least_squares",
    "static_associative",
)
RIDGE_LAMBDA = 1e-2
RLS_INITIAL_RIDGE = 1.0
ONLINE_LR = 0.03
ONLINE_WEIGHT_CLIP = 2.0
ONLINE_BIAS_CLIP = 1.0
REPEATED_UPDATES = 12


def _target_vector(memory, target: Mapping[str, object]) -> np.ndarray:
    output = np.zeros(memory.ca1.n_ca1, dtype=np.float64)
    sql = np.asarray(target["sql_support"], dtype=np.float64)
    graph = np.asarray(target["graph_support"], dtype=np.float64)
    sql_count = min(len(sql), memory.ca1.sql_dim, len(output))
    graph_start = memory.ca1.graph_offset
    graph_count = min(
        len(graph),
        memory.ca1.graph_dim,
        max(0, len(output) - graph_start),
    )
    output[:sql_count] = sql[:sql_count]
    output[graph_start:graph_start + graph_count] = graph[:graph_count]
    text = np.asarray(target.get("text_support", ()), dtype=np.float64)
    text_start = memory.ca1.text_offset
    text_count = min(
        len(text),
        memory.ca1.text_dim,
        max(0, len(output) - text_start),
    )
    if text_count:
        output[text_start:text_start + text_count] = text[:text_count]
    return output


def _feature_vector(memory, spikes: Mapping[int, Sequence[float]], duration: float,
                    representation: str) -> np.ndarray:
    ca1 = memory.ca1
    ca3_spikes = {
        int(neuron): [float(time) for time in times]
        for neuron, times in spikes.items()
        if 0 <= int(neuron) < ca1.n_ca3
    }
    if representation == "binary_support":
        vector = np.zeros(ca1.n_ca3, dtype=np.float64)
        for neuron, times in ca3_spikes.items():
            if times:
                vector[neuron] = 1.0
        return vector / max(1.0, float(np.linalg.norm(vector)))
    if representation == "normalized_rate":
        return ca1._normalized_rate_vector(ca3_spikes, duration).astype(np.float64)
    if representation in {"temporal_features", "temporal_active_only"}:
        vector = ca1._temporal_features(ca3_spikes, duration).astype(np.float64)
        if representation == "temporal_active_only":
            rates = ca1._rate_vector(ca3_spikes, duration)
            onset_start = ca1.n_ca3
            inactive_neurons = np.flatnonzero(rates <= 0.0)
            vector[onset_start + inactive_neurons] = 0.0
        return vector / max(1.0, float(np.linalg.norm(vector)))
    raise ValueError(f"unknown CA3 representation: {representation}")


def _cosine(left: np.ndarray, right: np.ndarray) -> float:
    denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
    return float(left @ right / denominator) if denominator > 1e-12 else 0.0


def _rank_output(
    prediction: np.ndarray,
    targets: Sequence[np.ndarray],
    target_index: int,
    feature_dim: int,
) -> dict[str, object]:
    raw_prediction = np.asarray(prediction, dtype=np.float64)
    predicted = np.maximum(0.0, raw_prediction[:feature_dim])
    candidates = [np.asarray(target[:feature_dim], dtype=np.float64) for target in targets]
    similarities = [_cosine(predicted, candidate) for candidate in candidates]
    target_score = similarities[target_index]
    best_rival = max(
        (score for index, score in enumerate(similarities) if index != target_index),
        default=0.0,
    )
    rank = 1 + sum(score > target_score + 1e-12 for score in similarities)
    ties = [index for index, score in enumerate(similarities)
            if np.isclose(score, max(similarities, default=0.0), rtol=0.0, atol=1e-12)]
    return {
        "target_cosine": float(target_score),
        "best_rival_cosine": float(best_rival),
        "target_margin": float(target_score - best_rival),
        "target_rank": int(rank),
        "target_unique_win": bool(ties == [target_index]),
        "target_ties_for_first": bool(target_index in ties and len(ties) > 1),
        "silent_output": bool(np.linalg.norm(predicted) <= 1e-12),
    }


def _prediction_metrics(
    prediction: np.ndarray,
    target: np.ndarray,
    target_index: int,
    targets: Sequence[np.ndarray],
    feature_dim: int,
    sql_dim: int,
    graph_dim: int,
) -> dict[str, object]:
    raw_prediction = np.asarray(prediction, dtype=np.float64)
    predicted = np.maximum(0.0, raw_prediction[:feature_dim])
    expected = np.asarray(target[:feature_dim], dtype=np.float64)
    binary = predicted >= 0.5
    expected_binary = expected >= 0.5

    def support_metrics(start: int, end: int) -> dict[str, float]:
        pred_slice = binary[start:end]
        target_slice = expected_binary[start:end]
        true_positive = int(np.count_nonzero(pred_slice & target_slice))
        false_positive = int(np.count_nonzero(pred_slice & ~target_slice))
        false_negative = int(np.count_nonzero(~pred_slice & target_slice))
        precision = true_positive / max(1, true_positive + false_positive)
        recall = true_positive / max(1, true_positive + false_negative)
        f1 = (
            2.0 * precision * recall / (precision + recall)
            if precision + recall else 0.0
        )
        return {
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "mse": float(np.mean((predicted[start:end] - expected[start:end]) ** 2))
            if end > start else 0.0,
        }

    metrics: dict[str, object] = {
        "mse": float(np.mean((predicted - expected) ** 2)),
        "target_cosine": _cosine(predicted, expected),
        "active_output_count": int(np.count_nonzero(predicted >= 0.5)),
        "target_active_count": int(np.count_nonzero(expected_binary)),
        "unused_ca1_output_norm": float(np.linalg.norm(raw_prediction[feature_dim:])),
        "unused_ca1_output_count": int(max(0, len(raw_prediction) - feature_dim)),
        "sql": support_metrics(0, min(sql_dim, feature_dim)),
        "graph": support_metrics(
            min(sql_dim, feature_dim),
            min(sql_dim + graph_dim, feature_dim),
        ),
    }
    metrics.update(_rank_output(predicted, targets, target_index, feature_dim))
    sql_end = min(sql_dim, feature_dim)
    graph_end = min(sql_dim + graph_dim, feature_dim)
    metrics["sql_candidate_ranking"] = _rank_output(
        predicted[:sql_end],
        [candidate[:sql_end] for candidate in targets],
        target_index,
        sql_end,
    )
    metrics["graph_candidate_ranking"] = _rank_output(
        predicted[sql_end:graph_end],
        [candidate[sql_end:graph_end] for candidate in targets],
        target_index,
        graph_end - sql_end,
    )
    return metrics


def _add_fixed_cohort_metrics(
    metrics: dict[str, object],
    prediction: np.ndarray,
    targets: Sequence[np.ndarray],
    target_index: int,
    feature_dim: int,
    sql_dim: int,
    graph_dim: int,
) -> None:
    fixed_cohort = _rank_output(
        prediction,
        targets[:target_index + 1],
        target_index,
        feature_dim,
    )
    metrics["same_cohort_target_rank"] = fixed_cohort["target_rank"]
    metrics["same_cohort_target_margin"] = fixed_cohort["target_margin"]
    metrics["same_cohort_unique_win"] = fixed_cohort["target_unique_win"]
    feature_slices = {
        "sql": (0, sql_dim),
        "graph": (sql_dim, sql_dim + graph_dim),
    }
    for modality, (start, end) in feature_slices.items():
        end = min(end, feature_dim)
        start = min(start, end)
        ranked = _rank_output(
            prediction[start:end],
            [target[start:end] for target in targets[:target_index + 1]],
            target_index,
            end - start,
        )
        metrics[f"same_cohort_{modality}_target_rank"] = ranked["target_rank"]
        metrics[f"same_cohort_{modality}_target_margin"] = ranked["target_margin"]
        metrics[f"same_cohort_{modality}_unique_win"] = ranked["target_unique_win"]


def _design_diagnostics(vectors: np.ndarray) -> dict[str, object]:
    values = np.asarray(vectors, dtype=np.float64)
    if values.ndim != 2 or not values.size:
        return {
            "sample_count": int(values.shape[0]) if values.ndim else 0,
            "feature_count": int(values.shape[1]) if values.ndim == 2 else 0,
            "effective_rank": 0.0,
            "singular_values": [],
            "mean_pairwise_cosine": 0.0,
        }
    centered = values - values.mean(axis=0, keepdims=True)
    singular = np.linalg.svd(centered, compute_uv=False)
    energy = singular ** 2
    total = float(energy.sum())
    probabilities = energy / total if total > 1e-12 else np.zeros_like(energy)
    effective_rank = (
        float(np.exp(-np.sum(probabilities[probabilities > 0] * np.log(probabilities[probabilities > 0]))))
        if np.any(probabilities > 0) else 0.0
    )
    normalized = values / np.maximum(
        np.linalg.norm(values, axis=1, keepdims=True), 1e-12
    )
    correlations = normalized @ normalized.T
    centered_norms = np.linalg.norm(centered, axis=1, keepdims=True)
    centered_normalized = centered / np.maximum(centered_norms, 1e-12)
    pearson_correlations = np.nan_to_num(
        centered_normalized @ centered_normalized.T,
        nan=0.0,
    )
    if len(values) > 1:
        pairwise = correlations[np.triu_indices(len(values), k=1)]
        mean_pairwise = float(np.mean(pairwise)) if pairwise.size else 0.0
    else:
        mean_pairwise = 1.0
    return {
        "sample_count": int(values.shape[0]),
        "feature_count": int(values.shape[1]),
        "effective_rank": effective_rank,
        "singular_values": [float(value) for value in singular],
        "mean_pairwise_cosine": mean_pairwise,
        "pairwise_cosine_matrix": correlations.tolist(),
        "pairwise_pearson_correlation_matrix": pearson_correlations.tolist(),
        "mean_input_norm": float(np.mean(np.linalg.norm(values, axis=1))),
        "feature_variance_mean": float(np.mean(np.var(values, axis=0))),
    }


def _ridge_fit(inputs: np.ndarray, targets: np.ndarray, ridge_lambda: float) -> np.ndarray:
    design = np.column_stack([inputs, np.ones(len(inputs), dtype=np.float64)])
    penalty = np.eye(design.shape[1], dtype=np.float64) * ridge_lambda
    penalty[-1, -1] = 0.0
    coefficients = np.linalg.solve(
        design.T @ design + penalty,
        design.T @ targets,
    )
    return coefficients


class _RLS:
    def __init__(self, input_dim: int, output_dim: int, initial_ridge: float):
        if not np.isfinite(initial_ridge) or initial_ridge <= 0.0:
            raise ValueError("initial_ridge must be finite and positive")
        self.weights = np.zeros((input_dim + 1, output_dim), dtype=np.float64)
        self.covariance = np.eye(input_dim + 1, dtype=np.float64) / initial_ridge
        self.updates = 0

    def update(self, x: np.ndarray, y: np.ndarray) -> float:
        sample = np.append(np.asarray(x, dtype=np.float64), 1.0)
        residual = y - sample @ self.weights
        projected = self.covariance @ sample
        denominator = 1.0 + float(sample @ projected)
        gain = projected / denominator
        self.weights += np.outer(gain, residual)
        self.covariance -= np.outer(gain, sample @ self.covariance)
        self.updates += 1
        return float(np.linalg.norm(np.outer(gain, residual)))

    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.append(np.asarray(x, dtype=np.float64), 1.0) @ self.weights


def _online_update(
    weights: np.ndarray,
    bias: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    *,
    learning_rate: float,
    update_bias: bool,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    prediction = weights @ x + bias
    error = y - prediction
    weight_delta = learning_rate * np.outer(error, x)
    weights = np.clip(weights + weight_delta, -ONLINE_WEIGHT_CLIP, ONLINE_WEIGHT_CLIP)
    bias_delta = learning_rate * error if update_bias else np.zeros_like(bias)
    bias = np.clip(bias + bias_delta, -ONLINE_BIAS_CLIP, ONLINE_BIAS_CLIP)
    return weights, bias, {
        "gradient_norm": float(np.linalg.norm(np.outer(error, x))),
        "weight_update_norm": float(np.linalg.norm(weight_delta)),
        "bias_update_norm": float(np.linalg.norm(bias_delta)),
        "pre_update_error_norm": float(np.linalg.norm(error)),
    }


def _model_prediction(model: Mapping[str, object], x: np.ndarray) -> np.ndarray:
    method = str(model["method"])
    if method == "static_associative":
        stored_x = np.asarray(model["inputs"], dtype=np.float64)
        stored_y = np.asarray(model["targets"], dtype=np.float64)
        normalized_query = x / max(float(np.linalg.norm(x)), 1e-12)
        normalized_stored = stored_x / np.maximum(
            np.linalg.norm(stored_x, axis=1, keepdims=True), 1e-12
        )
        scores = normalized_stored @ normalized_query
        best = np.flatnonzero(np.isclose(
            scores, np.max(scores), rtol=0.0, atol=1e-12
        ))
        return stored_y[int(best[0])]
    if method == "recursive_least_squares":
        rls = model["state"]
        return rls.predict(x)
    if method == "batch_ridge":
        coefficients = np.asarray(model["coefficients"], dtype=np.float64)
        return np.append(x, 1.0) @ coefficients
    weights = np.asarray(model["weights"], dtype=np.float64)
    bias = np.asarray(model["bias"], dtype=np.float64)
    return weights @ x + bias


def _prediction_components(
    model: Mapping[str, object], x: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    method = str(model["method"])
    if method == "static_associative":
        prediction = _model_prediction(model, x)
        return prediction, np.zeros_like(prediction)
    if method == "recursive_least_squares":
        coefficients = model["state"].weights
        return x @ coefficients[:-1], coefficients[-1]
    if method == "batch_ridge":
        coefficients = np.asarray(model["coefficients"], dtype=np.float64)
        return x @ coefficients[:-1], coefficients[-1]
    weights = np.asarray(model["weights"], dtype=np.float64)
    bias = np.asarray(model["bias"], dtype=np.float64)
    return weights @ x, bias


def _new_model(
    method: str,
    representation: str,
    input_dim: int,
    output_dim: int,
    rng: np.random.RandomState,
    memory,
) -> dict[str, object]:
    if method in {"online_1_update", "online_12_updates", "online_bias_free"}:
        if representation == "normalized_rate":
            weights = memory.ca1.W.copy()
            bias = memory.ca1.bias.copy()
        else:
            weights = rng.normal(0.0, 0.05, size=(output_dim, input_dim))
            bias = rng.normal(0.0, 0.01, size=output_dim)
        if method == "online_bias_free":
            bias = np.zeros(output_dim, dtype=np.float64)
        return {
            "method": method,
            "weights": weights,
            "bias": bias,
            "initial_bias_norm": float(np.linalg.norm(bias)),
            "update_norms": [],
        }
    if method == "recursive_least_squares":
        return {
            "method": method,
            "state": _RLS(input_dim, output_dim, RLS_INITIAL_RIDGE),
            "update_norms": [],
        }
    if method == "batch_ridge":
        return {
            "method": method,
            "coefficients": np.zeros((input_dim + 1, output_dim), dtype=np.float64),
            "update_norms": [],
        }
    if method == "static_associative":
        return {
            "method": method,
            "inputs": np.zeros((0, input_dim), dtype=np.float64),
            "targets": np.zeros((0, output_dim), dtype=np.float64),
            "update_norms": [],
        }
    raise ValueError(f"unknown CA1 learning method: {method}")


def _learn_one(
    model: dict[str, object],
    method: str,
    representation: str,
    inputs: Sequence[np.ndarray],
    outputs: Sequence[np.ndarray],
    checkpoint: int,
    x: np.ndarray,
    y: np.ndarray,
) -> None:
    if method in {"online_1_update", "online_12_updates", "online_bias_free"}:
        epochs = REPEATED_UPDATES if method == "online_12_updates" else 1
        update_bias = method != "online_bias_free"
        for _ in range(epochs):
            weights, bias, update = _online_update(
                np.asarray(model["weights"]),
                np.asarray(model["bias"]),
                x,
                y,
                learning_rate=ONLINE_LR,
                update_bias=update_bias,
            )
            model["weights"] = weights
            model["bias"] = bias
            model["update_norms"].append(update)
    elif method == "recursive_least_squares":
        update_norm = model["state"].update(x, y)
        model["update_norms"].append({"weight_update_norm": update_norm})
    elif method == "batch_ridge":
        prefix_inputs = np.asarray([*inputs[:checkpoint + 1]], dtype=np.float64)
        prefix_outputs = np.asarray([*outputs[:checkpoint + 1]], dtype=np.float64)
        previous = np.asarray(model["coefficients"])
        coefficients = _ridge_fit(prefix_inputs, prefix_outputs, RIDGE_LAMBDA)
        model["coefficients"] = coefficients
        model["update_norms"].append({
            "coefficient_change_norm": float(np.linalg.norm(coefficients - previous))
        })
    elif method == "static_associative":
        model["inputs"] = np.asarray([*inputs[:checkpoint + 1]], dtype=np.float64)
        model["targets"] = np.asarray([*outputs[:checkpoint + 1]], dtype=np.float64)
        model["update_norms"].append({"stored_associations": checkpoint + 1})


def _resource_summary(method: str, representation: str, model: Mapping[str, object],
                      input_dim: int, output_dim: int, checkpoint: int) -> dict[str, object]:
    if method == "static_associative":
        count = checkpoint + 1
        return {
            "trainable_parameter_count": 0,
            "stored_input_scalars": int(count * input_dim),
            "stored_target_scalars": int(count * output_dim),
            "query_similarity_multiply_adds": int(count * input_dim),
        }
    if method == "recursive_least_squares":
        state = model["state"]
        return {
            "trainable_parameter_count": int(state.weights.size),
            "auxiliary_state_scalars": int(state.covariance.size),
            "stored_episode_vectors": 0,
            "query_multiply_adds": int((input_dim + 1) * output_dim),
        }
    if method == "batch_ridge":
        return {
            "trainable_parameter_count": int(np.asarray(model["coefficients"]).size),
            "stored_input_scalars": int((checkpoint + 1) * input_dim),
            "stored_target_scalars": int((checkpoint + 1) * output_dim),
            "per_write_fit_cost_cubic_upper_bound": int((input_dim + 1) ** 3),
        }
    return {
        "trainable_parameter_count": int(
            np.asarray(model["weights"]).size + np.asarray(model["bias"]).size
        ),
        "stored_episode_vectors": 0,
        "per_update_multiply_adds": int(input_dim * output_dim),
    }


def _update_diagnostics(model: Mapping[str, object]) -> dict[str, object]:
    updates = model["update_norms"]
    numeric = {
        key: [float(row[key]) for row in updates if key in row]
        for key in (
            "gradient_norm",
            "weight_update_norm",
            "bias_update_norm",
            "pre_update_error_norm",
            "coefficient_change_norm",
        )
    }
    return {
        f"{key}_mean": float(np.mean(values)) if values else 0.0
        for key, values in numeric.items()
    }


def run_seed(seed: int, episode_count: int = 8) -> dict[str, object]:
    memory = _new_memory(seed, 0.0)
    memory.record_spike_traces = True
    memory.ca1_relation_lr = 0.0
    rows = _make_rows(seed, episode_count)
    for index, row in enumerate(rows):
        memory.encode_episode(
            dict(row["sql_row"]),
            tuple(row["graph_edge"]),
            episode_time=float(index),
            consolidate=False,
            train_ca1=False,
        )

    records = memory.episode_records
    if any(not record.ca3_spikes for record in records):
        raise RuntimeError("Iteration 013 needs recorded frozen write-time CA3 traces")
    outputs = [
        _target_vector(memory, memory.episode_targets[record.engram_id])
        for record in records
    ]
    feature_dim = int(memory.ca1.feature_dim)
    sql_dim = int(memory.ca1.sql_dim)
    graph_dim = int(memory.ca1.graph_dim)

    write_spikes = [record.ca3_spikes for record in records]
    query_spikes: list[dict[int, list[float]]] = []
    query_durations: list[float] = []
    for row in rows:
        retrieved = memory.retrieve(
            graph_cue=tuple(row["graph_edge"]),
            duration=30.0,
            use_dg=False,
        )
        query_spikes.append(retrieved["ca3_spikes"])
        query_durations.append(float(retrieved["duration"]))

    representation_data: dict[str, dict[str, np.ndarray]] = {}
    diagnostics = {}
    for representation in REPRESENTATIONS:
        writes = np.asarray([
            _feature_vector(memory, spikes, 50.0, representation)
            for spikes in write_spikes
        ])
        queries = np.asarray([
            _feature_vector(memory, spikes, duration, representation)
            for spikes, duration in zip(query_spikes, query_durations)
        ])
        representation_data[representation] = {
            "write": writes,
            "query": queries,
        }
        diagnostics[representation] = {
            "write": _design_diagnostics(writes),
            "independent_query": _design_diagnostics(queries),
            "write_vectors_sha256": hashlib.sha256(writes.tobytes()).hexdigest(),
            "query_vectors_sha256": hashlib.sha256(queries.tobytes()).hexdigest(),
            "write_query_mean_cosine_by_episode": [
                _cosine(writes[index], queries[index])
                for index in range(len(rows))
            ],
        }

    experiment: dict[str, object] = {
        "seed": int(seed),
        "episode_count": len(rows),
        "ca3_recurrent_scale": 0.0,
        "ca1_learning_during_storage": False,
        "frozen_representations": True,
        "source_sha256": {
            "runner": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "core": hashlib.sha256(
                (ROOT / "spiking_multimodal_memory.py").read_bytes()
            ).hexdigest(),
        },
        "frozen_ca3_synapse_sha256": hashlib.sha256(
            json.dumps([
                (
                    str(synapse.pre),
                    int(synapse.post),
                    float(synapse.w),
                    float(synapse.delay),
                    float(synapse.gain),
                )
                for synapse in memory.ca3.synapses
            ], separators=(",", ":"), allow_nan=False).encode("utf-8")
        ).hexdigest(),
        "stored_assembly_sha256": hashlib.sha256(
            json.dumps(
                [sorted(int(cell) for cell in record.ca3_assembly) for record in records],
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest(),
        "ca3_assembly_bias_sha256": hashlib.sha256(
            np.asarray(memory.ca3.assembly_bias, dtype=np.float64).tobytes()
        ).hexdigest(),
        "ca3_assembly_bias_l2_norm": float(
            np.linalg.norm(memory.ca3.assembly_bias)
        ),
        "readout_layout": {
            "ca1_population_size": int(memory.ca1.n_ca1),
            "feature_dim": feature_dim,
            "sql": [0, sql_dim],
            "graph": [int(memory.ca1.graph_offset), int(memory.ca1.graph_offset + graph_dim)],
            "text": [int(memory.ca1.text_offset), int(memory.ca1.text_offset + memory.ca1.text_dim)],
            "unused_ca1_outputs": int(max(0, memory.ca1.n_ca1 - feature_dim)),
        },
        "representation_diagnostics": diagnostics,
        "models": {},
    }

    for representation in REPRESENTATIONS:
        write_inputs = representation_data[representation]["write"]
        query_inputs = representation_data[representation]["query"]
        for method in METHODS:
            model_key = f"{representation}/{method}"
            rng = np.random.RandomState(seed * 1000003 + len(model_key) * 7919)
            model = _new_model(
                method,
                representation,
                int(write_inputs.shape[1]),
                int(memory.ca1.n_ca1),
                rng,
                memory,
            )
            row_checkpoints = []
            matrix: list[list[dict[str, object] | None]] = [
                [None for _ in range(len(rows))] for _ in range(len(rows))
            ]
            write_matrix: list[list[dict[str, object] | None]] = [
                [None for _ in range(len(rows))] for _ in range(len(rows))
            ]
            for checkpoint in range(len(rows)):
                _learn_one(
                    model,
                    method,
                    representation,
                    write_inputs,
                    outputs,
                    checkpoint,
                    write_inputs[checkpoint],
                    outputs[checkpoint],
                )
                current_write_metrics = []
                current_query_metrics = []
                for episode_index in range(checkpoint + 1):
                    write_prediction = _model_prediction(model, write_inputs[episode_index])
                    write_weight_part, write_bias_part = _prediction_components(
                        model, write_inputs[episode_index]
                    )
                    write_metrics = _prediction_metrics(
                        write_prediction,
                        outputs[episode_index],
                        episode_index,
                        outputs[:checkpoint + 1],
                        feature_dim,
                        sql_dim,
                        graph_dim,
                    )
                    _add_fixed_cohort_metrics(
                        write_metrics, write_prediction, outputs,
                        episode_index, feature_dim, sql_dim, graph_dim,
                    )
                    write_metrics["bias_contribution_norm"] = float(
                        np.linalg.norm(write_bias_part[:feature_dim])
                    )
                    write_metrics["weight_contribution_norm"] = float(
                        np.linalg.norm(write_weight_part[:feature_dim])
                    )
                    write_metrics["bias_to_weight_contribution_ratio"] = float(
                        np.linalg.norm(write_bias_part[:feature_dim])
                        / max(1e-12, float(np.linalg.norm(write_weight_part[:feature_dim])))
                    )
                    query_prediction = _model_prediction(model, query_inputs[episode_index])
                    query_weight_part, query_bias_part = _prediction_components(
                        model, query_inputs[episode_index]
                    )
                    query_metrics = _prediction_metrics(
                        query_prediction,
                        outputs[episode_index],
                        episode_index,
                        outputs[:checkpoint + 1],
                        feature_dim,
                        sql_dim,
                        graph_dim,
                    )
                    _add_fixed_cohort_metrics(
                        query_metrics, query_prediction, outputs,
                        episode_index, feature_dim, sql_dim, graph_dim,
                    )
                    query_metrics["bias_contribution_norm"] = float(
                        np.linalg.norm(query_bias_part[:feature_dim])
                    )
                    query_metrics["weight_contribution_norm"] = float(
                        np.linalg.norm(query_weight_part[:feature_dim])
                    )
                    query_metrics["bias_to_weight_contribution_ratio"] = float(
                        np.linalg.norm(query_bias_part[:feature_dim])
                        / max(1e-12, float(np.linalg.norm(query_weight_part[:feature_dim])))
                    )
                    write_matrix[checkpoint][episode_index] = write_metrics
                    matrix[checkpoint][episode_index] = query_metrics
                    if episode_index == checkpoint:
                        current_write_metrics.append(write_metrics)
                        current_query_metrics.append(query_metrics)

                row_checkpoints.append({
                    "trained_through_episode": checkpoint,
                    "episodes_retained": checkpoint + 1,
                    "mean_write_fit_mse": float(np.mean([
                        float(write_matrix[checkpoint][index]["mse"])
                        for index in range(checkpoint + 1)
                    ])),
                    "mean_independent_query_mse": float(np.mean([
                        float(matrix[checkpoint][index]["mse"])
                        for index in range(checkpoint + 1)
                    ])),
                    "new_episode_write_mse": float(current_write_metrics[0]["mse"]),
                    "new_episode_independent_query_mse": float(current_query_metrics[0]["mse"]),
                    "new_episode_independent_query_rank": int(
                        current_query_metrics[0]["target_rank"]
                    ),
                    "new_episode_independent_query_margin": float(
                        current_query_metrics[0]["target_margin"]
                    ),
                    "new_episode_fixed_cohort_rank": int(
                        current_query_metrics[0]["same_cohort_target_rank"]
                    ),
                    "resource": _resource_summary(
                        method, representation, model,
                        int(write_inputs.shape[1]),
                        int(memory.ca1.n_ca1),
                        checkpoint,
                    ),
                    "update_diagnostics": _update_diagnostics(model),
                })

            experiment["models"][model_key] = {
                "representation": representation,
                "method": method,
                "retention_matrix_independent_query": matrix,
                "retention_matrix_write_fit": write_matrix,
                "checkpoint_summary": row_checkpoints,
                "candidate_count_at_checkpoint": [index + 1 for index in range(len(rows))],
            }

    return experiment


def _aggregate_seeds(results: Sequence[Mapping[str, object]]) -> dict[str, object]:
    model_keys = sorted(results[0]["models"])
    models = {}
    for key in model_keys:
        per_seed = [result["models"][key] for result in results]
        seed_metrics = []
        for model in per_seed:
            query_matrix = model["retention_matrix_independent_query"]
            write_matrix = model["retention_matrix_write_fit"]
            episode_count = len(query_matrix)
            final_queries = query_matrix[-1]
            final_writes = write_matrix[-1]
            diagonal_queries = [
                query_matrix[index][index] for index in range(episode_count)
            ]
            old_query_deltas = [
                query_matrix[-1][index]["mse"] - query_matrix[index][index]["mse"]
                for index in range(max(0, episode_count - 1))
            ]
            fixed_cohort_margin_deltas = [
                query_matrix[-1][index]["same_cohort_target_margin"]
                - query_matrix[index][index]["same_cohort_target_margin"]
                for index in range(max(0, episode_count - 1))
            ]
            fixed_cohort_rank_deltas = [
                query_matrix[-1][index]["same_cohort_target_rank"]
                - query_matrix[index][index]["same_cohort_target_rank"]
                for index in range(max(0, episode_count - 1))
            ]
            final_summary = model["checkpoint_summary"][-1]
            seed_metrics.append({
                "final_write_mse": float(np.mean([row["mse"] for row in final_writes])),
                "final_independent_query_mse": float(np.mean([
                    row["mse"] for row in final_queries
                ])),
                "immediate_independent_query_mse": float(np.mean([
                    row["mse"] for row in diagonal_queries
                ])),
                "old_query_mse_change_after_later_writes": float(
                    np.mean(old_query_deltas)
                ) if old_query_deltas else 0.0,
                "old_fixed_cohort_margin_change": float(
                    np.mean(fixed_cohort_margin_deltas)
                ) if fixed_cohort_margin_deltas else 0.0,
                "old_fixed_cohort_rank_change": float(
                    np.mean(fixed_cohort_rank_deltas)
                ) if fixed_cohort_rank_deltas else 0.0,
                "final_fixed_cohort_target_rank": float(np.mean([
                    row["same_cohort_target_rank"] for row in final_queries
                ])),
                "final_fixed_cohort_margin": float(np.mean([
                    row["same_cohort_target_margin"] for row in final_queries
                ])),
                "final_current_pool_target_rank": float(np.mean([
                    row["target_rank"] for row in final_queries
                ])),
                "final_current_pool_unique_query_wins": int(sum(
                    bool(row["target_unique_win"]) for row in final_queries
                )),
                "final_sql_target_rank": float(np.mean([
                    row["sql_candidate_ranking"]["target_rank"]
                    for row in final_queries
                ])),
                "final_sql_unique_query_wins": int(sum(
                    bool(row["sql_candidate_ranking"]["target_unique_win"])
                    for row in final_queries
                )),
                "final_graph_target_rank": float(np.mean([
                    row["graph_candidate_ranking"]["target_rank"]
                    for row in final_queries
                ])),
                "final_graph_unique_query_wins": int(sum(
                    bool(row["graph_candidate_ranking"]["target_unique_win"])
                    for row in final_queries
                )),
                "final_sql_mse": float(np.mean([row["sql"]["mse"] for row in final_queries])),
                "final_graph_mse": float(np.mean([row["graph"]["mse"] for row in final_queries])),
                "final_sql_f1": float(np.mean([row["sql"]["f1"] for row in final_queries])),
                "final_graph_f1": float(np.mean([row["graph"]["f1"] for row in final_queries])),
                "final_bias_to_weight_ratio": float(np.mean([
                    row["bias_to_weight_contribution_ratio"] for row in final_queries
                ])),
                "final_model_resource": final_summary["resource"],
            })

        def summarize(metric: str) -> dict[str, object]:
            values = np.asarray([float(row[metric]) for row in seed_metrics])
            mean = float(np.mean(values))
            standard_deviation = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
            half_width = 2.571 * standard_deviation / np.sqrt(len(values)) if len(values) > 1 else 0.0
            return {
                "mean": mean,
                "standard_deviation": standard_deviation,
                "seed_level_ci95": [float(mean - half_width), float(mean + half_width)],
            }

        models[key] = {
            "seed_count": len(seed_metrics),
            "episode_count_per_seed": len(per_seed[0]["checkpoint_summary"]),
            "seed_metrics": seed_metrics,
            "final_write_mse": summarize("final_write_mse"),
            "final_independent_query_mse": summarize("final_independent_query_mse"),
            "immediate_independent_query_mse": summarize("immediate_independent_query_mse"),
            "old_query_mse_change_after_later_writes": summarize(
                "old_query_mse_change_after_later_writes"
            ),
            "old_fixed_cohort_margin_change": summarize("old_fixed_cohort_margin_change"),
            "old_fixed_cohort_rank_change": summarize("old_fixed_cohort_rank_change"),
            "final_fixed_cohort_target_rank": summarize("final_fixed_cohort_target_rank"),
            "final_fixed_cohort_margin": summarize("final_fixed_cohort_margin"),
            "final_current_pool_target_rank": summarize(
                "final_current_pool_target_rank"
            ),
            "final_sql_target_rank": summarize("final_sql_target_rank"),
            "final_graph_target_rank": summarize("final_graph_target_rank"),
            "final_current_pool_unique_query_wins_total": int(sum(
                int(row["final_current_pool_unique_query_wins"]) for row in seed_metrics
            )),
            "final_sql_unique_query_wins_total": int(sum(
                int(row["final_sql_unique_query_wins"]) for row in seed_metrics
            )),
            "final_graph_unique_query_wins_total": int(sum(
                int(row["final_graph_unique_query_wins"]) for row in seed_metrics
            )),
            "final_sql_mse": summarize("final_sql_mse"),
            "final_graph_mse": summarize("final_graph_mse"),
            "final_sql_f1": summarize("final_sql_f1"),
            "final_graph_f1": summarize("final_graph_f1"),
            "final_bias_to_weight_ratio": summarize("final_bias_to_weight_ratio"),
            "final_model_resource_per_seed": [
                row["final_model_resource"] for row in seed_metrics
            ],
        }
    return {"seed_count": len(results), "models": models}


def _render_summary_markdown(summary: Mapping[str, object]) -> str:
    lines = [
        "# Iteration 013 CA1 learning and retention",
        "",
        f"Run: `{summary['run_id']}`",
        f"Seeds: `{summary['seeds']}`; episodes per seed: `{summary['episodes_per_seed']}`",
        "",
        "| Representation / learner | Independent-query MSE (seed CI95) | Mean rank | Unique wins / queries |",
        "|---|---:|---:|---:|",
    ]
    for model_key, metrics in sorted(summary["aggregate"]["models"].items()):
        mse = metrics["final_independent_query_mse"]
        interval = mse["seed_level_ci95"]
        lines.append(
            f"| `{model_key}` | {mse['mean']:.4f} "
            f"[{interval[0]:.4f}, {interval[1]:.4f}] | "
            f"{metrics['final_current_pool_target_rank']['mean']:.2f} | "
            f"{metrics['final_current_pool_unique_query_wins_total']} / "
            f"{len(summary['seeds']) * summary['episodes_per_seed']} |"
        )
    lines.extend(["", "Per-seed retention matrices and representation diagnostics are in `seed_<n>.json`."])
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4, 5])
    parser.add_argument("--episodes", type=int, default=8)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "outputs" / "iteration013_ca1_learning",
    )
    args = parser.parse_args()
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = args.output_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    results = []
    for seed in args.seeds:
        result = run_seed(seed, args.episodes)
        results.append(result)
        (run_dir / f"seed_{seed}.json").write_text(
            json.dumps(result, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        print(f"seed {seed} completed", flush=True)
    summary = {
        "run_id": run_id,
        "status": "CA1_LEARNING_RETENTION_DIAGNOSTIC",
        "metadata": {
            "task": "CA1 learning and sequential retention on frozen CA3 representations",
            "seeds": [int(seed) for seed in args.seeds],
            "query_count": int(len(args.seeds) * args.episodes),
            "episode_count_per_seed": int(args.episodes),
            "representations": list(REPRESENTATIONS),
            "learning_methods": list(METHODS),
        },
        "seeds": [int(seed) for seed in args.seeds],
        "episodes_per_seed": int(args.episodes),
        "constants": {
            "methods": list(METHODS),
            "representations": list(REPRESENTATIONS),
            "online_learning_rate": ONLINE_LR,
            "online_repeated_updates": REPEATED_UPDATES,
            "ridge_lambda": RIDGE_LAMBDA,
            "rls_initial_ridge": RLS_INITIAL_RIDGE,
            "rls_forgetting_factor": 1.0,
            "support_threshold": 0.5,
            "ca3_recurrence": 0.0,
        },
        "aggregate": _aggregate_seeds(results),
    }
    (run_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (run_dir / "summary.md").write_text(
        _render_summary_markdown(summary),
        encoding="utf-8",
    )
    print(f"saved {run_dir}", flush=True)


if __name__ == "__main__":
    main()
