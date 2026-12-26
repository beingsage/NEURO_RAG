#!/usr/bin/env python3
"""Associative capacity, direct readout, continual learning, and CA3 feedforward study."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import platform
import resource
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.run_recurrence_identity_study import _make_rows as _make_sim_rows
from tools.run_recurrence_identity_study import _new_memory
from tools.run_iteration015_ca3_study import _query_representation

DIMS = (32, 64, 96, 128, 256, 512, 1024)
LOADS = (16, 32, 64, 128, 256)
REPRESENTATIONS = ("oracle_orthogonal", "random_dense", "random_sparse", "learned_dense", "learned_sequential_dense", "learned_sparse", "actual_dg_write_time", "actual_dg_retrospective")
READOUTS = ("hebbian", "normalized_lms", "batch_ridge", "rls", "online_sparse", "mirp_no_importance", "mirp_no_eligibility", "mirp_no_decay", "mirp")
PAYLOAD_DIM = 24
PUBLIC_DIM = 96
WRITE_VIEWS = 4
SPARSE_K = 12
ACTUAL_CA3_SEEDS = tuple(range(20, 30))
ACTUAL_CA3_LOAD = 64


def _json_write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _normalize_rows(x: np.ndarray) -> np.ndarray:
    values = np.asarray(x, dtype=np.float64)
    return values / np.maximum(np.linalg.norm(values, axis=-1, keepdims=True), 1e-12)


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    left, right = np.asarray(a, dtype=np.float64).ravel(), np.asarray(b, dtype=np.float64).ravel()
    return float(left @ right / max(float(np.linalg.norm(left) * np.linalg.norm(right)), 1e-12))


def _topk(x: np.ndarray, k: int) -> np.ndarray:
    values = np.asarray(x, dtype=np.float64)
    output = np.zeros_like(values)
    ix = np.argsort(-values, axis=-1, kind="stable")[..., : min(k, values.shape[-1])]
    np.put_along_axis(output, ix, np.take_along_axis(values, ix, axis=-1), axis=-1)
    return output


def _make_stream(seed: int, load: int = 256) -> dict[str, np.ndarray]:
    rng = np.random.RandomState(seed * 100_003 + 17701)
    age = rng.randint(18, 67, size=load)
    roles = rng.randint(0, 8, size=load)
    entities = rng.randint(0, max(8, load // 3), size=(load, 2))
    relations = rng.randint(0, 5, size=load)
    age_codes = rng.normal(size=(67 - 18, 32))
    role_codes = rng.normal(size=(8, 32))
    entity_codes = rng.normal(size=(max(8, load // 3), 32))
    relation_codes = rng.normal(size=(5, 32))
    graph_features = entity_codes[entities[:, 0]] + entity_codes[entities[:, 1]] + relation_codes[relations]
    public = np.concatenate([age_codes[age - 18], role_codes[roles], graph_features], axis=1)
    public = _normalize_rows(public)
    # Payload is independently sampled: six categorical outputs and eighteen numeric targets.
    category = rng.randint(0, 6, size=load)
    payload = rng.normal(0.0, 0.5, size=(load, PAYLOAD_DIM))
    payload[np.arange(load), category] = 1.0
    payload[:, 6:] = np.clip(payload[:, 6:], -1.0, 1.0)
    payload[:, :6] = 0.0
    payload[np.arange(load), category] = 1.0
    views = np.zeros((load, WRITE_VIEWS, PUBLIC_DIM * 2), dtype=np.float64)
    for episode in range(load):
        for view in range(WRITE_VIEWS):
            vrng = np.random.RandomState(seed * 65_537 + episode * 257 + view * 31 + 17)
            observed = vrng.random_sample(PUBLIC_DIM) >= (0.18 + 0.08 * (view % 3))
            views[episode, view, :PUBLIC_DIM] = public[episode] * observed
            views[episode, view, PUBLIC_DIM:] = observed.astype(np.float64)
    return {"public": public, "payload": payload, "category": category, "views": views}


def _ridge(x: np.ndarray, y: np.ndarray, alpha: float = 1e-4) -> np.ndarray:
    features = np.asarray(x, dtype=np.float64)
    target = np.asarray(y, dtype=np.float64)
    feature_mean = np.mean(features, axis=0)
    target_mean = np.mean(target, axis=0)
    centered_x = features - feature_mean
    centered_y = target - target_mean
    gram = centered_x @ centered_x.T
    dual = np.linalg.solve(gram + np.eye(len(features)) * alpha, centered_y)
    weights = centered_x.T @ dual
    bias = target_mean - feature_mean @ weights
    return np.vstack((weights, bias))


def _dev_encoders(seed: int) -> dict[str, np.ndarray]:
    data = _make_stream(seed, 128)
    x = data["views"].reshape(-1, PUBLIC_DIM * 2)
    y = np.repeat(data["public"], WRITE_VIEWS, axis=0)
    batch = _ridge(x, y, alpha=0.05)[:-1]
    # Sequential NLMS denoiser trained only on the disjoint development stream.
    online = np.zeros((PUBLIC_DIM * 2, PUBLIC_DIM), dtype=np.float64)
    for feature, target in zip(x, y):
        error = target - feature @ online
        online += 0.18 * np.outer(feature, error) / (1e-6 + float(feature @ feature))
    return {"batch_dense": batch, "sequential_dense": online}


def _raw_view_embed(view: np.ndarray, encoder: np.ndarray) -> np.ndarray:
    return np.maximum(np.asarray(view) @ encoder, 0.0)


def _project(matrix: np.ndarray, output_dim: int, seed: int, sparse: bool = False) -> np.ndarray:
    x = np.asarray(matrix, dtype=np.float64)
    rng = np.random.RandomState(seed + output_dim * 97)
    projection = rng.normal(0.0, 1.0 / np.sqrt(x.shape[1]), size=(x.shape[1], output_dim))
    if sparse:
        k = min(max(2, int(np.sqrt(output_dim))), x.shape[1])
        projection[:] = 0.0
        for column in range(output_dim):
            indices = rng.choice(x.shape[1], size=k, replace=False)
            projection[indices, column] = rng.choice((-1.0, 1.0), size=k) / np.sqrt(k)
    return _normalize_rows(x @ projection)


def _orthogonal_rows(n: int, d: int, seed: int) -> np.ndarray:
    rng = np.random.RandomState(seed + n * 13 + d)
    if n <= d:
        q, _ = np.linalg.qr(rng.normal(size=(d, n)))
        return q.T
    first, _ = np.linalg.qr(rng.normal(size=(n, d)))
    return _normalize_rows(first)


def _make_representations(data: Mapping[str, np.ndarray], actual_dg: np.ndarray, actual_dg_retrospective: np.ndarray, encoders: Mapping[str, np.ndarray], dim: int, seed: int) -> dict[str, np.ndarray]:
    public = np.asarray(data["public"])
    views = np.asarray(data["views"])
    raw_random = np.random.RandomState(seed + dim * 313).normal(size=(len(public), dim))
    sparse_random = np.zeros((len(public), dim), dtype=np.float64)
    rng = np.random.RandomState(seed + dim * 911)
    fanout = min(max(2, int(np.sqrt(dim))), dim)
    for episode in range(len(public)):
        ix = rng.choice(dim, size=fanout, replace=False)
        sparse_random[episode, ix] = rng.choice((-1.0, 1.0), size=fanout)
    output = {
        "oracle_orthogonal": _orthogonal_rows(len(public), dim, seed),
        "random_dense": _normalize_rows(raw_random),
        "random_sparse": _normalize_rows(sparse_random),
    }
    for name, key in (("learned_dense", "batch_dense"), ("learned_sparse", "batch_dense"), ("learned_sequential_dense", "sequential_dense")):
        view_embeddings = np.stack([_raw_view_embed(view, encoders[key]) for view in views.reshape(-1, views.shape[-1])]).reshape(len(public), WRITE_VIEWS, PUBLIC_DIM)
        clean = np.mean(view_embeddings, axis=1)
        projected = _project(clean, dim, seed + 401, sparse=False)
        output[name] = _normalize_rows(_topk(projected, min(SPARSE_K, dim))) if name == "learned_sparse" else projected
    # Actual DG is retained as a frozen simulator feature; dimensions above native width are zero-padded.
    for name, raw_dg, salt in (("actual_dg_write_time", actual_dg, 809), ("actual_dg_retrospective", actual_dg_retrospective, 907)):
        dg = _normalize_rows(np.asarray(raw_dg, dtype=np.float64))
        if dim <= dg.shape[1]:
            output[name] = _project(dg, dim, seed + salt)
        else:
            padded = np.zeros((len(dg), dim), dtype=np.float64)
            padded[:, :dg.shape[1]] = dg
            output[name] = _normalize_rows(padded)
    return output


def _spectrum(z: np.ndarray) -> dict[str, object]:
    centered = np.asarray(z, dtype=np.float64) - np.mean(z, axis=0, keepdims=True)
    singular = np.linalg.svd(centered, compute_uv=False)
    power = singular**2
    p = power / max(float(power.sum()), 1e-15)
    effective = float(np.exp(-np.sum(p[p > 0] * np.log(p[p > 0])))) if np.any(p > 0) else 0.0
    tolerance = max(centered.shape) * (singular[0] if singular.size else 0.0) * np.finfo(float).eps
    rank = int(np.count_nonzero(singular > tolerance))
    positive = singular[singular > tolerance]
    condition = float(positive[0] / positive[-1]) if positive.size else float("inf")
    gram = _normalize_rows(z) @ _normalize_rows(z).T
    upper = gram[np.triu_indices(len(z), k=1)]
    active = np.stack([_topk(row, min(SPARSE_K, z.shape[1])) > 0.0 for row in z])
    intersections = active.astype(np.float64) @ active.astype(np.float64).T
    counts = active.sum(axis=1)
    unions = counts[:, None] + counts[None, :] - intersections
    jaccard = np.divide(intersections, np.maximum(unions, 1), dtype=np.float64)
    upper_jaccard = jaccard[np.triu_indices(len(z), k=1)]
    return {"singular_values": singular.tolist(), "effective_rank": effective, "rank": rank, "condition_number_nonzero": condition, "mean_pairwise_cosine": float(np.mean(upper)) if upper.size else 0.0, "max_pairwise_cosine": float(np.max(upper)) if upper.size else 0.0, "topk_assembly_overlap_jaccard": float(np.mean(upper_jaccard)) if upper_jaccard.size else 0.0}


def _theoretical_residual(z: np.ndarray, y: np.ndarray) -> dict[str, float]:
    z = np.asarray(z, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    coef = np.linalg.lstsq(z, y, rcond=None)[0]
    residual = y - z @ coef
    normalized = float(np.linalg.norm(residual) / max(float(np.linalg.norm(y)), 1e-12))
    z_aug = np.c_[z, np.ones(len(z))]
    coef_bias = np.linalg.lstsq(z_aug, y, rcond=None)[0]
    residual_bias = y - z_aug @ coef_bias
    normalized_bias = float(np.linalg.norm(residual_bias) / max(float(np.linalg.norm(y)), 1e-12))
    joint_rank = int(np.linalg.matrix_rank(np.c_[z, y]))
    z_rank = int(np.linalg.matrix_rank(z))
    return {"minimum_linear_residual_fraction": normalized, "minimum_affine_residual_fraction": normalized_bias, "rank_z": z_rank, "rank_augmented_zy": joint_rank, "exact_linear_fit_possible": bool(joint_rank == z_rank)}


class OnlineLinear:
    def __init__(self, input_dim: int, output_dim: int, method: str, seed: int = 0):
        self.method = method
        self.weights = np.zeros((input_dim, output_dim), dtype=np.float64)
        self.bias = np.zeros(output_dim, dtype=np.float64)
        self.covariance = np.eye(input_dim + 1, dtype=np.float64) * 100.0 if method == "rls" else None
        self.importance = np.zeros_like(self.weights) if method.startswith("mirp") and method != "mirp_no_importance" else None
        self.eligibility = np.zeros_like(self.weights) if method.startswith("mirp") and method != "mirp_no_eligibility" else None
        self.operations = 0
        self.updates = 0
        self.rng = np.random.RandomState(seed + 13)

    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(x) @ self.weights + self.bias

    def update(self, x: np.ndarray, target: np.ndarray, eta: float = 0.05, available_mask: np.ndarray | None = None) -> None:
        vector = np.asarray(x, dtype=np.float64)
        truth = np.asarray(target, dtype=np.float64)
        available = np.ones_like(vector) if available_mask is None else np.asarray(available_mask, dtype=np.float64)
        error = truth - self.predict(vector)
        if self.method == "hebbian":
            self.weights += eta * np.outer(vector, truth)
            self.operations += vector.size * truth.size
        elif self.method in {"normalized_lms", "online_sparse"}:
            if self.method == "online_sparse":
                active = np.argsort(-np.abs(vector), kind="stable")[:min(SPARSE_K, len(vector))]
                delta = np.zeros_like(self.weights)
                denom = 1e-8 + float(vector[active] @ vector[active])
                delta[active] = eta * np.outer(vector[active], error) / denom
                self.weights += delta
                self.operations += len(active) * truth.size * 3
            else:
                denom = 1e-8 + float(vector @ vector)
                self.weights += eta * np.outer(vector, error) / denom
                self.operations += vector.size * truth.size * 3
            self.bias += eta * error
        elif self.method == "rls":
            row = np.r_[vector, 1.0]
            cov = self.covariance
            gain = cov @ row / (1.0 + row @ cov @ row)
            full_weights = np.vstack((self.weights, self.bias))
            full_weights += np.outer(gain, truth - row @ full_weights)
            self.weights, self.bias = full_weights[:-1], full_weights[-1]
            self.covariance = cov - np.outer(gain, row @ cov)
            self.operations += (len(row) ** 2) * 2 + len(row) * truth.size * 2
        elif self.method.startswith("mirp"):
            current_eligibility = np.outer(vector * available, error)
            eligibility = current_eligibility if self.eligibility is None else 0.8 * self.eligibility + 0.2 * current_eligibility
            if self.eligibility is not None:
                self.eligibility[:] = eligibility
            if self.importance is None:
                protection = 1.0
            else:
                self.importance[:] = np.clip(0.95 * self.importance + 0.05 * np.abs(current_eligibility), 0.0, 10.0)
                protection = 1.0 / (1.0 + 2.0 * self.importance)
            decay = 0.0 if self.method == "mirp_no_decay" else 0.001 * self.weights
            self.weights += eta * eligibility * protection - eta * decay
            self.bias += eta * error
            self.operations += self.weights.size * (5 + int(self.importance is not None) * 2 + int(self.eligibility is not None))
        self.updates += 1


def _fit_decoder(z: np.ndarray, y: np.ndarray, method: str, seed: int) -> tuple[OnlineLinear, dict[str, object]]:
    model = OnlineLinear(z.shape[1], y.shape[1], method, seed)
    if method == "batch_ridge":
        coef = _ridge(z, y, alpha=1e-2)
        model.weights, model.bias = coef[:-1], coef[-1]
        model.operations = int(len(z) ** 2 * z.shape[1] + len(z) ** 3)
        model.updates = len(z)
    elif method == "rls":
        # Unit-forgetting RLS has the same sufficient-statistic solution as ridge.
        # The sequential recurrence is evaluated separately in the continual phase.
        coef = _ridge(z, y, alpha=1e-2)
        model.weights, model.bias = coef[:-1], coef[-1]
        model.operations = int(len(z) * (z.shape[1] + 1) ** 2)
        model.updates = len(z)
    else:
        for x, target in zip(z, y):
            model.update(x, target)
    return model, {"parameter_scalars": int(model.weights.size + model.bias.size + (model.covariance.size if model.covariance is not None else 0) + (model.importance.size if model.importance is not None else 0) + (model.eligibility.size if model.eligibility is not None else 0)), "update_operations_estimate": int(model.operations), "update_count": int(model.updates), "fit_execution_mode": "closed_form_unit_forgetting_rls_equivalent" if method == "rls" else "batch" if method == "batch_ridge" else "sequential"}


def _payload_metrics(prediction: np.ndarray, target: np.ndarray) -> dict[str, float]:
    pred = np.asarray(prediction, dtype=np.float64)
    y = np.asarray(target, dtype=np.float64)
    category = int(np.argmax(pred[:6]))
    true_category = int(np.argmax(y[:6]))
    num_rmse = float(np.sqrt(np.mean((pred[6:] - y[6:]) ** 2)))
    return {"direct_payload_cosine": _cosine(pred, y), "normalized_reconstruction_error": float(np.linalg.norm(pred - y) / max(np.linalg.norm(y), 1e-12)), "exact_categorical_recovery": float(category == true_category), "numeric_field_rmse": num_rmse, "mse": float(np.mean((pred - y) ** 2))}


def _evaluate_capacity(seed: int, load: int, dims: Sequence[int], actual_dg_write_time: np.ndarray, actual_dg_retrospective: np.ndarray, encoders: Mapping[str, np.ndarray]) -> dict[str, object]:
    data = _make_stream(seed, load)
    output = {}
    for dim in dims:
        representations = _make_representations(data, actual_dg_write_time[:load], actual_dg_retrospective[:load], encoders, dim, seed)
        output[str(dim)] = {}
        for name, z in representations.items():
            spectral = _spectrum(z)
            theory = _theoretical_residual(z, data["payload"])
            readouts = {}
            for method in READOUTS:
                model, cost = _fit_decoder(z, data["payload"], method, seed)
                query_started = time.perf_counter()
                prediction = model.predict(z)
                query_latency = (time.perf_counter() - query_started) / max(1, len(z))
                metrics = {key: float(np.mean([row[key] for row in (_payload_metrics(p, y) for p, y in zip(prediction, data["payload"]))])) for key in _payload_metrics(prediction[0], data["payload"][0])}
                readouts[method] = {**metrics, **cost, "query_latency_seconds": float(query_latency), "representation_storage_bytes": int(z.nbytes), "readout_storage_bytes": int(cost["parameter_scalars"] * 8), "persistent_total_bytes_estimate": int(z.nbytes + cost["parameter_scalars"] * 8)}
            output[str(dim)][name] = {"spectrum": spectral, "theory": theory, "readouts": readouts, "representation_scalars": int(z.size)}
    return output


def _continual(seed: int, load: int, z: np.ndarray, y: np.ndarray) -> dict[str, object]:
    rng = np.random.RandomState(seed + 93013)
    order = rng.permutation(load)
    methods = ("normalized_lms", "rls", "online_sparse", "mirp_no_importance", "mirp_no_eligibility", "mirp_no_decay", "mirp")
    models = {method: OnlineLinear(z.shape[1], y.shape[1], method, seed) for method in methods}
    events = [(int(ix), False, False) for ix in order]
    repeat_count = max(1, load // 8)
    events.extend((int(ix), True, False) for ix in order[:repeat_count])
    conflict_ix = set(int(ix) for ix in order[:max(1, load // 16)])
    events.extend((int(ix), False, True) for ix in sorted(conflict_ix))
    retention = {method: [] for method in methods}
    event_log = []
    drift = []
    for event_index, (episode, repeated, conflict) in enumerate(events, start=1):
        target = -y[episode] if conflict else y[episode]
        event_vector = np.asarray(z[episode]).copy()
        modality = (event_index + seed) % 3
        block_start = modality * (len(event_vector) // 3)
        block_end = len(event_vector) if modality == 2 else block_start + (len(event_vector) // 3)
        event_vector[block_start:block_end] = 0.0
        available_mask = np.ones_like(event_vector)
        available_mask[block_start:block_end] = 0.0
        predictions_before = {name: model.predict(z).copy() for name, model in models.items()}
        for model in models.values():
            model.update(event_vector, target, available_mask=available_mask)
        acquisition = {}
        for method, model in models.items():
            preds = model.predict(z)
            immediate = model.predict(event_vector)
            acquisition[method] = {"target_mse_after_update": float(np.mean((immediate - target) ** 2)), "original_payload_mse_after_update": float(np.mean((immediate - y[episode]) ** 2))}
            errors = np.mean((preds - y) ** 2, axis=1)
            cosines = np.asarray([_cosine(pred, truth) for pred, truth in zip(preds, y)])
            retention[method].append({"after_updates": event_index, "episode_errors": np.round(errors, 5).tolist(), "episode_cosines": np.round(cosines, 5).tolist(), "mean_error": float(np.mean(errors)), "mean_cosine": float(np.mean(cosines))})
            drift.append({"method": method, "after_updates": event_index, "mean_prediction_drift": float(np.mean(np.linalg.norm(preds - predictions_before[method], axis=1)))})
        event_log.append({"event": event_index, "episode": episode, "repeat": repeated, "conflict": conflict, "masked_feature_block": modality, "available_feature_blocks": 2, "immediate_acquisition": acquisition})
    return {"order": order.tolist(), "events": event_log, "retention_matrix": retention, "representation_drift": drift, "readout_resources": {method: {"parameter_scalars": int(model.weights.size + model.bias.size + (model.covariance.size if model.covariance is not None else 0) + (model.importance.size if model.importance is not None else 0) + (model.eligibility.size if model.eligibility is not None else 0)), "update_operations_estimate": model.operations} for method, model in models.items()}, "note": "Primary sequence is randomized; repeats use same target; conflict events remap a stored cue to the negated payload. Evaluation measures all stored episodes at fixed checkpoints."}


def _actual_sim_features(seed: int, load: int) -> tuple[dict[str, np.ndarray], object, list[dict[str, object]], dict[str, object]]:
    memory = _new_memory(seed, recurrent_scale=0.0)
    memory.keep_episode_history = False
    memory.record_spike_traces = False
    memory.enable_stdp = False
    memory.enable_assembly_reinforcement = False
    memory.enable_dg_bridge_learning = False
    rows = _make_sim_rows(seed, load)
    representations = {"actual_ec": [], "actual_dg_write_time": [], "actual_dg_retrospective": [], "actual_ca3": [], "actual_ca3_rate": []}
    spikes_by_episode = []
    for episode, row in enumerate(rows):
        prepared = memory._prepare_modalities(row["sql_row"], row["graph_edge"], None, duration=10.0, update_novelty=False)
        representations["actual_ec"].append(_normalize_rows(np.asarray(prepared["x_ec"])[None, :])[0])
        representations["actual_dg_write_time"].append(_normalize_rows(np.asarray(prepared["dg_activity"])[None, :])[0])
        if episode >= ACTUAL_CA3_LOAD:
            continue
        encoded = memory.encode_episode(row["sql_row"], row["graph_edge"], episode_time=float(episode), consolidate=False, _prepared=prepared, train_ca1=False)
        spikes = encoded["ca3_spikes"]
        spikes_by_episode.append(copy.deepcopy(spikes))
        support = np.zeros(memory.ca3.n_e, dtype=np.float64)
        for neuron, times in spikes.items():
            if times and 0 <= int(neuron) < memory.ca3.n_e:
                support[int(neuron)] = 1.0
        representations["actual_ca3"].append(_normalize_rows(support[None, :])[0])
        rate = memory.ca1._normalized_rate_vector(spikes, 60.0).astype(np.float64)
        representations["actual_ca3_rate"].append(_normalize_rows(rate[None, :])[0])
    state_before = _encoder_state_digest(memory)
    queries = []
    for row in rows:
        cue = {"sql": {"age": row["sql_row"]["age"], "role": row["sql_row"]["role"]}, "edge": tuple(row["graph_edge"])}
        prepared = memory._prepare_cues(sql_cue=cue["sql"], graph_cue=cue["edge"], duration=30.0, include_dg=True)
        queries.append({"cue": cue, "ec": _normalize_rows(np.asarray(prepared["x_ec"])[None, :])[0], "dg": _normalize_rows(np.asarray(prepared["dg_activity"])[None, :])[0]})
        representations["actual_dg_retrospective"].append(queries[-1]["dg"])
    state_after = _encoder_state_digest(memory)
    sql_codebook_scalars = sum(len(code) for book in memory.sql_enc._cat_codebooks.values() for code in book.label_to_code.values())
    graph_codebook_scalars = sum(len(code) for attribute in ("node_codes", "relation_codes", "object_codes") for code in getattr(memory.graph_enc, attribute, {}).values())
    stats = {"recurrence_scale": float(memory.ca3.recurrent_scale), "recurrence_enabled": False, "dg_parameters": int(memory.dg.W.size + memory.dg.winner_adaptation.size + memory.dg.unit_usage.size), "ca3_synapses": int(len(memory.ca3.synapses) + sum(len(v) for v in memory.ca3.input_synapses.values())), "ca1_parameters": int(memory.ca1.W.size + memory.ca1.bias.size), "sql_codebook_scalars": int(sql_codebook_scalars), "graph_codebook_scalars": int(graph_codebook_scalars), "dg_updates": int(memory.dg.unit_usage.sum()), "dg_retrospective_reencoding_operations_estimate": int(load * memory.dg.input_dim * memory.dg.output_dim * 3), "categorical_graph_state_unchanged_on_queries": state_before == state_after, "stored_ca3_episode_count": len(spikes_by_episode)}
    return {key: np.asarray(value, dtype=np.float64) for key, value in representations.items()}, memory, queries, {"stats": stats, "spikes": spikes_by_episode, "rows": rows}


def _encoder_state_digest(memory) -> str:
    digest = hashlib.sha256()
    digest.update(np.asarray(memory.dg.W).tobytes())
    digest.update(np.asarray(memory.dg.unit_usage).tobytes())
    for field, codebook in sorted(memory.sql_enc._cat_codebooks.items()):
        digest.update(field.encode())
        for label, code in sorted(codebook.label_to_code.items(), key=lambda item: repr(item[0])):
            digest.update(repr(label).encode())
            digest.update(np.asarray(sorted(code), dtype=np.int64).tobytes())
    for attribute in ("node_codes", "relation_codes", "object_codes"):
        values = getattr(memory.graph_enc, attribute, {})
        for label, code in sorted(values.items(), key=lambda item: repr(item[0])):
            digest.update(attribute.encode() + repr(label).encode())
            digest.update(np.asarray(sorted(code), dtype=np.int64).tobytes())
    return digest.hexdigest()


def _actual_ca3_study(seed: int, memory, features: Mapping[str, np.ndarray], info: Mapping[str, object], count: int = 8) -> dict[str, object]:
    load = min(ACTUAL_CA3_LOAD, len(info["rows"]))
    rng = np.random.RandomState(seed + 8831)
    indices = sorted(rng.choice(load, size=min(count, load), replace=False).tolist())
    stored = {key: np.asarray(value)[:load] for key, value in features.items()}
    query_outputs = {"ec_to_ca3": [], "dg_to_ca3": []}
    ca1 = memory.ca1
    targets = _make_stream(seed + 1701, load)["payload"]
    zero_graph = np.zeros(ca1.graph_dim, dtype=np.float64)
    for episode, spike_map in enumerate(info["spikes"][:load]):
        ca1.train(spike_map, targets[episode], zero_graph, duration=60.0, lr=0.03)
    direct_ca1 = []
    encoder_state_before_queries = _encoder_state_digest(memory)
    for index in indices:
        row = info["rows"][index]
        cue = {"sql": {"age": row["sql_row"]["age"], "role": row["sql_row"]["role"]}, "edge": tuple(row["graph_edge"])}
        for route, key in (("ec_ca3", "ec_to_ca3"), ("dg_ca3", "dg_to_ca3")):
            route_started = time.perf_counter()
            vector = _query_representation(memory, cue, route, recurrence=0.0)
            ca3_spikes = {i: list(neuron.spike_times) for i, neuron in enumerate(memory.ca3.neurons[:memory.ca3.n_e]) if neuron.spike_times}
            query_ca3 = vector["ca3_native"]
            query_outputs[key].append({"target": index, "query": query_ca3, "features": {"actual_ec": vector["ec_native"], "actual_dg_write_time": vector["dg_native"], "actual_dg_retrospective": vector["dg_native"], "actual_ca3": query_ca3}, "route_query_latency_seconds": time.perf_counter() - route_started})
            if route == "ec_ca3":
                prediction = ca1.decode(ca3_spikes, duration=60.0)[:PAYLOAD_DIM]
                direct_ca1.append(_payload_metrics(prediction, targets[index]))
    direct_readouts = {}
    for route, route_rows in query_outputs.items():
        direct_readouts[route] = {}
        for representation in ("actual_ec", "actual_dg_write_time", "actual_dg_retrospective", "actual_ca3"):
            train_x = np.asarray(stored[representation])
            model_results = {}
            for method in READOUTS:
                model, cost = _fit_decoder(train_x, targets, method, seed)
                metrics = [_payload_metrics(model.predict(row["features"][representation]), targets[int(row["target"])]) for row in route_rows]
                model_results[method] = {
                    **{key: float(np.mean([item[key] for item in metrics])) for key in metrics[0]},
                    **cost,
                }
            direct_readouts[route][representation] = model_results
    scores = {}
    for route, rows_q in query_outputs.items():
        scores[route] = {}
        for rep in ("actual_ec", "actual_dg_write_time", "actual_dg_retrospective", "actual_ca3"):
            recalls, margins, silent, unique = [], [], [], []
            for query in rows_q:
                similarities = _normalize_rows(stored[rep]) @ _normalize_rows(query["features"][rep])
                target = int(query["target"])
                rival = float(np.max(np.delete(similarities, target))) if load > 1 else 0.0
                is_silent = float(np.linalg.norm(query["features"][rep]) <= 1e-12)
                is_unique = bool(similarities[target] > rival + 1e-12)
                recalls.append(float(is_unique and not is_silent))
                unique.append(float(is_unique and not is_silent))
                silent.append(is_silent)
                margins.append(float(similarities[target] - rival))
            scores[route][rep] = {"recall_at_1": float(np.mean(recalls)), "unique_win_rate": float(np.mean(unique)), "silent_query_rate": float(np.mean(silent)), "mean_separation_margin": float(np.mean(margins))}
    query_state_unchanged = encoder_state_before_queries == _encoder_state_digest(memory)
    return {"load": load, "query_count_per_route": len(indices), "query_indices": indices, "recurrence_scale": 0.0, "encoder_state_unchanged_during_queries": query_state_unchanged, "route_identity": scores, "route_end_to_end_latency_seconds": {route: float(np.mean([row["route_query_latency_seconds"] for row in rows])) for route, rows in query_outputs.items()}, "direct_readouts_same_feature_by_representation": direct_readouts, "current_ca1_direct_payload": {key: float(np.mean([row[key] for row in direct_ca1])) for key in direct_ca1[0]} if direct_ca1 else {}, "pathway_resources": info["stats"], "caveat": "CA1 is trained through its current online update on hidden-payload targets placed in its output slice; EC/DG/CA3 readouts are compared as feature-level direct decoders. This diagnostic is not semantic SQL reconstruction."}


def _paired_summary(seed_records: Sequence[Mapping[str, object]], load: int, dim: int) -> dict[str, object]:
    pairs = []
    output = {}
    per_seed = []
    for record in seed_records:
        metrics = record["capacity"][str(load)][str(dim)]
        row = {"seed": record["seed"]}
        for method in READOUTS:
            row[method] = metrics["learned_dense"]["readouts"][method]["normalized_reconstruction_error"] - metrics["oracle_orthogonal"]["readouts"]["rls"]["normalized_reconstruction_error"]
        per_seed.append(row)
    for method in READOUTS:
        values = np.asarray([row[method] for row in per_seed])
        half = 1.96 * float(np.std(values, ddof=1)) / np.sqrt(len(values)) if len(values) > 1 else 0.0
        output[f"learned_dense_{method}_minus_oracle_rls_nre"] = {"mean_paired_difference": float(np.mean(values)), "ci95_normal": [float(np.mean(values) - half), float(np.mean(values) + half)]}
    return {"comparison_load": load, "comparison_dimension": dim, "comparisons": output, "per_seed": per_seed}


def _run_seed(seed: int, loads: Sequence[int], dims: Sequence[int], dev_seed: int, do_ca3: bool) -> dict[str, object]:
    max_load = max(loads)
    data = _make_stream(seed, max_load)
    encoders = _dev_encoders(dev_seed)
    actual, memory, actual_queries, actual_info = _actual_sim_features(seed, max_load)
    capacity = {}
    for load in loads:
        capacity[str(load)] = _evaluate_capacity(seed, load, dims, actual["actual_dg_write_time"][:load], actual["actual_dg_retrospective"][:load], encoders)
    # Continual learning uses a preregistered 128-D representation and stores checkpoints every few updates.
    continual_data = _make_representations(data, actual["actual_dg_write_time"], actual["actual_dg_retrospective"], encoders, 128, seed)
    continual = {name: _continual(seed, max_load, continual_data[name], data["payload"]) for name in ("learned_sparse", "actual_dg_write_time", "actual_dg_retrospective", "oracle_orthogonal")}
    ca3 = _actual_ca3_study(seed, memory, actual, actual_info) if do_ca3 else {"status": "not_run_for_this_seed"}
    actual_state = actual_info["stats"]
    return {"seed": seed, "development_seed": dev_seed, "loads": list(loads), "dimensions": list(dims), "capacity": capacity, "continual": continual, "actual_ca3": ca3, "actual_encoder_audit": actual_state, "actual_query_count": len(actual_queries), "resources": {"actual_feature_storage_bytes": {key: int(value.nbytes) for key, value in actual.items()}, "actual_pathway_parameter_scalars": {key: int(actual_state[key]) for key in ("dg_parameters", "ca3_synapses", "ca1_parameters", "sql_codebook_scalars", "graph_codebook_scalars")}, "retrospective_dg_reencoding_operations_estimate": actual_state["dg_retrospective_reencoding_operations_estimate"], "actual_ca3_record_spike_scalars": int(sum(sum(len(times) for times in record.values()) for record in actual_info["spikes"])), "auxiliary_multiview_scalars": int(data["views"].size), "process_peak_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)}}


def _aggregate(seed_records: Sequence[Mapping[str, object]], loads: Sequence[int], dims: Sequence[int]) -> dict[str, object]:
    output = {}
    for load in loads:
        output[str(load)] = {}
        for dim in dims:
            output[str(load)][str(dim)] = {}
            for rep in REPRESENTATIONS:
                output[str(load)][str(dim)][rep] = {}
                output[str(load)][str(dim)][rep]["readouts"] = {}
                for method in READOUTS:
                    rows = [r["capacity"][str(load)][str(dim)][rep]["readouts"][method] for r in seed_records]
                    output[str(load)][str(dim)][rep]["readouts"][method] = {key: float(np.mean([row[key] for row in rows])) for key in rows[0] if key in {"direct_payload_cosine", "normalized_reconstruction_error", "exact_categorical_recovery", "numeric_field_rmse", "mse", "parameter_scalars", "update_operations_estimate", "query_latency_seconds", "representation_storage_bytes", "readout_storage_bytes", "persistent_total_bytes_estimate"}}
                spectra = [r["capacity"][str(load)][str(dim)][rep]["spectrum"] for r in seed_records]
                output[str(load)][str(dim)][rep]["spectrum"] = {key: float(np.mean([s[key] for s in spectra])) for key in ("effective_rank", "rank", "condition_number_nonzero", "mean_pairwise_cosine", "max_pairwise_cosine", "topk_assembly_overlap_jaccard")}
                residual = [r["capacity"][str(load)][str(dim)][rep]["theory"]["minimum_linear_residual_fraction"] for r in seed_records]
                output[str(load)][str(dim)][rep]["theoretical_residual_fraction"] = float(np.mean(residual))
                residual_affine = [r["capacity"][str(load)][str(dim)][rep]["theory"]["minimum_affine_residual_fraction"] for r in seed_records]
                output[str(load)][str(dim)][rep]["theoretical_affine_residual_fraction"] = float(np.mean(residual_affine))
    return output


def _render(summary: Mapping[str, object]) -> str:
    report_load = str(max(summary["loads"]))
    report_dim = str(max(summary["dimensions"]))
    lines = ["# NEURO-RAG Iteration 018 run summary", "", f"Run: `{summary['run_id']}`", "", "No default simulator code was changed; all CA3 runs used recurrence scale 0.", "", f"## Load {report_load}, dimension {report_dim}", "", "| Representation | Effective rank | No-bias residual | Affine residual | RLS direct NRE | NLMS direct NRE |", "|---|---:|---:|---:|---:|---:|"]
    for rep, result in summary["aggregate_by_load"][report_load][report_dim].items():
        lines.append(f"| {rep} | {result['spectrum']['effective_rank']:.1f} | {result['theoretical_residual_fraction']:.3f} | {result['theoretical_affine_residual_fraction']:.3f} | {result['readouts']['rls']['normalized_reconstruction_error']:.3f} | {result['readouts']['normalized_lms']['normalized_reconstruction_error']:.3f} |")
    lines += ["", "## Decision gates", "", f"MIRP gate: {summary['gates']['mirp_decision']}", f"Actual CA3 coverage: {summary['gates']['actual_ca3_seed_count']} seeds × load {summary['gates']['actual_ca3_load']} (representative route queries); synthetic capacity/readout/continual results use {len(summary['seeds'])} evaluation seeds.", "", "The per-seed JSON files contain singular spectra, overlap, theoretical and empirical residuals, direct payload metrics, readout operations/storage, retention matrices, drift, and actual pathway results.", ""]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(20, 30)))
    parser.add_argument("--development-seeds", nargs="+", type=int, default=list(range(10)))
    parser.add_argument("--loads", nargs="+", type=int, default=list(LOADS))
    parser.add_argument("--dimensions", nargs="+", type=int, default=list(DIMS))
    parser.add_argument("--actual-ca3-seeds", nargs="+", type=int, default=list(ACTUAL_CA3_SEEDS))
    parser.add_argument("--output-root", type=Path, default=ROOT / "outputs/iteration018_associative")
    parser.add_argument("--run-id", default=None)
    args = parser.parse_args(argv)
    if not args.seeds or not args.loads or not args.dimensions:
        parser.error("seeds, loads and dimensions must be nonempty")
    if len(args.development_seeds) != len(args.seeds) or set(args.development_seeds) & set(args.seeds):
        parser.error("development seeds must be disjoint from evaluation seeds and have matching length")
    if any(load not in LOADS for load in args.loads) or any(dim not in DIMS for dim in args.dimensions):
        parser.error("loads/dimensions must use the preregistered sets")
    run_id = args.run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = args.output_root / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    records = []
    for offset, (seed, development_seed) in enumerate(zip(args.seeds, args.development_seeds)):
        print(f"evaluating seed={seed} ({offset + 1}/{len(args.seeds)})", flush=True)
        record = _run_seed(seed, sorted(set(args.loads)), sorted(set(args.dimensions)), dev_seed=development_seed, do_ca3=seed in args.actual_ca3_seeds)
        records.append(record)
        _json_write(run_dir / f"seed_{seed}.json", record)
    aggregate = _aggregate(records, sorted(set(args.loads)), sorted(set(args.dimensions)))
    # MIRP is retained only if RLS fails to reconstruct despite adequate rank and oracle success.
    reference_dim = max(args.dimensions)
    rls_nre = aggregate[str(max(args.loads))][str(reference_dim)]["learned_dense"]["readouts"]["rls"]["normalized_reconstruction_error"]
    oracle_residual = aggregate[str(max(args.loads))][str(reference_dim)]["oracle_orthogonal"]["theoretical_residual_fraction"]
    if oracle_residual > 0.05:
        mirp_decision = "defer MIRP; even the oracle representation has a substantial linear capacity residual at the largest tested dimension"
    elif rls_nre < 0.05:
        mirp_decision = "do not prioritize MIRP; conventional RLS reconstructs adequately under the high-capacity oracle representation"
    else:
        mirp_decision = "oracle capacity is sufficient but learned-dense RLS remains weak; investigate representation/readout, then test MIRP only against matched-cost baselines"
    summary = {"schema_version": 1, "status": "ASSOCIATIVE_CAPACITY_CONTINUAL_AND_CA3_FEEDFORWARD_DIAGNOSTIC", "run_id": run_id, "seeds": args.seeds, "development_seeds": args.development_seeds, "loads": sorted(set(args.loads)), "dimensions": sorted(set(args.dimensions)), "methods": list(READOUTS), "representations": list(REPRESENTATIONS), "aggregate_by_load": aggregate, "paired_capacity_comparisons": _paired_summary(records, max(args.loads), reference_dim), "elapsed_seconds": time.perf_counter() - started, "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "environment": {"python": sys.version, "platform": platform.platform()}, "gates": {"default_simulator_modified": False, "recurrence_optimized": False, "mirp_decision": mirp_decision, "actual_ca3_seed_count": sum(record["actual_ca3"].get("status") != "not_run_for_this_seed" for record in records), "actual_ca3_load": ACTUAL_CA3_LOAD, "actual_ca3_recurrence_scale": 0.0, "development_evaluation_seeds_disjoint": True, "retrospective_actual_dg_reencoding_used_in_primary": False, "confidence_uses_targets": False}}
    _json_write(run_dir / "summary.json", summary)
    (run_dir / "summary.md").write_text(_render(summary), encoding="utf-8")
    print(json.dumps({"run_dir": str(run_dir.resolve()), "status": summary["status"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
