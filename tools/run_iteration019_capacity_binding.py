#!/usr/bin/env python3
"""Cue-derived nonlinear capacity, stable binding, calibration, and feedforward CA3 study."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import resource
import sys
import time
import zlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.run_iteration018_associative_study import (
    PAYLOAD_DIM,
    _actual_sim_features,
    _cosine,
    _encoder_state_digest,
    _make_stream as _make_payload_stream,
    _normalize_rows,
    _payload_metrics,
    _ridge,
    _spectrum,
    _theoretical_residual,
    _topk,
)
from tools.run_recurrence_identity_study import _make_rows as _sim_rows
from tools.run_recurrence_identity_study import _new_memory

DEFAULT_DIMS = (128, 256, 512, 1024, 2048, 4096)
DEFAULT_LOADS = (32, 64, 128, 256, 512, 1024)
EVAL_SEEDS = tuple(range(20, 30))
METHODS = (
    "maskaware_raw",
    "linear_random",
    "relu_random",
    "random_fourier",
    "tensor_binding",
    "learned_sparse_competitive",
    "multiview_contrastive",
    "relu_kwta_k8",
    "relu_kwta_k16",
    "relu_kwta_k32",
    "relu_kwta_k64",
)
COHORTS = (
    "unique_partial",
    "corrupted_identifying",
    "fundamentally_ambiguous",
    "temporal_context_resolvable",
    "unstored_or_contradictory",
)
MODALITIES = ("age", "role", "graph")
MODALITY_WIDTH = 32
PACKED_WIDTH = MODALITY_WIDTH * 4 + 4
ASSEMBLY_SIZES = (8, 16, 32, 64)


def _json_write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def _normalize(x: np.ndarray) -> np.ndarray:
    values = np.asarray(x, dtype=np.float64)
    return values / np.maximum(np.linalg.norm(values, axis=-1, keepdims=True), 1e-12)


def _stable_code(seed: int, token: object, width: int = MODALITY_WIDTH) -> np.ndarray:
    token_seed = zlib.crc32(repr(token).encode("utf-8"))
    rng = np.random.RandomState((int(seed) + token_seed) % (2**32 - 1))
    return rng.choice(np.asarray([-1.0, 1.0]), size=width)


def _make_rows(seed: int, load: int, codebook_seed: int = 17019) -> list[dict[str, object]]:
    rng = np.random.RandomState(seed * 100_003 + load * 97 + 33)
    rows = []
    role_values = ("analyst", "engineer", "manager", "designer", "scientist", "operator", "writer", "nurse")
    relations = ("WORKS_AT", "MANAGES", "REPORTS_TO", "KNOWS", "BUYS")
    group_count = (load + 3) // 4
    group_role = rng.randint(0, len(role_values), size=group_count)
    group_relation = rng.randint(0, len(relations), size=group_count)
    for index in range(load):
        group = index // 4
        within_group = index % 4
        base_age = 20 + (group * 7) % 40
        age_values = [base_age + offset for offset in range(4)]
        age = int(age_values[within_group])
        subject = int(group * 2)
        obj = int(group * 2 + 1)
        role = role_values[int(group_role[group])]
        edge = (subject, relations[int(group_relation[group])], obj)
        modalities = {
            "age": _stable_code(codebook_seed, ("age", age)),
            "role": _stable_code(codebook_seed, ("role", role)),
            "graph": np.sign(
                _stable_code(codebook_seed, ("node", subject))
                + _stable_code(codebook_seed, ("relation", edge[1]))
                + _stable_code(codebook_seed, ("node", obj))
            ),
        }
        modalities["graph"][modalities["graph"] == 0.0] = 1.0
        rows.append({
            "episode_id": f"s{seed}-e{index:04d}",
            "index": index,
            "sql_row": {
                "age": age,
                "role": role,
                "salary": int(rng.randint(42_000, 218_001)),
                "city": ("Delhi", "Pune", "Jaipur", "Kochi", "Indore")[int(rng.randint(5))],
                "dept": f"d{int(rng.randint(max(4, group_count)))}",
            },
            "graph_edge": edge,
            "modalities": modalities,
            "previous_age": None if index == 0 else None,
        })
    for index, row in enumerate(rows):
        row["previous_age"] = None if index == 0 else rows[index - 1]["modalities"]["age"].copy()
    return rows


def _observation(row: Mapping[str, object], present: Sequence[str], *, corrupt: str | None = None, context: np.ndarray | None = None) -> dict[str, object]:
    modalities = row["modalities"]
    values = {}
    for modality in MODALITIES:
        value = modalities[modality].copy() if modality in present else None
        if modality == corrupt and value is not None:
            value[0] *= -1.0
        values[modality] = value
    return {"values": values, "context": None if context is None else np.asarray(context, dtype=np.float64).copy()}


def _pack_observation(observation: Mapping[str, object]) -> np.ndarray:
    pieces = []
    for modality in MODALITIES:
        value = observation["values"][modality]
        observed = value is not None
        pieces.append(np.zeros(MODALITY_WIDTH) if not observed else np.asarray(value, dtype=np.float64))
        pieces.append(np.full(1, float(observed)))
    context = observation.get("context")
    pieces.extend((np.zeros(MODALITY_WIDTH) if context is None else np.asarray(context, dtype=np.float64), np.asarray([float(context is not None)])))
    return np.concatenate(pieces)


def _query_bank(rows: Sequence[Mapping[str, object]]) -> dict[str, list[dict[str, object]]]:
    cohorts = {name: [] for name in COHORTS}
    for index, row in enumerate(rows):
        cohorts["unique_partial"].append({"observation": _observation(row, ("age", "graph")), "target": index, "tolerance": {}})
        cohorts["corrupted_identifying"].append({"observation": _observation(row, ("age", "graph"), corrupt="age"), "target": index, "tolerance": {"age": 1}})
        cohorts["fundamentally_ambiguous"].append({"observation": _observation(row, ("role", "graph")), "target": index, "tolerance": {}})
        if index > 0:
            cohorts["temporal_context_resolvable"].append({
                "observation": _observation(row, ("role", "graph"), context=row["previous_age"]),
                "target": index,
                "tolerance": {},
            })
        contradictory = {"values": {"age": np.zeros(MODALITY_WIDTH), "role": None, "graph": np.zeros(MODALITY_WIDTH)}, "context": None}
        cohorts["unstored_or_contradictory"].append({"observation": contradictory, "target": None, "tolerance": {}})
    return cohorts


def _compatible_candidates(query: Mapping[str, object], rows: Sequence[Mapping[str, object]], tolerance: Mapping[str, int] | None = None) -> list[int]:
    limits = tolerance or {}
    matches = []
    obs = query["observation"]
    for index, row in enumerate(rows):
        compatible = True
        for modality in MODALITIES:
            qvalue = obs["values"][modality]
            if qvalue is None:
                continue
            cvalue = row["modalities"][modality]
            if int(np.count_nonzero(np.asarray(qvalue) != np.asarray(cvalue))) > int(limits.get(modality, 0)):
                compatible = False
                break
        if compatible and obs.get("context") is not None:
            previous = row.get("previous_age")
            compatible = previous is not None and np.array_equal(obs["context"], previous)
        if compatible:
            matches.append(index)
    return matches


def _query_bank_with_sets(rows: Sequence[Mapping[str, object]]) -> dict[str, list[dict[str, object]]]:
    bank = _query_bank(rows)
    for name in COHORTS:
        for query in bank[name]:
            query["compatible"] = _compatible_candidates(query, rows, query["tolerance"])
    return bank


def _write_views(rows: Sequence[Mapping[str, object]], seed: int, count: int = 4) -> np.ndarray:
    views = np.empty((len(rows), count, PACKED_WIDTH), dtype=np.float64)
    for index, row in enumerate(rows):
        for view_index in range(count):
            rng = np.random.RandomState(seed * 65_537 + index * 257 + view_index * 31 + 17)
            keep = [modality for modality in MODALITIES if rng.rand() >= 0.35]
            if not keep:
                keep = [MODALITIES[view_index % len(MODALITIES)]]
            views[index, view_index] = _pack_observation(_observation(row, keep))
    return views


def _fit_development(seed: int, codebook_seed: int = 17019) -> dict[str, np.ndarray]:
    rows = _make_rows(seed, 96, codebook_seed)
    views = _write_views(rows, seed)
    clean = np.stack([_pack_observation(_observation(row, MODALITIES)) for row in rows])
    x = views.reshape(-1, PACKED_WIDTH)
    y = np.repeat(clean, views.shape[1], axis=0)
    denoiser_coef = _ridge(x, y, alpha=0.1)
    # Regularized two-view CCA: whitening controls variance and truncation suppresses collapsed directions.
    left = views[:, 0]
    right = views[:, 1]
    left = left - left.mean(axis=0)
    right = right - right.mean(axis=0)
    cxx = left.T @ left / max(1, len(left) - 1) + 0.1 * np.eye(PACKED_WIDTH)
    cyy = right.T @ right / max(1, len(right) - 1) + 0.1 * np.eye(PACKED_WIDTH)
    cxy = left.T @ right / max(1, len(left) - 1)
    ex, vx = np.linalg.eigh(cxx)
    ey, vy = np.linalg.eigh(cyy)
    wx = (vx * (1.0 / np.sqrt(np.maximum(ex, 1e-6)))) @ vx.T
    wy = (vy * (1.0 / np.sqrt(np.maximum(ey, 1e-6)))) @ vy.T
    cross = wx @ cxy @ wy
    u, _, _ = np.linalg.svd(cross, full_matrices=False)
    cca = wx @ u[:, : min(PACKED_WIDTH, u.shape[1])]
    return {"denoiser": denoiser_coef[:-1], "cca": cca}


def _random_config(method: str, dimension: int, seed: int, learned: Mapping[str, np.ndarray]) -> dict[str, np.ndarray | int]:
    rng = np.random.RandomState(seed * 1_000_003 + dimension * 97 + zlib.crc32(method.encode()))
    if method in {"linear_random", "relu_random", "random_fourier"} or method.startswith("relu_kwta_k"):
        width = dimension if method != "random_fourier" else max(2, dimension // 2)
        return {"weights": rng.normal(0.0, 1.0 / np.sqrt(PACKED_WIDTH), (PACKED_WIDTH, width)), "bias": rng.uniform(-np.pi, np.pi, size=width)}
    if method == "tensor_binding":
        return {"weights": rng.normal(0.0, 1.0 / np.sqrt(MODALITY_WIDTH + 1), (3, MODALITY_WIDTH + 1, dimension))}
    if method == "learned_sparse_competitive":
        return {"denoiser": learned["denoiser"], "weights": rng.normal(0.0, 1.0 / np.sqrt(PACKED_WIDTH), (PACKED_WIDTH, dimension)), "bias": np.zeros(dimension)}
    if method == "multiview_contrastive":
        return {"cca": learned["cca"], "weights": rng.normal(0.0, 1.0 / np.sqrt(PACKED_WIDTH), (PACKED_WIDTH, dimension))}
    return {}


def _encode_one(observation: Mapping[str, object], method: str, dimension: int, config: Mapping[str, object], active_k: int = 32) -> np.ndarray:
    packed = _pack_observation(observation)
    if method == "maskaware_raw":
        result = np.zeros(dimension, dtype=np.float64)
        result[: min(dimension, len(packed))] = packed[: min(dimension, len(packed))]
    elif method in {"linear_random", "relu_random", "random_fourier"} or method.startswith("relu_kwta_k"):
        projected = packed @ np.asarray(config["weights"]) + np.asarray(config["bias"])
        if method == "linear_random":
            result = projected
        elif method == "random_fourier":
            features = np.concatenate((np.cos(projected), np.sin(projected))) / np.sqrt(max(1, 2 * len(projected)))
            result = np.zeros(dimension)
            result[: min(dimension, len(features))] = features[: min(dimension, len(features))]
        else:
            activated = np.maximum(projected, 0.0)
            if method.startswith("relu_kwta_k"):
                activated = _topk(activated, min(int(method.removeprefix("relu_kwta_k")), len(activated)))
            result = activated
    elif method == "tensor_binding":
        modalities = []
        for index, modality in enumerate(MODALITIES):
            value = observation["values"][modality]
            present = value is not None
            # Missing values use a neutral representation, not a zero
            # multiplicative annihilator. Presence is retained explicitly.
            block = np.r_[np.ones(MODALITY_WIDTH) if value is None else value, float(present)]
            modalities.append(np.tanh(block @ np.asarray(config["weights"])[index]))
        context = observation.get("context")
        if context is not None:
            context_gate = np.tanh(np.r_[context, 1.0] @ np.asarray(config["weights"])[0])
            modalities[0] *= context_gate
        result = modalities[0] * modalities[1] * modalities[2]
    elif method == "learned_sparse_competitive":
        denoised = packed @ np.asarray(config["denoiser"])
        result = _topk(np.maximum(denoised @ np.asarray(config["weights"]) + np.asarray(config["bias"]), 0.0), min(active_k, dimension))
    elif method == "multiview_contrastive":
        cca = packed @ np.asarray(config["cca"])
        expanded = cca @ np.asarray(config["weights"][:cca.shape[0]]) if np.asarray(config["weights"]).shape[0] == cca.shape[0] else cca
        result = np.zeros(dimension)
        result[: min(dimension, len(expanded))] = expanded[: min(dimension, len(expanded))]
    else:
        raise ValueError(f"unknown representation method {method}")
    return _normalize(result)


def _rank(scores: np.ndarray, target: int | None) -> tuple[float, float, float]:
    values = np.asarray(scores, dtype=np.float64)
    if not values.size:
        return 0.0, 0.0, 0.0
    ordered = np.sort(values)
    margin = float(ordered[-1] - ordered[-2]) if len(ordered) > 1 else float(ordered[-1])
    if target is None:
        return 0.0, 0.0, margin
    if target < 0 or target >= len(values):
        return 0.0, 0.0, margin
    score = values[target]
    better = int(np.count_nonzero(values > score + 1e-10))
    ties = max(1, int(np.count_nonzero(np.isclose(values, score, rtol=0.0, atol=1e-10))))
    rank = better + (ties + 1.0) / 2.0
    return float((better == 0) / ties), float(1.0 / rank), margin


def _capacity_metrics(z: np.ndarray, payload: np.ndarray) -> dict[str, object]:
    spectrum = _spectrum(z)
    theory = _theoretical_residual(z, payload)
    coef = _ridge(z, payload, alpha=1e-4)
    train_prediction = np.c_[z, np.ones(len(z))] @ coef
    nre = float(np.linalg.norm(train_prediction - payload) / max(np.linalg.norm(payload), 1e-12))
    return {"spectrum": spectrum, "theory": theory, "in_sample_nre": nre}


def _maskaware_distance(observation: Mapping[str, object], row: Mapping[str, object]) -> int:
    distance = 0
    for modality in MODALITIES:
        value = observation["values"][modality]
        if value is not None:
            distance += int(np.count_nonzero(np.asarray(value) != row["modalities"][modality]))
    context = observation.get("context")
    if context is not None:
        previous = row.get("previous_age")
        distance += MODALITY_WIDTH + 1 if previous is None else int(np.count_nonzero(context != previous))
    return distance


def _candidate_baselines(rows: Sequence[Mapping[str, object]], payload: np.ndarray, bank: Mapping[str, Sequence[Mapping[str, object]]], dev_seed: int, codebook_seed: int) -> dict[str, object]:
    dev_rows = _make_rows(dev_seed, 32, codebook_seed)
    dev_negatives = _query_bank_with_sets(dev_rows)["unstored_or_contradictory"]
    dev_margins = []
    for query in dev_negatives:
        scores = sorted(-_maskaware_distance(query["observation"], row) for row in dev_rows)
        dev_margins.append(float(scores[-1] - scores[-2]))
    threshold = float(np.quantile(dev_margins, 0.95)) if dev_margins else float("inf")
    output = {"maskaware_hamming": {}, "exact_lookup": {}}
    for cohort, queries in bank.items():
        for method in output:
            rows_out = []
            for query in queries:
                query_started = time.perf_counter()
                obs = query["observation"]
                candidates = _compatible_candidates(query, rows, query["tolerance"])
                if method == "maskaware_hamming":
                    distances = np.asarray([_maskaware_distance(obs, row) for row in rows], dtype=np.float64)
                    scores = -distances
                    order = np.argsort(-scores, kind="stable")
                    margin = float(scores[order[0]] - scores[order[1]]) if len(order) > 1 else float(scores[order[0]])
                    selected = int(order[0])
                    accepted = margin >= threshold
                else:
                    selected = candidates[0] if len(candidates) == 1 else None
                    margin = float(len(candidates) == 1)
                    accepted = selected is not None
                target = query["target"]
                correct = float(selected == target) if selected is not None and target is not None else 0.0
                cosine = _cosine(payload[selected], payload[target]) if accepted and selected is not None and target is not None else None
                rows_out.append({"recall_at_1": correct, "accepted": float(accepted), "candidate_payload_cosine": cosine, "margin": margin, "query_latency_seconds": time.perf_counter() - query_started})
            cosines = [row["candidate_payload_cosine"] for row in rows_out if row["candidate_payload_cosine"] is not None]
            output[method][cohort] = {"query_count": len(rows_out), "recall_at_1": float(np.mean([row["recall_at_1"] for row in rows_out])) if rows_out else 0.0, "acceptance_rate": float(np.mean([row["accepted"] for row in rows_out])) if rows_out else 0.0, "mean_candidate_payload_cosine_when_accepted": float(np.mean(cosines)) if cosines else None, "mean_query_latency_seconds": float(np.mean([row["query_latency_seconds"] for row in rows_out])) if rows_out else 0.0, "development_margin_threshold": threshold if method == "maskaware_hamming" else 0.0}
    return output


def _development_margin_threshold(dev_seed: int, method: str, dimension: int, config: Mapping[str, object], active_k: int, codebook_seed: int) -> float:
    dev_rows = _make_rows(dev_seed, 32, codebook_seed)
    stored = np.stack([_encode_one(_observation(row, MODALITIES), method, dimension, config, active_k) for row in dev_rows])
    negatives = _query_bank_with_sets(dev_rows)["unstored_or_contradictory"]
    margins = []
    for query in negatives:
        code = _encode_one(query["observation"], method, dimension, config, active_k)
        scores = np.sort(stored @ code)
        margins.append(float(scores[-1] - scores[-2]) if len(scores) > 1 else float(scores[-1]))
    return float(np.quantile(margins, 0.95)) if margins else float("inf")


def _evaluate_representation(rows: Sequence[Mapping[str, object]], payload: np.ndarray, bank: Mapping[str, Sequence[Mapping[str, object]]], method: str, dimension: int, config: Mapping[str, object], margin_threshold: float, active_k: int = 32, query_limit: int = 128) -> dict[str, object]:
    storage_observations = [_observation(row, MODALITIES) for row in rows]
    write_started = time.perf_counter()
    stored = np.stack([_encode_one(obs, method, dimension, config, active_k) for obs in storage_observations])
    write_encode_seconds = time.perf_counter() - write_started
    readout_started = time.perf_counter()
    readout = _ridge(stored, payload, alpha=1e-3)
    readout_fit_seconds = time.perf_counter() - readout_started
    encoder_bytes = int(sum(value.nbytes for value in config.values() if isinstance(value, np.ndarray)))
    output = {"capacity": _capacity_metrics(stored, payload), "cohorts": {}, "resources": {"representation_bytes": int(stored.nbytes), "encoder_parameter_bytes": encoder_bytes, "readout_parameters": int(readout.size), "readout_bytes": int(readout.nbytes), "persistent_total_bytes_estimate": int(stored.nbytes + encoder_bytes + readout.nbytes), "write_encode_seconds_total": float(write_encode_seconds), "readout_fit_seconds": float(readout_fit_seconds), "ridge_update_operations_estimate": int(len(stored) ** 2 * dimension + len(stored) ** 3)}}
    write_counts = np.count_nonzero(stored, axis=1)
    output["capacity"]["assembly_density"] = float(np.mean(write_counts) / dimension)
    for cohort, queries in bank.items():
        if len(queries) > query_limit:
            chosen = np.linspace(0, len(queries) - 1, query_limit, dtype=int)
            queries = [queries[int(index)] for index in chosen]
        started = time.perf_counter()
        rows_out = []
        for query in queries:
            cue = query["observation"]
            encoded = _encode_one(cue, method, dimension, config, active_k)
            similarity = stored @ encoded
            target = query["target"]
            recall, mrr, margin = _rank(similarity, target)
            direct = np.r_[encoded, 1.0] @ readout
            metric = _payload_metrics(direct, payload[target]) if target is not None else {}
            selected = int(np.argmax(similarity)) if similarity.size else None
            accepted = bool(margin >= margin_threshold)
            selected_cosine = _cosine(payload[selected], payload[target]) if accepted and selected is not None and target is not None else None
            compatible = query["compatible"]
            rival_score = float(np.max(np.delete(similarity, target))) if target is not None and len(similarity) > 1 else 0.0
            within_score = float(similarity[target]) if target is not None else 0.0
            rows_out.append({"target": target, "compatible_count_scoring_only": len(compatible), "recall_at_1": recall, "mrr": mrr, "margin": margin, "within_similarity": within_score, "best_rival_similarity": rival_score, "direct_payload": metric, "candidate_payload_cosine": selected_cosine, "accepted_by_margin": accepted})
        elapsed = (time.perf_counter() - started) / max(1, len(queries))
        labelled = [row for row in rows_out if row["target"] is not None]
        accepted = [row for row in labelled if row["accepted_by_margin"]]
        output["cohorts"][cohort] = {
            "query_count": len(rows_out),
            "oracle_candidate_count_mean_scoring_only": float(np.mean([row["compatible_count_scoring_only"] for row in rows_out])) if rows_out else 0.0,
            "recall_at_1": float(np.mean([row["recall_at_1"] for row in rows_out])) if rows_out else 0.0,
            "mrr": float(np.mean([row["mrr"] for row in rows_out])) if rows_out else 0.0,
            "mean_separation_margin": float(np.mean([row["margin"] for row in labelled])) if labelled else 0.0,
            "acceptance_rate_dev_calibrated_margin": float(np.mean([row["accepted_by_margin"] for row in rows_out])) if rows_out else 0.0,
            "selective_risk": 1.0 - float(np.mean([row["recall_at_1"] for row in accepted])) if accepted else None,
            "mean_direct_payload_cosine": float(np.mean([row["direct_payload"]["direct_payload_cosine"] for row in labelled])) if labelled else None,
            "mean_direct_payload_nre": float(np.mean([row["direct_payload"]["normalized_reconstruction_error"] for row in labelled])) if labelled else None,
            "mean_within_episode_similarity": float(np.mean([row["within_similarity"] for row in labelled])) if labelled else None,
            "mean_best_rival_similarity": float(np.mean([row["best_rival_similarity"] for row in labelled])) if labelled else None,
            "mean_candidate_payload_cosine_when_accepted": float(np.mean([row["candidate_payload_cosine"] for row in rows_out if row["candidate_payload_cosine"] is not None])) if any(row["candidate_payload_cosine"] is not None for row in rows_out) else None,
            "mean_query_encode_score_decode_seconds": elapsed,
            "development_margin_threshold": float(margin_threshold),
        }
    return output


def _oracle_capacity(seed: int, load: int, dimension: int, payload: np.ndarray) -> dict[str, object]:
    rng = np.random.RandomState(seed + dimension * 31 + load * 7)
    random_dense = _normalize_rows(rng.normal(size=(load, dimension)))
    sparse = np.zeros((load, dimension), dtype=np.float64)
    for index in range(load):
        active = rng.choice(dimension, size=min(32, dimension), replace=False)
        sparse[index, active] = rng.choice([-1.0, 1.0], size=len(active))
    sparse = _normalize_rows(sparse)
    if load <= dimension:
        basis, _ = np.linalg.qr(rng.normal(size=(dimension, load)))
        orthogonal = basis.T
    else:
        orthogonal = _normalize_rows(rng.normal(size=(load, dimension)))
    return {"assigned_random_dense_diagnostic_only": _capacity_metrics(random_dense, payload), "assigned_random_sparse_diagnostic_only": _capacity_metrics(sparse, payload), "assigned_orthogonal_diagnostic_only": _capacity_metrics(orthogonal, payload)}


def _calibrate_nlms() -> dict[str, object]:
    basis = np.eye(8)
    targets = np.eye(8) * 0.5
    weights = np.zeros((8, 8), dtype=np.float64)
    for cue, target in zip(basis, targets):
        weights += np.outer(cue, target - weights.T @ cue) / max(float(cue @ cue), 1e-12)
    prediction = basis @ weights
    return {"one_shot_normalized_lms_nre": float(np.linalg.norm(prediction - targets) / np.linalg.norm(targets)), "off_diagonal_max_abs": float(np.max(np.abs(prediction - np.diag(np.diag(prediction))))), "updates": len(basis), "eta": 1.0}


def _online_drift(seed: int, rows: Sequence[Mapping[str, object]], dimension: int = 256, plastic_fraction: float = 0.25) -> dict[str, object]:
    packed = np.stack([_pack_observation(_observation(row, MODALITIES)) for row in rows])
    rng = np.random.RandomState(seed + 5003)
    encoder = rng.normal(0.0, 1.0 / np.sqrt(PACKED_WIDTH), size=(PACKED_WIDTH, dimension))
    stable_count = int(round(dimension * (1.0 - plastic_fraction)))
    stored = []
    thresholds = np.zeros(dimension, dtype=np.float64)
    drift = []
    anchor = _normalize( np.maximum(packed[0] @ encoder, 0.0) )
    for index, observation in enumerate(packed):
        activation = np.maximum(observation @ encoder - thresholds, 0.0)
        code = _normalize(_topk(activation, min(32, dimension)))
        stored.append(code)
        plastic = encoder[:, stable_count:]
        plastic_y = np.maximum(observation @ plastic, 0.0)
        plastic += 1e-4 * (np.outer(observation, plastic_y) - plastic * (plastic_y**2)[None, :])
        plastic /= np.maximum(np.linalg.norm(plastic, axis=0, keepdims=True), 1e-12)
        thresholds = 0.995 * thresholds + 0.005 * (np.mean(np.maximum(packed[: index + 1] @ encoder, 0.0), axis=0) - 0.125)
        new_anchor = _normalize(np.maximum(packed[0] @ encoder - thresholds, 0.0))
        drift.append(float(np.linalg.norm(new_anchor - anchor)))
    current_anchor = _normalize(np.maximum(packed[0] @ encoder - thresholds, 0.0))
    return {"stored_code_scalars": int(len(stored) * dimension), "mean_anchor_drift": float(np.mean(drift)), "final_anchor_drift": float(np.linalg.norm(current_anchor - anchor)), "stable_dimensions": stable_count, "plastic_dimensions": dimension - stable_count, "encoder_bytes": int(encoder.nbytes + thresholds.nbytes), "retrospective_reencoding_used_for_primary": False}


def _actual_features_for_rows(seed: int, rows: Sequence[Mapping[str, object]], ca3_write_limit: int = 64) -> tuple[dict[str, np.ndarray], object, list[dict[str, object]], dict[str, object]]:
    memory = _new_memory(seed, recurrent_scale=0.0)
    memory.keep_episode_history = False
    memory.record_spike_traces = False
    memory.enable_stdp = False
    memory.enable_assembly_reinforcement = False
    memory.enable_dg_bridge_learning = False
    features = {"actual_ec": [], "actual_dg_write_time": [], "actual_dg_retrospective": [], "actual_ca3": [], "actual_ca3_rate": []}
    spike_records = []
    for episode, row in enumerate(rows):
        prepared = memory._prepare_modalities(row["sql_row"], row["graph_edge"], None, duration=10.0, update_novelty=False)
        features["actual_ec"].append(_normalize_rows(np.asarray(prepared["x_ec"])[None, :])[0])
        features["actual_dg_write_time"].append(_normalize_rows(np.asarray(prepared["dg_activity"])[None, :])[0])
        if episode >= ca3_write_limit:
            if memory.learn_dg_dictionary or memory.dg.recruit_unseen:
                memory.dg.update(prepared["x_ec"], prepared["dg_active"])
            continue
        encoded = memory.encode_episode(row["sql_row"], row["graph_edge"], episode_time=float(episode), consolidate=False, _prepared=prepared, train_ca1=False)
        spikes = encoded["ca3_spikes"]
        spike_records.append(spikes)
        support = np.zeros(memory.ca3.n_e, dtype=np.float64)
        for neuron, times in spikes.items():
            if times and 0 <= int(neuron) < memory.ca3.n_e:
                support[int(neuron)] = 1.0
        features["actual_ca3"].append(_normalize_rows(support[None, :])[0])
        rate = memory.ca1._normalized_rate_vector(spikes, 60.0).astype(np.float64)
        features["actual_ca3_rate"].append(_normalize_rows(rate[None, :])[0])
    state_before = _encoder_state_digest(memory)
    query_features = []
    for row in rows:
        cue = {"sql": {"age": row["sql_row"]["age"], "role": row["sql_row"]["role"]}, "edge": tuple(row["graph_edge"])}
        prepared = memory._prepare_cues(sql_cue=cue["sql"], graph_cue=cue["edge"], duration=10.0, include_dg=True)
        query_features.append({"cue": cue, "ec": _normalize_rows(np.asarray(prepared["x_ec"])[None, :])[0], "dg": _normalize_rows(np.asarray(prepared["dg_activity"])[None, :])[0]})
        features["actual_dg_retrospective"].append(query_features[-1]["dg"])
    state_after = _encoder_state_digest(memory)
    sql_codebook_scalars = sum(len(code) for book in memory.sql_enc._cat_codebooks.values() for code in book.label_to_code.values())
    graph_codebook_scalars = sum(len(code) for attribute in ("node_codes", "relation_codes", "object_codes") for code in getattr(memory.graph_enc, attribute, {}).values())
    stats = {"recurrence_scale": float(memory.ca3.recurrent_scale), "recurrence_enabled": False, "dg_parameters": int(memory.dg.W.size + memory.dg.winner_adaptation.size + memory.dg.unit_usage.size), "ca3_synapses": int(len(memory.ca3.synapses) + sum(len(value) for value in memory.ca3.input_synapses.values())), "ca1_parameters": int(memory.ca1.W.size + memory.ca1.bias.size), "sql_codebook_scalars": int(sql_codebook_scalars), "graph_codebook_scalars": int(graph_codebook_scalars), "dg_updates": int(memory.dg.unit_usage.sum()), "categorical_graph_state_unchanged_on_queries": state_before == state_after, "stored_ca3_episode_count": len(spike_records), "write_duration_ms": 60.0, "query_duration_ms": 60.0}
    return {key: np.asarray(value, dtype=np.float64) for key, value in features.items()}, memory, query_features, {"stats": stats, "spikes": spike_records, "rows": rows}


def _actual_ca3_stage_study(seed: int, load: int = 64, query_count: int = 8, simulation: tuple[dict[str, np.ndarray], object, list[dict[str, object]], dict[str, object]] | None = None) -> dict[str, object]:
    features, memory, _, info = simulation if simulation is not None else _actual_sim_features(seed, load)
    load = min(load, len(info["rows"]))
    rows = info["rows"]
    n_e = memory.ca3.n_e
    train_end = min(16, load // 4)
    query_indices = np.linspace(train_end, load - 1, min(query_count, load - train_end), dtype=int).tolist()
    targets = np.asarray(features["actual_ca3"][:load], dtype=np.float64)
    maps = {}
    for route, key in (("learned_ec_to_ca3", "actual_ec"), ("learned_dg_to_ca3", "actual_dg_write_time")):
        source = np.asarray(features[key][:load], dtype=np.float64)
        coef = _ridge(source[:train_end], targets[:train_end], alpha=0.1)
        maps[route] = {"coef": coef, "source": key, "dev_episode_count": train_end}
    # Add fixed external afferents for the learned LIF control; recurrence remains disabled.
    for route_prefix in ("ec_graph:it19learned", "dg:it19learned"):
        for neuron in range(n_e):
            memory.ca3.add_input_synapse(f"{route_prefix}:{neuron}", neuron, weight=1.5, delay=0.5, gain=60.0)
    records = {"ec_to_ca3": [], "dg_to_ca3": [], "learned_ec_to_ca3": [], "learned_dg_to_ca3": []}
    original_currents = {}
    stored_temporal = np.zeros((load, n_e * 4), dtype=np.float64)
    for episode, spike_map in enumerate(info["spikes"][:load]):
        for neuron, times in spike_map.items():
            if not 0 <= int(neuron) < n_e:
                continue
            for spike_time in times:
                bin_index = min(3, int(4 * float(spike_time) / 60.0))
                stored_temporal[episode, int(neuron) * 4 + bin_index] += 1.0
    stored_temporal = _normalize_rows(stored_temporal)
    for index in query_indices:
        row = rows[index]
        sql_cue = {"age": row["sql_row"]["age"], "role": row["sql_row"]["role"]}
        edge = tuple(row["graph_edge"])
        prepared = memory._prepare_cues(sql_cue=sql_cue, graph_cue=edge, duration=10.0, include_dg=True)
        source_vectors = {"actual_ec": _normalize_rows(np.asarray(prepared["x_ec"])[None, :])[0], "actual_dg_write_time": _normalize_rows(np.asarray(prepared["dg_activity"])[None, :])[0]}
        for pathway, prefix in (("ec_to_ca3", "ec_"), ("dg_to_ca3", "dg:")):
            inputs = {str(key): list(times) for key, times in prepared["ca3_inputs"].items() if str(key).startswith(prefix)}
            started = time.perf_counter()
            memory.ca3.reset()
            duration = max(60.0, float(memory._cue_window_ms(inputs)))
            spikes = memory.ca3.run(duration, inputs, M=0.0, apply_homeostasis=False, record_pathway_currents=True)
            elapsed = time.perf_counter() - started
            membrane = np.asarray([neuron.v for neuron in memory.ca3.neurons[:n_e]], dtype=np.float64)
            spike_counts = np.asarray([len(spikes.get(neuron, ())) for neuron in range(n_e)], dtype=np.float64)
            support = (spike_counts > 0).astype(np.float64)
            temporal = np.zeros((n_e, 4), dtype=np.float64)
            for neuron in range(n_e):
                for spike_time in spikes.get(neuron, ()):
                    bin_index = min(3, int(4 * float(spike_time) / max(duration, 1e-6)))
                    temporal[neuron, bin_index] += 1.0
            records[pathway].append({"target": index, "features": {"actual_ec": source_vectors["actual_ec"], "actual_dg_write_time": source_vectors["actual_dg_write_time"], "actual_ca3_membrane": _normalize(membrane), "actual_ca3_support": _normalize(support), "actual_ca3_count": _normalize(spike_counts), "actual_ca3_temporal": _normalize(temporal.reshape(-1))}, "silent": not bool(np.any(spike_counts)), "duration_ms": duration, "route_query_latency_seconds": elapsed, "synaptic_pathway_currents": memory.ca3.last_run_stats.get("input_pathway_current_time_integral", {}), "input_event_count": int(sum(len(times) for times in inputs.values()))})
            original_currents[pathway] = memory.ca3.last_run_stats.get("input_pathway_current_time_integral", {})
        for learned_route, source_key in (("learned_ec_to_ca3", "actual_ec"), ("learned_dg_to_ca3", "actual_dg_write_time")):
            activation = np.r_[source_vectors[source_key], 1.0] @ maps[learned_route]["coef"]
            nonspiking = _normalize(activation)
            records[learned_route].append({"target": index, "features": {"nonspiking_equivalent": nonspiking}, "dev_episode_count": train_end})
            route_prefix = "ec_graph:it19learned" if source_key == "actual_ec" else "dg:it19learned"
            active = np.argsort(-activation, kind="stable")[: min(16, n_e)]
            inputs = {f"{route_prefix}:{int(neuron)}": [0.5 + 0.05 * rank] for rank, neuron in enumerate(active)}
            started = time.perf_counter()
            memory.ca3.reset()
            spikes = memory.ca3.run(60.0, inputs, M=0.0, apply_homeostasis=False, record_pathway_currents=True)
            elapsed = time.perf_counter() - started
            membrane = np.asarray([neuron.v for neuron in memory.ca3.neurons[:n_e]], dtype=np.float64)
            counts = np.asarray([len(spikes.get(neuron, ())) for neuron in range(n_e)], dtype=np.float64)
            support = _normalize(counts > 0)
            temporal = np.zeros((n_e, 4), dtype=np.float64)
            for neuron in range(n_e):
                for spike_time in spikes.get(neuron, ()):
                    temporal[neuron, min(3, int(4 * float(spike_time) / 60.0))] += 1.0
            records[learned_route][-1]["features"].update({"actual_lif_membrane": _normalize(membrane), "actual_lif_support": support, "actual_lif_count": _normalize(counts), "actual_lif_temporal": _normalize(temporal.reshape(-1))})
            records[learned_route][-1].update({"silent": not bool(np.any(counts)), "route_query_latency_seconds": elapsed, "synaptic_pathway_currents": memory.ca3.last_run_stats.get("input_pathway_current_time_integral", {}), "input_event_count": int(len(inputs))})
    result = {}
    stored_all = {"actual_ec": _normalize_rows(features["actual_ec"][:load]), "actual_dg_write_time": _normalize_rows(features["actual_dg_write_time"][:load]), "actual_ca3_support": _normalize_rows(features["actual_ca3"][:load]), "actual_ca3_temporal": stored_temporal}
    for route, queries in records.items():
        stage_names = sorted(set.intersection(*(set(q["features"]) for q in queries)))
        result[route] = {"query_count": len(queries), "dev_episode_count": train_end if route.startswith("learned_") else 0, "stages": {}}
        for stage in stage_names:
            if stage in stored_all:
                stored = stored_all[stage]
            elif stage == "nonspiking_equivalent":
                stored = stored_all["actual_ca3_support"]
            elif stage.startswith("actual_lif_"):
                stored = stored_all["actual_ca3_temporal"] if stage.endswith("temporal") else stored_all["actual_ca3_support"]
            else:
                stored = stored_all["actual_ca3_support"]
            ranks, margins = [], []
            for query in queries:
                q = _normalize(query["features"][stage])
                scores = stored @ q
                target = int(query["target"])
                rank = 1 + int(np.count_nonzero(scores > scores[target] + 1e-10))
                rival = float(np.max(np.delete(scores, target))) if len(scores) > 1 else 0.0
                ranks.append(float(rank == 1 and np.count_nonzero(np.isclose(scores, np.max(scores), atol=1e-10)) == 1))
                margins.append(float(scores[target] - rival))
            result[route]["stages"][stage] = {"recall_at_1": float(np.mean(ranks)), "mean_margin": float(np.mean(margins)), "silent_query_rate": float(np.mean([bool(q.get("silent", False)) for q in queries])), "mean_query_latency_seconds": float(np.mean([q.get("route_query_latency_seconds", 0.0) for q in queries]))}
    return {"load": load, "development_episode_count": train_end, "recurrence_scale": 0.0, "routes": result, "query_indices": query_indices, "pathway_current_diagnostics": original_currents, "stored_ca3_spike_events": int(sum(sum(len(times) for times in spike_map.values()) for spike_map in info["spikes"][:load])), "ca3_parameter_scalars": int(memory.ca3.n_e * memory.ca3.n_i + len(memory.ca3.synapses))}


def _online_lms(z: np.ndarray, y: np.ndarray, eta: float, exposures: int = 1) -> np.ndarray:
    weights = np.zeros((z.shape[1], y.shape[1]), dtype=np.float64)
    for _ in range(exposures):
        for cue, target in zip(z, y):
            error = target - cue @ weights
            weights += eta * np.outer(cue, error) / max(float(cue @ cue), 1e-12)
    return weights


def _capacity_record(seed: int, dev_seed: int, load: int, dimension: int, payload: np.ndarray, rows: Sequence[Mapping[str, object]], bank: Mapping[str, Sequence[Mapping[str, object]]], learned: Mapping[str, np.ndarray], active_k: int, actual_features: Mapping[str, np.ndarray] | None = None, encoder_configs: Mapping[str, Mapping[str, object]] | None = None, thresholds: Mapping[str, float] | None = None) -> dict[str, object]:
    output = {"representations": {}, "diagnostic_oracles": _oracle_capacity(seed, load, dimension, payload), "retrieval_baselines": _candidate_baselines(rows, payload, bank, dev_seed, 17019)}
    for method in METHODS:
        config = encoder_configs[method] if encoder_configs is not None else _random_config(method, dimension, dev_seed, learned)
        assembly_k = int(method.removeprefix("relu_kwta_k")) if method.startswith("relu_kwta_k") else active_k
        threshold = thresholds[method] if thresholds is not None else _development_margin_threshold(dev_seed, method, dimension, config, assembly_k, 17019)
        result = _evaluate_representation(rows, payload, bank, method, dimension, config, threshold, active_k=assembly_k)
        output["representations"][method] = result
    if actual_features is not None and load <= len(actual_features["actual_dg_write_time"]):
        for representation, source in (("actual_ec", "actual_ec"), ("actual_dg", "actual_dg_write_time")):
            z = _normalize_rows(np.asarray(actual_features[source])[:load])
            cap = _capacity_metrics(z, payload)
            output["representations"][representation] = {"capacity": cap, "cohorts": {"unique_partial": {"recall_at_1": None, "reason": "actual partial feature queries are evaluated in CA3 pathway study"}}}
    return output


def _profile_learning(seed: int) -> dict[str, object]:
    rng = np.random.RandomState(seed)
    orthogonal = np.eye(16)
    y = rng.normal(size=(16, 4))
    one_shot = np.zeros((16, 4), dtype=np.float64)
    prior_prediction_drift = []
    for episode, (cue, target) in enumerate(zip(orthogonal, y)):
        prior = orthogonal[:episode] @ one_shot
        error = target - cue @ one_shot
        one_shot += np.outer(cue, error) / float(cue @ cue)
        prior_prediction_drift.append(float(np.max(np.abs(orthogonal[:episode] @ one_shot - prior))) if episode else 0.0)
    repeated = _online_lms(orthogonal, y, eta=0.5, exposures=4)
    return {"one_shot_eta_1_nre": float(np.linalg.norm(orthogonal @ one_shot - y) / np.linalg.norm(y)), "prior_association_max_drift": float(max(prior_prediction_drift)), "four_exposure_eta_0_5_nre": float(np.linalg.norm(orthogonal @ repeated - y) / np.linalg.norm(y)), "orthogonal_code_dimension": 16}


def _run_seed(seed: int, dev_seed: int, loads: Sequence[int], dims: Sequence[int], codebook_seed: int, ca3_enabled: bool, active_k: int) -> dict[str, object]:
    max_load = max(loads)
    rows = _make_rows(seed, max_load, codebook_seed)
    payload = _make_payload_stream(seed, max_load)["payload"]
    bank = _query_bank_with_sets(rows)
    learned = _fit_development(dev_seed, codebook_seed)
    # Simulator features are extracted once and reused across the entire decoder/dimension sweep.
    actual_features, memory, actual_queries, actual_info = _actual_features_for_rows(seed, rows, ca3_write_limit=min(64, max_load) if ca3_enabled else 0)
    capacity = {}
    config_cache = {}
    threshold_cache = {}
    for dimension in dims:
        config_cache[str(dimension)] = {}
        threshold_cache[str(dimension)] = {}
        for method in METHODS:
            config = _random_config(method, dimension, dev_seed, learned)
            active_size = int(method.removeprefix("relu_kwta_k")) if method.startswith("relu_kwta_k") else active_k
            config_cache[str(dimension)][method] = config
            threshold_cache[str(dimension)][method] = _development_margin_threshold(dev_seed, method, dimension, config, active_size, codebook_seed)
    for load in loads:
        capacity[str(load)] = {}
        for dimension in dims:
            capacity[str(load)][str(dimension)] = _capacity_record(seed, dev_seed, load, dimension, payload[:load], rows[:load], {name: [q for q in queries if q["target"] is None or q["target"] < load] for name, queries in bank.items()}, learned, active_k, actual_features if load <= 64 else None, config_cache[str(dimension)], threshold_cache[str(dimension)])
    drift = _online_drift(seed, rows[:min(max_load, 256)], dimension=256)
    result = {"seed": seed, "development_seed": dev_seed, "codebook_seed": codebook_seed, "active_k": active_k, "ca3_enabled": bool(ca3_enabled), "loads": list(loads), "dimensions": list(dims), "capacity": capacity, "online_stability": {"random_relu_partition": drift, "learning_calibration": _profile_learning(seed)}, "ca3_information_flow": _actual_ca3_stage_study(seed, load=min(64, max_load), simulation=(actual_features, memory, actual_queries, actual_info)) if ca3_enabled else {"status": "not_run"}, "resource_audit": {"actual_feature_bytes": {key: int(value.nbytes) for key, value in actual_features.items()}, "auxiliary_view_scalars": int(_write_views(rows[:max_load], seed).size), "actual_encoder_audit": actual_info["stats"], "process_peak_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)}}
    return result


def _aggregate(records: Sequence[Mapping[str, object]], loads: Sequence[int], dims: Sequence[int]) -> dict[str, object]:
    output = {}
    for load in loads:
        output[str(load)] = {}
        for dim in dims:
            output[str(load)][str(dim)] = {}
            rep_names = list(records[0]["capacity"][str(load)][str(dim)]["representations"])
            for rep in rep_names:
                rows = [record["capacity"][str(load)][str(dim)]["representations"][rep] for record in records]
                if rep.startswith("actual_"):
                    continue
                output[str(load)][str(dim)][rep] = {
                    "effective_rank": float(np.mean([row["capacity"]["spectrum"]["effective_rank"] for row in rows])),
                    "algebraic_rank": float(np.mean([row["capacity"]["spectrum"]["rank"] for row in rows])),
                    "condition_number": float(np.mean([row["capacity"]["spectrum"]["condition_number_nonzero"] for row in rows])),
                    "theoretical_residual": float(np.mean([row["capacity"]["theory"]["minimum_linear_residual_fraction"] for row in rows])),
                    "in_sample_nre": float(np.mean([row["capacity"]["in_sample_nre"] for row in rows])),
                    "resources": {key: float(np.mean([row["resources"][key] for row in rows])) for key in ("representation_bytes", "encoder_parameter_bytes", "readout_parameters", "readout_bytes", "persistent_total_bytes_estimate", "write_encode_seconds_total", "readout_fit_seconds", "ridge_update_operations_estimate")},
                    "cohorts": {
                        cohort: {
                            metric: (
                                float(np.mean([
                                    row["cohorts"][cohort][metric]
                                    for row in rows
                                    if row["cohorts"][cohort][metric] is not None
                                ]))
                                if any(row["cohorts"][cohort][metric] is not None for row in rows)
                                else None
                            )
                            for metric in (
                                "recall_at_1", "mrr", "mean_separation_margin",
                                "acceptance_rate_dev_calibrated_margin",
                                "mean_direct_payload_cosine", "mean_direct_payload_nre",
                                "mean_candidate_payload_cosine_when_accepted",
                            )
                        }
                        for cohort in COHORTS
                    },
                }
            baseline_names = list(records[0]["capacity"][str(load)][str(dim)]["retrieval_baselines"])
            output[str(load)][str(dim)]["retrieval_baselines"] = {
                name: {
                    cohort: {
                        metric: (
                            float(np.mean([
                                record["capacity"][str(load)][str(dim)]["retrieval_baselines"][name][cohort][metric]
                                for record in records
                                if record["capacity"][str(load)][str(dim)]["retrieval_baselines"][name][cohort][metric] is not None
                            ]))
                            if any(record["capacity"][str(load)][str(dim)]["retrieval_baselines"][name][cohort][metric] is not None for record in records)
                            else None
                        )
                        for metric in ("recall_at_1", "acceptance_rate", "mean_candidate_payload_cosine_when_accepted", "mean_query_latency_seconds")
                    }
                    for cohort in COHORTS
                }
                for name in baseline_names
            }
    return output


def _render(summary: Mapping[str, object]) -> str:
    max_load, max_dim = str(max(summary["loads"])), str(max(summary["dimensions"]))
    lines = ["# NEURO-RAG Iteration 019 run summary", "", f"Run: `{summary['run_id']}`", "", "All assigned random/orthogonal episode codes are diagnostic reconstruction oracles only; no cue retrieval scores use them.", "", f"## Capacity at load {max_load}, dimension {max_dim}", "", "| Representation | Effective rank | Theoretical residual | In-sample NRE | Unique-partial R@1 | Corrupt R@1 |", "|---|---:|---:|---:|---:|---:|"]
    for name, metrics in summary["aggregate_by_load"][max_load][max_dim].items():
        if name == "retrieval_baselines":
            continue
        lines.append(f"| {name} | {metrics['effective_rank']:.1f} | {metrics['theoretical_residual']:.3f} | {metrics['in_sample_nre']:.3f} | {metrics['cohorts']['unique_partial']['recall_at_1']:.3f} | {metrics['cohorts']['corrupted_identifying']['recall_at_1']:.3f} |")
    ca3_count = summary["gates"]["ca3_seed_count"]
    lines += ["", "## Advancement gates", "", f"CA3 pathway coverage: {ca3_count} seeds × load 64; recurrence scale 0.", f"MIRP advanced: {False}. No recurrence or default simulator changes were made.", "", "Per-seed JSON includes spectra, payload reconstruction, cue consistency, drift, oracle-only capacity controls, online-learning calibration, stage-by-stage CA3 diagnostics, and storage/runtime counters.", ""]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(EVAL_SEEDS))
    parser.add_argument("--development-seeds", nargs="+", type=int, default=list(range(10)))
    parser.add_argument("--loads", nargs="+", type=int, default=list(DEFAULT_LOADS))
    parser.add_argument("--dimensions", nargs="+", type=int, default=list(DEFAULT_DIMS))
    parser.add_argument("--active-k", type=int, choices=ASSEMBLY_SIZES, default=32)
    parser.add_argument("--codebook-seed", type=int, default=17019)
    parser.add_argument("--ca3-seeds", nargs="+", type=int, default=list(EVAL_SEEDS))
    parser.add_argument("--output-root", type=Path, default=ROOT / "outputs/iteration019_capacity_binding")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--resume", action="store_true", help="resume missing seed checkpoints under an explicit run id")
    args = parser.parse_args(argv)
    if len(args.seeds) != len(args.development_seeds) or set(args.seeds) & set(args.development_seeds):
        parser.error("development and evaluation seeds must be disjoint and paired")
    if any(load not in DEFAULT_LOADS for load in args.loads) or any(dim not in DEFAULT_DIMS for dim in args.dimensions):
        parser.error("loads and dimensions must use the requested sets")
    run_id = args.run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = args.output_root / run_id
    if run_dir.exists() and not args.resume:
        parser.error("run directory exists; choose a new --run-id or pass --resume")
    run_dir.mkdir(parents=True, exist_ok=args.resume)
    started = time.perf_counter()
    records = []
    for offset, (seed, dev_seed) in enumerate(zip(args.seeds, args.development_seeds), start=1):
        checkpoint = run_dir / f"seed_{seed}.json"
        if args.resume and checkpoint.exists():
            record = json.loads(checkpoint.read_text(encoding="utf-8"))
            expected = (seed, dev_seed, sorted(set(args.loads)), sorted(set(args.dimensions)), args.codebook_seed, args.active_k, seed in args.ca3_seeds)
            observed = (record["seed"], record["development_seed"], record["loads"], record["dimensions"], record["codebook_seed"], record["active_k"], record["ca3_enabled"])
            if observed != expected:
                parser.error(f"checkpoint configuration mismatch for seed {seed}")
            print(f"reusing checkpoint seed={seed}", flush=True)
        else:
            print(f"stream {offset}/{len(args.seeds)} seed={seed}", flush=True)
            record = _run_seed(seed, dev_seed, sorted(set(args.loads)), sorted(set(args.dimensions)), args.codebook_seed, seed in args.ca3_seeds, args.active_k)
            _json_write(checkpoint, record)
        records.append(record)
    summary = {"schema_version": 1, "status": "CUE_DERIVED_CAPACITY_BINDING_AND_CA3_FEEDFORWARD_DIAGNOSTIC", "run_id": run_id, "seeds": args.seeds, "development_seeds": args.development_seeds, "loads": sorted(set(args.loads)), "dimensions": sorted(set(args.dimensions)), "active_assembly_sizes": list(ASSEMBLY_SIZES), "methods": list(METHODS), "cohorts": list(COHORTS), "aggregate_by_load": _aggregate(records, sorted(set(args.loads)), sorted(set(args.dimensions))), "capacity_oracle_role": "assigned random/orthogonal codes score reconstruction only and are excluded from cue retrieval", "elapsed_seconds": time.perf_counter() - started, "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "environment": {"python": sys.version, "platform": platform.platform()}, "gates": {"default_simulator_modified": False, "recurrence_enabled": False, "ca3_seed_count": sum(seed in args.ca3_seeds for seed in args.seeds), "ca3_load": 64, "unseen_random_payload_generalization_scored": False, "complete_hardware_matched_comparison": False, "mIRP_advanced": False}}
    _json_write(run_dir / "summary.json", summary)
    (run_dir / "summary.md").write_text(_render(summary), encoding="utf-8")
    print(json.dumps({"run_dir": str(run_dir.resolve()), "status": summary["status"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
