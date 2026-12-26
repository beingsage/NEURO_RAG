#!/usr/bin/env python3
"""Mask-aware multi-view representation and associative information study."""
from __future__ import annotations

import argparse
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

from tools.run_recurrence_identity_study import _new_memory

LOADS = (16, 32, 64, 128, 256)
SEEDS = tuple(range(20, 30))
FIELDS = ("age", "role", "graph")
COHORTS = ("unique_partial", "corrupted_identifying", "fundamentally_ambiguous", "temporal_context_resolvable", "unstored_or_contradictory")
MODALITY_WIDTH = 32
VALUE_DIM = len(FIELDS) * MODALITY_WIDTH
PACKED_DIM = VALUE_DIM * 2
PAYLOAD_DIM = 24
WRITE_VIEWS = 4
SPARSE_K = 12
METHODS = ("mask_aware_hamming", "exact_lookup", "mask_aware_nearest_neighbor", "corrected_random_projection", "corrected_competitive_sparse_projection", "dense_multiview_encoder", "sparse_multiview_encoder", "actual_ec", "actual_dg")


def _json_write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _normalize_rows(values: np.ndarray) -> np.ndarray:
    x = np.asarray(values, dtype=np.float64)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def _cosine(left: np.ndarray, right: np.ndarray) -> float:
    a = np.asarray(left, dtype=np.float64).reshape(-1)
    b = np.asarray(right, dtype=np.float64).reshape(-1)
    return float(a @ b / max(float(np.linalg.norm(a) * np.linalg.norm(b)), 1e-12))


def _pack_masked(values: np.ndarray, observed: np.ndarray) -> np.ndarray:
    """Store values and observation indicators separately; observed zero stays observable."""
    value = np.asarray(values, dtype=np.float64).reshape(-1)
    mask = np.asarray(observed, dtype=bool).reshape(-1)
    if value.shape != mask.shape:
        raise ValueError("values and observation mask must have the same shape")
    return np.concatenate([np.where(mask, value, 0.0), mask.astype(np.float64)])


def _topk(values: np.ndarray, k: int) -> np.ndarray:
    x = np.asarray(values, dtype=np.float64).reshape(-1)
    out = np.zeros_like(x)
    winners = np.argsort(-x, kind="stable")[:min(max(1, k), len(x))]
    out[winners] = np.maximum(x[winners], 0.0)
    return out


def _make_rows(seed: int, load: int) -> list[dict[str, object]]:
    rng = np.random.RandomState(seed * 100_003 + 8017)
    rows = []
    graph_codes: dict[tuple[object, ...], np.ndarray] = {}
    for index in range(load):
        group, within = divmod(index, 4)
        age = 25 + within * 5
        edge = (group, "WORKS_AT", 10_000 + group)
        if edge not in graph_codes:
            code_rng = np.random.RandomState(seed * 7919 + group + 113)
            code = code_rng.randint(0, 2, size=MODALITY_WIDTH).astype(np.float64)
            graph_codes[edge] = code
        rows.append({
            "episode_id": f"private-{seed}-{index}",
            "sql_row": {
                "age": age,
                "salary": int(rng.randint(42_000, 218_001)),
                "city": ("Delhi", "Pune", "Jaipur", "Kochi", "Indore")[int(rng.randint(5))],
                "role": "analyst",
                "dept": f"private-department-{seed}-{index}",
            },
            "graph_edge": edge,
            "public_vector": np.concatenate([
                np.eye(MODALITY_WIDTH)[within],
                np.eye(MODALITY_WIDTH)[0],
                graph_codes[edge],
            ]),
        })
    return rows


def _visible_fields(row: Mapping[str, object], fields: Sequence[str]) -> tuple[object, ...]:
    sql = row["sql_row"]
    edge = row["graph_edge"]
    return tuple(sql["age"] if name == "age" else sql["role"] if name == "role" else edge if name == "graph" else None for name in fields)


def _compatible(query: Mapping[str, object], row: Mapping[str, object]) -> bool:
    visible = query["visible"]
    target = row["sql_row"]
    edge = row["graph_edge"]
    if visible.get("age") is not None and abs(float(target["age"]) - float(visible["age"])) > float(query.get("age_tolerance", 0.0)):
        return False
    if visible.get("role") is not None and target["role"] != visible["role"]:
        return False
    if visible.get("graph") is not None and edge != visible["graph"]:
        return False
    context = query.get("context")
    if context is not None:
        previous = None if row["index"] == 0 else row["previous_public"]
        if previous != context:
            return False
    return True


def _query_bank(rows: Sequence[Mapping[str, object]]) -> dict[str, list[dict[str, object]]]:
    cohorts: dict[str, list[dict[str, object]]] = {name: [] for name in COHORTS}
    for index, row in enumerate(rows):
        row["index"] = index
        row["previous_public"] = None if index == 0 else _visible_fields(rows[index - 1], FIELDS)
        sql = row["sql_row"]
        edge = row["graph_edge"]
        # Age plus group edge identifies within the four-member group.
        cohorts["unique_partial"].append({"target": index, "visible": {"age": sql["age"], "role": None, "graph": edge}, "observed": (True, False, True), "age_tolerance": 0.0, "context": None})
        cohorts["corrupted_identifying"].append({"target": index, "visible": {"age": sql["age"] + 1, "role": None, "graph": edge}, "observed": (True, False, True), "age_tolerance": 2.0, "context": None})
        cohorts["fundamentally_ambiguous"].append({"target": index, "visible": {"age": None, "role": sql["role"], "graph": edge}, "observed": (False, True, True), "age_tolerance": 0.0, "context": None})
        if index > 0:
            cohorts["temporal_context_resolvable"].append({"target": index, "visible": {"age": None, "role": sql["role"], "graph": edge}, "observed": (False, True, True), "age_tolerance": 0.0, "context": row["previous_public"]})
        cohorts["unstored_or_contradictory"].append({"target": None, "visible": {"age": sql["age"], "role": sql["role"], "graph": (edge[0], "NEVER_STORED", -1)}, "observed": (True, True, True), "age_tolerance": 0.0, "context": None})
    return cohorts


def _compatible_candidates(query: Mapping[str, object], rows: Sequence[Mapping[str, object]]) -> list[int]:
    return [int(row["index"]) for row in rows if _compatible(query, row)]


def _query_vector(query: Mapping[str, object], rows: Sequence[Mapping[str, object]]) -> np.ndarray:
    target = int(query["target"]) if query["target"] is not None else 0
    base = np.asarray(rows[target]["public_vector"], dtype=np.float64).copy()
    observed = np.repeat(np.asarray(query["observed"], dtype=bool), MODALITY_WIDTH)
    if query["visible"].get("age") is not None:
        # Replace the age one-hot for the observed/corrupted value.
        base[:MODALITY_WIDTH] = 0.0
        age_position = float(np.clip((float(query["visible"]["age"]) - 25.0) / 5.0, 0.0, MODALITY_WIDTH - 1.0))
        lower = int(np.floor(age_position))
        upper = min(lower + 1, MODALITY_WIDTH - 1)
        fraction = age_position - lower
        base[lower] = 1.0 - fraction
        base[upper] += fraction
    if query["visible"].get("graph") is not None:
        edge = tuple(query["visible"]["graph"])
        group = int(edge[0]) if edge[1] == "WORKS_AT" else -1
        code_rng = np.random.RandomState(113 + group + 7919 * int(rows[0]["episode_id"].split("-")[1]))
        base[2 * MODALITY_WIDTH:] = code_rng.randint(0, 2, size=MODALITY_WIDTH) if group >= 0 else 0.0
    return _pack_masked(base, observed)


def _write_views(rows: Sequence[Mapping[str, object]], seed: int) -> np.ndarray:
    views = np.zeros((len(rows), WRITE_VIEWS, PACKED_DIM), dtype=np.float64)
    for episode, row in enumerate(rows):
        rng = np.random.RandomState(seed * 65_537 + episode * 257 + 5)
        for view in range(WRITE_VIEWS):
            observed_modalities = rng.random_sample(len(FIELDS)) < (0.55 + 0.1 * (view % 3))
            if not np.any(observed_modalities):
                observed_modalities[int(rng.randint(len(FIELDS)))] = True
            mask = np.repeat(observed_modalities, MODALITY_WIDTH)
            views[episode, view] = _pack_masked(row["public_vector"], mask)
    return views


def _ridge(x: np.ndarray, y: np.ndarray, alpha: float = 1.0) -> np.ndarray:
    design = np.c_[np.asarray(x, dtype=np.float64), np.ones(len(x))]
    penalty = np.eye(design.shape[1]) * alpha
    penalty[-1, -1] = 0.0
    return np.linalg.solve(design.T @ design + penalty, design.T @ y)


class OnlineHomeostasis:
    """Causal threshold updates during writes; inference only reads frozen thresholds."""

    def __init__(self, width: int, target_activity: float = 0.15, learning_rate: float = 0.01):
        self.threshold = np.zeros(width, dtype=np.float64)
        self.target_activity = float(target_activity)
        self.learning_rate = float(learning_rate)
        self.update_count = 0
        self.operation_count = 0

    def write_update(self, activity: np.ndarray) -> np.ndarray:
        value = np.asarray(activity, dtype=np.float64)
        self.threshold += self.learning_rate * ((value > self.threshold).astype(np.float64) - self.target_activity)
        self.threshold[:] = np.clip(self.threshold, -1.0, 1.0)
        self.update_count += 1
        self.operation_count += int(value.size * 3)
        return np.maximum(value - self.threshold, 0.0)

    def infer(self, activity: np.ndarray) -> np.ndarray:
        return np.maximum(np.asarray(activity, dtype=np.float64) - self.threshold, 0.0)


def _fit_synthetic_encoders(write_views: np.ndarray, rows: Sequence[Mapping[str, object]], seed: int) -> dict[str, object]:
    x = write_views.reshape(-1, PACKED_DIM)
    targets = np.repeat(np.stack([row["public_vector"] for row in rows]), WRITE_VIEWS, axis=0)
    denoiser = _ridge(x, targets, alpha=0.5)
    rng = np.random.RandomState(seed + 317)
    random_projection = rng.normal(0.0, 1.0 / np.sqrt(PACKED_DIM), size=(PACKED_DIM, VALUE_DIM))
    homeostasis = OnlineHomeostasis(VALUE_DIM)
    for view in x:
        homeostasis.write_update(np.maximum(view @ denoiser[:-1], 0.0))
    return {"denoiser": denoiser, "random_projection": random_projection, "homeostasis": homeostasis}


def _synthetic_embed(view: np.ndarray, models: Mapping[str, object]) -> dict[str, np.ndarray]:
    denoiser = np.r_[view, 1.0] @ models["denoiser"]
    dense = models["homeostasis"].infer(np.maximum(denoiser, 0.0))
    random = np.maximum(view @ models["random_projection"], 0.0)
    return {
        "corrected_random_projection": _normalize_rows(random),
        "corrected_competitive_sparse_projection": _normalize_rows(_topk(random, SPARSE_K)),
        "dense_multiview_encoder": _normalize_rows(dense),
        "sparse_multiview_encoder": _normalize_rows(_topk(dense, SPARSE_K)),
    }


def _candidate_scores(query: np.ndarray, stored_views: np.ndarray, *, mode: str) -> np.ndarray:
    if mode == "mask_aware_hamming":
        dim = query.size // 2
        values, mask = query[:dim], query[dim:] > 0.5
        matrix = stored_views[:, 0, :dim]
        if not np.any(mask):
            return np.zeros(len(stored_views))
        mismatches = (matrix[:, mask] > 0.5) != (values[None, mask] > 0.5)
        return -np.mean(mismatches, axis=1)
    if mode == "mask_aware_nearest_neighbor":
        dim = query.size // 2
        qvalues, qmask = query[:dim], query[dim:] > 0.5
        out = []
        for views in stored_views:
            v = views[0, :dim]
            if not np.any(qmask):
                out.append(0.0)
                continue
            left, right = v[qmask], qvalues[qmask]
            out.append(float(left @ right / max(float(np.linalg.norm(left) * np.linalg.norm(right)), 1e-12)))
        return np.asarray(out)
    similarities = []
    q = _normalize_rows(query)
    for views in stored_views:
        similarities.append(max(_cosine(q, v) for v in views))
    return np.asarray(similarities)


def _rank(scores: np.ndarray, target: int | None) -> tuple[float, float, float]:
    x = np.asarray(scores, dtype=np.float64)
    if target is None or len(x) == 0:
        return 0.0, 0.0, 0.0
    order = np.argsort(-x, kind="stable")
    top = float(x[order[0]])
    tied = max(1, int(np.count_nonzero(np.isclose(x, top, rtol=0.0, atol=1e-12))))
    rank = 1 + int(np.count_nonzero(x > x[target] + 1e-12))
    reciprocal = 1.0 / (rank - 1 + (tied + 1.0) / 2.0) if x[target] == top else 1.0 / rank
    margin = top - float(x[order[1]]) if len(order) > 1 else top
    return (1.0 / tied if x[target] == top else 0.0), float(reciprocal), margin


def _set_metrics(predicted: Sequence[int], compatible: Sequence[int]) -> tuple[float, float]:
    pred, truth = set(predicted), set(compatible)
    return (len(pred & truth) / len(pred) if pred else 0.0, len(pred & truth) / len(truth) if truth else 0.0)


def _actual_memory(seed: int):
    return _new_memory(seed, recurrent_scale=0.0)


def _actual_observation(memory, row: Mapping[str, object], query: Mapping[str, object], *, update_dg: bool) -> tuple[np.ndarray, np.ndarray]:
    visible = query["visible"]
    observed_fields = [field for field in ("age", "role") if visible.get(field) is not None]
    graph_observed = visible.get("graph") is not None
    sql_row = dict(row["sql_row"])
    if visible.get("age") is not None:
        sql_row["age"] = visible["age"]
    prepared = memory._prepare_cues(
        sql_cue=sql_row,
        graph_cue=visible.get("graph") if graph_observed else None,
        duration=10.0,
        sql_field_mask=observed_fields,
        include_dg=False,
    )
    ec_values = np.asarray(prepared["x_ec"], dtype=np.float64)
    sql_dim = len(prepared["x_sql"])
    graph_dim = len(prepared["x_graph"])
    text_dim = len(prepared["x_text"])
    mask = np.zeros_like(ec_values, dtype=bool)
    for field in observed_fields:
        field_index = memory.sql_enc.FIELDS.index(field)
        start = field_index * memory.sql_enc.N_PER_FIELD
        mask[start:start + memory.sql_enc.N_PER_FIELD] = True
    if graph_observed:
        mask[sql_dim:sql_dim + graph_dim] = True
    packed = _pack_masked(ec_values, mask)
    normalized = ec_values / max(float(np.linalg.norm(ec_values)), 1e-9)
    if update_dg:
        active, activity = memory.dg.encode_with_activity(normalized, update_state=True)
        memory.dg.update(normalized, active)
    else:
        _active, activity = memory.dg.encode_with_activity(normalized, update_state=False)
    dg_values = np.asarray(activity, dtype=np.float64)
    dg_mask = np.ones_like(dg_values, dtype=bool) if observed_fields or graph_observed else np.zeros_like(dg_values, dtype=bool)
    return packed, _pack_masked(dg_values, dg_mask)


def _actual_views(seed: int, rows: Sequence[Mapping[str, object]], queries: Mapping[str, Sequence[Mapping[str, object]]]) -> tuple[dict[str, np.ndarray], dict[str, object], object]:
    memory = _actual_memory(seed)
    augmented = _write_views(rows, seed + 41)
    # DG learning sees only the current write view; no query view is used to adapt it.
    for episode, row in enumerate(rows):
        for view_index in range(WRITE_VIEWS):
            observed = augmented[episode, view_index, VALUE_DIM:] > 0.5
            modality_observed = [bool(np.any(observed[i * MODALITY_WIDTH:(i + 1) * MODALITY_WIDTH])) for i in range(3)]
            query = {"visible": {"age": row["sql_row"]["age"] if modality_observed[0] else None, "role": row["sql_row"]["role"] if modality_observed[1] else None, "graph": row["graph_edge"] if modality_observed[2] else None}}
            _actual_observation(memory, row, query, update_dg=True)
    # All stored and query views use the same frozen final EC/DG transformations.
    stored = {"actual_ec": [], "actual_dg": []}
    for row in rows:
        ec_views, dg_views = [], []
        for view_index in range(WRITE_VIEWS):
            observed = augmented[int(row["index"]), view_index, VALUE_DIM:] > 0.5
            flags = [bool(np.any(observed[i * MODALITY_WIDTH:(i + 1) * MODALITY_WIDTH])) for i in range(3)]
            query = {"visible": {"age": row["sql_row"]["age"] if flags[0] else None, "role": row["sql_row"]["role"] if flags[1] else None, "graph": row["graph_edge"] if flags[2] else None}}
            ec, dg = _actual_observation(memory, row, query, update_dg=False)
            ec_views.append(_normalize_rows(ec))
            dg_views.append(_normalize_rows(dg))
        stored["actual_ec"].append(ec_views)
        stored["actual_dg"].append(dg_views)
    sql_code_scalars = sum(len(code) for book in memory.sql_enc._cat_codebooks.values() for code in book.label_to_code.values())
    graph_code_scalars = sum(
        len(code)
        for attr in ("node_codes", "relation_codes", "object_codes")
        for codes in (getattr(memory.graph_enc, attr, {}),)
        for code in codes.values()
    )
    sql_numeric_scalars = sum(
        int(np.asarray(profile.get("centers", ())).size)
        for profile in memory.sql_enc.numeric_profiles.values()
    )
    return {key: np.asarray(value, dtype=np.float64) for key, value in stored.items()}, {
        "dg_write_updates": int(memory.dg.unit_usage.sum()),
        "dg_update_operations_estimate": int(memory.dg.unit_usage.sum() * memory.dg.input_dim * 3),
        "dg_persistent_parameters": int(memory.dg.W.size + memory.dg.winner_adaptation.size + memory.dg.unit_usage.size),
        "actual_sql_codebook_scalars": int(sql_code_scalars),
        "actual_graph_codebook_scalars": int(graph_code_scalars),
        "actual_sql_numeric_profile_scalars": int(sql_numeric_scalars),
        "actual_dg_weight_bytes": int(memory.dg.W.nbytes + memory.dg.winner_adaptation.nbytes + memory.dg.unit_usage.nbytes),
    }, memory


def _evaluate(seed: int, load: int) -> dict[str, object]:
    rows = _make_rows(seed, load)
    for index, row in enumerate(rows):
        row["index"] = index
        row["previous_public"] = None if index == 0 else _visible_fields(rows[index - 1], FIELDS)
    query_bank = _query_bank(rows)
    full_views = _write_views(rows, seed)
    models = _fit_synthetic_encoders(full_views, rows, seed)
    synthetic_stored = {name: [] for name in METHODS[:7] if name not in {"mask_aware_hamming", "exact_lookup", "mask_aware_nearest_neighbor"}}
    for episode in range(load):
        embeds_by_view = [_synthetic_embed(full_views[episode, view], models) for view in range(WRITE_VIEWS)]
        for method in synthetic_stored:
            synthetic_stored[method].append([embed[method] for embed in embeds_by_view])
    actual_stored, actual_stats, actual_memory = _actual_views(seed, rows, query_bank)
    full_packed = np.stack([_pack_masked(row["public_vector"], np.ones(VALUE_DIM, dtype=bool)) for row in rows])[:, None, :]
    all_stored = {**synthetic_stored, **actual_stored}
    # Train direct payload readouts on the same augmented, mask-aware write views.
    payloads = _normalize_rows(np.random.RandomState(seed * 31337 + 7).normal(size=(load, PAYLOAD_DIM)))
    direct_models = {}
    for method, candidates in all_stored.items():
        flat = np.asarray(candidates).reshape(-1, np.asarray(candidates).shape[-1])
        direct_models[method] = _ridge(flat, np.repeat(payloads, WRITE_VIEWS, axis=0), alpha=1.0)
    packed_training = full_views.reshape(-1, PACKED_DIM)
    packed_payloads = np.repeat(payloads, WRITE_VIEWS, axis=0)
    for method in ("mask_aware_hamming", "mask_aware_nearest_neighbor", "exact_lookup"):
        direct_models[method] = _ridge(packed_training, packed_payloads, alpha=1.0)
    cohort_results = {}
    all_query_rows = []
    for cohort, queries in query_bank.items():
        results = []
        for query in queries:
            target = query["target"]
            compatible = _compatible_candidates(query, rows)
            qpacked = _query_vector(query, rows)
            observed = np.asarray(query["observed"], dtype=bool)
            query_embeds = _synthetic_embed(qpacked, models)
            actual_query, actual_dg = _actual_observation(
                actual_memory, rows[int(target)] if target is not None else rows[0], query, update_dg=False
            )
            scores_by_method = {}
            latencies = {}
            for method in METHODS:
                method_started = time.perf_counter()
                if method in {"mask_aware_hamming", "mask_aware_nearest_neighbor"}:
                    scores = _candidate_scores(qpacked, full_packed, mode=method)
                elif method == "exact_lookup":
                    scores = np.asarray([1.0 if i in compatible else 0.0 for i in range(load)])
                elif method in query_embeds:
                    scores = _candidate_scores(query_embeds[method], np.asarray(synthetic_stored[method]), mode="embedding")
                else:
                    values = actual_query if method == "actual_ec" else actual_dg
                    scores = _candidate_scores(values, all_stored[method], mode="embedding")
                scores_by_method[method] = scores
                latencies[method] = time.perf_counter() - method_started
            query_result = {"target": target, "compatible_candidates": compatible, "compatible_count": len(compatible), "method_results": {}}
            for method, scores in scores_by_method.items():
                if method == "exact_lookup":
                    chosen = compatible[0] if len(compatible) == 1 else None
                    confidence = 1.0 if chosen is not None else 0.0
                    recall, mrr = (float(chosen == target), float(chosen == target)) if target is not None and chosen is not None else (0.0, 0.0)
                    candidate_set = compatible if chosen is not None else []
                else:
                    recall, mrr, confidence = _rank(scores, target)
                    order = np.argsort(-scores, kind="stable")
                    candidate_set = [int(x) for x in order[:max(1, len(compatible))]]
                precision, set_recall = _set_metrics(candidate_set, compatible)
                winner = int(np.argmax(scores)) if len(scores) else None
                candidate_payload_cosine = _cosine(payloads[target], payloads[winner]) if target is not None and winner is not None else 0.0
                if method == "exact_lookup" and winner is None:
                    candidate_payload_cosine = 0.0
                if method in direct_models:
                    q = query_embeds[method] if method in query_embeds else qpacked if method in {"mask_aware_hamming", "mask_aware_nearest_neighbor", "exact_lookup"} else actual_query if method == "actual_ec" else actual_dg
                    direct = np.r_[q, 1.0] @ direct_models[method]
                    direct_cosine = _cosine(payloads[target], direct) if target is not None else 0.0
                    direct_mse = float(np.mean((direct - payloads[target]) ** 2)) if target is not None else 0.0
                else:
                    direct_cosine, direct_mse = 0.0, 0.0
                query_result["method_results"][method] = {"recall_at_1": recall, "mrr": mrr, "observable_confidence_margin": confidence, "candidate_set_precision": precision, "candidate_set_recall": set_recall, "candidate_payload_cosine": candidate_payload_cosine, "direct_payload_cosine": direct_cosine, "direct_payload_mse": direct_mse, "accepted": float(confidence > 0.0), "query_latency_seconds": latencies[method]}
            results.append(query_result)
            all_query_rows.append({"cohort": cohort, **query_result})
        cohort_results[cohort] = {"query_count": len(results), "queries": results, "method_metrics": {method: {key: float(np.mean([row["method_results"][method][key] for row in results])) for key in results[0]["method_results"][method]} for method in METHODS} if results else {}}
    resources = {"per_method": {}, "actual_pathway_state": actual_stats, "dg_online_update_operations_estimate": actual_stats["dg_update_operations_estimate"], "auxiliary_multiview_record_scalars": int(full_views.size + sum(value.size for value in actual_stored.values())), "process_peak_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)}
    for method, candidates in all_stored.items():
        array = np.asarray(candidates)
        pathway_bytes = actual_stats["actual_dg_weight_bytes"] if method == "actual_dg" else 0
        if method == "actual_ec":
            pathway_bytes = 8 * sum(actual_stats[key] for key in ("actual_sql_codebook_scalars", "actual_graph_codebook_scalars", "actual_sql_numeric_profile_scalars"))
        if method in {"corrected_random_projection", "corrected_competitive_sparse_projection"}:
            pathway_bytes += models["random_projection"].nbytes
        if method in {"dense_multiview_encoder", "sparse_multiview_encoder"}:
            pathway_bytes += models["denoiser"].nbytes + models["homeostasis"].threshold.nbytes
        training_ops = int(load * WRITE_VIEWS * PACKED_DIM * VALUE_DIM) if method in {"dense_multiview_encoder", "sparse_multiview_encoder"} else 0
        if method in {"dense_multiview_encoder", "sparse_multiview_encoder"}:
            training_ops += models["homeostasis"].operation_count
        resources["per_method"][method] = {"stored_view_scalars": int(array.size), "persistent_view_bytes": int(array.nbytes + direct_models[method].nbytes + pathway_bytes), "direct_readout_parameters": int(direct_models[method].size), "candidate_count": load, "write_views_per_candidate": WRITE_VIEWS, "query_latency_seconds_mean": float(np.mean([q["method_results"][method]["query_latency_seconds"] for q in all_query_rows])) if all_query_rows else 0.0, "update_operations_estimate": int(actual_stats["dg_update_operations_estimate"] if method == "actual_dg" else training_ops)}
    resources["per_method"]["mask_aware_hamming"] = {"stored_view_scalars": int(full_views.size), "persistent_view_bytes": int(full_views.nbytes), "candidate_count": load, "write_views_per_candidate": WRITE_VIEWS}
    resources["per_method"]["exact_lookup"] = {"stored_view_scalars": int(load * (VALUE_DIM + PAYLOAD_DIM)), "persistent_view_bytes": int(rows[0]["public_vector"].nbytes * load + payloads.nbytes), "candidate_count": load, "write_views_per_candidate": 1}
    return {"seed": seed, "load": load, "cohorts": cohort_results, "resources": resources, "homeostasis": {"updates": models["homeostasis"].update_count, "operations_estimate": models["homeostasis"].operation_count, "frozen_thresholds": models["homeostasis"].threshold.tolist()}, "context_initialization": {"stream_start_context": None, "temporal_queries_excluded_without_predecessor": True}}


def _aggregate(records: Sequence[Mapping[str, object]]) -> dict[str, object]:
    output = {}
    for load in sorted({int(record["load"]) for record in records}):
        subset = [r for r in records if int(r["load"]) == load]
        output[str(load)] = {}
        for cohort in COHORTS:
            output[str(load)][cohort] = {}
            for method in METHODS:
                keys = subset[0]["cohorts"][cohort]["method_metrics"].get(method, {})
                output[str(load)][cohort][method] = {key: float(np.mean([r["cohorts"][cohort]["method_metrics"][method][key] for r in subset])) for key in keys}
            output[str(load)][cohort]["oracle"] = {"query_count_per_seed": float(np.mean([r["cohorts"][cohort]["query_count"] for r in subset])), "mean_compatible_candidates": float(np.mean([q["compatible_count"] for r in subset for q in r["cohorts"][cohort]["queries"]])) if subset else 0.0}
    return output


def _risk_coverage(records: Sequence[Mapping[str, object]]) -> dict[str, object]:
    output = {}
    for load in sorted({int(record["load"]) for record in records}):
        output[str(load)] = {}
        for cohort in ("unique_partial", "corrupted_identifying", "temporal_context_resolvable"):
            output[str(load)][cohort] = {}
            queries = [q for record in records if int(record["load"]) == load for q in record["cohorts"][cohort]["queries"] if q["target"] is not None]
            for method in METHODS:
                margins = np.asarray([q["method_results"][method]["observable_confidence_margin"] for q in queries])
                curve = []
                for threshold in np.quantile(margins, [0.0, 0.25, 0.5, 0.75, 1.0]):
                    accepted = [q for q in queries if q["method_results"][method]["observable_confidence_margin"] >= threshold]
                    acc = float(np.mean([q["method_results"][method]["recall_at_1"] for q in accepted])) if accepted else 0.0
                    curve.append({"threshold": float(threshold), "coverage": len(accepted) / len(queries) if queries else 0.0, "selective_risk": 1.0 - acc})
                output[str(load)][cohort][method] = curve
    return {"threshold_source": "observable score-margin quantiles; labels are used only to score risk", "curves": output}


def _render(summary: Mapping[str, object]) -> str:
    lines = ["# NEURO_RAG Iteration 017 run summary", "", f"Run: `{summary['run_id']}`", "", "Mask-aware multi-view synthetic benchmark plus frozen actual EC/DG feature controls. No recurrence optimization or default simulator changes.", "", "| Load | Cohort | Queries/seed | Exact candidate ceiling | Exact accepted |", "|---:|---|---:|---:|---:|"]
    for load, cohorts in summary["aggregate_by_load"].items():
        for cohort, values in cohorts.items():
            exact = values["exact_lookup"]
            ceiling = 1.0 / max(1.0, values["oracle"]["mean_compatible_candidates"]) if values["oracle"]["mean_compatible_candidates"] else 0.0
            lines.append(f"| {load} | {cohort} | {values['oracle']['query_count_per_seed']:.1f} | {ceiling:.3f} | {exact['accepted']:.3f} |")
    lines += ["", "Per-seed artifacts contain mask-aware candidate metrics, direct payload reconstruction and candidate-selected payload scores, risk/coverage curves, online update accounting, storage, latency, and auxiliary state. The actual EC/DG feature baselines are frozen projections from the repository simulator; they do not imply an end-to-end CA3 or biological advantage.", ""]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--loads", nargs="+", type=int, default=list(LOADS))
    parser.add_argument("--output-root", type=Path, default=ROOT / "outputs/iteration017_representation")
    parser.add_argument("--run-id", default=None)
    args = parser.parse_args(argv)
    if not args.seeds or not args.loads or any(load not in LOADS for load in args.loads):
        parser.error("provide seeds and loads selected from the supported capacity loads")
    run_id = args.run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = args.output_root / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    records = []
    started = time.perf_counter()
    for load in sorted(set(args.loads)):
        for seed in args.seeds:
            print(f"evaluating seed={seed} load={load}", flush=True)
            record = _evaluate(seed, load)
            records.append(record)
            _json_write(run_dir / f"seed_{seed}_load_{load}.json", record)
    summary = {"schema_version": 1, "status": "MASK_AWARE_MULTIVIEW_REPRESENTATION_DIAGNOSTIC", "run_id": run_id, "seeds": args.seeds, "loads": sorted(set(args.loads)), "cohorts": list(COHORTS), "methods": list(METHODS), "aggregate_by_load": _aggregate(records), "risk_coverage": _risk_coverage(records), "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "elapsed_seconds": time.perf_counter() - started, "environment": {"python": sys.version, "platform": platform.platform()}, "gates": {"recurrence_optimized": False, "default_simulator_replaced": False, "confidence_uses_hidden_target": False, "write_query_transform_shared": True}}
    _json_write(run_dir / "summary.json", summary)
    (run_dir / "summary.md").write_text(_render(summary), encoding="utf-8")
    print(json.dumps({"run_dir": str(run_dir.resolve()), "status": summary["status"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
