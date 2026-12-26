#!/usr/bin/env python3
"""Identifiability-aware synthetic benchmark and isolated sparse CA3 V2 prototype."""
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

LOADS = (16, 32, 64, 128, 256)
COHORTS = ("unique_partial", "corrupted_identifying", "fundamentally_ambiguous", "temporal_context_resolvable", "unstored_or_contradictory")
INPUT_DIM = 48
NEURONS = 128
K = 8
PAYLOAD_DIM = 16
V2_ABLATIONS = ("baseline", "kwta", "adaptive_threshold", "homeostasis", "masked_write", "sparse_update", "context_conditioned", "combined")


def _json_write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _normalize_rows(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    return values / np.maximum(np.linalg.norm(values, axis=-1, keepdims=True), 1e-12)


def _cosine(left: np.ndarray, right: np.ndarray) -> float:
    a = np.asarray(left, dtype=np.float64).reshape(-1)
    b = np.asarray(right, dtype=np.float64).reshape(-1)
    return float(a @ b / max(float(np.linalg.norm(a) * np.linalg.norm(b)), 1e-12))


def _candidate_set(query: np.ndarray, mask: np.ndarray, stored: np.ndarray, radius: int = 0) -> list[int]:
    return [i for i, row in enumerate(stored) if int(np.count_nonzero((query != row) & mask)) <= radius]


def _make_stream(seed: int, load: int) -> dict[str, object]:
    """Randomized public cues/payloads; episode indices never enter the representations."""
    rng = np.random.RandomState(seed * 1_000_003 + 256 * 97)
    all_cues = rng.randint(0, 2, size=(256, INPUT_DIM), dtype=np.int8)
    all_payloads = _normalize_rows(rng.normal(size=(256, PAYLOAD_DIM)))
    seen_signatures = set()
    for start in range(0, 256, 4):
        signature = tuple(all_cues[start, :16].tolist())
        while signature in seen_signatures:
            all_cues[start:start + 4, :16] = rng.randint(0, 2, size=(1, 16), dtype=np.int8)
            signature = tuple(all_cues[start, :16].tolist())
        seen_signatures.add(signature)
        all_cues[start:start + 4, :16] = all_cues[start, :16]
    # Context is the preceding public cue in a fixed circular sequence, not an episode token.
    all_contexts = np.roll(all_cues, shift=1, axis=0).copy()
    all_cues = all_cues[:load]
    cues = all_cues
    payloads = all_payloads[:load]
    contexts = all_contexts[:load]
    ambiguous_n = min(load, max(4, (load // 4) * 4))
    cohorts: dict[str, list[dict[str, object]]] = {name: [] for name in COHORTS}
    for target in range(load):
        query_rng = np.random.RandomState(seed * 1_000_003 + target * 257 + 19)
        mask = np.zeros(INPUT_DIM, dtype=bool)
        for atom in query_rng.permutation(INPUT_DIM):
            mask[atom] = True
            if len(_candidate_set(cues[target], mask, all_cues)) == 1:
                break
        if len(_candidate_set(cues[target], mask, all_cues)) == 1:
            cohorts["unique_partial"].append({"target": target, "cue": cues[target].copy(), "mask": mask.copy(), "radius": 0, "context": None})

        noisy = cues[target].copy()
        noisy[int(query_rng.randint(INPUT_DIM))] ^= 1
        if len(_candidate_set(noisy, np.ones(INPUT_DIM, dtype=bool), all_cues, radius=1)) == 1:
            cohorts["corrupted_identifying"].append({"target": target, "cue": noisy, "mask": np.ones(INPUT_DIM, dtype=bool), "radius": 1, "context": None})

        if target < ambiguous_n:
            partial_mask = np.r_[np.ones(16, dtype=bool), np.zeros(INPUT_DIM - 16, dtype=bool)]
            cohorts["fundamentally_ambiguous"].append({"target": target, "cue": cues[target].copy(), "mask": partial_mask, "radius": 0, "context": None})
            cohorts["temporal_context_resolvable"].append({"target": target, "cue": cues[target].copy(), "mask": partial_mask, "radius": 0, "context": contexts[target].copy()})

        contradictory = 1 - cues[target]
        if not _candidate_set(contradictory, np.ones(INPUT_DIM, dtype=bool), all_cues, radius=1):
            cohorts["unstored_or_contradictory"].append({"target": None, "cue": contradictory, "mask": np.ones(INPUT_DIM, dtype=bool), "radius": 1, "context": None})
    return {"cues": cues, "payloads": payloads, "contexts": contexts, "cohorts": cohorts, "ambiguous_n": ambiguous_n}


def _k_wta(values: np.ndarray, k: int) -> np.ndarray:
    x = np.asarray(values, dtype=np.float64)
    if x.ndim != 1 or k <= 0:
        raise ValueError("k-WTA expects one vector and positive k")
    result = np.zeros_like(x)
    winners = np.argsort(-x, kind="stable")[:min(k, len(x))]
    result[winners] = np.maximum(x[winners], 0.0)
    return result


def _effective_rank(matrix: np.ndarray) -> float:
    singular = np.linalg.svd(np.asarray(matrix, dtype=np.float64), compute_uv=False)
    power = singular**2
    if power.sum() <= 1e-12:
        return 0.0
    p = power / power.sum()
    return float(np.exp(-np.sum(p[p > 0] * np.log(p[p > 0]))))


def _encoder(seed: int, salt: int) -> np.ndarray:
    return np.random.RandomState(seed + salt).normal(0, 1 / np.sqrt(INPUT_DIM), (INPUT_DIM, NEURONS))


def _sparse_ca3_fit(cues: np.ndarray, *, seed: int, ablation: str) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    encoder = _encoder(seed, 81031)
    raw = np.maximum(np.asarray(cues, dtype=np.float64) @ encoder, 0.0)
    if ablation in {"adaptive_threshold", "combined"}:
        raw = np.maximum(raw - np.quantile(raw, 0.72, axis=1, keepdims=True), 0.0)
    if ablation in {"homeostasis", "combined"}:
        target_rate = K / NEURONS
        adjustment = np.clip(np.mean(raw > 0, axis=0) - target_rate, -0.15, 0.15)
        raw = np.maximum(raw - adjustment[None, :], 0.0)
    if ablation in {"kwta", "combined"}:
        raw = np.stack([_k_wta(row, K) for row in raw])
    codes = _normalize_rows(raw)
    weights = np.zeros((cues.shape[1], NEURONS), dtype=np.float64)
    fanout = 4 if ablation in {"sparse_update", "combined"} else NEURONS
    for cue, code in zip(cues, codes):
        active_in = np.flatnonzero(cue)
        active_out = np.flatnonzero(code)
        if len(active_out) > fanout:
            active_out = active_out[np.argsort(-code[active_out], kind="stable")[:fanout]]
        weights[np.ix_(active_in, active_out)] += np.outer(cue[active_in], code[active_out])
    return codes, weights, {"encoder_parameters": int(encoder.size), "association_parameters": int(np.count_nonzero(weights)), "activity_density": float(np.mean(codes > 0)), "effective_rank": _effective_rank(codes), "recurrence_enabled": False, "write_mode": "masked_public_cue"}


def _ridge(x: np.ndarray, y: np.ndarray, alpha: float = 1.0) -> np.ndarray:
    design = np.c_[x, np.ones(len(x))]
    penalty = np.eye(design.shape[1]) * alpha
    penalty[-1, -1] = 0.0
    return np.linalg.solve(design.T @ design + penalty, design.T @ y)


def _rls_fit(x: np.ndarray, y: np.ndarray, alpha: float = 1.0) -> np.ndarray:
    design = np.c_[x, np.ones(len(x))]
    covariance = np.eye(design.shape[1]) / alpha
    weights = np.zeros((design.shape[1], y.shape[1]), dtype=np.float64)
    for row, target in zip(design, y):
        gain = covariance @ row / (1.0 + row @ covariance @ row)
        weights += np.outer(gain, target - row @ weights)
        covariance -= np.outer(gain, row @ covariance)
    return weights


def _rank(scores: np.ndarray, target: int | None) -> tuple[float, float]:
    if target is None:
        return 0.0, 0.0
    values = np.asarray(scores, dtype=np.float64)
    score = values[target]
    greater = int(np.count_nonzero(values > score + 1e-12))
    tied = max(1, int(np.count_nonzero(np.isclose(values, score, rtol=0.0, atol=1e-12))))
    expected_rank = greater + (tied + 1.0) / 2.0
    return float(1.0 / tied if greater == 0 else 0.0), float(1.0 / expected_rank)


def _set_scores(predicted: Sequence[int], compatible: Sequence[int]) -> tuple[float, float]:
    p, c = set(predicted), set(compatible)
    return (len(p & c) / len(p) if p else float(not c), len(p & c) / len(c) if c else float(not p))


def _mean_records(rows: Sequence[Mapping[str, object]]) -> dict[str, float]:
    if not rows:
        return {}
    keys = sorted(set.intersection(*(set(row) for row in rows)))
    return {key: float(np.mean([float(row[key]) for row in rows])) for key in keys}


def _evaluate_stream(seed: int, load: int) -> dict[str, object]:
    data = _make_stream(seed, load)
    cues = np.asarray(data["cues"], dtype=np.float64)
    payloads = np.asarray(data["payloads"], dtype=np.float64)
    dg_encoder = _encoder(seed, 40891)
    dg = _normalize_rows(np.stack([_k_wta(np.maximum(row @ dg_encoder, 0), K) for row in cues]))
    masked_cues = cues.copy()
    for episode in range(load):
        dropped_modality = int(np.random.RandomState(seed * 65537 + episode).randint(3))
        masked_cues[episode, dropped_modality * 16:(dropped_modality + 1) * 16] = 0.0
    ridge_weights, rls_weights = _ridge(masked_cues, payloads), _rls_fit(masked_cues, payloads)
    sparse_cues = np.stack([_k_wta(row, K) for row in cues])
    classical_weights = sparse_cues.T @ payloads
    hopfield_patterns = _normalize_rows(cues)
    legacy_encoder = _encoder(seed, 7117)
    sparse_codes, sparse_weights, sparse_resources = _sparse_ca3_fit(cues, seed=seed, ablation="sparse_update")
    ablation_codes, ablation_weights, ablation_resources = {}, {}, {}
    for ablation in V2_ABLATIONS:
        write_cues = masked_cues if ablation == "masked_write" else cues
        ablation_codes[ablation], ablation_weights[ablation], ablation_resources[ablation] = _sparse_ca3_fit(write_cues, seed=seed, ablation=ablation)
    methods = ("exact_lookup", "temporal_context_exact", "ec_nearest_neighbor", "dg_nearest_neighbor", "ridge", "rls", "competitive_sparse_projection", "classical_sparse_association", "modern_hopfield_style", "existing_ca3_reference", *[f"ca3_v2_{a}" for a in V2_ABLATIONS])
    method_rows = {name: {cohort: [] for cohort in COHORTS} for name in methods}
    cohort_queries: dict[str, list[dict[str, object]]] = {}
    query_rng = np.random.RandomState(seed + 19241)
    competitive_encoder = _encoder(seed, 62011)
    for cohort, queries in data["cohorts"].items():
        cohort_queries[cohort] = []
        for query in queries:
            query_started = time.perf_counter()
            target = query["target"]
            target_index = None if target is None else int(target)
            per_method = {}
            cue = np.asarray(query["cue"], dtype=np.int8)
            mask = np.asarray(query["mask"], dtype=bool)
            compatible = _candidate_set(cue, mask, np.asarray(data["cues"]), int(query["radius"]))
            cue_only_compatible = compatible
            if cohort == "temporal_context_resolvable":
                combined_query = np.r_[cue[:16], np.asarray(query["context"], dtype=np.int8)]
                compatible = [i for i in range(int(data["ambiguous_n"])) if np.array_equal(np.r_[cues[i, :16], data["contexts"][i]], combined_query)]
            public_query = cue.astype(np.float64) * mask
            query_features = {
                "ec_nearest_neighbor": _normalize_rows(public_query[None, :])[0],
                "dg_nearest_neighbor": _normalize_rows(np.maximum(public_query @ dg_encoder, 0)[None, :])[0],
                "competitive_sparse_projection": _normalize_rows(_k_wta(np.maximum(public_query @ competitive_encoder, 0), K)[None, :])[0],
                "existing_ca3_reference": _normalize_rows(np.maximum(public_query @ legacy_encoder, 0)[None, :])[0],
            }
            matrices = {"ec_nearest_neighbor": _normalize_rows(cues), "dg_nearest_neighbor": dg, "competitive_sparse_projection": _normalize_rows(np.stack([_k_wta(row, K) for row in np.maximum(cues @ competitive_encoder, 0)])), "existing_ca3_reference": _normalize_rows(np.maximum(cues @ legacy_encoder, 0))}
            for name in query_features:
                score = matrices[name] @ query_features[name]
                recall, mrr = _rank(score, target_index)
                pred_set = np.argsort(-score, kind="stable")[:max(1, len(compatible))]
                precision, set_recall = _set_scores(pred_set, compatible)
                candidate = int(np.argmax(score))
                payload_cosine = float(payloads[target_index] @ payloads[candidate]) if target_index is not None else 0.0
                method_rows[name][cohort].append({"recall_at_1": recall, "mrr": mrr, "set_precision": precision, "set_recall": set_recall, "payload_cosine": payload_cosine})
                per_method[name] = {"recall_at_1": recall, "mrr": mrr, "payload_cosine": payload_cosine}

            for name, weights in (("ridge", ridge_weights), ("rls", rls_weights)):
                predicted_payload = np.r_[public_query, 1.0] @ weights
                payload_scores = payloads @ predicted_payload
                recall, mrr = _rank(payload_scores, target_index)
                payload_cosine = _cosine(payloads[target_index], predicted_payload) if target_index is not None else 0.0
                method_rows[name][cohort].append({"recall_at_1": recall, "mrr": mrr, "payload_cosine": payload_cosine})
                per_method[name] = {"recall_at_1": recall, "mrr": mrr}

            exact = cue_only_compatible[0] if len(cue_only_compatible) == 1 else None
            exact_payload_cosine = _cosine(payloads[target_index], payloads[exact]) if exact is not None and target_index is not None else 0.0
            method_rows["exact_lookup"][cohort].append({"accepted": float(exact is not None), "correct": float(exact == target_index) if exact is not None else 0.0, "payload_cosine": exact_payload_cosine})
            per_method["exact_lookup"] = {"recall_at_1": float(exact == target_index) if exact is not None else 0.0, "mrr": float(exact == target_index) if exact is not None else 0.0, "payload_cosine": exact_payload_cosine}
            context_exact = None
            if cohort == "temporal_context_resolvable":
                context_query = np.r_[cue[:16], np.asarray(query["context"], dtype=np.int8)]
                context_matches = [i for i in range(int(data["ambiguous_n"])) if np.array_equal(np.r_[cues[i, :16], data["contexts"][i]], context_query)]
                context_exact = context_matches[0] if len(context_matches) == 1 else None
            method_rows["temporal_context_exact"][cohort].append({"accepted": float(context_exact is not None), "correct": float(context_exact == target_index) if context_exact is not None else 0.0})
            per_method["temporal_context_exact"] = {"recall_at_1": float(context_exact == target_index) if context_exact is not None else 0.0, "mrr": float(context_exact == target_index) if context_exact is not None else 0.0}
            associative_payload = _k_wta(public_query, K) @ classical_weights
            associative_scores = payloads @ associative_payload
            assoc_recall, assoc_mrr = _rank(associative_scores, target_index)
            assoc_payload_cosine = _cosine(payloads[target_index], associative_payload) if target_index is not None else 0.0
            method_rows["classical_sparse_association"][cohort].append({"recall_at_1": assoc_recall, "mrr": assoc_mrr, "payload_cosine": assoc_payload_cosine})
            per_method["classical_sparse_association"] = {"recall_at_1": assoc_recall, "mrr": assoc_mrr}
            hopfield_scores = np.exp(np.clip(8.0 * (hopfield_patterns @ public_query), -40, 40))
            hopfield_payload = (hopfield_scores[:, None] * payloads).sum(axis=0) / max(float(hopfield_scores.sum()), 1e-12)
            modern_scores = payloads @ hopfield_payload
            modern_recall, modern_mrr = _rank(modern_scores, target_index)
            modern_payload_cosine = _cosine(payloads[target_index], hopfield_payload) if target_index is not None else 0.0
            method_rows["modern_hopfield_style"][cohort].append({"recall_at_1": modern_recall, "mrr": modern_mrr, "payload_cosine": modern_payload_cosine})
            per_method["modern_hopfield_style"] = {"recall_at_1": modern_recall, "mrr": modern_mrr}

            for ablation in V2_ABLATIONS:
                qcode = _normalize_rows(np.maximum(public_query @ _encoder(seed, 81031), 0)[None, :])[0]
                codes = ablation_codes[ablation]
                representation_scores = codes @ qcode
                query_activity = public_query @ ablation_weights[ablation]
                scores = codes @ _normalize_rows(query_activity[None, :])[0]
                if ablation in {"context_conditioned", "combined"} and query["context"] is not None:
                    context = np.asarray(query["context"], dtype=np.int8)
                    scores = scores + (np.asarray(data["contexts"], dtype=np.float64) @ context) / max(float(np.linalg.norm(context)), 1.0)
                recall, mrr = _rank(scores, target_index)
                representation_recall, _ = _rank(representation_scores, target_index)
                candidate = int(np.argmax(scores))
                payload_cosine = _cosine(payloads[target_index], payloads[candidate]) if target_index is not None else 0.0
                if target_index is not None:
                    between = np.delete(representation_scores, target_index)
                    within_similarity = float(representation_scores[target_index])
                    between_similarity = float(np.mean(between)) if between.size else 0.0
                    separation_margin = within_similarity - float(np.max(between)) if between.size else within_similarity
                else:
                    within_similarity = between_similarity = separation_margin = 0.0
                method_rows[f"ca3_v2_{ablation}"][cohort].append({"recall_at_1": recall, "mrr": mrr, "feedforward_identity_recall_at_1": representation_recall, "within_episode_similarity": within_similarity, "between_episode_similarity": between_similarity, "feedforward_separation_margin": separation_margin, "payload_cosine": payload_cosine, "target_completion_after_cue_removal": 0.0, "effective_rank": ablation_resources[ablation]["effective_rank"], "activity_density": ablation_resources[ablation]["activity_density"]})
                per_method[f"ca3_v2_{ablation}"] = {"recall_at_1": recall, "mrr": mrr, "feedforward_identity_recall_at_1": representation_recall, "payload_cosine": payload_cosine}
            cohort_queries[cohort].append({"target": target_index, "compatible_candidates": compatible, "compatible_count": len(compatible), "query_mask_count": int(mask.sum()), "oracle_ceiling_recall_at_1": float(1.0 / len(compatible)) if target_index is not None and target_index in compatible and compatible else 0.0, "method_results": per_method})
            cohort_queries[cohort][-1]["measured_query_seconds"] = time.perf_counter() - query_started
    summaries = {cohort: {"query_count": len(rows), "queries": rows, "method_metrics": {name: _mean_records(method_rows[name][cohort]) for name in methods}} for cohort, rows in cohort_queries.items()}
    persistent_arrays = (
        cues, payloads, np.asarray(data["contexts"]), dg, dg_encoder,
        competitive_encoder, legacy_encoder, masked_cues, ridge_weights,
        rls_weights, classical_weights, hopfield_patterns, sparse_codes,
        sparse_weights, *ablation_codes.values(), *ablation_weights.values(),
    )
    resources = {"ca3_v2_combined": ablation_resources["combined"], "competitive_sparse_projection": sparse_resources, "competitive_projection_dense_parameter_count": int(competitive_encoder.size), "ridge_parameters": int(ridge_weights.size), "rls_weights_and_covariance": int(rls_weights.size + (INPUT_DIM + 1) ** 2), "classical_association_weights": int(np.count_nonzero(classical_weights)), "hopfield_pattern_scalars": int(hopfield_patterns.size), "auxiliary_episode_record_scalars": int(load * (INPUT_DIM + PAYLOAD_DIM + INPUT_DIM)), "persistent_context_scalars": int(np.asarray(data["contexts"]).size), "estimated_persistent_array_bytes": int(sum(array.nbytes for array in persistent_arrays)), "process_peak_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024), "mean_query_latency_seconds": float(np.mean([q["measured_query_seconds"] for rows in cohort_queries.values() for q in rows])) if any(cohort_queries.values()) else 0.0}
    return {"seed": seed, "load": load, "cohorts": summaries, "resources": resources}


def _summarize(records: Sequence[Mapping[str, object]], loads: Sequence[int]) -> dict[str, object]:
    output = {}
    for load in loads:
        rows = [r for r in records if int(r["load"]) == load]
        output[str(load)] = {}
        for cohort in COHORTS:
            method_names = list(rows[0]["cohorts"][cohort]["method_metrics"])
            cohort_result = {}
            for method in method_names:
                sample = rows[0]["cohorts"][cohort]["method_metrics"][method]
                cohort_result[method] = {metric: float(np.mean([r["cohorts"][cohort]["method_metrics"][method].get(metric, 0.0) for r in rows])) for metric in sample}
            queries = [q for r in rows for q in r["cohorts"][cohort]["queries"]]
            cohort_result["oracle"] = {"mean_query_count_per_seed": float(np.mean([r["cohorts"][cohort]["query_count"] for r in rows])), "mean_recall_at_1_ceiling": float(np.mean([q["oracle_ceiling_recall_at_1"] for q in queries])) if queries else 0.0}
            output[str(load)][cohort] = cohort_result
    return output


def _fixed_cohort_retention(records: Sequence[Mapping[str, object]], loads: Sequence[int]) -> dict[str, object]:
    first_load = min(loads)
    methods = list(records[0]["cohorts"]["unique_partial"]["queries"][0]["method_results"])
    output = {}
    for load in loads:
        output[str(load)] = {}
        for cohort in ("unique_partial", "corrupted_identifying", "temporal_context_resolvable"):
            seed_scores = []
            for seed in sorted({int(record["seed"]) for record in records}):
                base = next(record for record in records if int(record["seed"]) == seed and int(record["load"]) == first_load)
                current = next(record for record in records if int(record["seed"]) == seed and int(record["load"]) == load)
                base_targets = {q["target"] for q in base["cohorts"][cohort]["queries"] if q["target"] is not None}
                current_by_target = {q["target"]: q for q in current["cohorts"][cohort]["queries"]}
                per_method = {}
                for method in methods:
                    values = [current_by_target[target]["method_results"][method]["recall_at_1"] for target in base_targets if target in current_by_target]
                    per_method[method] = float(np.mean(values)) if values else 0.0
                seed_scores.append(per_method)
            output[str(load)][cohort] = {method: float(np.mean([row[method] for row in seed_scores])) for method in methods}
    return {"reference_load": first_load, "metrics": output}


def _risk_coverage(records: Sequence[Mapping[str, object]], loads: Sequence[int]) -> dict[str, object]:
    thresholds = (0.0, 0.25, 0.5, 0.75, 1.0)
    output = {}
    cohorts = ("unique_partial", "corrupted_identifying", "temporal_context_resolvable")
    for load in loads:
        output[str(load)] = {}
        subset = [record for record in records if int(record["load"]) == load]
        methods = list(subset[0]["cohorts"][cohorts[0]]["queries"][0]["method_results"])
        for cohort in cohorts:
            output[str(load)][cohort] = {}
            queries = [q for record in subset for q in record["cohorts"][cohort]["queries"]]
            for method in methods:
                curve = []
                for threshold in thresholds:
                    accepted = [q["method_results"][method] for q in queries if q["method_results"][method]["mrr"] >= threshold]
                    curve.append({"minimum_mrr": threshold, "coverage": len(accepted) / len(queries) if queries else 0.0, "selective_risk": 1.0 - float(np.mean([row["recall_at_1"] for row in accepted])) if accepted else None})
                output[str(load)][cohort][method] = curve
    return {"confidence_proxy": "reciprocal_rank (not calibrated probability)", "thresholds": list(thresholds), "curves": output}


def _feedforward_gate(records: Sequence[Mapping[str, object]], maximum_load: int) -> dict[str, object]:
    relevant = ("unique_partial", "corrupted_identifying")
    per_seed = {}
    for record in records:
        if int(record["load"]) != maximum_load:
            continue
        seed = int(record["seed"])
        per_seed[str(seed)] = {}
        for cohort in relevant:
            metrics = record["cohorts"][cohort]["method_metrics"]["ca3_v2_combined"]
            per_seed[str(seed)][cohort] = {
                "mean_separation_margin": metrics["feedforward_separation_margin"],
                "feedforward_identity_recall_at_1": metrics["feedforward_identity_recall_at_1"],
            }
    positive = all(
        cohort_result["mean_separation_margin"] > 0.0
        for seed_result in per_seed.values()
        for cohort_result in seed_result.values()
    )
    return {
        "load": maximum_load,
        "required_cohorts": list(relevant),
        "positive_margin_in_every_seed_and_cohort": positive,
        "recurrence_eligible": positive,
        "per_seed": per_seed,
        "decision": "eligible for a separate recurrence test" if positive else "do not optimize recurrence; redesign feedforward representation first",
    }


def _render(summary: Mapping[str, object]) -> str:
    lines = ["# NEURO_RAG Iteration 016 run summary", "", f"Run: `{summary['run_id']}`", "", "Synthetic identifiability diagnostic. `existing_ca3_reference` is a fixed feedforward projection control, not a run of the project's spiking simulator. Recurrence stayed disabled in every V2 arm; no temporal advantage or spiking superiority is claimed.", "", "| Load | Cohort | Queries/seed | Exact identity ceiling | Exact accepted |", "|---:|---|---:|---:|---:|"]
    for load, cohorts in summary["aggregate_by_load"].items():
        for cohort, values in cohorts.items():
            oracle = values["oracle"]
            exact = values["exact_lookup"]
            lines.append(f"| {load} | {cohort} | {oracle['mean_query_count_per_seed']:.1f} | {oracle['mean_recall_at_1_ceiling']:.3f} | {exact.get('accepted', 0):.3f} |")
    gate = summary["feedforward_gate"]
    lines += ["", "## Temporal control", "", "The cue-only exact lookup rejects the fundamentally ambiguous cohort. `temporal_context_exact` uses the immediately preceding public cue, and is compared only on that same-info cohort; the context is not an episode ID.", "", "## V2 Decision Gate", "", f"At load {gate['load']}, positive feedforward separation margins held in every seed and identifying cohort: **{gate['positive_margin_in_every_seed_and_cohort']}**. Decision: {gate['decision']}. Recurrence remains disabled.", "", "Per-seed/per-load ablation tables, risk-coverage curves, and fixed-cohort retention are in the JSON artifacts.", "", "## Resource and Claim Boundary", "", "Query latency, process peak RSS, and NumPy-array bytes are captured in artifacts; array bytes omit Python/object overhead and RSS is process-wide. The actual existing spiking CA3, byte-accurate storage, sequential state retention, and post-cue completion are not measured. No spiking superiority claim is supported.", ""]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(20, 30)))
    parser.add_argument("--loads", nargs="+", type=int, default=list(LOADS))
    parser.add_argument("--output-root", type=Path, default=ROOT / "outputs/iteration016_identifiability")
    parser.add_argument("--run-id", default=None)
    args = parser.parse_args(argv)
    if not args.seeds or len(set(args.seeds)) != len(args.seeds):
        parser.error("--seeds must contain unique seeds")
    if not args.loads or any(load not in LOADS for load in args.loads):
        parser.error(f"--loads must be selected from {LOADS}")
    run_id = args.run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = args.output_root / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    records = []
    for load in sorted(set(args.loads)):
        for seed in args.seeds:
            print(f"evaluating seed={seed} load={load}", flush=True)
            record = _evaluate_stream(seed, load)
            records.append(record)
            _json_write(run_dir / f"seed_{seed}_load_{load}.json", record)
    aggregate = _summarize(records, sorted(set(args.loads)))
    summary = {"schema_version": 1, "status": "SYNTHETIC_IDENTIFIABILITY_AND_CA3_V2_FEEDFORWARD_DIAGNOSTIC", "run_id": run_id, "seeds": args.seeds, "loads": sorted(set(args.loads)), "cohorts": list(COHORTS), "v2_ablations": list(V2_ABLATIONS), "aggregate_by_load": aggregate, "fixed_cohort_retention": _fixed_cohort_retention(records, sorted(set(args.loads))), "risk_coverage": _risk_coverage(records, sorted(set(args.loads))), "feedforward_gate": _feedforward_gate(records, max(args.loads)), "elapsed_seconds": time.perf_counter() - started, "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "environment": {"python": sys.version, "platform": platform.platform()}, "gates": {"recurrence_enabled": False, "temporal_advantage_claimed": False, "spiking_superiority_claimed": False, "existing_spiking_ca3_measured": False, "peak_memory_bytes_measured": True, "latency_measured": True, "persistent_array_bytes_estimated": True, "byte_accurate_storage_measured": False}}
    _json_write(run_dir / "summary.json", summary)
    (run_dir / "summary.md").write_text(_render(summary), encoding="utf-8")
    print(json.dumps({"run_dir": str(run_dir.resolve()), "status": summary["status"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
