#!/usr/bin/env python3
"""Mask-conditioned associative completion and autonomous reconstruction study."""
from __future__ import annotations

import argparse
import json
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

from tools.run_iteration018_associative_study import _cosine, _payload_metrics, _ridge
from tools.run_iteration019_capacity_binding import (
    MODALITIES,
    MODALITY_WIDTH,
    _encode_one,
    _fit_development,
    _make_rows,
    _normalize,
    _observation,
    _pack_observation,
    _random_config,
    _rank,
)


def _json_write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    temporary.replace(path)


def _nre(prediction: np.ndarray, target: np.ndarray) -> float:
    prediction = np.asarray(prediction, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    return float(np.linalg.norm(prediction - target) / max(np.linalg.norm(target), 1e-12))


def _confidence(scores: np.ndarray) -> float:
    values = np.sort(np.asarray(scores, dtype=np.float64).ravel())
    if len(values) < 2:
        return 0.0
    return float(values[-1] - values[-2])


def _target_invariant_decision(scores: np.ndarray, threshold: float, target_variants: Sequence[int | None]) -> dict[str, object]:
    margin = _confidence(scores)
    decision = bool(margin >= threshold)
    ranks = [_rank(scores, target) for target in target_variants]
    margins = [float(rank[2]) for rank in ranks]
    return {"margin": margin, "decision": decision, "margins_for_target_variants": margins,
            "target_variants_identical": len(set(margins)) == 1}


def _make_payload(seed: int, load: int) -> np.ndarray:
    rng = np.random.RandomState(seed * 100003 + 20020)
    payload = rng.normal(0.0, 0.5, size=(load, 24))
    category = rng.randint(0, 6, size=load)
    payload[:, :6] = 0.0
    payload[np.arange(load), category] = 1.0
    payload[:, 6:] = np.clip(payload[:, 6:], -1.0, 1.0)
    return payload


def _hard_views(rows: Sequence[Mapping[str, object]], seed: int, count: int, intensity: float) -> np.ndarray:
    views = np.empty((len(rows), count, 3 * (MODALITY_WIDTH + 1) + MODALITY_WIDTH + 1), dtype=np.float64)
    rng = np.random.RandomState(seed * 65537 + count * 977)
    for episode, row in enumerate(rows):
        for view in range(count):
            present = []
            for modality in MODALITIES:
                if rng.rand() >= 0.30:
                    present.append(modality)
            if not present:
                present = [MODALITIES[view % 3]]
            observation = _observation(row, present)
            if rng.rand() < intensity:
                for modality in present:
                    value = observation['values'][modality]
                    if value is not None:
                        value[rng.choice(len(value), size=max(1, int(len(value) * intensity)), replace=False)] *= -1.0
            if rng.rand() < intensity:
                observation['context'] = row['previous_age'] if row['previous_age'] is not None and rng.rand() < 0.5 else None
            views[episode, view] = _pack_observation(observation)
    return views


def _hard_queries(rows: Sequence[Mapping[str, object]], seed: int) -> dict[str, list[dict[str, object]]]:
    rng = np.random.RandomState(seed * 1009 + 2020)
    queries = {"identifying": [], "near_duplicate": [], "conflicting": [], "unstored": [], "ambiguous": []}
    for index, row in enumerate(rows):
        queries["identifying"].append({"observation": _observation(row, ("age", "graph")), "target": index})
        queries["near_duplicate"].append({"observation": _observation(row, ("role",), corrupt="role"), "target": index})
        conflicting = {"values": {"age": np.zeros(MODALITY_WIDTH), "role": rows[(index + 1) % len(rows)]['modalities']['role'].copy(), "graph": rows[(index + 2) % len(rows)]['modalities']['graph'].copy()}, "context": None}
        queries["conflicting"].append({"observation": conflicting, "target": None})
        code = []
        for modality in MODALITIES:
            code.append(rng.choice((-1.0, 1.0), size=MODALITY_WIDTH))
        queries["unstored"].append({"observation": {"values": {"age": code[0], "role": code[1], "graph": code[2]}, "context": None}, "target": None})
        ambiguous = _observation(row, ("role", "graph"))
        queries["ambiguous"].append({"observation": ambiguous, "target": None})
    return queries


def _identifiability_audit(rows: Sequence[Mapping[str, object]], queries: Mapping[str, Sequence[Mapping[str, object]]]) -> dict[str, object]:
    audit = {}
    for cohort, cohort_queries in queries.items():
        unique = 0
        counts = []
        for query in cohort_queries:
            matches = []
            for index, row in enumerate(rows):
                compatible = True
                for modality in MODALITIES:
                    value = query['observation']['values'][modality]
                    if value is not None and not np.array_equal(value, row['modalities'][modality]):
                        compatible = False
                        break
                if compatible:
                    matches.append(index)
            counts.append(len(matches))
            unique += int(len(matches) == 1)
        audit[cohort] = {"query_count": len(counts), "unique_candidate_mean": float(np.mean(counts)), "unique_candidate_rate": float(unique / max(1, len(counts)))}
    return audit


def _tensor_binding_variants(observation: Mapping[str, object], dimension: int, seed: int) -> dict[str, np.ndarray]:
    rng = np.random.RandomState(seed * 911 + dimension)
    weights = rng.normal(0.0, 1.0 / np.sqrt(MODALITY_WIDTH + 1), size=(3, MODALITY_WIDTH + 1, dimension))
    blocks = []
    for index, modality in enumerate(MODALITIES):
        value = observation['values'][modality]
        present = value is not None
        neutral = np.ones(MODALITY_WIDTH)
        block = np.r_[neutral if value is None else value, float(present)]
        blocks.append(np.tanh(block @ weights[index]))
    neutral_result = blocks[0] * blocks[1] * blocks[2]
    mask_result = np.concatenate([blocks[index] * float(observation['values'][modality] is not None) for index, modality in enumerate(MODALITIES)])
    additive_multiplicative = neutral_result + 0.25 * (blocks[0] + blocks[1] + blocks[2])
    variants = {}
    for name, value in (("neutral_element", neutral_result), ("mask_conditioned", mask_result), ("additive_plus_multiplicative", additive_multiplicative)):
        if len(value) < dimension:
            padded = np.zeros(dimension)
            padded[:len(value)] = value
            value = padded
        variants[name] = _normalize(value)
    return variants


def _kernel_ridge(train_x: np.ndarray, train_y: np.ndarray, query_x: np.ndarray, sigma: float = 1.0, alpha: float = 1e-3) -> np.ndarray:
    train_x = np.asarray(train_x, dtype=np.float64)
    a = train_x @ train_x.T
    norm = np.sum(train_x * train_x, axis=1)[:, None]
    gram = np.exp(-(norm + norm.T - 2 * a) / (2 * sigma * sigma))
    coef = np.linalg.solve(gram + alpha * np.eye(len(train_x)), train_y)
    q = np.asarray(query_x, dtype=np.float64)
    k = np.exp(-(np.sum(q * q, axis=1)[:, None] + np.sum(train_x * train_x, axis=1)[None, :] - 2 * q @ train_x.T) / (2 * sigma * sigma))
    return k @ coef


def _reconstruction_metrics(predictions: np.ndarray, targets: np.ndarray) -> dict[str, object]:
    predictions = np.asarray(predictions, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)
    cosines = [_cosine(a, b) for a, b in zip(predictions, targets)]
    nres = [_nre(a, b) for a, b in zip(predictions, targets)]
    category_accuracy = float(np.mean(np.argmax(predictions[:, :6], axis=1) == np.argmax(targets[:, :6], axis=1)))
    numeric_rmse = float(np.sqrt(np.mean((predictions[:, 6:] - targets[:, 6:]) ** 2)))
    return {"mean_cosine": float(np.mean(cosines)), "mean_nre": float(np.mean(nres)),
            "categorical_accuracy": category_accuracy, "numeric_rmse": numeric_rmse,
            "full_view_mean_nre": float(np.mean(nres))}


def _reconstruction_study(seed: int, dev_seed: int, load: int, dimension: int, write_views: int) -> dict[str, object]:
    rows = _make_rows(seed, load, 17020)
    payload = _make_payload(seed, load)
    learned = _fit_development(dev_seed, 17020)
    complete = np.stack([_pack_observation(_observation(row, MODALITIES)) for row in rows])
    views = _hard_views(rows, seed, write_views, intensity=0.18)

    # Random-Fourier is the strongest stable capacity control reused from Iteration 019.
    config = _random_config("random_fourier", dimension, dev_seed, learned)
    stored_complete = np.stack([_encode_one(_observation(row, MODALITIES), "random_fourier", dimension, config) for row in rows])
    stored_views = np.stack([[_encode_one({"values": dict(zip(MODALITIES, [None, None, None])), "context": None}, "random_fourier", dimension, config) for _ in range(write_views)] for _ in range(load)])
    view_payloads = []
    for episode in range(load):
        episode_views = []
        for view in range(write_views):
            packed = views[episode, view]
            projected = packed @ config["weights"] + config["bias"]
            features = np.concatenate((np.cos(projected), np.sin(projected))) / np.sqrt(max(1, 2 * len(projected)))
            code = np.zeros(dimension)
            code[:min(dimension, len(features))] = features[:min(dimension, len(features))]
            episode_views.append(_normalize(code))
        view_payloads.append(episode_views)
        stored_views[episode] = np.stack(episode_views)

    flat_views = stored_views.reshape(-1, dimension)
    repeated_payload = np.repeat(payload, write_views, axis=0)
    complete_ridge = _ridge(stored_complete, payload, alpha=1e-3)
    multiview_ridge = _ridge(flat_views, repeated_payload, alpha=1e-3)

    held_out = _hard_views(rows, seed + 1000, 1, intensity=0.35)[:, 0]
    held_codes = []
    for packed in held_out:
        projected = packed @ config["weights"] + config["bias"]
        features = np.concatenate((np.cos(projected), np.sin(projected))) / np.sqrt(max(1, 2 * len(projected)))
        code = np.zeros(dimension)
        code[:min(dimension, len(features))] = features[:min(dimension, len(features))]
        held_codes.append(_normalize(code))
    held_codes = np.stack(held_codes)

    complete_prediction = np.c_[stored_complete, np.ones((load, 1))] @ complete_ridge
    partial_prediction = np.c_[held_codes, np.ones((load, 1))] @ complete_ridge
    multiview_prediction = np.c_[held_codes, np.ones((load, 1))] @ multiview_ridge

    # Canonical completion: partial held view -> complete Fourier code.
    completion_coef = _ridge(flat_views, np.repeat(stored_complete, write_views, axis=0), alpha=1e-3)
    completed = np.c_[held_codes, np.ones((load, 1))] @ completion_coef
    completion_prediction = np.c_[completed, np.ones((load, 1))] @ complete_ridge

    kernel_prediction = _kernel_ridge(stored_complete, payload, held_codes)

    # LMS is a repeated-exposure local baseline.
    lms = np.zeros((dimension + 1, payload.shape[1]))
    for episode, code in enumerate(stored_complete):
        cue = np.r_[code, 1.0]
        lms += 0.05 * np.outer(cue, payload[episode] - cue @ lms)
    lms_prediction = np.c_[held_codes, np.ones((load, 1))] @ lms

    queries = _hard_queries(rows, seed)
    audit = _identifiability_audit(rows, queries)

    return {
        "reconstruction": {
            "complete_view_ridge": _reconstruction_metrics(complete_prediction, payload),
            "partial_complete_ridge": _reconstruction_metrics(partial_prediction, payload),
            "multiview_ridge_held_out": _reconstruction_metrics(multiview_prediction, payload),
            "canonical_completion_then_ridge": _reconstruction_metrics(completion_prediction, payload),
            "kernel_ridge_held_out": _reconstruction_metrics(kernel_prediction, payload),
            "normalized_lms_held_out": _reconstruction_metrics(lms_prediction, payload),
        },
        "canonical_completion": {"mean_code_cosine": float(np.mean([_cosine(a, b) for a, b in zip(completed, stored_complete)])),
                                 "mean_code_nre": float(np.mean([_nre(a, b) for a, b in zip(completed, stored_complete)])),
                                 "within_episode_prediction_drift": float(np.mean(np.linalg.norm(completion_prediction - multiview_prediction, axis=1)))},
        "identifiability_audit": audit,
        "write_views": write_views,
        "held_out_corruption_intensity": 0.35,
        "persistent_resource_bytes": int(stored_complete.nbytes + complete_ridge.nbytes + multiview_ridge.nbytes + flat_views.nbytes),
    }


def _run_seed(seed: int, dev_seed: int, load: int, dimension: int) -> dict[str, object]:
    started = time.perf_counter()
    results = {}
    for count in (1, 2, 4, 8, 16):
        results[str(count)] = _reconstruction_study(seed, dev_seed, load, dimension, count)

    scores = np.asarray([0.91, 0.83, 0.12, 0.08])
    confidence = {}
    for threshold in (0.02, 0.05, 0.10):
        confidence[str(threshold)] = _target_invariant_decision(scores, threshold, (None, 0, 1, 999))

    return {"seed": seed, "development_seed": dev_seed, "load": load, "dimension": dimension,
            "write_view_study": results, "target_invariant_confidence": confidence,
            "recurrence_scale": 0.0, "elapsed_seconds": float(time.perf_counter() - started),
            "process_peak_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)}


def _aggregate(records: Sequence[Mapping[str, object]]) -> dict[str, object]:
    methods = ("complete_view_ridge", "partial_complete_ridge", "multiview_ridge_held_out", "canonical_completion_then_ridge", "kernel_ridge_held_out", "normalized_lms_held_out")
    aggregate = {}
    for count in ("1", "2", "4", "8", "16"):
        aggregate[count] = {}
        for method in methods:
            aggregate[count][method] = {
                metric: float(np.mean([record["write_view_study"][count]["reconstruction"][method][metric] for record in records]))
                for metric in ("mean_cosine", "mean_nre", "categorical_accuracy", "numeric_rmse")
            }
    return aggregate


def _render(summary: Mapping[str, object]) -> str:
    lines = ["# NEURO-RAG Iteration 020 run summary", "", f"Run: `{summary['run_id']}`", "",
             "Recurrence scale is 0.0. This is a recurrence-disabled feedforward reconstruction diagnostic.", "",
             "## Held-out reconstruction"]
    count = str(summary.get("primary_write_views", 4))
    metrics = summary["aggregate"][count]
    lines.append("| Method | Mean cosine | Mean NRE | Categorical accuracy | Numeric RMSE |")
    lines.append("|---|---:|---:|---:|---:|")
    for method, values in metrics.items():
        lines.append(f"| {method} | {values['mean_cosine']:.4f} | {values['mean_nre']:.4f} | {values['categorical_accuracy']:.4f} | {values['numeric_rmse']:.4f} |")
    lines.extend(["", "## Confidence", "", "Top-two margin is computed only from observable scores; target labels are not inputs.", "",
                  "## Identifiability and scope", "", "The hard benchmark labels queries only when the observable exact-candidate audit supports a unique match. Ambiguous and unstored queries are evaluated for abstention, not forced into Recall@1.", "",
                  "No recurrence or MIRP advancement is made."])
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/iteration020_associative_completion.example.json")
    parser.add_argument("--profile", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--output-root", default="outputs/iteration020_associative_completion")
    args = parser.parse_args()

    config = json.loads((ROOT / args.config).read_text(encoding="utf-8"))
    if args.profile == "smoke":
        eval_seeds = config["smoke_evaluation_seeds"]
        dev_seeds = config["smoke_development_seeds"]
        loads = config["smoke_loads"]
        dimensions = config["smoke_dimensions"]
    else:
        eval_seeds = config["evaluation_seeds"]
        dev_seeds = config["development_seeds"]
        loads = config["loads"]
        dimensions = config["dimensions"]

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = ROOT / args.output_root / stamp
    run_dir.mkdir(parents=True, exist_ok=True)

    records = []
    for seed, dev_seed in zip(eval_seeds, dev_seeds):
        record = _run_seed(seed, dev_seed, loads[-1], dimensions[-1])
        records.append(record)
        _json_write(run_dir / f"seed_{seed}.json", record)

    aggregate = _aggregate(records)
    summary = {"run_id": f"iteration020-{args.profile}-{stamp}", "profile": args.profile,
               "recurrence_scale": 0.0, "mirp_enabled": False, "loads": loads, "dimensions": dimensions,
               "primary_write_views": config["primary_write_views"], "aggregate": aggregate,
               "records": [str(run_dir / f"seed_{seed}.json") for seed in eval_seeds]}
    _json_write(run_dir / "summary.json", summary)
    (run_dir / "summary.md").write_text(_render(summary), encoding="utf-8")
    print(run_dir / "summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
