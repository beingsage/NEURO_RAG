#!/usr/bin/env python3
"""Identifiability-controlled associative reconstruction diagnostics."""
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

from tools.run_iteration018_associative_study import _ridge
from tools.run_iteration019_capacity_binding import (
    MODALITIES,
    MODALITY_WIDTH,
    _encode_one,
    _fit_development,
    _make_rows,
    _observation,
    _random_config,
)

REPRESENTATIONS = ("maskaware_raw", "random_fourier", "learned_sparse_competitive", "tensor_binding")
DECODERS = ("ridge", "multiview_ridge", "sequential_rls", "normalized_lms", "kernel_ridge", "canonical_completion")
COHORTS = ("complete_clean", "complete_corrupted", "identifying_partial_clean", "identifying_partial_corrupted", "context_resolvable", "fundamentally_ambiguous", "valid_unstored", "conflicting")


def _json_write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    temporary.replace(path)


def _nre(prediction: np.ndarray, target: np.ndarray) -> float:
    prediction = np.asarray(prediction, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    return float(np.linalg.norm(prediction - target) / max(np.linalg.norm(target), 1e-12))


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    return float(a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-12))


def _corrupt(observation: Mapping[str, object], rng: np.random.RandomState, intensity: float, modality_dropout: bool = False, bit_corruption: bool = True, context_change: bool = False) -> dict[str, object]:
    result = {"values": {}, "context": None if observation.get("context") is None else np.asarray(observation["context"]).copy()}
    for modality in MODALITIES:
        value = observation["values"][modality]
        if value is None:
            result["values"][modality] = None
            continue
        value = np.asarray(value, dtype=np.float64).copy()
        if modality_dropout and rng.rand() < intensity:
            result["values"][modality] = None
        else:
            if bit_corruption and intensity > 0:
                count = int(round(intensity * len(value)))
                if count:
                    indices = rng.choice(len(value), size=count, replace=False)
                    value[indices] *= -1.0
            result["values"][modality] = value
    if context_change and result["context"] is not None:
        if rng.rand() < intensity:
            result["context"] = None
    return result


def _nested_write_views(rows: Sequence[Mapping[str, object]], seed: int, max_count: int, intensity: float) -> np.ndarray:
    rng = np.random.RandomState(seed * 1000003 + 20)
    views = np.empty((len(rows), max_count), dtype=object)
    for episode, row in enumerate(rows):
        for view in range(max_count):
            present = [m for m in MODALITIES if rng.rand() >= 0.30]
            if not present:
                present = [MODALITIES[view % len(MODALITIES)]]
            clean = _observation(row, present)
            if view % 2 == 1:
                clean = _corrupt(clean, rng, intensity)
            views[episode, view] = clean
    return views


def _cohort_observations(rows: Sequence[Mapping[str, object]], seed: int, corruption_intensity: float) -> dict[str, list[dict[str, object]]]:
    rng = np.random.RandomState(seed * 65537 + 20)
    result = {name: [] for name in COHORTS}
    for index, row in enumerate(rows):
        complete = _observation(row, MODALITIES)
        identifying = _observation(row, ("age", "graph"))
        result["complete_clean"].append({"observation": complete, "target": index, "candidate_source": "identity"})
        result["complete_corrupted"].append({"observation": _corrupt(complete, rng, corruption_intensity), "target": index, "candidate_source": "corruption_channel"})
        result["identifying_partial_clean"].append({"observation": identifying, "target": index, "candidate_source": "identity"})
        result["identifying_partial_corrupted"].append({"observation": _corrupt(identifying, rng, corruption_intensity), "target": index, "candidate_source": "corruption_channel"})
        if row["previous_age"] is not None:
            result["context_resolvable"].append({"observation": _observation(row, ("role", "graph"), context=row["previous_age"]), "target": index, "candidate_source": "identity"})
        result["fundamentally_ambiguous"].append({"observation": _observation(row, ("role", "graph")), "target": None, "candidate_source": "identity"})
        code = {m: rng.choice((-1.0, 1.0), size=MODALITY_WIDTH) for m in MODALITIES}
        result["valid_unstored"].append({"observation": {"values": code, "context": None}, "target": None, "candidate_source": "identity"})
        conflicting = {"values": {"age": np.zeros(MODALITY_WIDTH), "role": rows[(index + 1) % len(rows)]["modalities"]["role"].copy(), "graph": rows[(index + 2) % len(rows)]["modalities"]["graph"].copy()}, "context": None}
        result["conflicting"].append({"observation": conflicting, "target": None, "candidate_source": "identity"})
    return result


def _candidate_audit(rows: Sequence[Mapping[str, object]], cohort_queries: Sequence[Mapping[str, object]], corruption_intensity: float) -> dict[str, object]:
    counts = []
    for query in cohort_queries:
        obs = query["observation"]
        matches = []
        for index, row in enumerate(rows):
            compatible = True
            for modality in MODALITIES:
                value = obs["values"][modality]
                if value is None:
                    continue
                target_value = row["modalities"][modality]
                if query["candidate_source"] == "corruption_channel":
                    allowed = int(round(corruption_intensity * MODALITY_WIDTH))
                    if int(np.count_nonzero(np.asarray(value) != np.asarray(target_value))) > allowed:
                        compatible = False
                        break
                elif not np.array_equal(np.asarray(value), np.asarray(target_value)):
                    compatible = False
                    break
            if compatible and obs.get("context") is not None:
                previous = row.get("previous_age")
                compatible = previous is not None and np.array_equal(obs["context"], previous)
            if compatible:
                matches.append(index)
        counts.append(len(matches))
    return {"candidate_count_mean": float(np.mean(counts)) if counts else 0.0,
            "candidate_count_median": float(np.median(counts)) if counts else 0.0,
            "candidate_count_histogram": {str(k): int(sum(count == k for count in counts)) for k in sorted(set(counts))},
            "unique_candidate_rate": float(np.mean([count == 1 for count in counts])) if counts else 0.0,
            "zero_candidate_rate": float(np.mean([count == 0 for count in counts])) if counts else 0.0,
            "query_count": len(counts)}


def _encode_observation(observation: Mapping[str, object], representation: str, dimension: int, learned: Mapping[str, np.ndarray], seed: int) -> np.ndarray:
    config = _random_config(representation, dimension, seed, learned)
    active_k = 32
    return _encode_one(observation, representation, dimension, config, active_k)


def _normalized_lms(train_x: np.ndarray, train_y: np.ndarray, eta: float = 0.5, exposures: int = 1) -> np.ndarray:
    weights = np.zeros((train_x.shape[1], train_y.shape[1]), dtype=np.float64)
    for _ in range(exposures):
        for cue, target in zip(train_x, train_y):
            prediction = cue @ weights
            error = target - prediction
            weights += eta * np.outer(cue, error) / max(float(cue @ cue), 1e-12)
    return weights


def _rls(train_x: np.ndarray, train_y: np.ndarray, delta: float = 1e-6, forgetting: float = 1.0) -> np.ndarray:
    p = np.eye(train_x.shape[1]) / delta
    weights = np.zeros((train_x.shape[1], train_y.shape[1]), dtype=np.float64)
    for cue, target in zip(train_x, train_y):
        cue = np.asarray(cue, dtype=np.float64)
        gain = p @ cue / (forgetting + cue @ p @ cue)
        error = target - cue @ weights
        weights += np.outer(gain, error)
        p = (p - np.outer(gain, cue @ p)) / forgetting
    return weights


def _kernel_ridge(train_x: np.ndarray, train_y: np.ndarray, query_x: np.ndarray, sigma: float = 1.0, alpha: float = 1e-3) -> np.ndarray:
    train_x = np.asarray(train_x, dtype=np.float64)
    q = np.asarray(query_x, dtype=np.float64)
    norm_train = np.sum(train_x * train_x, axis=1)
    gram = np.exp(-(norm_train[:, None] + norm_train[None, :] - 2 * train_x @ train_x.T) / (2 * sigma * sigma))
    coef = np.linalg.solve(gram + alpha * np.eye(len(train_x)), train_y)
    norm_query = np.sum(q * q, axis=1)
    kernel = np.exp(-(norm_query[:, None] + norm_train[None, :] - 2 * q @ train_x.T) / (2 * sigma * sigma))
    return kernel @ coef


def _pairwise_ci(values: Sequence[float]) -> dict[str, float]:
    values = np.asarray(values, dtype=np.float64)
    if not values.size:
        return {"mean": 0.0, "ci95_low": 0.0, "ci95_high": 0.0}
    mean = float(np.mean(values))
    se = float(np.std(values, ddof=1) / np.sqrt(len(values))) if len(values) > 1 else 0.0
    return {"mean": mean, "ci95_low": mean - 1.96 * se, "ci95_high": mean + 1.96 * se}


def _run_seed(seed: int, dev_seed: int, load: int, dimension: int, corruption_intensity: float = 0.15) -> dict[str, object]:
    started = time.perf_counter()
    rows = _make_rows(seed, load, 17020)
    rng = np.random.RandomState(seed * 100003 + 20020)
    payload = rng.normal(0.0, 0.5, size=(load, 24))
    category = rng.randint(0, 6, size=load)
    payload[:, :6] = 0.0
    payload[np.arange(load), category] = 1.0
    payload[:, 6:] = np.clip(payload[:, 6:], -1.0, 1.0)

    learned = _fit_development(dev_seed, 17020)
    complete = [_observation(row, MODALITIES) for row in rows]
    max_views = 16
    views = _nested_write_views(rows, seed, max_views, 0.18)
    cohort_queries = _cohort_observations(rows, seed + 1000, corruption_intensity)

    audit = {cohort: _candidate_audit(rows, queries, corruption_intensity) for cohort, queries in cohort_queries.items()}
    output = {"seed": seed, "development_seed": dev_seed, "load": load, "dimension": dimension,
              "corruption_intensity": corruption_intensity, "recurrence_scale": 0.0, "mirp_enabled": False,
              "identifiability_audit": audit, "representations": {}, "elapsed_seconds": 0.0}

    for representation in REPRESENTATIONS:
        stored_complete = np.stack([_encode_observation(obs, representation, dimension, learned, dev_seed) for obs in complete])
        stored_code_sims = stored_complete @ stored_complete.T
        representation_output = {"exposure_results": {}, "persistent_model_bytes": int(stored_complete.nbytes)}

        for exposure in (1, 2, 4, 8, 16):
            train_x = np.stack([[_encode_observation(obs, representation, dimension, learned, dev_seed) for obs in episode_views[:exposure]] for episode_views in views])
            flat_x = train_x.reshape(-1, dimension)
            repeated_payload = np.repeat(payload, exposure, axis=0)

            complete_ridge = _ridge(stored_complete, payload, alpha=1e-3)
            multiview_ridge = _ridge(flat_x, repeated_payload, alpha=1e-3)
            rls_weights = _rls(flat_x, repeated_payload)
            lms_weights = _normalized_lms(flat_x, repeated_payload, eta=0.5, exposures=1)

            evaluation = {cohort: [] for cohort in COHORTS}
            oracle = []
            observable = []
            for cohort in COHORTS:
                queries = cohort_queries[cohort]
                for query in queries:
                    cue = _encode_observation(query["observation"], representation, dimension, learned, dev_seed)
                    scores = stored_complete @ cue
                    margin = float(np.sort(scores)[-1] - np.sort(scores)[-2]) if len(scores) > 1 else 0.0
                    target = query["target"]
                    candidate_count = audit[cohort]["candidate_count_mean"]
                    oracle.append(candidate_count)
                    observable.append(margin)
                    ridge_pred = np.r_[cue, 1.0] @ complete_ridge
                    multiview_pred = np.r_[cue, 1.0] @ multiview_ridge
                    rls_pred = cue @ rls_weights
                    lms_pred = cue @ lms_weights
                    kernel_pred = _kernel_ridge(stored_complete, payload, cue[None, :])[0]
                    rank = int(np.argsort(-scores, kind="stable")[0])
                    true_nre = _nre(ridge_pred, payload[target]) if target is not None else None
                    evaluation[cohort].append({"target": target, "representation_margin": margin,
                                               "scores": scores.tolist(), "top_candidate": rank,
                                               "ridge_nre": true_nre,
                                               "multiview_ridge_nre": _nre(multiview_pred, payload[target]) if target is not None else None,
                                               "sequential_rls_nre": _nre(rls_pred, payload[target]) if target is not None else None,
                                               "normalized_lms_nre": _nre(lms_pred, payload[target]) if target is not None else None,
                                               "kernel_ridge_nre": _nre(kernel_pred, payload[target]) if target is not None else None,
                                               "stored_code_similarity": float(scores[target]) if target is not None and 0 <= target < len(scores) else None,
                                               "competing_code_similarity": float(np.max(np.delete(scores, target))) if target is not None and len(scores) > 1 else None})

            metrics = {}
            for cohort, rows_out in evaluation.items():
                labelled = [row for row in rows_out if row["target"] is not None]
                if not labelled:
                    metrics[cohort] = {"query_count": len(rows_out), "accepted_from_model_margin": 0.0,
                                       "identifying_recall_at_1": None}
                    continue
                predictions = [row["ridge_nre"] for row in labelled if row["ridge_nre"] is not None]
                recall = float(np.mean([row["top_candidate"] == row["target"] for row in labelled]))
                accepted = [row for row in labelled if row["representation_margin"] >= 0.0]
                metrics[cohort] = {"query_count": len(labelled), "mean_ridge_nre": float(np.mean(predictions)) if predictions else None,
                                   "identifying_recall_at_1": recall,
                                   "accepted_from_model_margin": float(len(accepted) / len(labelled)),
                                   "mean_representation_margin": float(np.mean([row["representation_margin"] for row in labelled]))}

            representation_output["exposure_results"][str(exposure)] = {"cohorts": metrics,
                                                                          "decoder_operator_norm": {"ridge": float(np.linalg.norm(complete_ridge, ord=2)),
                                                                                                    "multiview_ridge": float(np.linalg.norm(multiview_ridge, ord=2)),
                                                                                                    "sequential_rls": float(np.linalg.norm(rls_weights, ord=2)),
                                                                                                    "normalized_lms": float(np.linalg.norm(lms_weights, ord=2))},
                                                                          "evaluation_observations_fixed": True,
                                                                          "nested_view_prefixes": True,
                                                                          "oracle_candidate_mean_diagnostic": float(np.mean(oracle)),
                                                                          "observable_margin_mean": float(np.mean(observable))}

        output["representations"][representation] = representation_output

    output["elapsed_seconds"] = float(time.perf_counter() - started)
    output["process_peak_rss_bytes"] = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)
    return output


def _aggregate(records: Sequence[Mapping[str, object]], exposures: Sequence[int]) -> dict[str, object]:
    aggregate = {}
    for representation in REPRESENTATIONS:
        aggregate[representation] = {}
        for exposure in exposures:
            cohort_values = {cohort: [] for cohort in COHORTS}
            for record in records:
                cohort_metrics = record["representations"][representation]["exposure_results"][str(exposure)]["cohorts"]
                for cohort in COHORTS:
                    value = cohort_metrics[cohort].get("mean_ridge_nre")
                    if value is not None:
                        cohort_values[cohort].append(value)
            aggregate[representation][str(exposure)] = {cohort: _pairwise_ci(values) for cohort, values in cohort_values.items()}
    return aggregate


def _render(summary: Mapping[str, object]) -> str:
    lines = ["# NEURO-RAG Iteration 020B run summary", "", f"Run: `{summary['run_id']}`", "",
             "Recurrence scale is 0.0. MIRP is disabled.", "", "## Identifying partial reconstruction"]
    lines.append("| Representation | 1 view NRE | 4 view NRE | 16 view NRE |")
    lines.append("|---|---:|---:|---:|")
    for representation in REPRESENTATIONS:
        values = summary["aggregate"][representation]
        def mean(count: str) -> float:
            data = values[count].get("identifying_partial_clean", {})
            return float(data.get("mean", 0.0))
        lines.append(f"| {representation} | {mean('1'):.4f} | {mean('4'):.4f} | {mean('16'):.4f} |")
    lines.extend(["", "## Scope", "", "This run is an identifiability and decoder diagnostic. Oracle identifiability fields are diagnostic only and are never used to accept or rank deployable predictions."])
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/iteration020b_associative_completion.example.json")
    parser.add_argument("--profile", choices=("smoke", "confirmatory", "full"), default="smoke")
    parser.add_argument("--output-root", default="outputs/iteration020b_associative_completion")
    args = parser.parse_args()
    config = json.loads((ROOT / args.config).read_text(encoding="utf-8"))
    profile = config["profiles"][args.profile]

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = ROOT / args.output_root / stamp
    run_dir.mkdir(parents=True, exist_ok=True)

    records = []
    pairings = list(zip(profile["evaluation_seeds"], profile["development_seeds"]))
    for seed, dev_seed in pairings:
        record = _run_seed(seed, dev_seed, profile["loads"][-1], profile["dimensions"][-1], profile["corruption_intensity"])
        records.append(record)
        _json_write(run_dir / f"seed_{seed}.json", record)

    summary = {"run_id": f"iteration020b-{args.profile}-{stamp}", "profile": args.profile,
               "recurrence_scale": 0.0, "mirp_enabled": False,
               "aggregate": _aggregate(records, (1, 2, 4, 8, 16)),
               "records": [str(run_dir / f"seed_{seed}.json") for seed in profile["evaluation_seeds"]]}
    _json_write(run_dir / "summary.json", summary)
    (run_dir / "summary.md").write_text(_render(summary), encoding="utf-8")
    print(run_dir / "summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
