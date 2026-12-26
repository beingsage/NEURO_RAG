#!/usr/bin/env python3
"""Iteration 020E: bank-free familiarity, identifiability and calibrated reconstruction."""
from __future__ import annotations

import argparse
import json
import pickle
import resource
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Mapping, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.run_iteration019_capacity_binding import MODALITIES, _encode_one, _fit_development, _make_rows, _observation, _random_config
from tools.run_iteration020d_bank_free_memory import (
    _cohorts,
    _corrupt,
    _kernel_ridge,
    _make_payload,
    _nre,
    _rff_expansion,
    _relu_expansion,
    _ridge,
)

REPRESENTATIONS = ("maskaware_raw", "random_fourier", "learned_sparse_competitive")
WEIGHT_ONLY_DECODERS = ("complete_ridge", "identifying_ridge", "random_rff_ridge", "random_relu_ridge")
BANK_DECODERS = ("exact_kernel_ridge", "masked_nearest_neighbor")
EXPOSURES = (1, 2, 4, 8, 16)
SCHEMA_VERSION = "neuro-rag-020e-v1"


def _json_write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def _decode_prediction(features: np.ndarray, weights: np.ndarray) -> np.ndarray:
    return np.r_[np.asarray(features), 1.0] @ weights


def _default_perturb(features: np.ndarray, rng: np.random.RandomState, count: int = 3) -> np.ndarray:
    perturbed = np.asarray(features).copy()
    if perturbed.size:
        indices = rng.choice(perturbed.size, size=min(count, perturbed.size), replace=False)
        perturbed[indices] *= -1.0
    return perturbed


def _decoder_confidence(
    features: np.ndarray,
    predict: Callable[[np.ndarray], np.ndarray],
    perturb: Callable[[np.ndarray, np.random.RandomState], np.ndarray],
    rng: np.random.RandomState,
) -> float:
    base = np.asarray(predict(features), dtype=np.float64)
    perturbed = np.asarray(predict(perturb(features, rng)), dtype=np.float64)
    scale = max(float(np.linalg.norm(base)), 1e-12)
    return float(np.clip(1.0 - np.linalg.norm(perturbed - base) / scale, 0.0, 1.0))


def _calibrate_confidence(
    features: Sequence[np.ndarray],
    predict: Callable[[np.ndarray], np.ndarray],
    perturb: Callable[[np.ndarray, np.random.RandomState], np.ndarray],
    rng: np.random.RandomState,
) -> dict[str, object]:
    scores = [_decoder_confidence(np.asarray(item), predict, perturb, rng) for item in features]
    threshold = float(np.quantile(scores, 0.05)) if scores else 0.0
    return {
        "method": "perturbation_prediction_consistency",
        "threshold": threshold,
        "score_mean": float(np.mean(scores)) if scores else 0.0,
        "score_std": float(np.std(scores)) if scores else 0.0,
    }


def _supervision_audit(
    identifying_targets: Sequence[object],
    ambiguous_targets: Sequence[object],
    conflicting_targets: Sequence[object],
) -> dict[str, object]:
    identifying = len(identifying_targets)
    ambiguous = len(ambiguous_targets)
    contradictory = len(conflicting_targets)
    total = identifying + ambiguous + contradictory
    return {
        "identifying_only": identifying,
        "fundamentally_ambiguous": ambiguous,
        "contradictory": contradictory,
        "unambiguous_training_fraction": float(identifying / total) if total else 0.0,
    }


STRICT_REQUIRED_KEYS = {
    "schema_version", "representation", "decoder", "run_id", "seed", "load", "dimension",
    "feature_dimension", "exposure", "encoder", "feature_expansion", "decoder_parameters",
    "confidence_parameters",
}
STRICT_FORBIDDEN_KEY_TOKENS = (
    "episode_payload", "payload_bank", "kernel_support", "candidate_representations",
    "episode_ids", "lookup_table", "teacher_model", "per_episode",
)


def _serialize_strict_model(path: Path, model: Mapping[str, object]) -> dict[str, object]:
    missing = sorted(STRICT_REQUIRED_KEYS - set(model))
    forbidden = sorted(key for key in model if any(token in key.lower() for token in STRICT_FORBIDDEN_KEY_TOKENS))
    if missing:
        raise ValueError(f"strict 020E schema missing keys: {missing}")
    if forbidden:
        raise ValueError(f"strict 020E schema forbids keys: {forbidden}")
    if model["schema_version"] != SCHEMA_VERSION:
        raise ValueError("strict 020E schema version mismatch")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps(dict(model), protocol=pickle.HIGHEST_PROTOCOL))
    return {"schema": SCHEMA_VERSION, "bytes": int(path.stat().st_size), "keys": sorted(model)}


def _strict_reload(path: Path) -> dict[str, object]:
    model = pickle.loads(path.read_bytes())
    if not isinstance(model, dict):
        raise ValueError("strict 020E model payload must be a mapping")
    missing = sorted(STRICT_REQUIRED_KEYS - set(model))
    forbidden = sorted(key for key in model if any(token in key.lower() for token in STRICT_FORBIDDEN_KEY_TOKENS))
    if model.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("strict 020E schema version mismatch")
    if missing:
        raise ValueError(f"strict 020E schema missing keys: {missing}")
    if forbidden:
        raise ValueError(f"strict 020E schema forbids keys: {forbidden}")
    return model


def _encode(observation: Mapping[str, object], representation: str, dimension: int, learned: Mapping[str, np.ndarray], dev_seed: int) -> np.ndarray:
    config = _random_config(representation, dimension, dev_seed, learned)
    return _encode_one(observation, representation, dimension, config)


def _feature_expand(features: np.ndarray, kind: str, seed: int, feature_dimension: int) -> np.ndarray:
    if kind == "rff":
        return _rff_expansion(features[None, :], seed, feature_dimension)[0]
    if kind == "relu":
        return _relu_expansion(features[None, :], seed, feature_dimension)[0]
    return np.asarray(features)


def _leverage(features: np.ndarray, reference: np.ndarray, ridge: float = 1e-3) -> float:
    feature = np.asarray(features)
    gram = reference @ reference.T
    gram += ridge * np.eye(len(reference))
    try:
        leverages = np.einsum("ij,jk,ik->i", reference, np.linalg.pinv(gram), reference)
    except np.linalg.LinAlgError:
        leverages = np.asarray([0.0])
    return float(feature @ np.linalg.pinv(reference @ reference.T + ridge * np.eye(reference.shape[1])) @ feature) if reference.shape[0] == reference.shape[1] else float(np.mean(leverages))


def _risk_metrics(rows: Sequence[Mapping[str, object]]) -> dict[str, float]:
    positives = [row for row in rows if row["target"] is not None]
    negatives = [row for row in rows if row["target"] is None]
    accepted = [row for row in rows if row["accepted"]]
    accepted_correct = [row for row in accepted if row["target"] is not None and row["correct"]]
    false_accept = [row for row in negatives if row["accepted"]]
    false_reject = [row for row in positives if not row["accepted"]]
    return {
        "accepted_correct_rate": float(len(accepted_correct) / len(positives)) if positives else 0.0,
        "false_acceptance_rate": float(len(false_accept) / len(negatives)) if negatives else 0.0,
        "false_rejection_rate": float(len(false_reject) / len(positives)) if positives else 0.0,
        "identifying_coverage": float(len([row for row in positives if row["accepted"]]) / len(positives)) if positives else 0.0,
        "accepted_count": len(accepted),
    }


def _familiarity_signals(train_features: np.ndarray, queries: np.ndarray) -> dict[str, object]:
    train_features = np.asarray(train_features, dtype=np.float64)
    queries = np.asarray(queries, dtype=np.float64)
    ridge = 1e-3
    gram = train_features @ train_features.T
    inverse_gram = np.linalg.pinv(gram + ridge * np.eye(len(train_features)))

    leverage = np.asarray([float(q @ train_features.T @ inverse_gram @ train_features @ q) for q in queries])
    mean = train_features.mean(axis=0)
    centered = train_features - mean
    covariance = centered.T @ centered / max(len(centered), 1)
    covariance_inverse = np.linalg.pinv(covariance + ridge * np.eye(covariance.shape[0]))
    mahalanobis = np.asarray([float((q - mean) @ covariance_inverse @ (q - mean)) for q in queries])

    frequency = np.abs(train_features).mean(axis=0)
    diagonal_novelty = np.asarray([
        float(np.mean(((q - mean) * frequency) ** 2)) for q in queries
    ])

    density_proxy = np.asarray([
        float(np.mean(np.exp(-np.sum((train_features - q) ** 2, axis=1) / max(2.0 * feature_var, 1e-12))))
        for q in queries
        for feature_var in [float(np.mean(np.var(train_features, axis=0)))]
    ])

    return {
        "positive_only": True,
        "negative_training_required": False,
        "regularized_leverage_mean": float(np.mean(leverage)),
        "mahalanobis_mean": float(np.mean(mahalanobis)),
        "diagonal_frequency_mean": float(np.mean(diagonal_novelty)),
        "random_feature_density_mean": float(np.mean(density_proxy)),
        "persistent_state_scalars": int(train_features.size),
    }


def _auroc(labels: np.ndarray, scores: np.ndarray) -> float:
    labels = np.asarray(labels, dtype=bool)
    scores = np.asarray(scores, dtype=np.float64)
    order = np.argsort(-scores, kind="stable")
    labels = labels[order]
    positives = int(labels.sum())
    negatives = int(len(labels) - positives)
    if not positives or not negatives:
        return 0.0
    tp = 0
    fp = 0
    pairs = 0.0
    total_pairs = positives * negatives
    for score in np.unique(scores)[::-1]:
        at = scores == score
        tp_delta = int(labels[at].sum())
        fp_delta = int(at.sum() - tp_delta)
        pairs += tp * fp_delta + 0.5 * tp_delta * fp_delta
        tp += tp_delta
        fp += fp_delta
    return float(pairs / total_pairs)


def _serialization_name(run_id: str, representation: str, decoder: str, seed: int, load: int, dimension: int, exposure: int) -> str:
    safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in run_id)
    return f"model_{safe}_{representation}_{decoder}_seed{seed}_load{load}_dim{dimension}_exp{exposure}.pkl"


def _run_seed(seed: int, dev_seed: int, load: int, dimension: int, feature_dimension: int, corruption_intensity: float, run_id: str, run_dir: Path) -> dict[str, object]:
    started = time.perf_counter()
    rows = _make_rows(seed, load, 17020)
    dev_rows = _make_rows(dev_seed, 32, 17020)
    payload = _make_payload(seed, load)
    learned = _fit_development(dev_seed, 17020)
    nested = np.empty((load, 16), dtype=object)
    rng = np.random.RandomState(seed * 65537 + 20)
    for episode, row in enumerate(rows):
        for view in range(16):
            present = [modality for modality in MODALITIES if rng.rand() >= 0.30]
            if not present:
                present = [MODALITIES[view % len(MODALITIES)]]
            observation = _observation(row, present)
            if view % 2:
                observation = _corrupt(observation, rng, corruption_intensity)
            nested[episode, view] = observation
    queries = _cohorts(rows, seed + 1000, corruption_intensity)

    output = {"seed": seed, "development_seed": dev_seed, "load": load, "dimension": dimension,
              "feature_dimension": feature_dimension, "corruption_intensity": corruption_intensity,
              "recurrence_scale": 0.0, "mirp_enabled": False, "representations": {}}

    for representation in REPRESENTATIONS:
        complete_observations = [_encode(_observation(row, MODALITIES), representation, dimension, learned, dev_seed) for row in rows]
        complete_codes = np.stack(complete_observations)
        complete_ridge = _ridge(complete_codes, payload, alpha=1e-3)
        query_codes = np.stack([
            _encode(item["observation"], representation, dimension, learned, dev_seed)
            for cohort in ("complete_clean", "identifying_partial_clean", "identifying_partial_corrupted", "fundamentally_ambiguous", "valid_unstored", "conflicting")
            for item in queries[cohort]
        ])
        familiarity = _familiarity_signals(complete_codes, query_codes)
        representation_output = {"exposure_results": {}, "persistent_model_bytes": int(complete_codes.nbytes + complete_ridge.nbytes), "familiarity": familiarity}

        for exposure in EXPOSURES:
            flat_observations = [nested[episode, view] for episode in range(load) for view in range(exposure)]
            flat_codes = np.stack([_encode(observation, representation, dimension, learned, dev_seed) for observation in flat_observations])
            repeated_payload = np.repeat(payload, exposure, axis=0)

            identifying_codes = np.stack([_encode(_observation(row, ("age", "graph")), representation, dimension, learned, dev_seed) for row in rows])
            identifying_ridge = _ridge(identifying_codes, payload, alpha=1e-3)

            rff_train = np.stack([_feature_expand(code, "rff", dev_seed, feature_dimension) for code in flat_codes])
            rff_weights = _ridge(rff_train, repeated_payload, alpha=1e-3)
            relu_train = np.stack([_feature_expand(code, "relu", dev_seed, feature_dimension) for code in flat_codes])
            relu_weights = _ridge(relu_train, repeated_payload, alpha=1e-3)

            all_queries = []
            for cohort in ("complete_clean", "identifying_partial_clean", "identifying_partial_corrupted", "fundamentally_ambiguous", "valid_unstored", "conflicting"):
                all_queries.extend((cohort, item) for item in queries[cohort])

            exposure_output = {}
            for decoder in WEIGHT_ONLY_DECODERS:
                labelled = []
                nre_values = []
                confidence_values = []
                for cohort, query in all_queries:
                    cue = _encode(query["observation"], representation, dimension, learned, dev_seed)
                    target = query["target"]
                    if decoder == "complete_ridge":
                        prediction = np.r_[cue, 1.0] @ complete_ridge
                    elif decoder == "identifying_ridge":
                        prediction = np.r_[cue, 1.0] @ identifying_ridge
                    elif decoder == "random_rff_ridge":
                        prediction = np.r_[ _feature_expand(cue, "rff", dev_seed, feature_dimension), 1.0] @ rff_weights
                    else:
                        prediction = np.r_[ _feature_expand(cue, "relu", dev_seed, feature_dimension), 1.0] @ relu_weights

                    if target is not None:
                        nre_value = _nre(prediction, payload[target])
                        nre_values.append(nre_value)
                        complete_prediction = np.r_[complete_codes[target], 1.0] @ complete_ridge
                        correct = bool(nre_value < 0.20)
                    else:
                        nre_value = None
                        complete_prediction = None
                        correct = False

                    if decoder == "complete_ridge":
                        predict = lambda item, weights=complete_ridge: np.r_[item, 1.0] @ weights
                    elif decoder == "identifying_ridge":
                        predict = lambda item, weights=identifying_ridge: np.r_[item, 1.0] @ weights
                    elif decoder == "random_rff_ridge":
                        predict = lambda item, weights=rff_weights: np.r_[ _feature_expand(item, "rff", dev_seed, feature_dimension), 1.0] @ weights
                    else:
                        predict = lambda item, weights=relu_weights: np.r_[ _feature_expand(item, "relu", dev_seed, feature_dimension), 1.0] @ weights
                    confidence = _decoder_confidence(cue, predict, lambda item, rng: _default_perturb(item, rng, 3), np.random.RandomState(seed + exposure))
                    confidence_values.append(confidence)
                    accepted = bool(confidence >= 0.5)
                    labelled.append({"target": target, "accepted": accepted, "correct": correct,
                                     "cohort": cohort, "nre": nre_value,
                                     "confidence": confidence})

                dev_features = [_encode(_observation(row, ("age", "graph")), representation, dimension, learned, dev_seed) for row in dev_rows]
                if decoder == "complete_ridge":
                    dev_predict = lambda item: np.r_[item, 1.0] @ complete_ridge
                elif decoder == "identifying_ridge":
                    dev_predict = lambda item: np.r_[item, 1.0] @ identifying_ridge
                elif decoder == "random_rff_ridge":
                    dev_predict = lambda item: np.r_[ _feature_expand(item, "rff", dev_seed, feature_dimension), 1.0] @ rff_weights
                else:
                    dev_predict = lambda item: np.r_[ _feature_expand(item, "relu", dev_seed, feature_dimension), 1.0] @ relu_weights
                calibration = _calibrate_confidence(dev_features, dev_predict, lambda item, rng: _default_perturb(item, rng, 3), np.random.RandomState(dev_seed * 3331))
                for row in labelled:
                    row["accepted"] = bool(row["confidence"] >= calibration["threshold"])

                by_cohort = {}
                for cohort in ("complete_clean", "identifying_partial_clean", "identifying_partial_corrupted", "fundamentally_ambiguous", "valid_unstored", "conflicting"):
                    cohort_rows = [row for row in labelled if row["cohort"] == cohort]
                    nres = [row["nre"] for row in cohort_rows if row["nre"] is not None]
                    by_cohort[cohort] = {
                        "query_count": len(cohort_rows),
                        "mean_nre": float(np.mean(nres)) if nres else None,
                        "fraction_below_0_20": float(np.mean([nre < 0.20 for nre in nres])) if nres else 0.0,
                    }

                risk = _risk_metrics(labelled)
                model = {
                    "schema_version": SCHEMA_VERSION,
                    "representation": representation,
                    "decoder": decoder,
                    "run_id": run_id,
                    "seed": seed,
                    "load": load,
                    "dimension": dimension,
                    "feature_dimension": feature_dimension,
                    "exposure": exposure,
                    "encoder": {"kind": representation, "dimension": dimension, "development_seed": dev_seed},
                    "feature_expansion": {"kind": "rff" if decoder == "random_rff_ridge" else "relu" if decoder == "random_relu_ridge" else "identity", "dimension": feature_dimension},
                    "decoder_parameters": {"weights": rff_weights if decoder == "random_rff_ridge" else relu_weights if decoder == "random_relu_ridge" else identifying_ridge if decoder == "identifying_ridge" else complete_ridge},
                    "confidence_parameters": calibration,
                }
                serialization_path = run_dir / _serialization_name(run_id, representation, decoder, seed, load, dimension, exposure)
                serial = _serialize_strict_model(serialization_path, model)
                reloaded = _strict_reload(serialization_path)
                exposure_output[decoder] = {"cohorts": by_cohort, "risk": risk, "confidence": calibration,
                                           "serialization": serial,
                                           "reload_match": bool(reloaded["confidence_parameters"] == calibration)}

            for decoder in BANK_DECODERS:
                nres = []
                for cohort, query in all_queries:
                    cue = _encode(query["observation"], representation, dimension, learned, dev_seed)
                    target = query["target"]
                    if target is None:
                        continue
                    if decoder == "exact_kernel_ridge":
                        prediction = _kernel_ridge(flat_codes, repeated_payload, cue[None, :])[0]
                    else:
                        scores = complete_codes @ cue
                        prediction = payload[int(np.argmax(scores))]
                    nres.append(_nre(prediction, payload[target]))
                exposure_output[decoder] = {"cohorts": {"identifying_partial_clean": {
                    "mean_nre": float(np.mean(nres)) if nres else None,
                    "fraction_below_0_20": float(np.mean([nre < 0.20 for nre in nres])) if nres else 0.0,
                }}, "bank_assisted": True}

            representation_output["exposure_results"][str(exposure)] = exposure_output

        output["representations"][representation] = representation_output

    output["elapsed_seconds"] = float(time.perf_counter() - started)
    output["process_peak_rss_bytes"] = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)
    return output


def _render(summary: Mapping[str, object]) -> str:
    lines = ["# NEURO-RAG Iteration 020E run summary", "", f"Run: `{summary['run_id']}`", "", "Recurrence scale is 0.0. MIRP is disabled.", ""]
    lines.append("## Reconstruction gate")
    lines.append("| Key | Representation | Decoder | Exposure | Mean NRE | Fraction < 0.20 | False acceptance | Identifying coverage |")
    lines.append("|---|---|---|---:|---:|---:|---:|---:|")
    for record in summary["records"]:
        for representation, representation_output in record["representations"].items():
            for exposure, decoders in representation_output["exposure_results"].items():
                for decoder, result in decoders.items():
                    if decoder not in WEIGHT_ONLY_DECODERS:
                        continue
                    cohort = result["cohorts"]["identifying_partial_clean"]
                    risk = result["risk"]
                    lines.append(f"| {record['load']}d{record['dimension']}f{record['feature_dimension']} | {representation} | {decoder} | {exposure} | {cohort['mean_nre']:.4f} | {cohort['fraction_below_0_20']:.4f} | {risk['false_acceptance_rate']:.4f} | {risk['identifying_coverage']:.4f} |")
    lines.extend(["", "## Status", "", "This smoke is not confirmatory until three independent development/evaluation seed pairs pass the reconstruction and abstention gates."])
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/iteration020e_uncertainty_memory.example.json")
    parser.add_argument("--profile", choices=("smoke", "confirmatory", "full"), default="smoke")
    parser.add_argument("--output-root", default="outputs/iteration020e_uncertainty_memory")
    args = parser.parse_args()
    config = json.loads((ROOT / args.config).read_text(encoding="utf-8"))
    profile = config["profiles"][args.profile]
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"iteration020e-{args.profile}-{stamp}"
    run_dir = ROOT / args.output_root / stamp
    run_dir.mkdir(parents=True, exist_ok=True)

    records = []
    feature_dimensions = profile["feature_dimensions"]
    corruption_intensities = profile["corruption_intensities"]
    for seed, dev_seed in zip(profile["evaluation_seeds"], profile["development_seeds"]):
        for load in profile["loads"]:
            for dimension in profile["dimensions"]:
                for feature_dimension in feature_dimensions:
                    for corruption_intensity in corruption_intensities:
                        record = _run_seed(seed, dev_seed, load, dimension, feature_dimension, corruption_intensity, run_id, run_dir)
                        records.append(record)
                        name = f"seed{seed}_load{load}_dim{dimension}_feat{feature_dimension}_corruption{corruption_intensity:.2f}.json"
                        _json_write(run_dir / name, record)

    summary = {"run_id": run_id, "profile": args.profile, "recurrence_scale": 0.0,
               "mirp_enabled": False, "gate_targets": config["gate_targets"],
               "records": records}
    _json_write(run_dir / "summary.json", summary)
    (run_dir / "summary.md").write_text(_render(summary), encoding="utf-8")
    print(run_dir / "summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
