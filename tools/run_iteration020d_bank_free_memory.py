#!/usr/bin/env python3
"""Iteration 020D: nonlinear bank-free associative reconstruction."""
from __future__ import annotations

import argparse
import json
import pickle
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

REPRESENTATIONS = ("maskaware_raw", "random_fourier", "learned_sparse_competitive")
WEIGHT_ONLY_DECODERS = ("complete_ridge", "identifying_multiview_ridge", "random_relu_ridge", "random_fourier_ridge", "mask_specific_ridge", "canonical_ridge")
BANK_DECODERS = ("masked_nearest_neighbor", "exact_kernel_ridge")
EXPOSURES = (1, 2, 4, 8, 16)
COHORTS = ("complete_clean", "identifying_partial_clean", "identifying_partial_corrupted", "fundamentally_ambiguous", "valid_unstored", "conflicting")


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


def _make_payload(seed: int, load: int) -> np.ndarray:
    rng = np.random.RandomState(seed * 100003 + 20020)
    payload = rng.normal(0.0, 0.5, size=(load, 24))
    category = rng.randint(0, 6, size=load)
    payload[:, :6] = 0.0
    payload[np.arange(load), category] = 1.0
    payload[:, 6:] = np.clip(payload[:, 6:], -1.0, 1.0)
    return payload


def _corrupt(observation: Mapping[str, object], rng: np.random.RandomState, intensity: float) -> dict[str, object]:
    result = {"values": {}, "context": None}
    for modality in MODALITIES:
        value = observation["values"][modality]
        if value is None:
            result["values"][modality] = None
            continue
        value = np.asarray(value, dtype=np.float64).copy()
        count = int(round(intensity * len(value)))
        if count:
            indices = rng.choice(len(value), size=count, replace=False)
            value[indices] *= -1.0
        result["values"][modality] = value
    return result


def _nested_views(rows: Sequence[Mapping[str, object]], seed: int, max_exposure: int, intensity: float) -> np.ndarray:
    rng = np.random.RandomState(seed * 65537 + 20)
    views = np.empty((len(rows), max_exposure), dtype=object)
    for episode, row in enumerate(rows):
        for view in range(max_exposure):
            present = [modality for modality in MODALITIES if rng.rand() >= 0.30]
            if not present:
                present = [MODALITIES[view % len(MODALITIES)]]
            observation = _observation(row, present)
            if view % 2:
                observation = _corrupt(observation, rng, intensity)
            views[episode, view] = observation
    return views


def _cohorts(rows: Sequence[Mapping[str, object]], seed: int, intensity: float) -> dict[str, list[dict[str, object]]]:
    rng = np.random.RandomState(seed * 1009 + 20)
    output = {cohort: [] for cohort in COHORTS}
    vocab_rows = list(rows)
    for index, row in enumerate(rows):
        complete = _observation(row, MODALITIES)
        partial = _observation(row, ("age", "graph"))
        output["complete_clean"].append({"observation": complete, "target": index})
        output["identifying_partial_clean"].append({"observation": partial, "target": index})
        output["identifying_partial_corrupted"].append({"observation": _corrupt(partial, rng, intensity), "target": index})
        output["fundamentally_ambiguous"].append({"observation": _observation(row, ("role", "graph")), "target": None})

        # Valid vocabulary combinations are constructed only from existing modality values.
        # Advance through rotations until the exact triple is absent from every stored episode.
        found = None
        for offset in range(1, len(vocab_rows) + 1):
            age = vocab_rows[(index + offset) % len(vocab_rows)]["modalities"]["age"]
            role = vocab_rows[(index + 2 * offset) % len(vocab_rows)]["modalities"]["role"]
            graph = vocab_rows[(index + 3 * offset) % len(vocab_rows)]["modalities"]["graph"]
            absent = not any(
                np.array_equal(age, stored["modalities"]["age"])
                and np.array_equal(role, stored["modalities"]["role"])
                and np.array_equal(graph, stored["modalities"]["graph"])
                for stored in vocab_rows
            )
            if absent:
                found = (age, role, graph)
                break
        if found is None:
            found = (vocab_rows[index]["modalities"]["age"], vocab_rows[index]["modalities"]["role"], -np.ones(MODALITY_WIDTH))
        age, role, graph = found
        output["valid_unstored"].append({"observation": {"values": {"age": age.copy(), "role": role.copy(), "graph": graph.copy()}, "context": None}, "target": None})
        output["conflicting"].append({"observation": {"values": {
            "age": np.zeros(MODALITY_WIDTH),
            "role": vocab_rows[(index + 1) % len(vocab_rows)]["modalities"]["role"].copy(),
            "graph": vocab_rows[(index + 2) % len(vocab_rows)]["modalities"]["graph"].copy(),
        }, "context": None}, "target": None})
    return output


def _encode(observation: Mapping[str, object], representation: str, dimension: int, learned: Mapping[str, np.ndarray], dev_seed: int) -> np.ndarray:
    config = _random_config(representation, dimension, dev_seed, learned)
    return _encode_one(observation, representation, dimension, config)


def _rff_expansion(codes: np.ndarray, seed: int, feature_dimension: int) -> np.ndarray:
    rng = np.random.RandomState(seed * 911 + feature_dimension)
    omega = rng.normal(0.0, 1.0, size=(codes.shape[1], feature_dimension))
    bias = rng.uniform(0.0, 2 * np.pi, size=feature_dimension)
    projected = np.asarray(codes) @ omega + bias
    return np.sqrt(2.0 / feature_dimension) * np.cos(projected)


def _relu_expansion(codes: np.ndarray, seed: int, feature_dimension: int) -> np.ndarray:
    rng = np.random.RandomState(seed * 701 + feature_dimension)
    weights = rng.normal(0.0, 1.0 / np.sqrt(codes.shape[1]), size=(codes.shape[1], feature_dimension))
    bias = rng.normal(0.0, 0.1, size=feature_dimension)
    return np.maximum(codes @ weights + bias, 0.0)


def _kernel_ridge(train_x: np.ndarray, train_y: np.ndarray, query_x: np.ndarray, alpha: float = 1e-3, sigma: float = 1.0) -> np.ndarray:
    train_norm = np.sum(train_x * train_x, axis=1)
    gram = np.exp(-(train_norm[:, None] + train_norm[None, :] - 2 * train_x @ train_x.T) / (2 * sigma * sigma))
    coefficient = np.linalg.solve(gram + alpha * np.eye(len(train_x)), train_y)
    query_norm = np.sum(query_x * query_x, axis=1)
    kernel = np.exp(-(query_norm[:, None] + train_norm[None, :] - 2 * query_x @ train_x.T) / (2 * sigma * sigma))
    return kernel @ coefficient


def _normalized_lms(train_x: np.ndarray, train_y: np.ndarray, eta: float = 0.5) -> np.ndarray:
    weights = np.zeros((train_x.shape[1], train_y.shape[1]))
    for cue, target in zip(train_x, train_y):
        weights += eta * np.outer(cue, target - cue @ weights) / max(float(cue @ cue), 1e-12)
    return weights


def _sequential_rls(train_x: np.ndarray, train_y: np.ndarray, delta: float = 1e-6) -> np.ndarray:
    covariance = np.eye(train_x.shape[1]) / delta
    weights = np.zeros((train_x.shape[1], train_y.shape[1]))
    for cue, target in zip(train_x, train_y):
        gain = covariance @ cue / (1.0 + cue @ covariance @ cue)
        weights += np.outer(gain, target - cue @ weights)
        covariance -= np.outer(gain, cue @ covariance)
    return weights


def _decomposition(storage_prediction: np.ndarray, cue_prediction: np.ndarray, target: np.ndarray) -> dict[str, object]:
    storage_vector = np.asarray(storage_prediction) - np.asarray(target)
    mismatch_vector = np.asarray(cue_prediction) - np.asarray(storage_prediction)
    total_vector = np.asarray(cue_prediction) - np.asarray(target)
    residual_identity = total_vector - (storage_vector + mismatch_vector)
    return {"storage_error_vector": storage_vector, "cue_mismatch_error_vector": mismatch_vector,
            "total_error_vector": total_vector,
            "storage_norm": float(np.linalg.norm(storage_vector)),
            "cue_mismatch_norm": float(np.linalg.norm(mismatch_vector)),
            "total_norm": float(np.linalg.norm(total_vector)),
            "identity_residual_norm": float(np.linalg.norm(residual_identity)),
            "storage_nre": float(np.linalg.norm(storage_vector) / max(np.linalg.norm(target), 1e-12)),
            "cue_mismatch_nre": float(np.linalg.norm(mismatch_vector) / max(np.linalg.norm(target), 1e-12)),
            "total_nre": float(np.linalg.norm(total_vector) / max(np.linalg.norm(target), 1e-12))}


def _bank_free_confidence(query: np.ndarray, perturbed: np.ndarray) -> float:
    # Reconstruction consistency uses only query representations and no episode bank.
    return 1.0 - float(np.linalg.norm(query - perturbed) / max(np.linalg.norm(query), 1e-12))


def _candidate_audit(rows: Sequence[Mapping[str, object]], queries: Sequence[Mapping[str, object]], corrupted: bool = False, intensity: float = 0.15) -> dict[str, object]:
    counts = []
    for query in queries:
        matches = []
        for index, row in enumerate(rows):
            compatible = True
            for modality in MODALITIES:
                value = query["observation"]["values"][modality]
                if value is None:
                    continue
                differences = int(np.count_nonzero(np.asarray(value) != row["modalities"][modality]))
                if corrupted:
                    allowed = int(round(intensity * MODALITY_WIDTH))
                    if differences > allowed:
                        compatible = False
                        break
                elif differences:
                    compatible = False
                    break
            if compatible:
                matches.append(index)
        counts.append(len(matches))
    return {"query_count": len(counts), "candidate_count_mean": float(np.mean(counts)) if counts else 0.0,
            "unique_candidate_rate": float(np.mean([count == 1 for count in counts])) if counts else 0.0,
            "zero_candidate_rate": float(np.mean([count == 0 for count in counts])) if counts else 0.0,
            "histogram": {str(count): int(sum(value == count for value in counts)) for count in sorted(set(counts))}}


def _calibrate_bank_free_threshold(dev_rows: Sequence[Mapping[str, object]], representation: str, dimension: int, learned: Mapping[str, np.ndarray], dev_seed: int) -> float:
    rng = np.random.RandomState(dev_seed * 3331)
    positive = []
    negative = []
    for row in dev_rows:
        cue = _encode(_observation(row, ("age", "graph")), representation, dimension, learned, dev_seed)
        perturbed = cue.copy()
        perturbed[rng.choice(len(perturbed), size=min(3, len(perturbed)), replace=False)] *= -1.0
        positive.append(_bank_free_confidence(cue, perturbed))

        random_cue = rng.choice((-1.0, 1.0), size=len(cue))
        negative.append(_bank_free_confidence(cue, random_cue))
    negative_floor = float(np.quantile(negative, 0.95)) if negative else 0.0
    positive_floor = float(np.quantile(positive, 0.05)) if positive else 0.0
    return float(min(max(negative_floor, positive_floor), 1.0))


def _serialize_weight_only_model(path: Path, model: Mapping[str, object]) -> dict[str, object]:
    forbidden = ("episode", "payload_bank", "kernel_support", "candidate_representations", "episode_ids", "lookup_table")
    def is_forbidden(key: str) -> bool:
        lower = key.lower()
        return any(token in lower for token in forbidden)
    body = {key: value for key, value in model.items() if not is_forbidden(key)}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps(body, protocol=pickle.HIGHEST_PROTOCOL))
    present = [key for key in model if is_forbidden(key)]
    return {"bytes": int(path.stat().st_size), "keys": sorted(body), "forbidden_keys_present": present}


def _risk_metrics(labelled: Sequence[Mapping[str, object]]) -> dict[str, float]:
    accepted = [row for row in labelled if row["accepted"]]
    positives = [row for row in labelled if row["target"] is not None]
    negatives = [row for row in labelled if row["target"] is None]
    accepted_correct = [row for row in accepted if row["target"] is not None and row["correct"]]
    false_accept = [row for row in negatives if row["accepted"]]
    false_reject = [row for row in positives if not row["accepted"]]
    return {"accepted_correct_rate": float(len(accepted_correct) / len(positives)) if positives else 0.0,
            "false_acceptance_rate": float(len(false_accept) / len(negatives)) if negatives else 0.0,
            "false_rejection_rate": float(len(false_reject) / len(positives)) if positives else 0.0,
            "identifying_coverage": float(len([row for row in positives if row["accepted"]]) / len(positives)) if positives else 0.0}


def _aggregate(records: Sequence[Mapping[str, object]]) -> dict[str, object]:
    aggregate = {}
    for record in records:
        key = f"{record['load']}d{record['dimension']}"
        aggregate.setdefault(key, {})[str(record["seed"])] = record

    output = {}
    for key, seed_records in aggregate.items():
        output[key] = {}
        for representation in REPRESENTATIONS:
            representation_output = {}
            for decoder in WEIGHT_ONLY_DECODERS + BANK_DECODERS:
                decoder_output = {}
                for exposure in EXPOSURES:
                    values = []
                    recalls = []
                    for record in seed_records.values():
                        cohort = record["representations"][representation]["exposure_results"][str(exposure)][decoder]["identifying_partial_clean"]
                        if cohort["mean_nre"] is not None:
                            values.append(cohort["mean_nre"])
                        recall = cohort["identifying_recall_at_1"]
                        if recall is not None:
                            recalls.append(recall)
                    mean = float(np.mean(values)) if values else 0.0
                    decoder_output[str(exposure)] = {
                        "nre_mean": mean,
                        "nre_ci95": [mean - 1.96 * np.std(values, ddof=1) / np.sqrt(len(values)) if len(values) > 1 else mean,
                                     mean + 1.96 * np.std(values, ddof=1) / np.sqrt(len(values)) if len(values) > 1 else mean],
                        "recall_mean": float(np.mean(recalls)) if recalls else None,
                    }
                representation_output[decoder] = decoder_output
            output[key][representation] = representation_output
    return output


def _run_seed(seed: int, dev_seed: int, load: int, dimension: int, corruption_intensity: float) -> dict[str, object]:
    started = time.perf_counter()
    rows = _make_rows(seed, load, 17020)
    dev_rows = _make_rows(dev_seed, 32, 17020)
    payload = _make_payload(seed, load)
    learned = _fit_development(dev_seed, 17020)
    complete_observations = [_observation(row, MODALITIES) for row in rows]
    nested = _nested_views(rows, seed, 16, corruption_intensity)
    queries = _cohorts(rows, seed + 1000, corruption_intensity)

    audit = {}
    for cohort, cohort_queries in queries.items():
        audit[cohort] = _candidate_audit(rows, cohort_queries, corrupted=(cohort == "identifying_partial_corrupted"), intensity=corruption_intensity)

    output = {"seed": seed, "development_seed": dev_seed, "load": load, "dimension": dimension,
              "corruption_intensity": corruption_intensity, "recurrence_scale": 0.0, "mirp_enabled": False,
              "identifiability_audit": audit, "representations": {}}

    for representation in REPRESENTATIONS:
        stored_complete = np.stack([_encode(observation, representation, dimension, learned, dev_seed) for observation in complete_observations])
        complete_ridge = _ridge(stored_complete, payload, alpha=1e-3)
        bank_free_threshold = _calibrate_bank_free_threshold(dev_rows, representation, dimension, learned, dev_seed)
        representation_output = {"exposure_results": {}, "persistent_model_bytes": int(stored_complete.nbytes + complete_ridge.nbytes),
                                 "bank_free_confidence_threshold": bank_free_threshold}

        for exposure in EXPOSURES:
            flat_observations = [observation for episode in range(load) for observation in nested[episode, :exposure]]
            flat_codes = np.stack([_encode(observation, representation, dimension, learned, dev_seed) for observation in flat_observations])
            repeated_payload = np.repeat(payload, exposure, axis=0)

            identifying_codes = np.stack([
                _encode(_observation(row, ("age", "graph")), representation, dimension, learned, dev_seed)
                for row in rows
            ])
            identifying_ridge = _ridge(identifying_codes, payload, alpha=1e-3)

            rff_train = _rff_expansion(flat_codes, dev_seed, 512)
            rff_weights = _ridge(rff_train, repeated_payload, alpha=1e-3)
            relu_train = _relu_expansion(flat_codes, dev_seed, 512)
            relu_weights = _ridge(relu_train, repeated_payload, alpha=1e-3)

            canonical_mapping = _ridge(flat_codes, np.repeat(stored_complete, exposure, axis=0), alpha=1e-3)

            mask_keys = {}
            for episode in range(load):
                for observation in nested[episode, :exposure]:
                    key = ''.join('1' if observation['values'][modality] is not None else '0' for modality in MODALITIES)
                    mask_keys.setdefault(key, []).append((_encode(observation, representation, dimension, learned, dev_seed), payload[episode]))
            mask_ridge = {}
            for key, pairs in mask_keys.items():
                codes = np.stack([pair[0] for pair in pairs])
                targets = np.stack([pair[1] for pair in pairs])
                mask_ridge[key] = _ridge(codes, targets, alpha=1e-3)

            all_queries = []
            for cohort in COHORTS:
                all_queries.extend((cohort, query) for query in queries[cohort])
            query_codes = np.stack([_encode(query['observation'], representation, dimension, learned, dev_seed) for _, query in all_queries])

            kernel_values = _kernel_ridge(flat_codes, repeated_payload, query_codes)

            decoder_output = {decoder: {cohort: {"nres": [], "cosines": [], "accepted": [], "correct": [], "recall": [], "decomposition": []} for cohort in COHORTS}
                             for decoder in WEIGHT_ONLY_DECODERS + BANK_DECODERS}

            bank_free_confidence = []
            risk_rows = []
            for query_index, (cohort, query) in enumerate(all_queries):
                cue = query_codes[query_index]
                target = query["target"]

                complete_prediction = np.r_[stored_complete[target], 1.0] @ complete_ridge if target is not None else None

                predictions = {
                    "complete_ridge": np.r_[cue, 1.0] @ complete_ridge,
                    "identifying_multiview_ridge": np.r_[cue, 1.0] @ identifying_ridge,
                    "random_relu_ridge": np.r_[ _relu_expansion(cue[None, :], dev_seed, 512)[0], 1.0] @ relu_weights,
                    "random_fourier_ridge": np.r_[ _rff_expansion(cue[None, :], dev_seed, 512)[0], 1.0] @ rff_weights,
                    "canonical_ridge": np.r_[np.r_[cue, 1.0] @ canonical_mapping, 1.0] @ complete_ridge,
                }

                key = ''.join('1' if query['observation']['values'][modality] is not None else '0' for modality in MODALITIES)
                predictions["mask_specific_ridge"] = np.r_[cue, 1.0] @ mask_ridge[key] if key in mask_ridge else np.r_[cue, 1.0] @ identifying_ridge

                scores = stored_complete @ cue
                rank = int(np.argsort(-scores, kind='stable')[0])
                predictions["masked_nearest_neighbor"] = payload[rank]
                predictions["exact_kernel_ridge"] = kernel_values[query_index]

                # Independent bank-free confidence: perturb the cue and measure prediction consistency.
                perturbed = cue.copy()
                if perturbed.size:
                    perturbed[np.random.RandomState(seed + query_index).choice(perturbed.size, size=min(3, perturbed.size), replace=False)] *= -1.0
                perturb_prediction = np.r_[perturbed, 1.0] @ complete_ridge
                confidence = _bank_free_confidence(np.r_[cue, 1.0] @ complete_ridge, perturb_prediction)
                bank_free_confidence.append(confidence)
                accepted = bool(confidence >= bank_free_threshold)

                for decoder, prediction in predictions.items():
                    record = decoder_output[decoder][cohort]
                    correct = False
                    if target is not None:
                        decomposition = _decomposition(
                            np.r_[stored_complete[target], 1.0] @ complete_ridge,
                            prediction,
                            payload[target],
                        )
                        record["nres"].append(decomposition["total_nre"])
                        record["cosines"].append(_cosine(prediction, payload[target]))
                        # Recall is candidate retrieval evidence, not direct reconstruction correctness.
                        if decoder in ("masked_nearest_neighbor", "exact_kernel_ridge"):
                            record["recall"].append(float(rank == target))
                        record["decomposition"].append(decomposition)
                        correct = bool(decomposition["total_nre"] < 0.20)
                    record["accepted"].append(float(accepted))
                    record["correct"].append(bool(correct))

                complete_nre = _nre(predictions["complete_ridge"], payload[target]) if target is not None else None
                risk_rows.append({"target": target, "accepted": accepted, "correct": bool(complete_nre is not None and complete_nre < 0.20)})

            exposure_output = {}
            persistent_bytes = int(stored_complete.nbytes + complete_ridge.nbytes + rff_weights.nbytes + relu_weights.nbytes + identifying_ridge.nbytes + canonical_mapping.nbytes)
            serialization_path = ROOT / "outputs" / "iteration020d_bank_free_memory" / f"bank_free_seed_{seed}_load_{load}_dim_{dimension}_exp_{exposure}.pkl"
            serial = _serialize_weight_only_model(serialization_path, {
                "complete_weights": complete_ridge,
                "identifying_weights": identifying_ridge,
                "rff_weights": rff_weights,
                "relu_weights": relu_weights,
                "canonical_weights": canonical_mapping,
            })

            for decoder in WEIGHT_ONLY_DECODERS + BANK_DECODERS:
                cohort_output = {}
                for cohort in COHORTS:
                    values = decoder_output[decoder][cohort]
                    cohort_output[cohort] = {
                        "query_count": len(queries[cohort]),
                        "mean_nre": float(np.mean(values["nres"])) if values["nres"] else None,
                        "mean_cosine": float(np.mean(values["cosines"])) if values["cosines"] else None,
                        "identifying_recall_at_1": float(np.mean(values["recall"])) if values["recall"] else None,
                        "accepted_rate": float(np.mean(values["accepted"])) if values["accepted"] else 0.0,
                        "accepted_correct_rate": float(np.mean([int(a and c) for a, c in zip(values["accepted"], values["correct"])])) if values["correct"] else 0.0,
                        "mean_storage_nre": float(np.mean([item["storage_nre"] for item in values["decomposition"]])) if values["decomposition"] else None,
                        "mean_cue_mismatch_nre": float(np.mean([item["cue_mismatch_nre"] for item in values["decomposition"]])) if values["decomposition"] else None,
                        "mean_total_nre": float(np.mean([item["total_nre"] for item in values["decomposition"]])) if values["decomposition"] else None,
                        "mean_identity_residual_norm": float(np.mean([item["identity_residual_norm"] for item in values["decomposition"]])) if values["decomposition"] else None,
                    }
                exposure_output[decoder] = cohort_output

            risk = _risk_metrics(risk_rows)
            representation_output["exposure_results"][str(exposure)] = exposure_output
            representation_output["exposure_results"][str(exposure)]["bank_free_confidence"] = {
                "mean": float(np.mean(bank_free_confidence)), "threshold": bank_free_threshold, "risk": risk,
                "serialization": serial,
            }
            representation_output["persistent_model_bytes"] = max(representation_output["persistent_model_bytes"], persistent_bytes)

        output["representations"][representation] = representation_output

    output["elapsed_seconds"] = float(time.perf_counter() - started)
    output["process_peak_rss_bytes"] = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)
    return output


def _render(summary: Mapping[str, object]) -> str:
    lines = ["# NEURO-RAG Iteration 020D run summary", "", f"Run: `{summary['run_id']}`", "", "Recurrence scale is 0.0. MIRP is disabled.", "", "## Bank-free clean identifying partial NRE"]
    lines.append("| Key | Representation | 16-view complete ridge | 16-view random Fourier | 16-view random ReLU | 16-view exact kernel |")
    lines.append("|---|---|---:|---:|---:|---:|")
    for key, representations in summary["aggregate"].items():
        for representation in REPRESENTATIONS:
            decoders = representations[representation]
            def nre(decoder: str) -> float:
                return decoders[decoder]["16"]["nre_mean"]
            lines.append(f"| {key} | {representation} | {nre('complete_ridge'):.4f} | {nre('random_fourier_ridge'):.4f} | {nre('random_relu_ridge'):.4f} | {nre('exact_kernel_ridge'):.4f} |")
    lines.extend(["", "## Scope", "", "Kernel and nearest-neighbor entries retain episode banks. The other entries are serialized weight-only inference controls."])
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/iteration020d_bank_free_memory.example.json")
    parser.add_argument("--profile", choices=("smoke", "confirmatory", "full"), default="smoke")
    parser.add_argument("--output-root", default="outputs/iteration020d_bank_free_memory")
    args = parser.parse_args()
    config = json.loads((ROOT / args.config).read_text(encoding="utf-8"))
    profile = config["profiles"][args.profile]

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = ROOT / args.output_root / stamp
    run_dir.mkdir(parents=True, exist_ok=True)

    records = []
    combinations = [(seed, dev_seed, load, dimension) for seed, dev_seed in zip(profile["evaluation_seeds"], profile["development_seeds"]) for load in profile["loads"] for dimension in profile["dimensions"]]
    for seed, dev_seed, load, dimension in combinations:
        record = _run_seed(seed, dev_seed, load, dimension, profile["corruption_intensity"])
        records.append(record)
        _json_write(run_dir / f"seed_{seed}_load_{load}_dim_{dimension}.json", record)

    summary = {"run_id": f"iteration020d-{args.profile}-{stamp}", "profile": args.profile,
               "recurrence_scale": 0.0, "mirp_enabled": False,
               "aggregate": _aggregate(records),
               "records": [str(run_dir / f"seed_{seed}_load_{load}_dim_{dimension}.json") for seed, dev_seed, load, dimension in combinations]}
    _json_write(run_dir / "summary.json", summary)
    (run_dir / "summary.md").write_text(_render(summary), encoding="utf-8")
    print(run_dir / "summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
