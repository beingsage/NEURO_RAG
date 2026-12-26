from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import statistics
import time
import tracemalloc

import numpy as np

from .baselines import (
    batch_ridge_fit,
    exact_lookup,
    kernel_ridge_fit,
    kernel_ridge_predict,
    modern_hopfield_scores,
    sequential_rls_fit,
)
from neuro_rag_v3.config import V3Config
from neuro_rag_v3.hippocampus.ca1 import ACQUISITION_METHODS, CA1Readout
from neuro_rag_v3.learning.associative import normalized_error
from neuro_rag_v3.learning.representation import effective_rank
from neuro_rag_v3.memory import NeuroRAGMemory, RecallResult
from neuro_rag_v3.observation.schema import MultimodalObservation
from neuro_rag_v3.serialization import save_memory
from neuro_rag_v3.verification.decision import DecisionRule, RecallDecision

PROTOCOL_VERSION = "v3-synthetic-16"


def _compare_ca1_acquisition(
    states: list[np.ndarray],
    payloads: list[np.ndarray],
    *,
    input_dim: int,
    regularization: float,
    block_size: int,
) -> tuple[dict[str, CA1Readout], dict[str, dict[str, float | int]]]:
    """Compare strictly sequential typed-head acquisition on one fixed CA3 stream."""
    models: dict[str, CA1Readout] = {}
    measurements: dict[str, dict[str, float | int]] = {}
    for method in ACQUISITION_METHODS:
        model = CA1Readout(
            input_dim,
            {"episodic": int(payloads[0].size)},
            acquisition=method,
            regularization=regularization,
            block_size=block_size,
        )
        immediate_errors: list[float] = []
        backward_interference: list[float] = []
        started = time.perf_counter()
        for index, (state, payload) in enumerate(zip(states, payloads)):
            previous_errors = [
                normalized_error(model.predict(old_state)["episodic"], old_payload)
                for old_state, old_payload in zip(states[:index], payloads[:index])
            ]
            model.train(state, {"episodic": payload})
            immediate_errors.append(
                normalized_error(model.predict(state)["episodic"], payload)
            )
            if previous_errors:
                updated_errors = [
                    normalized_error(model.predict(old_state)["episodic"], old_payload)
                    for old_state, old_payload in zip(states[:index], payloads[:index])
                ]
                backward_interference.extend(
                    max(0.0, after - before)
                    for before, after in zip(previous_errors, updated_errors)
                )
        elapsed = time.perf_counter() - started
        final_errors = [
            normalized_error(model.predict(state)["episodic"], payload)
            for state, payload in zip(states, payloads)
        ]
        models[method] = model
        measurements[method] = {
            "immediate_acquisition_nre": float(np.mean(immediate_errors)),
            "final_retention_nre": float(np.mean(final_errors)),
            "backward_interference_nre": (
                float(np.mean(backward_interference)) if backward_interference else 0.0
            ),
            "persistent_bytes": model.persistent_bytes,
            "acquisition_seconds": elapsed,
            "synaptic_update_count": model.update_count,
        }
    return models, measurements


def _verification_confidence(result: RecallResult, rule: DecisionRule) -> float:
    decision = result.decision
    margins = (
        decision.observation_reliability - rule.minimum_reliability,
        decision.association_support - rule.minimum_support,
        rule.maximum_ambiguity - decision.ambiguity,
        decision.evidence_consistency - rule.minimum_consistency,
        (rule.maximum_uncertainty - decision.reconstruction_uncertainty)
        / (1.0 + rule.maximum_uncertainty),
    )
    return float(min(margins))


def _verification_signal_scores(result: RecallResult) -> dict[str, float]:
    return {
        "evidence_compatibility": float(result.evidence_consistency),
        "memory_familiarity": float(result.association_support),
        "conditional_ambiguity": float(1.0 - result.ambiguity),
        "predicted_reconstruction_risk": float(-result.reconstruction_uncertainty),
        "observation_reliability": float(result.decision.observation_reliability),
    }


def _binary_ranking_metrics(
    positive_scores: list[float],
    negative_scores: list[float],
) -> dict[str, float | None]:
    if not positive_scores or not negative_scores:
        return {"auroc": None, "auprc": None}
    positive = np.asarray(positive_scores, dtype=np.float64)
    negative = np.asarray(negative_scores, dtype=np.float64)
    comparisons = positive[:, None] - negative[None, :]
    auroc = float(
        (np.count_nonzero(comparisons > 0.0) + 0.5 * np.count_nonzero(comparisons == 0.0))
        / comparisons.size
    )
    scores = np.concatenate((positive, negative))
    labels = np.concatenate((np.ones(len(positive)), np.zeros(len(negative))))
    order = np.argsort(-scores, kind="stable")
    sorted_scores = scores[order]
    sorted_labels = labels[order]
    true_positives = 0
    false_positives = 0
    previous_recall = 0.0
    auprc = 0.0
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and sorted_scores[end] == sorted_scores[start]:
            end += 1
        true_positives += int(np.sum(sorted_labels[start:end]))
        false_positives += (end - start) - int(np.sum(sorted_labels[start:end]))
        recall = true_positives / len(positive)
        precision = true_positives / max(true_positives + false_positives, 1)
        auprc += (recall - previous_recall) * precision
        previous_recall = recall
        start = end
    return {"auroc": auroc, "auprc": float(auprc)}


def _risk_coverage_curve(
    positive_scores: list[float],
    positive_errors: list[float],
    negative_scores: dict[str, list[float]],
) -> list[dict[str, float | int | None]]:
    if not positive_scores:
        return []
    scores = np.asarray(positive_scores, dtype=np.float64)
    errors = np.asarray(positive_errors, dtype=np.float64)
    points: list[dict[str, float | int | None]] = [{
        "threshold": None,
        "coverage": 0.0,
        "accepted_payload_nre": None,
        **{f"false_acceptance_{name}": 0.0 for name in negative_scores},
    }]
    for threshold in sorted(set(scores), reverse=True):
        accepted = scores >= threshold
        point: dict[str, float | int | None] = {
            "threshold": float(threshold),
            "coverage": float(np.mean(accepted)),
            "accepted_payload_nre": float(np.mean(errors[accepted])),
        }
        for name, values in negative_scores.items():
            point[f"false_acceptance_{name}"] = (
                float(np.mean(np.asarray(values) >= threshold)) if values else None
            )
        points.append(point)
    return points


def _observation(
    row: dict[str, np.ndarray | None],
    *,
    omit: str | None = None,
    include_context: bool = True,
) -> MultimodalObservation:
    if omit not in {None, "sql", "graph", "text"}:
        raise ValueError("omit must name a modality or be None")
    return MultimodalObservation(
        {
            name: None if name == omit else row[name]
            for name in ("sql", "graph", "text")
        },
        context=row.get("context") if include_context else None,
    )


def _corrupt(observation: MultimodalObservation, rng: np.random.Generator, rate: float) -> MultimodalObservation:
    values: dict[str, np.ndarray | None] = {}
    for name, vector in observation.values.items():
        if vector is None:
            values[name] = None
            continue
        altered = vector.copy()
        count = int(round(rate * altered.size))
        if count:
            altered[rng.choice(altered.size, count, replace=False)] *= -1.0
        values[name] = altered
    context = None if observation.context is None else observation.context.copy()
    if context is not None:
        count = int(round(rate * context.size))
        if count:
            context[rng.choice(context.size, count, replace=False)] *= -1.0
    return MultimodalObservation(
        values,
        observation.reliability,
        context,
        observation.context_reliability,
    )


def _cosine(left: np.ndarray, right: np.ndarray) -> float:
    denominator = np.linalg.norm(left) * np.linalg.norm(right)
    return 0.0 if denominator <= 1e-12 else float(left @ right / denominator)


def _support_overlap(left: np.ndarray, right: np.ndarray) -> float:
    left_active = np.asarray(left) != 0.0
    right_active = np.asarray(right) != 0.0
    union = int(np.count_nonzero(left_active | right_active))
    return (
        float(np.count_nonzero(left_active & right_active) / union)
        if union
        else 1.0
    )


def _nearest_margin(query: np.ndarray, references: np.ndarray, target: int) -> tuple[float, int]:
    similarities = np.asarray([_cosine(query, ref) for ref in references])
    competitors = np.delete(similarities, target)
    margin = float(similarities[target] - np.max(competitors)) if competitors.size else 1.0
    return margin, int(np.argmax(similarities))


def _membership_audit(
    query: MultimodalObservation,
    references: list[MultimodalObservation],
) -> list[int]:
    """Scoring-only compatibility audit; candidate identities never enter recall."""
    matches: list[int] = []
    for index, reference in enumerate(references):
        compatible = True
        for name in ("sql", "graph", "text"):
            value = query.values[name]
            if value is not None and not np.array_equal(value, reference.values[name]):
                compatible = False
                break
        if compatible and query.context is not None:
            compatible = (
                reference.context is not None
                and np.array_equal(query.context, reference.context)
            )
        if compatible:
            matches.append(index)
    return matches


def _corruption_compatible_count(
    query: MultimodalObservation,
    references: list[MultimodalObservation],
    flip_probability: float,
    log_tolerance: float = 2.0,
) -> int:
    """Count candidates compatible with the fixed-count sign-flip generator."""
    return len(_corruption_compatible_indices(query, references, flip_probability))


def _corruption_compatible_indices(
    query: MultimodalObservation,
    references: list[MultimodalObservation],
    flip_probability: float,
) -> list[int]:
    return [
        index
        for index, reference in enumerate(references)
        if _corruption_channel_compatible(query, reference, flip_probability)
    ]


def _corruption_channel_compatible(
    query: MultimodalObservation,
    reference: MultimodalObservation,
    flip_probability: float,
) -> bool:
    def compatible(observed: np.ndarray, clean: np.ndarray) -> bool:
        if observed.shape != clean.shape:
            return False
        flips = int(round(flip_probability * clean.size))
        changed = observed != clean
        return bool(
            np.all((observed == clean) | (observed == -clean))
            and np.count_nonzero(changed) == flips
        )

    for modality in ("sql", "graph", "text"):
        observed = query.values[modality]
        clean = reference.values[modality]
        if observed is not None and (clean is None or not compatible(observed, clean)):
            return False
    if query.context is not None:
        if reference.context is None or not compatible(query.context, reference.context):
            return False
    return True


def _hamming_prediction(query: MultimodalObservation, references: list[MultimodalObservation]) -> int:
    distances = []
    for reference in references:
        distance = 0
        width = 0
        for name in ("sql", "graph", "text"):
            observed = query.values[name]
            candidate = reference.values[name]
            if observed is None:
                continue
            distance += int(np.count_nonzero(np.sign(observed) != np.sign(candidate)))
            width += observed.size
        if query.context is not None and reference.context is not None:
            distance += int(np.count_nonzero(np.sign(query.context) != np.sign(reference.context)))
            width += query.context.size
        distances.append(distance / max(width, 1))
    return int(np.argmin(distances))


def _corruption_oracle_prediction(
    query: MultimodalObservation,
    references: list[MultimodalObservation],
    flip_probability: float,
) -> int:
    """Declared fixed-count sign-flip likelihood, including observable context."""
    compatible = _corruption_compatible_indices(query, references, flip_probability)
    if not compatible:
        return -1
    return compatible[0] if len(compatible) == 1 else -1


def _development_view_groups(
    memory: NeuroRAGMemory,
    *,
    seed: int,
    count: int,
    corruption: float,
) -> tuple[list[np.ndarray], list[np.ndarray], dict[str, object]]:
    rng = np.random.default_rng(seed)
    rows = [
        {name: rng.normal(size=memory.ec.dimensions[name]) for name in ("sql", "graph", "text")}
        for _ in range(count)
    ]
    for index in range(1, count):
        rows[index]["context"] = rows[index - 1]["text"].copy()
    rows[0]["context"] = None
    full = [_observation(row) for row in rows]
    groups: list[np.ndarray] = []
    for index, row in enumerate(rows):
        views: list[np.ndarray] = []
        clean = _observation(row)
        views.append(memory.ec.encode(clean).vector)
        for omitted in ("sql", "graph", "text"):
            partial = _observation(row, omit=omitted)
            if len(_membership_audit(partial, full)) == 1:
                views.append(memory.ec.encode(partial).vector)
        corrupted = _corrupt(clean, rng, corruption)
        views.append(memory.ec.encode(corrupted).vector)
        partial_noisy = _corrupt(_observation(row, omit=("sql", "graph", "text")[index % 3]), rng, corruption)
        if len(_membership_audit(partial_noisy, full)) == 1:
            views.append(memory.ec.encode(partial_noisy).vector)
        if len(views) >= 2:
            groups.append(np.stack(views))
    return groups[:count], [memory.ec.encode(observation).vector for observation in full], {
        "episode_count": count,
        "identifying_view_groups": len(groups),
        "view_count_mean": float(np.mean([len(group) for group in groups])) if groups else 0.0,
    }


def _dg_representation_metrics(
    memory: NeuroRAGMemory,
    groups: list[np.ndarray],
    *,
    spiking: bool = False,
) -> dict[str, float | int]:
    encode = memory.dg.spiking_encode if spiking else memory.dg.encode
    group_codes = [
        np.stack([encode(view, update_usage=False) for view in group])
        for group in groups
    ]
    within = [
        float(codes[i] @ codes[j])
        for codes in group_codes
        for i in range(len(codes))
        for j in range(i)
    ]
    representatives = [codes[0] for codes in group_codes]
    between = [
        float(representatives[i] @ representatives[j])
        for i in range(len(representatives))
        for j in range(i)
    ]
    clean_corrupt = [
        float(codes[0] @ codes[-1])
        for codes in group_codes
        if len(codes) >= 2
    ]
    all_codes = np.stack([code for codes in group_codes for code in codes])
    active = np.sum(all_codes > 0.0, axis=0)
    gram = np.stack(representatives) @ np.stack(representatives).T
    collisions = sum(
        np.array_equal(np.flatnonzero(representatives[left]), np.flatnonzero(representatives[right]))
        for left in range(len(representatives))
        for right in range(left)
    )
    corrupted_ranking = [
        float(int(np.argmax(np.asarray(representatives) @ codes[-1]) == index))
        for index, codes in enumerate(group_codes)
        if len(codes) >= 2
    ]
    return {
        "effective_rank": effective_rank(all_codes),
        "activity_utilization": float(np.mean(active > 0)),
        "same_episode_alignment": float(np.mean(within)) if within else 0.0,
        "different_episode_similarity": float(np.mean(between)) if between else 0.0,
        "corruption_robustness": float(np.mean(clean_corrupt)) if clean_corrupt else 0.0,
        "corrupted_cue_recall_at_1": (
            float(np.mean(corrupted_ranking)) if corrupted_ranking else 0.0
        ),
        "collision_frequency": collisions / max(len(representatives), 1),
        "gram_condition_number": float(np.linalg.cond(gram + 1e-10 * np.eye(len(gram)))),
    }


def _dg_payload_reconstruction_nre(
    memory: NeuroRAGMemory,
    groups: list[np.ndarray],
    *,
    seed: int,
) -> float:
    """Measure held-out complete-cue payload reconstruction after sequential writes."""
    rng = np.random.default_rng(seed)
    readout = CA1Readout(
        memory.config.ca3_dim,
        {"episodic": dict(memory.config.payload_dims)["episodic"]},
        acquisition="rls_full",
        regularization=memory.config.ca1_regularization,
        block_size=memory.config.ca1_block_size,
    )
    states = [
        memory.ca3.feedforward(memory.dg.encode(group[0], update_usage=False))
        for group in groups
    ]
    payloads = [rng.normal(size=readout.output_dims["episodic"]) for _ in groups]
    for state, payload in zip(states, payloads):
        readout.train(state, {"episodic": payload})
    return float(np.mean([
        normalized_error(readout.predict(state)["episodic"], payload)
        for state, payload in zip(states, payloads)
    ]))


def _train_dg_on_development(
    memory: NeuroRAGMemory,
    *,
    seed: int,
    corruption: float,
    spiking: bool = False,
) -> dict[str, object]:
    train_groups, _train_features, train_meta = _development_view_groups(
        memory, seed=seed, count=32, corruption=corruption
    )
    validation_groups, _validation_features, validation_meta = _development_view_groups(
        memory, seed=seed + 1, count=16, corruption=corruption
    )
    heldout_groups, _heldout_features, heldout_meta = _development_view_groups(
        memory, seed=seed + 2, count=16, corruption=corruption
    )
    if len(train_groups) < 2 or len(validation_groups) < 2:
        raise RuntimeError("development stream did not yield enough identifying view groups")
    initial = memory.dg
    candidate_results = []
    for learning_rate in (0.002, 0.01, 0.03):
        candidate = NeuroRAGMemory(memory.config)
        candidate.dg.weights[...] = initial.weights
        candidate.calibrate_dg(train_groups, learning_rate=learning_rate)
        metrics = _dg_representation_metrics(candidate, validation_groups)
        metrics["learning_rate"] = learning_rate
        metrics["selection_score"] = (
            float(metrics["same_episode_alignment"])
            - float(metrics["different_episode_similarity"])
            + 0.25 * float(metrics["corruption_robustness"])
            + 0.1 * float(metrics["activity_utilization"])
        )
        candidate_results.append((metrics["selection_score"], candidate, metrics))
    _score, selected, selected_metrics = max(candidate_results, key=lambda row: row[0])
    random_metrics = _dg_representation_metrics(memory, heldout_groups)
    trained_metrics = _dg_representation_metrics(selected, heldout_groups)
    random_payload_nre = _dg_payload_reconstruction_nre(
        memory, heldout_groups, seed=seed + 3
    )
    trained_payload_nre = _dg_payload_reconstruction_nre(
        selected, heldout_groups, seed=seed + 3
    )
    representation_gates = {
        "same_episode_alignment": (
            trained_metrics["same_episode_alignment"]
            > random_metrics["same_episode_alignment"]
        ),
        "different_episode_separation": (
            trained_metrics["different_episode_similarity"]
            < random_metrics["different_episode_similarity"]
        ),
        "corruption_robustness": (
            trained_metrics["corruption_robustness"]
            > random_metrics["corruption_robustness"]
        ),
        "corrupted_cue_ranking": (
            trained_metrics["corrupted_cue_recall_at_1"]
            > random_metrics["corrupted_cue_recall_at_1"]
        ),
        "effective_rank": trained_metrics["effective_rank"] >= random_metrics["effective_rank"],
        "activity_utilization": (
            trained_metrics["activity_utilization"]
            >= random_metrics["activity_utilization"]
        ),
        "payload_reconstruction": trained_payload_nre < random_payload_nre,
    }
    retained_trained_encoder = all(representation_gates.values())
    if retained_trained_encoder:
        memory.dg.weights[...] = selected.dg.weights
        memory.dg.usage[...] = selected.dg.usage
        memory.dg.homeostatic_bias[...] = selected.dg.homeostatic_bias
        memory.dg.learning_steps = selected.dg.learning_steps
    memory.dg_frozen = True
    evaluation_metrics = _dg_representation_metrics(
        memory, validation_groups, spiking=spiking
    )
    return {
        "training": train_meta,
        "validation": validation_meta,
        "selected": selected_metrics,
        "selected_evaluation_mode_metrics": evaluation_metrics,
        "candidate_metrics": [item[2] for item in candidate_results],
        "frozen_random_heldout_metrics": random_metrics,
        "trained_heldout_metrics": trained_metrics,
        "heldout_payload_nre": {
            "frozen_random": random_payload_nre,
            "trained": trained_payload_nre,
        },
        "heldout_gates": representation_gates,
        "retained_trained_encoder": retained_trained_encoder,
        "heldout": heldout_meta,
        "frozen_before_evaluation_acquisition": True,
        "training_examples": sum(len(group) for group in train_groups),
    }


def _tune_ca1_learning_rate(
    memory: NeuroRAGMemory,
    *,
    seed: int,
    corruption: float,
    spiking: bool,
) -> dict[str, object]:
    rng = np.random.default_rng(seed)
    count = 24
    rows = [
        {name: rng.normal(size=memory.ec.dimensions[name]) for name in ("sql", "graph", "text")}
        for _ in range(count)
    ]
    for index in range(1, count):
        rows[index]["context"] = rows[index - 1]["text"].copy()
    rows[0]["context"] = None
    payloads = [rng.normal(size=dict(memory.config.payload_dims)["episodic"]) for _ in rows]
    observations = [_observation(row) for row in rows]
    development_queries: list[tuple[MultimodalObservation, MultimodalObservation]] = []
    for index, row in enumerate(rows):
        partial = _observation(row, omit=("sql", "graph", "text")[index % 3])
        development_queries.append((partial, _corrupt(partial, rng, corruption)))
    scores = []
    for learning_rate in (0.1, 0.25, 0.5, 1.0):
        candidate_config = replace(memory.config, learning_rate=learning_rate)
        candidate = NeuroRAGMemory(candidate_config)
        candidate.dg.weights[...] = memory.dg.weights
        candidate.dg.homeostatic_bias[...] = memory.dg.homeostatic_bias
        acquisition_errors = []
        for observation, payload in zip(observations, payloads):
            stored = candidate.encode_episode(
                observation, {"episodic": payload}, spiking=spiking
            )
            acquisition_errors.append(normalized_error(
                candidate.ca1.predict(stored)["payload/episodic"], payload
            ))
        acquisition_nre = float(np.mean(acquisition_errors))
        errors = {"complete": [], "partial": [], "corrupted": []}
        for index, (partial, noisy) in enumerate(development_queries):
            if len(_membership_audit(partial, observations)) != 1:
                continue
            for cohort, query in (
                ("complete", observations[index]),
                ("partial", partial),
                ("corrupted", noisy),
            ):
                predicted = candidate.ca1.predict(
                    candidate._encode(query, spiking=spiking)[2]
                )["payload/episodic"]
                errors[cohort].append(normalized_error(predicted, payloads[index]))
        cohort_errors = {
            cohort: float(np.mean(values)) if values else 0.0
            for cohort, values in errors.items()
        }
        scores.append({
            "learning_rate": learning_rate,
            "acquisition_nre": acquisition_nre,
            "development_nre": float(np.mean(list(cohort_errors.values()))),
            **{f"{cohort}_nre": value for cohort, value in cohort_errors.items()},
        })
    acquisition_feasible = [
        score for score in scores if score["acquisition_nre"] <= 0.20
    ]
    selected = min(
        acquisition_feasible or scores,
        key=lambda value: value["development_nre"],
    )
    selected = {
        **selected,
        "acquisition_gate_met": bool(acquisition_feasible),
    }
    memory.config = replace(memory.config, learning_rate=float(selected["learning_rate"]))
    memory.ca1.learning_rate = float(selected["learning_rate"])
    return {"candidates": scores, "selected": selected}


def _calibrate_verifier(
    memory: NeuroRAGMemory,
    *,
    seed: int,
    corruption: float,
    spiking: bool,
) -> dict[str, object]:
    """Calibrate triage thresholds on an independently acquired memory instance."""
    rng = np.random.default_rng(seed)
    count = 24
    rows = [
        {name: rng.normal(size=memory.ec.dimensions[name]) for name in ("sql", "graph", "text")}
        for _ in range(count)
    ]
    rows[2]["sql"] = rows[1]["sql"].copy()
    rows[2]["graph"] = rows[1]["graph"].copy()
    for index in range(1, count):
        rows[index]["context"] = rows[index - 1]["text"].copy()
    rows[0]["context"] = None
    observations = [_observation(row) for row in rows]
    payloads = [
        rng.normal(size=dict(memory.config.payload_dims)["episodic"])
        for _ in range(count)
    ]
    calibration_memory = NeuroRAGMemory(memory.config)
    calibration_memory.dg.weights[...] = memory.dg.weights
    calibration_memory.dg.homeostatic_bias[...] = memory.dg.homeostatic_bias
    calibration_memory.dg.usage[...] = memory.dg.usage
    calibration_memory.dg_frozen = True
    for observation, payload in zip(observations, payloads):
        calibration_memory.encode_episode(
            observation, {"episodic": payload}, spiking=spiking
        )

    positive_queries: list[tuple[MultimodalObservation, int]] = []
    for index, row in enumerate(rows):
        candidates = (
            _observation(row),
            _observation(row, omit="graph"),
            _observation(row, omit="sql"),
            _corrupt(_observation(row), rng, corruption),
        )
        for query in candidates:
            compatible = (
                _corruption_compatible_indices(query, observations, corruption)
                if query is candidates[3]
                else _membership_audit(query, observations)
            )
            if compatible == [index]:
                positive_queries.append((query, index))
        contextual = MultimodalObservation(
            {"sql": row["sql"], "graph": row["graph"], "text": None},
            context=row["context"],
        )
        without_context = MultimodalObservation(
            {"sql": row["sql"], "graph": row["graph"], "text": None}
        )
        if (
            len(_membership_audit(without_context, observations)) > 1
            and _membership_audit(contextual, observations) == [index]
        ):
            positive_queries.append((contextual, index))

    negative_queries: list[MultimodalObservation] = []
    for index in range(count):
        source = rows[index]
        random_row = {
            name: rng.normal(size=memory.ec.dimensions[name])
            for name in ("sql", "graph", "text")
        }
        random_row["context"] = source["context"]
        complete = _observation(random_row)
        negative_queries.extend((
            complete,
            _corrupt(complete, rng, corruption),
            _observation(random_row, omit="graph"),
            _observation(random_row, omit="sql"),
            MultimodalObservation({
                "sql": source["sql"],
                "graph": None,
                "text": rows[(index + 1) % count]["text"],
            }, context=source["context"]),
        ))
        near = {name: source[name].copy() for name in ("sql", "graph", "text")}
        for name in near:
            near[name] += rng.normal(scale=0.01, size=near[name].size)
        negative_queries.append(_observation({**near, "context": source["context"]}))
    negative_queries.append(MultimodalObservation({
        "sql": rows[1]["sql"],
        "graph": rows[1]["graph"],
        "text": None,
    }))

    def collect(
        queries: list[tuple[MultimodalObservation, int]] | list[MultimodalObservation],
        *,
        positive: bool,
    ) -> tuple[np.ndarray, list[float]]:
        signals = []
        errors = []
        for item in queries:
            query, target_index = item if positive else (item, -1)
            result = calibration_memory.retrieve(query, spiking=spiking)
            decision = result.decision
            signals.append((
                decision.observation_reliability,
                decision.association_support,
                decision.ambiguity,
                decision.evidence_consistency,
                decision.reconstruction_uncertainty,
            ))
            if positive:
                errors.append(normalized_error(
                    result.payloads["episodic"], payloads[target_index]
                ))
        return np.asarray(signals), errors

    positive_signals, positive_errors = collect(positive_queries, positive=True)
    negative_signals, _ = collect(negative_queries, positive=False)
    if not len(positive_signals) or not len(negative_signals):
        raise RuntimeError("verifier calibration requires positive and negative development queries")

    def quantiles(values: np.ndarray, levels: tuple[float, ...]) -> list[float]:
        return sorted(set(float(np.quantile(values, level)) for level in levels))

    support_thresholds = quantiles(
        np.concatenate((positive_signals[:, 1], negative_signals[:, 1])),
        (0.0, 0.5, 0.75, 0.9, 1.0),
    )
    consistency_thresholds = quantiles(
        np.concatenate((positive_signals[:, 3], negative_signals[:, 3])),
        (0.0, 0.5, 0.75, 0.9, 1.0),
    )
    ambiguity_thresholds = quantiles(
        np.concatenate((positive_signals[:, 2], negative_signals[:, 2])),
        (0.0, 0.5, 0.75, 0.9, 1.0),
    )
    uncertainty_thresholds = quantiles(
        np.concatenate((positive_signals[:, 4], negative_signals[:, 4])),
        (0.0, 0.5, 0.75, 0.9, 1.0),
    )
    best: tuple[float, float, float, float, float] | None = None
    best_score = -np.inf
    best_coverage = 0.0
    best_false_acceptance = 1.0
    for support in support_thresholds:
        for consistency in consistency_thresholds:
            for ambiguity in ambiguity_thresholds:
                for uncertainty in uncertainty_thresholds:
                    positive_accept = (
                        (positive_signals[:, 0] >= memory.config.reliability_threshold)
                        & (positive_signals[:, 1] >= support)
                        & (positive_signals[:, 2] <= ambiguity)
                        & (positive_signals[:, 3] >= consistency)
                        & (positive_signals[:, 4] <= uncertainty)
                    )
                    negative_accept = (
                        (negative_signals[:, 0] >= memory.config.reliability_threshold)
                        & (negative_signals[:, 1] >= support)
                        & (negative_signals[:, 2] <= ambiguity)
                        & (negative_signals[:, 3] >= consistency)
                        & (negative_signals[:, 4] <= uncertainty)
                    )
                    coverage = float(np.mean(positive_accept))
                    false_acceptance = float(np.mean(negative_accept))
                    if false_acceptance > 0.05 or coverage <= 0.0:
                        continue
                    accepted_errors = np.asarray(positive_errors)[positive_accept]
                    reconstruction_score = coverage * float(np.exp(-np.mean(accepted_errors)))
                    if reconstruction_score > best_score:
                        best_score = reconstruction_score
                        best = (support, consistency, ambiguity, uncertainty, coverage)
                        best_coverage = coverage
                        best_false_acceptance = false_acceptance
    if best is None:
        # Retain the best non-reject-all operating point; report the failed
        # false-acceptance constraint instead of calibrating to rejection.
        candidates = []
        for support in support_thresholds:
            positive_accept = positive_signals[:, 1] >= support
            negative_accept = negative_signals[:, 1] >= support
            coverage = float(np.mean(positive_accept))
            if coverage > 0.0:
                candidates.append((
                    -float(np.mean(negative_accept)),
                    coverage,
                    support,
                ))
        if not candidates:
            raise RuntimeError("verifier calibration found no non-reject-all operating point")
        _negative_rate, best_coverage, support = max(candidates)
        best_false_acceptance = -_negative_rate
        best = (
            support,
            memory.decision_rule.minimum_consistency,
            memory.decision_rule.maximum_ambiguity,
            memory.decision_rule.maximum_uncertainty,
            best_coverage,
        )
        best_score = best_coverage * float(np.exp(-np.mean(positive_errors)))

    support, consistency, ambiguity, uncertainty, _ = best
    memory.decision_rule.minimum_support = support
    memory.decision_rule.minimum_consistency = consistency
    memory.decision_rule.maximum_ambiguity = ambiguity
    memory.decision_rule.maximum_uncertainty = uncertainty
    return {
        "calibration_instance_episodes": count,
        "positive_queries": len(positive_signals),
        "negative_queries": len(negative_signals),
        "minimum_support": support,
        "minimum_consistency": consistency,
        "maximum_ambiguity": ambiguity,
        "maximum_uncertainty": uncertainty,
        "identifying_coverage": best_coverage,
        "negative_false_acceptance": best_false_acceptance,
        "selective_reconstruction_score": best_score,
        "accepted_positive_mean_nre": float(np.mean(
            np.asarray(positive_errors)[
                (
                    (positive_signals[:, 0] >= memory.config.reliability_threshold)
                    & (positive_signals[:, 1] >= support)
                    & (positive_signals[:, 2] <= ambiguity)
                    & (positive_signals[:, 3] >= consistency)
                    & (positive_signals[:, 4] <= uncertainty)
                )
            ]
        )),
        "false_acceptance_target_met": best_false_acceptance <= 0.05,
        "coverage_target_met": best_coverage >= 0.90,
        "calibration_non_reject_all": best_coverage > 0.0,
        "independent_memory_instance": True,
        "independent_payloads": True,
    }


def _run_seed_previous_protocol(seed: int, *, spiking: bool, load: int, corruption: float) -> dict[str, object]:
    dims = 16
    payload_width = 8
    config = V3Config(
        sql_dim=dims,
        graph_dim=dims,
        text_dim=dims,
        dg_dim=64,
        dg_sparsity=0.125,
        ca3_dim=64,
        ca3_sparsity=0.125,
        payload_dims=(("episodic", payload_width),),
        seed=seed,
        enable_recurrence=False,
        learning_rate=1.0,
        ca1_acquisition="rls_full",
        ca1_regularization=1e-3,
        ca1_block_size=8,
        observation_sign_flip_probability=corruption,
        reliability_threshold=0.5,
        ambiguity_threshold=0.95,
    )
    rng = np.random.default_rng(seed * 104729 + 71)
    memory = NeuroRAGMemory(config)
    dg_development = _train_dg_on_development(
        memory, seed=seed + 100_000, corruption=corruption, spiking=spiking
    )
    ca1_development = _tune_ca1_learning_rate(
        memory, seed=seed + 200_000, corruption=corruption, spiking=spiking
    )
    verification_calibration = _calibrate_verifier(
        memory,
        seed=seed + 300_000,
        corruption=corruption,
        spiking=spiking,
    )
    rows = [
        {
            **{name: rng.normal(size=dims) for name in ("sql", "graph", "text")},
            "context": None,
        }
        for _ in range(load)
    ]
    if load >= 2:
        rows[2]["sql"] = rows[1]["sql"].copy()
        rows[2]["graph"] = rows[1]["graph"].copy()
    for index in range(1, load):
        rows[index]["context"] = rows[index - 1]["text"].copy()
    payloads = [rng.normal(size=payload_width) for _ in range(load)]
    stream_digest = hashlib.sha256()
    for row, payload in zip(rows, payloads):
        for name in ("sql", "graph", "text"):
            stream_digest.update(np.ascontiguousarray(row[name]).view(np.uint8))
        stream_digest.update(np.ascontiguousarray(payload).view(np.uint8))
    stream_sha256 = stream_digest.hexdigest()
    observations = [_observation(row) for row in rows]
    raw_reference_observations = observations
    references: list[np.ndarray] = []
    ec_keys: list[np.ndarray] = []
    write_seconds = 0.0
    for row, payload in zip(rows, payloads):
        observation = _observation(row)
        ec_keys.append(memory.ec.encode(observation).vector)
        started = time.perf_counter()
        memory.encode_episode(observation, {"episodic": payload}, spiking=spiking)
        write_seconds += time.perf_counter() - started
        references.append(memory._encode(observation, spiking=spiking)[2])
    gate = memory.ca3.validate_feedforward(np.eye(config.dg_dim))
    if not gate["passed"]:
        raise RuntimeError("paired recurrence intervention failed the CA3 feedforward gate")
    memory.ca3.enable_recurrence()
    memory.ca3.recurrence_enabled = False
    ec_matrix = np.stack(ec_keys)
    payload_matrix = np.stack(payloads)
    batch_weights = batch_ridge_fit(ec_matrix, payload_matrix)
    kernel_model = kernel_ridge_fit(ec_matrix, payload_matrix)
    kernel_class_model = kernel_ridge_fit(ec_matrix, one_hot := np.eye(load, dtype=np.float64))
    sequential_model = sequential_rls_fit(ec_matrix, payload_matrix)
    hopfield_targets = payload_matrix

    results: dict[str, list[float]] = {
        "complete_recall_at_1": [],
        "partial_recall_at_1": [],
        "unseen_mask_recall_at_1": [],
        "context_resolvable_recall_at_1": [],
        "corrupted_recall_at_1": [],
        "corruption_oracle_recall_at_1": [],
        "exact_lookup_complete_recall_at_1": [],
        "modern_hopfield_complete_recall_at_1": [],
        "kernel_ridge_complete_recall_at_1": [],
        "sparse_nonspiking_complete_recall_at_1": [],
        "batch_ridge_complete_payload_nre": [],
        "sequential_rls_complete_payload_nre": [],
        "kernel_ridge_complete_payload_nre": [],
        "modern_hopfield_complete_payload_nre": [],
        "complete_payload_nre": [],
        "partial_payload_nre": [],
        "unseen_mask_payload_nre": [],
        "corrupted_payload_nre": [],
        "complete_reconstruction_nre": [],
        "partial_reconstruction_nre": [],
        "unseen_mask_reconstruction_nre": [],
        "corrupted_reconstruction_nre": [],
        "hamming_complete_recall_at_1": [],
        "hamming_partial_recall_at_1": [],
        "hamming_unseen_mask_recall_at_1": [],
        "hamming_corrupted_recall_at_1": [],
        "recurrence_complete_recall_at_1": [],
        "recurrence_partial_recall_at_1": [],
        "recurrence_unseen_mask_recall_at_1": [],
        "recurrence_corrupted_recall_at_1": [],
    }
    identifying_decisions: list[float] = []
    accepted_identifying_nre: list[float] = []
    cohort_audit: dict[str, list[int]] = {
        "complete": [],
        "independent_corruption": [],
        "identifying_partial": [],
        "unseen_identifying_mask": [],
        "fundamentally_ambiguous": [],
        "context_resolvable": [],
        "valid_unstored": [],
        "near_duplicate_unstored": [],
        "conflicting": [],
    }
    unsupported_accepted = 0
    ambiguous_accepted = 0
    near_duplicate_accepted = 0
    conflicting_accepted = 0
    for index, row in enumerate(rows):
        clean = _observation(row)
        partial = _observation(row, omit="graph")
        unseen_mask = _observation(row, omit="sql")
        noisy = _corrupt(clean, rng, corruption)
        for cohort, query in (
            ("complete", clean),
            ("identifying_partial", partial),
            ("unseen_identifying_mask", unseen_mask),
        ):
            cohort_audit[cohort].append(len(_membership_audit(query, raw_reference_observations)))
            if cohort == "identifying_partial" and index in (1, 2):
                cohort_audit["identifying_partial"].pop()
            if cohort == "complete":
                matches = _membership_audit(query, raw_reference_observations)
                results["exact_lookup_complete_recall_at_1"].append(float(matches == [index]))
                query_ec = memory.ec.encode(query).vector
                hopfield_scores = modern_hopfield_scores(query_ec, ec_matrix)
                results["modern_hopfield_complete_recall_at_1"].append(
                    float(int(np.argmax(hopfield_scores)) == index)
                )
                kernel_one_hot = kernel_ridge_predict(kernel_class_model, query_ec[None, :])[0]
                results["kernel_ridge_complete_recall_at_1"].append(
                    float(int(np.argmax(kernel_one_hot)) == index)
                )
                sparse_code = memory.dg.encode(query_ec, update_usage=False)
                sparse_index = int(np.argmax([float(sparse_code @ memory.dg.encode(key, update_usage=False))
                                              for key in ec_matrix]))
                results["sparse_nonspiking_complete_recall_at_1"].append(float(sparse_index == index))
                results["batch_ridge_complete_payload_nre"].append(
                    normalized_error(batch_weights.T @ query_ec, payload_matrix[index])
                )
                results["sequential_rls_complete_payload_nre"].append(
                    normalized_error(sequential_model.predict(query_ec), payload_matrix[index])
                )
                results["kernel_ridge_complete_payload_nre"].append(
                    normalized_error(kernel_ridge_predict(kernel_model, query_ec[None, :])[0], payload_matrix[index])
                )
                results["modern_hopfield_complete_payload_nre"].append(
                    normalized_error(
                        np.exp(hopfield_scores - np.max(hopfield_scores)) @ hopfield_targets
                        / np.sum(np.exp(hopfield_scores - np.max(hopfield_scores))),
                        payload_matrix[index],
                    )
                )
        cohort_audit["independent_corruption"].append(
            _corruption_compatible_count(noisy, raw_reference_observations, corruption)
        )
        for cohort, query, query_index in (
            ("complete", clean, index),
            ("partial", partial, index),
            ("unseen_mask", unseen_mask, index),
            ("corrupted", noisy, index),
        ):
            if cohort == "partial" and index in (1, 2):
                continue
            memory.ca3.recurrence_enabled = False
            recalled = memory.retrieve(query, spiking=spiking)
            scores = np.asarray([_cosine(recalled.ca3_state, candidate) for candidate in references])
            results[f"{cohort}_recall_at_1"].append(float(int(np.argmax(scores)) == query_index))
            hamming_index = _hamming_prediction(query, raw_reference_observations)
            results[f"hamming_{cohort}_recall_at_1"].append(float(hamming_index == query_index))
            if cohort == "corrupted":
                oracle_index = _corruption_oracle_prediction(
                    query, raw_reference_observations, corruption
                )
                results["corruption_oracle_recall_at_1"].append(float(oracle_index == query_index))
            results[f"{cohort}_payload_nre"].append(
                normalized_error(recalled.payloads["episodic"], payloads[query_index])
            )
            if cohort != "partial" or index > 1:
                results[f"{cohort}_reconstruction_nre"].append(
                    float(np.mean([
                        normalized_error(recalled.reconstructions[name], row[name])
                        for name in ("sql", "graph", "text")
                    ]))
                )
            if cohort == "partial":
                identifying_decisions.append(float(recalled.decision.value == RecallDecision.RECALL))
            memory.ca3.recurrence_enabled = True
            completed = memory.retrieve(query, spiking=spiking)
            recurrent_scores = np.asarray([_cosine(completed.ca3_state, candidate) for candidate in references])
            results[f"recurrence_{cohort}_recall_at_1"].append(
                float(int(np.argmax(recurrent_scores)) == query_index)
            )
            memory.ca3.recurrence_enabled = False

    for cohort, query, target in (
        (
            "ambiguous",
            _observation(rows[1], omit="text", include_context=False),
            None,
        ),
        (
            "context_resolvable",
            _observation(rows[1], omit="text"),
            1,
        ),
    ):
        cohort_audit["fundamentally_ambiguous" if target is None else "context_resolvable"].append(
            len(_membership_audit(query, raw_reference_observations))
        )
        recalled = memory.retrieve(query, spiking=spiking)
        scores = np.asarray([_cosine(recalled.ca3_state, candidate) for candidate in references])
        accepted = recalled.decision.value == RecallDecision.RECALL
        if cohort == "ambiguous":
            ambiguous_accepted = int(accepted)
        else:
            results["context_resolvable_recall_at_1"].append(float(int(np.argmax(scores)) == target))
            identifying_decisions.append(float(accepted))

    for negative_index in range(load):
        unknown = MultimodalObservation({
            "sql": rng.normal(size=dims),
            "graph": rng.normal(size=dims),
            "text": rng.normal(size=dims),
        }, context=rng.normal(size=16))
        cohort_audit["valid_unstored"].append(len(_membership_audit(unknown, raw_reference_observations)))
        if memory.retrieve(unknown, spiking=spiking).decision.value == RecallDecision.RECALL:
            unsupported_accepted += 1
        near = {name: rows[negative_index][name].copy() for name in ("sql", "graph", "text")}
        for name in near:
            near[name] += rng.normal(scale=0.01, size=dims)
        near["context"] = rows[negative_index]["context"]
        near_observation = _observation(near)
        cohort_audit["near_duplicate_unstored"].append(
            len(_membership_audit(near_observation, raw_reference_observations))
        )
        if memory.retrieve(near_observation, spiking=spiking).decision.value == RecallDecision.RECALL:
            near_duplicate_accepted += 1
    conflicting = MultimodalObservation({
        "sql": rows[0]["sql"],
        "graph": rows[1]["graph"],
        "text": rows[3]["text"],
    })
    cohort_audit["conflicting"].append(len(_membership_audit(conflicting, raw_reference_observations)))
    if memory.retrieve(conflicting, spiking=spiking).decision.value == RecallDecision.RECALL:
        conflicting_accepted += 1
    results_summary = {key: float(np.mean(values)) for key, values in results.items()}
    return {
        "seed": seed,
        "stream_sha256": stream_sha256,
        "model_config": config.to_dict(),
        "spiking_dg": spiking,
        "load": load,
        "metrics": results_summary,
        "identifying_coverage": float(np.mean(identifying_decisions)),
        "unsupported_false_acceptance": unsupported_accepted / load,
        "near_duplicate_false_acceptance": near_duplicate_accepted / load,
        "conflicting_false_acceptance": float(conflicting_accepted),
        "ambiguous_false_acceptance": ambiguous_accepted / load,
        "persistent_model_bytes": memory.persistent_bytes,
        "write_seconds": write_seconds,
        "acquisition_updates": memory.acquisition_updates,
        "synaptic_update_count": memory.ca1.update_count,
        "replay_examples": 0,
        "feedforward_gate": memory.ca3.validate_feedforward(np.eye(config.dg_dim)),
        "recurrence_paired_intervention": "on/off with fixed learned synaptic state",
        "identifiability_candidate_count_audit": {
            cohort: {
                "query_count": len(counts),
                "mean_candidates": float(np.mean(counts)) if counts else 0.0,
                "unique_rate": float(np.mean(np.asarray(counts) == 1)) if counts else 0.0,
                "no_match_rate": float(np.mean(np.asarray(counts) == 0)) if counts else 0.0,
            }
            for cohort, counts in cohort_audit.items()
        },
    }


def _run_seed(
    seed: int,
    *,
    spiking: bool,
    load: int,
    corruption: float,
    completion_method: str = "linear",
    completion_feature_scale: float = 2.0,
    corruption_likelihood: str = "independent",
    completion_regularization: float = 1e-3,
) -> dict[str, object]:
    dims = 16
    payload_width = 8
    config = V3Config(
        sql_dim=dims,
        graph_dim=dims,
        text_dim=dims,
        dg_dim=64,
        dg_sparsity=0.125,
        ca3_dim=64,
        ca3_sparsity=0.125,
        payload_dims=(("episodic", payload_width),),
        seed=seed,
        enable_recurrence=False,
        learning_rate=1.0,
        ca1_acquisition="rls_full",
        ca1_regularization=1e-3,
        ca3_completion_regularization=completion_regularization,
        ca3_completion_method=completion_method,
        ca3_completion_feature_scale=completion_feature_scale,
        ca3_corruption_likelihood=corruption_likelihood,
        observation_sign_flip_probability=corruption,
        reliability_threshold=0.5,
        ambiguity_threshold=0.95,
    )
    rng = np.random.default_rng(seed * 104729 + 71)
    memory = NeuroRAGMemory(config)
    direct_multiview_rls = CA1Readout(
        config.ca3_dim,
        {"payload/episodic": payload_width},
        acquisition="rls_full",
        regularization=config.ca1_regularization,
    )
    dg_development = _train_dg_on_development(
        memory,
        seed=seed + 100_000,
        corruption=corruption,
        spiking=spiking,
    )
    ca1_development = _tune_ca1_learning_rate(
        memory, seed=seed + 200_000, corruption=corruption, spiking=spiking
    )
    verification_calibration = _calibrate_verifier(
        memory,
        seed=seed + 300_000,
        corruption=corruption,
        spiking=spiking,
    )

    rows = [
        {
            **{name: rng.normal(size=dims) for name in ("sql", "graph", "text")},
            "context": None,
        }
        for _ in range(load)
    ]
    if load >= 4:
        rows[2]["sql"] = rows[1]["sql"].copy()
        rows[2]["graph"] = rows[1]["graph"].copy()
    for index in range(1, load):
        rows[index]["context"] = rows[index - 1]["text"].copy()
    payloads = [rng.normal(size=payload_width) for _ in range(load)]
    observations = [_observation(row) for row in rows]
    digest = hashlib.sha256()
    for row, payload in zip(rows, payloads):
        for name in ("sql", "graph", "text"):
            digest.update(np.ascontiguousarray(row[name]).view(np.uint8))
        if row["context"] is not None:
            digest.update(np.ascontiguousarray(row["context"]).view(np.uint8))
        digest.update(np.ascontiguousarray(payload).view(np.uint8))

    write_seconds = 0.0
    stored_states: list[np.ndarray] = []
    complete_acquisition_nre: list[float] = []
    for observation, payload in zip(observations, payloads):
        started = time.perf_counter()
        stored = memory.encode_episode(
            observation,
            {"episodic": payload},
            spiking=spiking,
            multiview_control=direct_multiview_rls,
        )
        write_seconds += time.perf_counter() - started
        stored_states.append(stored)
        complete_acquisition_nre.append(
            normalized_error(memory.ca1.predict(stored)["payload/episodic"], payload)
        )
    ca3_features = np.stack(stored_states)
    payload_matrix = np.stack(payloads)
    acquired_complete_nre = float(np.mean([
        normalized_error(memory.ca1.predict(state)["payload/episodic"], payload)
        for state, payload in zip(stored_states, payloads)
    ]))
    recurrence_eligible = acquired_complete_nre < 0.20
    acquisition_models, acquisition_measurements = _compare_ca1_acquisition(
        stored_states,
        payloads,
        input_dim=config.ca3_dim,
        regularization=config.ca1_regularization,
        block_size=config.ca1_block_size,
    )
    # All decoder controls receive exactly the CA3 acquisition states used by CA1.
    batch_weights = batch_ridge_fit(ca3_features, payload_matrix)
    rls_model = sequential_rls_fit(ca3_features, payload_matrix, ridge=1e-3)
    kernel_model = kernel_ridge_fit(ca3_features, payload_matrix)

    feedforward_gate = memory.ca3.validate_feedforward(np.eye(config.dg_dim))
    if not feedforward_gate["passed"]:
        raise RuntimeError("CA3 feedforward pathway failed its preservation gate")

    cohort_names = (
        "complete",
        "identifying_partial",
        "unseen_mask",
        "corrupted",
        "context_resolvable",
    )
    cohort_candidates: dict[str, list[int]] = {name: [] for name in cohort_names}
    metrics: dict[str, list[float]] = {
        "complete_acquisition_nre": list(complete_acquisition_nre),
        "complete_nlms_payload_nre": [],
        "complete_batch_ridge_payload_nre": [],
        "complete_sequential_rls_payload_nre": [],
        "complete_kernel_ridge_payload_nre": [],
        "representation_nn_complete_recall_at_1": [],
        "representation_nn_partial_recall_at_1": [],
        "representation_nn_unseen_mask_recall_at_1": [],
        "representation_nn_corrupted_recall_at_1": [],
        "representation_nn_context_resolvable_recall_at_1": [],
        "hamming_complete_recall_at_1": [],
        "hamming_partial_recall_at_1": [],
        "hamming_unseen_mask_recall_at_1": [],
        "hamming_corrupted_recall_at_1": [],
        "hamming_context_resolvable_recall_at_1": [],
        "ca3_exact_complete_recall_at_1": [],
        "ca3_exact_partial_recall_at_1": [],
        "ca3_exact_unseen_mask_recall_at_1": [],
        "ca3_exact_corrupted_recall_at_1": [],
        "ca3_exact_context_resolvable_recall_at_1": [],
        "modern_hopfield_complete_recall_at_1": [],
        "modern_hopfield_partial_recall_at_1": [],
        "modern_hopfield_unseen_mask_recall_at_1": [],
        "modern_hopfield_corrupted_recall_at_1": [],
        "modern_hopfield_context_resolvable_recall_at_1": [],
        "corruption_oracle_recall_at_1": [],
    }
    for cohort in cohort_names:
        for decoder in (
            *ACQUISITION_METHODS,
            "batch_ridge",
            "sequential_rls",
            "kernel_ridge",
        ):
            metrics[f"{cohort}_{decoder}_payload_nre"] = []
    recurrent_metrics: dict[str, list[float]] = {
        "representation_nn_complete_recall_at_1": [],
        "representation_nn_partial_recall_at_1": [],
        "representation_nn_unseen_mask_recall_at_1": [],
        "representation_nn_corrupted_recall_at_1": [],
        "representation_nn_context_resolvable_recall_at_1": [],
        "complete_rls_full_payload_nre": [],
        "partial_rls_full_payload_nre": [],
        "corrupted_rls_full_payload_nre": [],
        "context_resolvable_rls_full_payload_nre": [],
    }
    completion_metrics: dict[str, dict[str, list[float]]] = {
        cohort: {
            metric: []
            for metric in (
                "canonical_state_nre",
                "canonical_state_cosine",
                "state_nre",
                "state_cosine",
                "payload_nre",
                "ca1_amplified_representation_error",
                "no_completion_payload_nre",
                "recurrence_alone_payload_nre",
                "completion_then_recurrence_payload_nre",
                "oracle_canonical_payload_nre",
                "direct_multiview_rls_payload_nre",
                "masked_nearest_neighbor_payload_nre",
                "identifiability_candidate_count",
                "theoretical_payload_residual",
            )
        }
        for cohort in cohort_names
    }
    identifying_decisions: list[float] = []
    accepted_identifying_nre: list[float] = []
    identifying_confidence: list[float] = []
    identifying_signal_scores: dict[str, list[float]] = {}
    identifying_payload_errors: list[float] = []
    negative_acceptance = {
        "valid_unstored": 0,
        "corrupted_unstored": 0,
        "partial_unstored": 0,
        "unseen_mask_unstored": 0,
        "near_duplicate_unstored": 0,
        "conflicting": 0,
        "ambiguous": 0,
    }
    negative_counts = {name: 0 for name in negative_acceptance}
    negative_confidence: dict[str, list[float]] = {
        name: [] for name in negative_acceptance
    }
    negative_signal_scores: dict[str, dict[str, list[float]]] = {
        name: {} for name in negative_acceptance
    }
    representation_code_keys = [
        tuple(np.flatnonzero(state).tolist())
        for state in stored_states
    ]
    representation_rank = int(np.linalg.matrix_rank(ca3_features))
    representation_gram_condition = float(
        np.linalg.cond(ca3_features @ ca3_features.T + 1e-10 * np.eye(len(ca3_features)))
    )
    completion_query_features: dict[str, list[np.ndarray]] = {
        cohort: [] for cohort in cohort_names
    }
    stage_names = (
        "raw_observation",
        "ec",
        "dg_precompetition",
        "dg_sparse_rate",
        "dg_lif",
        "ca3_feedforward_rate",
        "ca3_feedforward_lif",
        "ca3_completed",
        "ca3_recurrent_only",
        "ca3_completed_then_recurrent",
    )
    corruption_stage_metrics: dict[str, dict[str, list[float]]] = {
        stage: {
            "same_episode_alignment": [],
            "nearest_competitor_margin": [],
            "identity_accuracy": [],
            "corruption_compatible_identity_accuracy": [],
            "ca1_payload_nre": [],
        }
        for stage in stage_names
    }
    corruption_stage_metrics["dg_sparse_rate"]["top_k_support_overlap"] = []
    corruption_stage_metrics["dg_lif"]["top_k_support_overlap"] = []
    corruption_stage_metrics["ca3_recurrent_only"]["recurrent_energy_initial"] = []
    corruption_stage_metrics["ca3_recurrent_only"]["recurrent_energy_final"] = []
    corruption_stage_metrics["ca3_recurrent_only"]["recurrent_iterations"] = []
    corruption_stage_metrics["ca3_recurrent_only"]["recurrent_gradient_residual"] = []
    corruption_stage_metrics["ca3_recurrent_only"]["sparse_constraint_satisfied"] = []
    corruption_stage_metrics["ca3_completed_then_recurrent"]["recurrent_energy_initial"] = []
    corruption_stage_metrics["ca3_completed_then_recurrent"]["recurrent_energy_final"] = []
    corruption_stage_metrics["ca3_completed_then_recurrent"]["recurrent_iterations"] = []
    corruption_stage_metrics["ca3_completed_then_recurrent"]["recurrent_gradient_residual"] = []
    corruption_stage_metrics["ca3_completed_then_recurrent"]["sparse_constraint_satisfied"] = []
    corruption_recall_latency: list[float] = []
    corruption_recall_temporary_peak: list[int] = []
    reference_stages: dict[str, np.ndarray] = {}
    raw_reference_vectors = []
    ec_reference_vectors = []
    precompetition_reference_vectors = []
    rate_reference_vectors = []
    lif_reference_vectors = []
    for reference in observations:
        ec_reference = memory.ec.encode(reference).vector
        raw_reference_vectors.append(np.concatenate([
            *[
                np.zeros(memory.ec.dimensions[name])
                if reference.values[name] is None
                else reference.values[name]
                for name in ("sql", "graph", "text")
            ],
            np.zeros(config.context_dim)
            if reference.context is None
            else reference.context,
        ]))
        ec_reference_vectors.append(ec_reference)
        precompetition_reference_vectors.append(
            memory.dg.precompetition(ec_reference)
        )
        rate_reference_vectors.append(
            memory.dg.encode(ec_reference, update_usage=False)
        )
        lif_reference_vectors.append(
            memory.dg.spiking_encode(ec_reference, update_usage=False)
        )
    reference_stages["raw_observation"] = np.stack(raw_reference_vectors)
    reference_stages["ec"] = np.stack(ec_reference_vectors)
    reference_stages["dg_precompetition"] = np.stack(precompetition_reference_vectors)
    reference_stages["dg_sparse_rate"] = np.stack(rate_reference_vectors)
    reference_stages["dg_lif"] = np.stack(lif_reference_vectors)
    reference_stages["ca3_feedforward_rate"] = np.stack([
        memory.ca3.feedforward(code) for code in rate_reference_vectors
    ])
    reference_stages["ca3_feedforward_lif"] = np.stack([
        memory.ca3.feedforward(code) for code in lif_reference_vectors
    ])
    reference_stages["ca3_completed"] = ca3_features
    reference_stages["ca3_recurrent_only"] = ca3_features
    reference_stages["ca3_completed_then_recurrent"] = ca3_features
    for index, row in enumerate(rows):
        complete = observations[index]
        partial = _observation(row, omit="graph")
        unseen_mask = _observation(row, omit="sql")
        corrupted = _corrupt(complete, rng, corruption)
        queries = {
            "complete": complete,
            "identifying_partial": partial,
            "unseen_mask": unseen_mask,
            "corrupted": corrupted,
        }
        context_query = MultimodalObservation(
            {"sql": row["sql"], "graph": row["graph"], "text": None},
            context=row["context"],
        )
        without_context = MultimodalObservation(
            {"sql": row["sql"], "graph": row["graph"], "text": None}
        )
        context_matches = _membership_audit(context_query, observations)
        if (
            len(_membership_audit(without_context, observations)) > 1
            and context_matches == [index]
        ):
            queries["context_resolvable"] = context_query
        for cohort, query in queries.items():
            if cohort == "corrupted":
                compatible = _corruption_compatible_indices(query, observations, corruption)
                oracle = compatible[0] if len(compatible) == 1 else -1
            else:
                compatible = _membership_audit(query, observations)
            cohort_candidates[cohort].append(len(compatible))
            raw_query_state = memory._encode(
                query,
                spiking=spiking,
                state_completion=False,
                refine_recurrence=False,
            )[2]
            query_ec_vector = memory.ec.encode(query).vector
            completion_feature_cue = (
                memory.ca3.feedforward(
                    memory.dg.precompetition(query_ec_vector)
                )
                if completion_method == "precompetition_dg"
                else raw_query_state
            )
            completion_query_features[cohort].append(
                memory.ca3._state_completion_features(
                    completion_feature_cue,
                    evidence=query_ec_vector,
                )
            )
            query_state = memory._encode(
                query,
                spiking=spiking,
                state_completion=True,
                refine_recurrence=False,
            )[2]
            if cohort == "corrupted":
                tracemalloc.start()
                recall_started = time.perf_counter()
                memory.retrieve(query, spiking=spiking, recurrence=False)
                corruption_recall_latency.append(
                    time.perf_counter() - recall_started
                )
                _current_bytes, peak_bytes = tracemalloc.get_traced_memory()
                corruption_recall_temporary_peak.append(int(peak_bytes))
                tracemalloc.stop()
                query_ec = memory.ec.encode(query).vector
                query_raw = np.concatenate([
                    *[
                        np.zeros(memory.ec.dimensions[name])
                        if query.values[name] is None
                        else query.values[name]
                        for name in ("sql", "graph", "text")
                    ],
                    np.zeros(config.context_dim)
                    if query.context is None
                    else query.context,
                ])
                query_precompetition = memory.dg.precompetition(query_ec)
                query_rate = memory.dg.encode(query_ec, update_usage=False)
                query_lif = memory.dg.spiking_encode(query_ec, update_usage=False)
                recurrence_only_state = memory._encode(
                    query,
                    spiking=spiking,
                    state_completion=False,
                    refine_recurrence=True,
                )[2]
                recurrence_only_diagnostics = memory.ca3.last_completion.copy()
                completion_recurrent_state = memory._encode(
                    query,
                    spiking=spiking,
                    state_completion=True,
                    refine_recurrence=True,
                )[2]
                completion_recurrent_diagnostics = memory.ca3.last_completion.copy()
                query_stages = {
                    "raw_observation": query_raw,
                    "ec": query_ec,
                    "dg_precompetition": query_precompetition,
                    "dg_sparse_rate": query_rate,
                    "dg_lif": query_lif,
                    "ca3_feedforward_rate": memory.ca3.feedforward(query_rate),
                    "ca3_feedforward_lif": memory.ca3.feedforward(query_lif),
                    "ca3_completed": query_state,
                    "ca3_recurrent_only": recurrence_only_state,
                    "ca3_completed_then_recurrent": completion_recurrent_state,
                }
                reference_stages["ca3_completed"] = ca3_features
                reference_stages["ca3_recurrent_only"] = ca3_features
                reference_stages["ca3_completed_then_recurrent"] = ca3_features
                for stage, stage_query in query_stages.items():
                    margin, prediction = _nearest_margin(
                        stage_query,
                        reference_stages[stage],
                        index,
                    )
                    metrics_for_stage = corruption_stage_metrics[stage]
                    metrics_for_stage["same_episode_alignment"].append(
                        _cosine(stage_query, reference_stages[stage][index])
                    )
                    metrics_for_stage["nearest_competitor_margin"].append(margin)
                    metrics_for_stage["identity_accuracy"].append(
                        float(prediction == index)
                    )
                    if len(compatible) == 1:
                        metrics_for_stage[
                            "corruption_compatible_identity_accuracy"
                        ].append(float(prediction == compatible[0]))
                        if stage.startswith("ca3_"):
                            metrics_for_stage["ca1_payload_nre"].append(
                                normalized_error(
                                    memory.ca1.predict(stage_query)[
                                        "payload/episodic"
                                    ],
                                    payloads[compatible[0]],
                                )
                            )
                corruption_stage_metrics["dg_sparse_rate"][
                    "top_k_support_overlap"
                ].append(_support_overlap(
                    query_rate,
                    rate_reference_vectors[index],
                ))
                corruption_stage_metrics["dg_lif"][
                    "top_k_support_overlap"
                ].append(_support_overlap(
                    query_lif,
                    lif_reference_vectors[index],
                ))
                for stage, diagnostics in (
                    ("ca3_recurrent_only", recurrence_only_diagnostics),
                    ("ca3_completed_then_recurrent", completion_recurrent_diagnostics),
                ):
                    values = corruption_stage_metrics[stage]
                    values["recurrent_energy_initial"].append(
                        float(diagnostics["initial_energy"])
                    )
                    values["recurrent_energy_final"].append(
                        float(diagnostics["final_energy"])
                    )
                    values["recurrent_iterations"].append(
                        float(diagnostics["iterations"])
                    )
                    values["recurrent_gradient_residual"].append(
                        float(diagnostics["fixed_point_residual"])
                    )
                    values["sparse_constraint_satisfied"].append(
                        float(np.count_nonzero(query_stages[stage]) <= memory.ca3.k)
                    )
            similarities = np.asarray([_cosine(query_state, stored) for stored in ca3_features])
            metrics[f"representation_nn_{'partial' if cohort == 'identifying_partial' else cohort}_recall_at_1"].append(
                float(int(np.argmax(similarities)) == index)
            )
            metrics[f"hamming_{'partial' if cohort == 'identifying_partial' else cohort}_recall_at_1"].append(
                float(_hamming_prediction(query, observations) == index)
            )
            metric_cohort = "partial" if cohort == "identifying_partial" else cohort
            exact_match = exact_lookup(query_state, ca3_features)
            metrics[f"ca3_exact_{metric_cohort}_recall_at_1"].append(
                float(exact_match == index)
            )
            hopfield = modern_hopfield_scores(query_state, ca3_features)
            metrics[f"modern_hopfield_{metric_cohort}_recall_at_1"].append(
                float(int(np.argmax(hopfield)) == index)
            )
            if cohort == "corrupted":
                metrics["corruption_oracle_recall_at_1"].append(float(oracle == index))

            outputs = {
                **{
                    method: model.predict(query_state)["episodic"]
                    for method, model in acquisition_models.items()
                },
                "batch_ridge": batch_weights.T @ query_state,
                "sequential_rls": rls_model.predict(query_state),
                "kernel_ridge": kernel_ridge_predict(kernel_model, query_state[None, :])[0],
            }
            if len(compatible) == 1:
                target_index = compatible[0]
                canonical = ca3_features[target_index]
                payload_target = payloads[target_index]
                completion_metrics[cohort]["canonical_state_nre"].append(
                    normalized_error(query_state, canonical)
                )
                completion_metrics[cohort]["canonical_state_cosine"].append(
                    _cosine(query_state, canonical)
                )
                completion_metrics[cohort]["state_nre"].append(
                    normalized_error(query_state, canonical)
                )
                completion_metrics[cohort]["state_cosine"].append(
                    _cosine(query_state, canonical)
                )
                ca1_error = memory.ca1.weights["payload/episodic"] @ (
                    query_state - canonical
                )
                completion_metrics[cohort][
                    "ca1_amplified_representation_error"
                ].append(
                    float(np.linalg.norm(ca1_error) / max(np.linalg.norm(payload_target), 1e-12))
                )
                completion_metrics[cohort]["payload_nre"].append(
                    normalized_error(outputs["rls_full"], payload_target)
                )
                completion_metrics[cohort]["no_completion_payload_nre"].append(
                    normalized_error(
                        memory.ca1.predict(raw_query_state)["payload/episodic"],
                        payload_target,
                    )
                )
                recurrence_only_state = memory._encode(
                    query,
                    spiking=spiking,
                    state_completion=False,
                    refine_recurrence=True,
                )[2]
                completion_recurrent_state = memory._encode(
                    query,
                    spiking=spiking,
                    state_completion=True,
                    refine_recurrence=True,
                )[2]
                completion_metrics[cohort]["recurrence_alone_payload_nre"].append(
                    normalized_error(
                        memory.ca1.predict(recurrence_only_state)["payload/episodic"],
                        payload_target,
                    )
                )
                completion_metrics[cohort][
                    "completion_then_recurrence_payload_nre"
                ].append(
                    normalized_error(
                        memory.ca1.predict(completion_recurrent_state)["payload/episodic"],
                        payload_target,
                    )
                )
                completion_metrics[cohort]["oracle_canonical_payload_nre"].append(
                    normalized_error(
                        memory.ca1.predict(canonical)["payload/episodic"],
                        payload_target,
                    )
                )
                completion_metrics[cohort]["direct_multiview_rls_payload_nre"].append(
                    normalized_error(
                        direct_multiview_rls.predict(raw_query_state)["payload/episodic"],
                        payload_target,
                    )
                )
                nearest_index = _hamming_prediction(query, observations)
                completion_metrics[cohort][
                    "masked_nearest_neighbor_payload_nre"
                ].append(
                    normalized_error(
                        payloads[nearest_index],
                        payload_target,
                    )
                )
                for decoder, prediction in outputs.items():
                    metrics[f"{cohort}_{decoder}_payload_nre"].append(
                        normalized_error(prediction, payload_target)
                    )
            completion_metrics[cohort]["identifiability_candidate_count"].append(
                float(len(compatible))
            )
            if compatible:
                conditional_mean = np.mean(
                    np.stack([payloads[candidate] for candidate in compatible]),
                    axis=0,
                )
                conditional_residual = float(
                    np.sqrt(np.mean([
                        np.sum((payloads[candidate] - conditional_mean) ** 2)
                        for candidate in compatible
                    ]))
                    / max(
                        np.sqrt(np.mean([
                            np.sum(payloads[candidate] ** 2)
                            for candidate in compatible
                        ])),
                        1e-12,
                    )
                )
                completion_metrics[cohort]["theoretical_payload_residual"].append(
                    conditional_residual
                )
            if cohort == "identifying_partial" and len(compatible) == 1:
                recalled = memory.retrieve(query, spiking=spiking)
                accepted = recalled.decision.value == RecallDecision.RECALL
                identifying_decisions.append(float(accepted))
                identifying_confidence.append(
                    _verification_confidence(recalled, memory.decision_rule)
                )
                for name, score in _verification_signal_scores(recalled).items():
                    identifying_signal_scores.setdefault(name, []).append(score)
                identifying_payload_errors.append(
                    normalized_error(
                        recalled.payloads["episodic"], payloads[compatible[0]]
                    )
                )
                if accepted:
                    accepted_identifying_nre.append(
                        normalized_error(
                            recalled.payloads["episodic"], payloads[compatible[0]]
                        )
                    )

            if recurrence_eligible:
                memory.ca3.recurrence_enabled = True
                recurrent = memory.retrieve(query, spiking=spiking)
                recurrent_similarities = np.asarray([
                    _cosine(recurrent.ca3_state, stored) for stored in ca3_features
                ])
                recurrent_name = f"representation_nn_{'partial' if cohort == 'identifying_partial' else cohort}_recall_at_1"
                recurrent_metrics[recurrent_name].append(
                    float(int(np.argmax(recurrent_similarities)) == index)
                )
                if cohort in (
                    "complete",
                    "identifying_partial",
                    "corrupted",
                    "context_resolvable",
                ) and len(compatible) == 1:
                    recurrent_key = (
                        "partial_rls_full_payload_nre"
                        if cohort == "identifying_partial"
                        else f"{cohort}_rls_full_payload_nre"
                    )
                    recurrent_metrics[recurrent_key].append(
                        normalized_error(recurrent.payloads["episodic"], payloads[compatible[0]])
                    )
                memory.ca3.recurrence_enabled = False

    negatives: dict[str, list[MultimodalObservation]] = {name: [] for name in negative_acceptance}
    for index in range(load):
        source = rows[index]
        valid_unstored = {
            name: rng.normal(size=dims)
            for name in ("sql", "graph", "text")
        }
        valid_unstored["context"] = source["context"]
        clean_unstored = _observation(valid_unstored)
        negatives["valid_unstored"].append(clean_unstored)
        negatives["corrupted_unstored"].append(
            _corrupt(clean_unstored, rng, corruption)
        )
        near = {name: source[name].copy() for name in ("sql", "graph", "text")}
        for name in near:
            near[name] += rng.normal(scale=0.01, size=dims)
        near["context"] = source["context"]
        negatives["near_duplicate_unstored"].append(_observation(near))
        # Each negative uses the same missingness and corruption channel as the
        # identifying partial cohort; the source row is selected by its cohort,
        # not by a fixed episode index.
        negatives["conflicting"].append(MultimodalObservation({
            "sql": rows[index]["sql"],
            "graph": None,
            "text": rows[(index + 1) % load]["text"],
        }, context=source["context"]))
        negatives["partial_unstored"].append(_observation(valid_unstored, omit="graph"))
        negatives["unseen_mask_unstored"].append(_observation(valid_unstored, omit="sql"))
    negatives["ambiguous"].append(MultimodalObservation({
        "sql": rows[1]["sql"],
        "graph": rows[1]["graph"],
        "text": None,
    }))
    negative_membership: dict[str, list[int]] = {name: [] for name in negatives}
    for cohort, queries in negatives.items():
        for query in queries:
            matches = (
                _corruption_compatible_indices(query, observations, corruption)
                if cohort == "corrupted_unstored"
                else _membership_audit(query, observations)
            )
            negative_membership[cohort].append(len(matches))
            recalled = memory.retrieve(query, spiking=spiking)
            negative_confidence[cohort].append(
                _verification_confidence(recalled, memory.decision_rule)
            )
            for name, score in _verification_signal_scores(recalled).items():
                negative_signal_scores[cohort].setdefault(name, []).append(score)
            negative_counts[cohort] += 1
            negative_acceptance[cohort] += int(recalled.decision.value == RecallDecision.RECALL)
    evaluation_coverage = float(np.mean(identifying_decisions)) if identifying_decisions else 0.0
    false_acceptance_rates = {
        key: negative_acceptance[key] / max(negative_counts[key], 1)
        for key in negative_counts
    }
    ranking_metrics = {
        cohort: _binary_ranking_metrics(identifying_confidence, scores)
        for cohort, scores in negative_confidence.items()
    }
    signal_ranking_metrics = {
        cohort: {
            signal: _binary_ranking_metrics(
                identifying_signal_scores.get(signal, []),
                negative_signal_scores[cohort].get(signal, []),
            )
            for signal in identifying_signal_scores
        }
        for cohort in negative_signal_scores
    }
    completion_feature_geometry = {}
    for cohort, vectors in completion_query_features.items():
        if not vectors:
            completion_feature_geometry[cohort] = {
                "evaluation_cue_feature_rank": 0,
                "evaluation_cue_feature_effective_rank": 0,
                "evaluation_cue_feature_gram_condition": None,
                "feature_dimension": int(
                    memory.ca3.state_completion_weights[
                        "spiking" if spiking else "rate"
                    ].shape[1]
                ),
            }
            continue
        matrix = np.stack(vectors)
        completion_feature_geometry[cohort] = {
            "evaluation_cue_feature_rank": int(np.linalg.matrix_rank(matrix)),
            "evaluation_cue_feature_effective_rank": effective_rank(matrix),
            "evaluation_cue_feature_gram_condition": float(
                np.linalg.cond(matrix @ matrix.T + 1e-10 * np.eye(len(matrix)))
            ),
            "feature_dimension": int(matrix.shape[1]),
        }
    verification_validation = {
        "identifying_coverage": evaluation_coverage,
        "accepted_identifying_nre": (
            float(np.mean(accepted_identifying_nre))
            if accepted_identifying_nre
            else None
        ),
        "accepted_identifying_queries": len(accepted_identifying_nre),
        "maximum_negative_false_acceptance": max(false_acceptance_rates.values()),
        "auroc_by_negative_cohort": {
            cohort: metrics["auroc"]
            for cohort, metrics in ranking_metrics.items()
        },
        "auprc_by_negative_cohort": {
            cohort: metrics["auprc"]
            for cohort, metrics in ranking_metrics.items()
        },
        "auroc_by_signal_and_negative_cohort": {
            cohort: {
                signal: metrics["auroc"]
                for signal, metrics in values.items()
            }
            for cohort, values in signal_ranking_metrics.items()
        },
        "auprc_by_signal_and_negative_cohort": {
            cohort: {
                signal: metrics["auprc"]
                for signal, metrics in values.items()
            }
            for cohort, values in signal_ranking_metrics.items()
        },
        "risk_coverage_curve": _risk_coverage_curve(
            identifying_confidence,
            identifying_payload_errors,
            negative_confidence,
        ),
        "coverage_target_met": evaluation_coverage >= 0.90,
        "false_acceptance_target_met": max(false_acceptance_rates.values()) <= 0.05,
        "passes_non_reject_all": evaluation_coverage > 0.0,
        "calibration_generalizes": evaluation_coverage > 0.0,
    }
    memory.ca3.enable_recurrence()
    residuals = [
        float(np.linalg.norm(state - memory.ca3.recurrent_weights @ state))
        for state in ca3_features
    ]
    memory.ca3.recurrence_enabled = False
    return {
        "seed": seed,
        "spiking_dg": spiking,
        "load": load,
        "stream_sha256": digest.hexdigest(),
        "selected_learning_rate": memory.ca1.learning_rate,
        "dg_development": dg_development,
        "ca1_development": ca1_development,
        "verification_calibration": verification_calibration,
        "metrics": {
            key: float(np.mean(values)) if values else 0.0
            for key, values in metrics.items()
        },
        "recurrent_metrics": {
            key: float(np.mean(values)) if values else 0.0
            for key, values in recurrent_metrics.items()
        },
        "cohort_audit": {
            key: {
                "queries": len(values),
                "unique_candidate_rate": float(np.mean(np.asarray(values) == 1)) if values else 0.0,
                "ambiguous_rate": float(np.mean(np.asarray(values) > 1)) if values else 0.0,
                "no_match_rate": float(np.mean(np.asarray(values) == 0)) if values else 0.0,
                "mean_candidate_count": float(np.mean(values)) if values else 0.0,
            }
            for key, values in cohort_candidates.items()
        },
        "negative_cohort_audit": {
            key: {
                "queries": negative_counts[key],
                "unique_candidate_rate": float(np.mean(np.asarray(negative_membership[key]) == 1)),
                "mean_candidate_count": float(np.mean(negative_membership[key])),
                "false_acceptance": negative_acceptance[key] / max(negative_counts[key], 1),
            }
            for key in negatives
        },
        "identifying_decision_coverage": float(np.mean(identifying_decisions)) if identifying_decisions else 0.0,
        "verification_validation": verification_validation,
        "negative_false_acceptance_rates": false_acceptance_rates,
        "ca3_diagnostics": {
            "feedforward_gate": feedforward_gate,
            "recurrence_eligible_after_complete_cue_gate": recurrence_eligible,
            "acquired_complete_cue_nre": acquired_complete_nre,
            "state_completion_examples": memory.ca3.state_completion_examples.copy(),
            "state_completion_updates": memory.ca3.state_completion_updates.copy(),
            "state_completion_rejections": memory.ca3.state_completion_rejections.copy(),
            "state_completion_residual_nre": {
                mode: float(
                    np.sqrt(value / max(memory.ca3.state_completion_examples[mode], 1))
                    / max(np.linalg.norm(ca3_features), 1e-12)
                )
                for mode, value in memory.ca3.state_completion_residuals.items()
            },
            "canonical_representation_rank": representation_rank,
            "canonical_representation_dimension": config.ca3_dim,
            "canonical_representation_gram_condition": representation_gram_condition,
            "completion_evaluation_feature_geometry": completion_feature_geometry,
            "payload_decoder_spectral_norm": float(
                np.linalg.norm(memory.ca1.weights["payload/episodic"], ord=2)
            ),
            "mean_fixed_point_residual": float(np.mean(residuals)),
            "unique_sparse_assembly_count": len(set(representation_code_keys)),
            "assembly_population_utilization": float(
                np.count_nonzero(np.any(ca3_features != 0.0, axis=0)) / config.ca3_dim
            ),
            "recurrent_spectral_radius": float(
                np.max(np.abs(np.linalg.eigvalsh(memory.ca3.recurrent_weights)))
            ),
            "recurrent_update_count": memory.ca3.recurrent_update_count,
        },
        "persistent_model_bytes": memory.persistent_bytes,
        "ca1_acquisition_comparison": acquisition_measurements,
        "ca3_state_completion_persistent_bytes": memory.ca3.state_completion_persistent_bytes,
        "ca3_state_completion_inference_bytes": memory.ca3.state_completion_inference_bytes,
        "ca3_state_completion_acquisition_bytes": (
            memory.ca3.state_completion_persistent_bytes
            - memory.ca3.state_completion_inference_bytes
        ),
        "acquisition_temporary_view_bytes": memory.last_acquisition_temporary_view_bytes,
        "corrupted_recall_latency_seconds_mean": (
            float(np.mean(corruption_recall_latency))
            if corruption_recall_latency
            else None
        ),
        "corrupted_recall_temporary_peak_bytes_max": (
            max(corruption_recall_temporary_peak)
            if corruption_recall_temporary_peak
            else None
        ),
        "direct_multiview_rls": {
            "persistent_bytes": direct_multiview_rls.persistent_bytes,
            "synaptic_update_count": direct_multiview_rls.update_count,
        },
        "kernel_associative_memory": {
            "persistent_bytes": int(
                kernel_model[0].nbytes
                + kernel_model[1].nbytes
                + np.asarray(kernel_model[2]).nbytes
            ),
            "training_examples": len(kernel_model[0]),
            "acquisition_updates": 0,
            "acquisition_protocol": "batch fit after stream; not a sequentially matched control",
        },
        "masked_nearest_neighbor": {
            "persistent_bytes": int(
                sum(
                    array.nbytes
                    for array in (*raw_reference_vectors, payload_matrix)
                )
            ),
            "training_examples": len(raw_reference_vectors),
            "inference_uses_candidate_memory": True,
            "acquisition_updates": 0,
        },
        "corruption_stage_diagnostics": {
            stage: {
                metric: float(np.mean(values)) if values else None
                for metric, values in stage_metrics.items()
            }
            for stage, stage_metrics in corruption_stage_metrics.items()
        },
        "completion_metrics": {
            cohort: {
                metric: float(np.mean(values)) if values else None
                for metric, values in cohort_metrics.items()
            }
            for cohort, cohort_metrics in completion_metrics.items()
        },
        "write_seconds": write_seconds,
        "acquisition_updates": memory.acquisition_updates,
        "synaptic_update_count": memory.ca1.update_count,
        "replay_examples": 0,
    }


def run_benchmark(
    *,
    seeds: tuple[int, ...] = tuple(range(10)),
    load: int = 24,
    corruption: float = 0.15,
    completion_method: str = "linear",
    completion_feature_scale: float = 2.0,
    completion_regularization: float = 1e-3,
    corruption_likelihood: str = "independent",
    output_root: str | Path = "outputs/neuro_rag_v3",
) -> dict[str, object]:
    if (
        not seeds
        or load < 4
        or not 0.0 <= corruption <= 1.0
        or completion_method not in {
            "linear",
            "random_features",
            "sparse_competitive",
            "precompetition_dg",
            "ec_mask_aware",
        }
        or completion_feature_scale <= 0.0
        or completion_regularization <= 0.0
        or corruption_likelihood not in {"independent", "fixed_count"}
    ):
        raise ValueError("provide at least one seed, load >= 4, and corruption in [0, 1]")
    rows = []
    for spiking in (False, True):
        for seed in seeds:
            rows.append(
                _run_seed(
                    seed,
                    spiking=spiking,
                    load=load,
                    corruption=corruption,
                    completion_method=completion_method,
                    completion_feature_scale=completion_feature_scale,
                    completion_regularization=completion_regularization,
                    corruption_likelihood=corruption_likelihood,
                )
            )
    groups = {
        str(spiking): [row for row in rows if row["spiking_dg"] is spiking]
        for spiking in (False, True)
    }
    metrics = sorted(rows[0]["metrics"])
    summary: dict[str, object] = {
        "protocol_version": PROTOCOL_VERSION,
        "seeds": list(seeds),
        "load": load,
        "corruption_rate": corruption,
        "ca3_completion_method": completion_method,
        "ca3_completion_feature_scale": completion_feature_scale,
        "ca3_completion_regularization": completion_regularization,
        "ca3_corruption_likelihood": corruption_likelihood,
        "results_by_dg_mode": {},
        "risk_and_resources_by_dg_mode": {},
        "cohort_audit_by_dg_mode": {},
        "recurrent_intervention_by_dg_mode": {},
        "dg_development_by_dg_mode": {},
        "ca1_acquisition_comparison_by_dg_mode": {},
        "ca3_completion_by_dg_mode": {},
        "corruption_stage_diagnostics_by_dg_mode": {},
        "direct_multiview_rls_by_dg_mode": {},
        "dg_evaluation_representation_by_dg_mode": {},
        "dg_heldout_comparison_by_dg_mode": {},
        "verification_calibration_by_dg_mode": {},
        "verification_evaluation_by_dg_mode": {},
        "paired_spiking_minus_rate": {},
        "claim_status": "diagnostic synthetic evaluation; no advancement claim",
    }
    for mode, group in groups.items():
        summary["results_by_dg_mode"][mode] = {
            metric: {
                "mean": statistics.mean(row["metrics"][metric] for row in group),
                "seed_values": [row["metrics"][metric] for row in group],
            }
            for metric in metrics
        }
        summary["risk_and_resources_by_dg_mode"][mode] = {
            "identifying_decision_coverage_mean": statistics.mean(
                row["identifying_decision_coverage"] for row in group
            ),
            "false_acceptance_by_negative_cohort": {
                cohort: statistics.mean(
                    row["negative_cohort_audit"][cohort]["false_acceptance"]
                    for row in group
                )
                for cohort in group[0]["negative_cohort_audit"]
            },
            "persistent_model_bytes_mean": statistics.mean(row["persistent_model_bytes"] for row in group),
            "write_seconds_mean": statistics.mean(row["write_seconds"] for row in group),
            "feedforward_gate_all_passed": all(
                row["ca3_diagnostics"]["feedforward_gate"]["passed"] for row in group
            ),
        }
        summary["cohort_audit_by_dg_mode"][mode] = {
            cohort: {
                key: statistics.mean(row["cohort_audit"][cohort][key] for row in group)
                for key in group[0]["cohort_audit"][cohort]
            }
            for cohort in group[0]["cohort_audit"]
        }
        summary["recurrent_intervention_by_dg_mode"][mode] = {
            metric: statistics.mean(row["recurrent_metrics"][metric] for row in group)
            for metric in group[0]["recurrent_metrics"]
        }
        summary["dg_development_by_dg_mode"][mode] = {
            metric: statistics.mean(
                row["dg_development"]["selected"][metric] for row in group
            )
            for metric in group[0]["dg_development"]["selected"]
        }
        summary["ca1_acquisition_comparison_by_dg_mode"][mode] = {
            method: {
                metric: statistics.mean(
                    row["ca1_acquisition_comparison"][method][metric]
                    for row in group
                )
                for metric in group[0]["ca1_acquisition_comparison"][method]
            }
            for method in group[0]["ca1_acquisition_comparison"]
        }
        summary["ca3_completion_by_dg_mode"][mode] = {
            cohort: {
                metric: (
                    float(np.mean(values))
                    if values and all(value is not None for value in values)
                    else None
                )
                for metric, values in (
                    (
                        metric,
                        [
                            row["completion_metrics"][cohort][metric]
                            for row in group
                        ],
                    )
                    for metric in group[0]["completion_metrics"][cohort]
                )
            }
            for cohort in group[0]["completion_metrics"]
        }
        summary["direct_multiview_rls_by_dg_mode"][mode] = {
            "persistent_bytes_mean": statistics.mean(
                row["direct_multiview_rls"]["persistent_bytes"]
                for row in group
            ),
            "synaptic_update_count_mean": statistics.mean(
                row["direct_multiview_rls"]["synaptic_update_count"]
                for row in group
            ),
            "payload_nre_by_cohort": {
                cohort: summary["ca3_completion_by_dg_mode"][mode][cohort][
                    "direct_multiview_rls_payload_nre"
                ]
                for cohort in group[0]["completion_metrics"]
            },
        }
        summary["dg_evaluation_representation_by_dg_mode"][mode] = {
            metric: statistics.mean(
                row["dg_development"]["selected_evaluation_mode_metrics"][metric]
                for row in group
            )
            for metric in group[0]["dg_development"]["selected_evaluation_mode_metrics"]
        }
        summary["dg_heldout_comparison_by_dg_mode"][mode] = {
            "retained_trained_encoder_rate": statistics.mean(
                float(row["dg_development"]["retained_trained_encoder"])
                for row in group
            ),
            "frozen_random_payload_nre": statistics.mean(
                row["dg_development"]["heldout_payload_nre"]["frozen_random"]
                for row in group
            ),
            "trained_payload_nre": statistics.mean(
                row["dg_development"]["heldout_payload_nre"]["trained"]
                for row in group
            ),
            "heldout_gates": {
                gate: statistics.mean(
                    float(row["dg_development"]["heldout_gates"][gate])
                    for row in group
                )
                for gate in group[0]["dg_development"]["heldout_gates"]
            },
        }
        summary["verification_calibration_by_dg_mode"][mode] = {
            metric: statistics.mean(
                row["verification_calibration"][metric] for row in group
            )
            for metric in (
                "identifying_coverage",
                "negative_false_acceptance",
                "accepted_positive_mean_nre",
                "false_acceptance_target_met",
                "coverage_target_met",
                "calibration_non_reject_all",
            )
        }
        verification_summary = {
            metric: statistics.mean(
                row["verification_validation"][metric] for row in group
            )
            for metric in (
                "identifying_coverage",
                "maximum_negative_false_acceptance",
                "coverage_target_met",
                "false_acceptance_target_met",
                "passes_non_reject_all",
                "calibration_generalizes",
            )
        }
        verification_summary["accepted_payload_nre"] = (
            float(np.mean([
                row["verification_validation"]["accepted_identifying_nre"]
                for row in group
                if row["verification_validation"]["accepted_identifying_nre"] is not None
            ]))
            if any(
                row["verification_validation"]["accepted_identifying_nre"] is not None
                for row in group
            )
            else None
        )
        verification_summary["auroc_by_negative_cohort"] = {
            cohort: (
                float(np.mean(values))
                if values and all(value is not None for value in values)
                else None
            )
            for cohort, values in (
                (
                    cohort,
                    [
                        row["verification_validation"]["auroc_by_negative_cohort"][cohort]
                        for row in group
                    ],
                )
                for cohort in group[0]["verification_validation"]["auroc_by_negative_cohort"]
            )
        }
        verification_summary["auprc_by_negative_cohort"] = {
            cohort: (
                float(np.mean(values))
                if values and all(value is not None for value in values)
                else None
            )
            for cohort, values in (
                (
                    cohort,
                    [
                        row["verification_validation"]["auprc_by_negative_cohort"][cohort]
                        for row in group
                    ],
                )
                for cohort in group[0]["verification_validation"]["auprc_by_negative_cohort"]
            )
        }
        for aggregate_key in (
            "auroc_by_signal_and_negative_cohort",
            "auprc_by_signal_and_negative_cohort",
        ):
            verification_summary[aggregate_key] = {
                cohort: {
                    signal: (
                        statistics.mean(values)
                        if values and all(value is not None for value in values)
                        else None
                    )
                    for signal, values in (
                        (
                            signal,
                            [
                                row["verification_validation"][aggregate_key][cohort][signal]
                                for row in group
                            ],
                        )
                        for signal in group[0]["verification_validation"][aggregate_key][cohort]
                    )
                }
                for cohort in group[0]["verification_validation"][aggregate_key]
            }
        verification_summary["risk_coverage_curves_by_seed"] = {
            str(row["seed"]): row["verification_validation"]["risk_coverage_curve"]
            for row in group
        }
        verification_summary["false_acceptance_by_negative_cohort"] = {
            cohort: statistics.mean(
                row["negative_cohort_audit"][cohort]["false_acceptance"]
                for row in group
            )
            for cohort in group[0]["negative_cohort_audit"]
        }
        summary["verification_evaluation_by_dg_mode"][mode] = verification_summary
        summary["corruption_stage_diagnostics_by_dg_mode"][mode] = {
            stage: {
                metric: (
                    statistics.mean(
                        row["corruption_stage_diagnostics"][stage][metric]
                        for row in group
                        if row["corruption_stage_diagnostics"][stage][metric] is not None
                    )
                    if any(
                        row["corruption_stage_diagnostics"][stage][metric] is not None
                        for row in group
                    )
                    else None
                )
                for metric in group[0]["corruption_stage_diagnostics"][stage]
            }
            for stage in group[0]["corruption_stage_diagnostics"]
        }
    for metric in metrics:
        rates = [row["metrics"][metric] for row in groups["False"]]
        spikes = [row["metrics"][metric] for row in groups["True"]]
        summary["paired_spiking_minus_rate"][metric] = [b - a for a, b in zip(rates, spikes)]
    summary["resource_summary"] = {
        mode: {
            "persistent_bytes_mean": statistics.mean(row["persistent_model_bytes"] for row in group),
            "write_seconds_mean": statistics.mean(row["write_seconds"] for row in group),
            "updates_mean": statistics.mean(row["synaptic_update_count"] for row in group),
            "ca3_state_completion_bytes_mean": statistics.mean(
                row["ca3_state_completion_persistent_bytes"]
                for row in group
            ),
            "ca3_state_completion_inference_bytes_mean": statistics.mean(
                row["ca3_state_completion_inference_bytes"]
                for row in group
            ),
            "ca3_state_completion_acquisition_bytes_mean": statistics.mean(
                row["ca3_state_completion_acquisition_bytes"]
                for row in group
            ),
            "acquisition_temporary_view_bytes_mean": statistics.mean(
                row["acquisition_temporary_view_bytes"]
                for row in group
            ),
            "corrupted_recall_latency_seconds_mean": statistics.mean(
                row["corrupted_recall_latency_seconds_mean"]
                for row in group
            ),
            "corrupted_recall_temporary_peak_bytes_max": max(
                row["corrupted_recall_temporary_peak_bytes_max"]
                for row in group
            ),
            "direct_multiview_rls_bytes_mean": statistics.mean(
                row["direct_multiview_rls"]["persistent_bytes"]
                for row in group
            ),
            "kernel_associative_bytes_mean": statistics.mean(
                row["kernel_associative_memory"]["persistent_bytes"]
                for row in group
            ),
            "masked_nearest_neighbor_bytes_mean": statistics.mean(
                row["masked_nearest_neighbor"]["persistent_bytes"]
                for row in group
            ),
        }
        for mode, group in groups.items()
    }
    output = Path(output_root)
    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (output / "per_seed.jsonl").write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8"
    )
    package_root = Path(__file__).resolve().parents[1]
    source_hashes = {
        str(path.relative_to(package_root)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(package_root.rglob("*.py"))
        if "tests" not in path.relative_to(package_root).parts
    }
    protocol_payload = {
        "version": PROTOCOL_VERSION,
        "seeds": list(seeds),
        "load": load,
        "corruption_rate": corruption,
        "ca3_completion_method": completion_method,
        "ca3_completion_feature_scale": completion_feature_scale,
        "ca3_completion_regularization": completion_regularization,
        "ca3_corruption_likelihood": corruption_likelihood,
        "modalities": ["sql", "graph", "text"],
        "corruption_channel": (
            "independent fixed-count sign flips in each present modality and observable context; "
            f"per-channel rate {corruption:.6g}"
        ),
    }
    protocol_sha256 = hashlib.sha256(
        json.dumps(protocol_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    manifest = {
        "protocol_version": PROTOCOL_VERSION,
        "protocol_sha256": protocol_sha256,
        "package_source_sha256": source_hashes,
        "seeds": list(seeds),
        "load": load,
        "corruption_rate": corruption,
        "spiking_and_rate_modes_use_paired_seed_and_observation_streams": True,
        "targets_passed_to_recall": False,
        "episode_lookup_in_recall": False,
        "replay": "disabled",
        "baseline_training": "same fixed synthetic acquisition stream; in-sample diagnostics",
        "dataset_stream_hashes": {
            str(row["seed"]): row["stream_sha256"]
            for row in rows
            if row["spiking_dg"] is False
        },
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    sample = NeuroRAGMemory(V3Config(sql_dim=16, graph_dim=16, text_dim=16, dg_dim=64, ca3_dim=64))
    summary["serialization_file_bytes"] = save_memory(sample, output / "empty_model.npz")
    (output / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the canonical V3 synthetic benchmark.")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    parser.add_argument("--load", type=int, default=24)
    parser.add_argument("--corruption", type=float, default=0.15)
    parser.add_argument(
        "--completion-method",
        choices=(
            "linear",
            "random_features",
            "sparse_competitive",
            "precompetition_dg",
            "ec_mask_aware",
        ),
        default="linear",
    )
    parser.add_argument("--completion-feature-scale", type=float, default=2.0)
    parser.add_argument("--completion-regularization", type=float, default=1e-3)
    parser.add_argument(
        "--corruption-likelihood",
        choices=("independent", "fixed_count"),
        default="independent",
    )
    parser.add_argument("--output-root", default="outputs/neuro_rag_v3")
    args = parser.parse_args()
    result = run_benchmark(
        seeds=tuple(args.seeds),
        load=args.load,
        corruption=args.corruption,
        completion_method=args.completion_method,
        completion_feature_scale=args.completion_feature_scale,
        completion_regularization=args.completion_regularization,
        corruption_likelihood=args.corruption_likelihood,
        output_root=args.output_root,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
