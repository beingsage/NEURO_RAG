from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
import time

import numpy as np

from neuro_rag_v3.benchmarks.baselines import (
    kernel_ridge_fit,
    kernel_ridge_predict,
    sequential_rls_fit,
)
from neuro_rag_v3.benchmarks.oracle import BayesianCompatibilityOracle
from neuro_rag_v3.benchmarks.run import (
    _corrupt,
    _observation,
    _calibrate_verifier,
    _train_dg_on_development,
    _tune_ca1_learning_rate,
)
from neuro_rag_v3.config import V3Config
from neuro_rag_v3.hippocampus.ca1 import CA1Readout
from neuro_rag_v3.hippocampus.dg import DentateGyrus
from neuro_rag_v3.learning.associative import SequentialRLS
from neuro_rag_v3.learning.associative import normalized_error
from neuro_rag_v3.memory import NeuroRAGMemory
from neuro_rag_v3.observation.schema import MODALITIES, MultimodalObservation

PROTOCOL_VERSION = "v3-scientific-decision-01"
EVALUATION_SEEDS = tuple(range(500, 510))
SPARSITY_LEVELS = (0.05, 0.10, 0.20, 0.40, 1.0)


def _stream(seed: int, load: int = 24) -> tuple[list[dict], list[MultimodalObservation], list[np.ndarray], np.random.Generator]:
    dimensions = 16
    rng = np.random.default_rng(seed * 104729 + 71)
    rows = [
        {
            **{name: rng.normal(size=dimensions) for name in ("sql", "graph", "text")},
            "context": None,
        }
        for _ in range(load)
    ]
    if load >= 4:
        rows[2]["sql"] = rows[1]["sql"].copy()
        rows[2]["graph"] = rows[1]["graph"].copy()
    for index in range(1, load):
        rows[index]["context"] = rows[index - 1]["text"].copy()
    payloads = [rng.normal(size=8) for _ in range(load)]
    observations = [_observation(row) for row in rows]
    return rows, observations, payloads, rng


def _near_duplicate(
    row: dict,
    rng: np.random.Generator,
    sigma: float = 0.01,
) -> MultimodalObservation:
    values = {
        name: row[name] + rng.normal(scale=sigma, size=row[name].shape)
        for name in MODALITIES
    }
    return MultimodalObservation(values, context=row["context"])


def _valid_unstored(row: dict, rng: np.random.Generator) -> MultimodalObservation:
    values = {name: rng.normal(size=16) for name in MODALITIES}
    return MultimodalObservation(values, context=row["context"])


def _oracle_study(
    seed: int,
    rows: list[dict],
    observations: list[MultimodalObservation],
    payloads: list[np.ndarray],
    rng: np.random.Generator,
) -> dict[str, object]:
    oracle = BayesianCompatibilityOracle(
        observations,
        np.stack(payloads),
        corruption_rate=0.15,
        near_duplicate_sigma=0.01,
        stored_prior=0.5,
        near_duplicate_prior=0.5,
    )
    positives = []
    for index, observation in enumerate(observations):
        positives.append((_corrupt(observation, rng, 0.15), index))
    negatives = {
        "near_duplicate_unstored": [
            _near_duplicate(row, rng) for row in rows
        ],
        "valid_unstored": [
            _valid_unstored(row, rng) for row in rows
        ],
    }
    ambiguous = MultimodalObservation({
        "sql": rows[1]["sql"],
        "graph": rows[1]["graph"],
        "text": None,
    })
    compatible_ambiguous = tuple(
        index
        for index, reference in enumerate(observations)
        if all(
            ambiguous.values[name] is None
            or np.array_equal(ambiguous.values[name], reference.values[name])
            for name in MODALITIES
        )
    )
    frontier = oracle.risk_coverage(positives, negatives)
    ambiguous_payload_nre = oracle.expected_payload_nre(
        oracle.posterior(ambiguous, channel="exact")
    )
    return {
        "seed": seed,
        "explicit_hypotheses": {
            "stored_episode_count": len(observations),
            "unstored_observation": {
                "prior": 0.5,
                "mixture": {
                    "independent_standard_normal": 0.5,
                    "near_duplicate_gaussian_sigma": 0.01,
                },
            },
            "stored_memory_prior": 0.5,
            "corruption_channel": "exact fixed-count sign flips per observed modality/context",
            "ambiguity_query_compatible_episodes": list(compatible_ambiguous),
            "ambiguity_query_episode_posterior": (
                [1.0 / len(compatible_ambiguous) if i in compatible_ambiguous else 0.0
                 for i in range(len(observations))]
                if compatible_ambiguous
                else [0.0] * len(observations)
            ),
            "ambiguous_query_minimum_expected_payload_nre": ambiguous_payload_nre,
        },
        **frontier,
    }


def _dense_code(dg: DentateGyrus, ec_vector: np.ndarray, sparsity: float) -> np.ndarray:
    drive = dg.weights @ ec_vector - dg.homeostatic_bias
    code = np.maximum(drive, 0.0)
    if not np.any(code):
        shifted = drive - float(np.max(drive))
        code = np.exp(np.clip(shifted, -60.0, 0.0))
    active_count = min(
        dg.output_dim,
        max(1, int(round(dg.output_dim * sparsity))),
    )
    winners = np.argpartition(code, code.size - active_count)[-active_count:]
    sparse = np.zeros_like(code)
    sparse[winners] = np.maximum(code[winners], 1e-12)
    code = sparse
    norm = float(np.linalg.norm(code))
    return code / norm if norm > 0.0 else code


def _sparsity_sweep(
    seed: int,
    rows: list[dict],
    observations: list[MultimodalObservation],
    payloads: list[np.ndarray],
    corruption_queries: list[MultimodalObservation],
) -> dict[str, object]:
    base = V3Config(
        sql_dim=16,
        graph_dim=16,
        text_dim=16,
        context_dim=16,
        dg_dim=64,
        dg_sparsity=0.05,
        ca3_dim=64,
        ca3_sparsity=0.125,
        payload_dims=(("episodic", 8),),
        seed=seed,
        ca1_acquisition="rls_full",
        ca1_regularization=1e-3,
    )
    ec = NeuroRAGMemory(base).ec
    results = {}
    for sparsity in SPARSITY_LEVELS:
        dg = DentateGyrus(ec.output_dim, base.dg_dim, sparsity, seed=seed)
        # This controlled sweep changes only the number of retained units.
        dg.k = max(1, int(round(dg.output_dim * sparsity)))
        memory = NeuroRAGMemory(base)
        memory.dg.weights[...] = dg.weights
        memory.dg.k = dg.k
        states = []
        active_counts = []
        for observation in observations:
            encoded = memory.ec.encode(observation)
            code = _dense_code(memory.dg, encoded.vector, sparsity)
            active_counts.append(int(np.count_nonzero(code)))
            states.append(memory.ca3.feedforward(code))
        readout = CA1Readout(
            base.ca3_dim,
            {"payload/episodic": 8},
            acquisition="rls_full",
            regularization=base.ca1_regularization,
        )
        interference = []
        write_seconds = 0.0
        previous_errors: list[float] = []
        for index, (state, payload) in enumerate(zip(states, payloads)):
            before = [
                normalized_error(
                    readout.predict(old_state)["payload/episodic"],
                    payloads[old_index],
                )
                for old_index, old_state in enumerate(states[:index])
            ]
            started = time.perf_counter()
            readout.train(state, {"payload/episodic": payload})
            write_seconds += time.perf_counter() - started
            after = [
                normalized_error(
                    readout.predict(old_state)["payload/episodic"],
                    payloads[old_index],
                )
                for old_index, old_state in enumerate(states[:index])
            ]
            interference.extend(
                max(0.0, next_error - prior_error)
                for prior_error, next_error in zip(before, after)
            )
        clean_matrix = np.stack(states)
        noisy_states = []
        for query in corruption_queries:
            ec_query = memory.ec.encode(query)
            code = _dense_code(memory.dg, ec_query.vector, sparsity)
            noisy_states.append(memory.ca3.feedforward(code))
        noisy_matrix = np.stack(noisy_states)
        pairwise = clean_matrix @ clean_matrix.T
        norms = np.maximum(np.linalg.norm(clean_matrix, axis=1), 1e-12)
        pairwise = pairwise / np.maximum(norms[:, None] * norms[None, :], 1e-12)
        np.fill_diagonal(pairwise, np.nan)
        corrupted_similarities = np.asarray([
            noisy_matrix[index] @ clean_matrix.T
            / np.maximum(
                np.linalg.norm(noisy_matrix[index]) * norms,
                1e-12,
            )
            for index in range(len(observations))
        ])
        corrupt_prediction = np.argmax(corrupted_similarities, axis=1)
        corrupt_nre = [
            normalized_error(
                readout.predict(noisy_matrix[index])["payload/episodic"],
                payloads[index],
            )
            for index in range(len(payloads))
        ]
        final_errors = [
            normalized_error(
                readout.predict(state)["payload/episodic"],
                payload,
            )
            for state, payload in zip(states, payloads)
        ]
        active_mean = float(np.mean(active_counts))
        downstream_operations = int(
            sum(count * (1 + 8) for count in active_counts)
        )
        results[f"{sparsity:.2f}"] = {
            "nominal_activity": sparsity,
            "observed_active_fraction_mean": active_mean / dg.output_dim,
            "same_episode_corruption_cosine_mean": float(np.mean([
                corrupted_similarities[i, i] for i in range(len(observations))
            ])),
            "between_episode_cosine_mean": float(np.nanmean(pairwise)),
            "corruption_identity_accuracy": float(np.mean(
                corrupt_prediction == np.arange(len(observations))
            )),
            "corrupted_payload_nre": float(np.mean(corrupt_nre)),
            "complete_payload_nre": float(np.mean(final_errors)),
            "backward_interference_nre": float(np.mean(interference)) if interference else 0.0,
            "mean_active_dg_units": active_mean,
            "active_dg_to_ca3_and_ca1_operations": downstream_operations,
            "dense_dg_encoder_multiply_adds": int(
                len(observations) * dg.output_dim * dg.input_dim
            ),
            "active_outgoing_synaptic_operations": downstream_operations,
            "persistent_inference_bytes": int(
                memory.dg.weights.nbytes
                + memory.ca3.feedforward_weights.nbytes
                + memory.ca3.recurrent_weights.nbytes
                + sum(readout.weights[key].nbytes for key in readout.weights)
            ),
            "persistent_acquisition_bytes": int(
                sum(
                    value.nbytes
                    for value in readout.inverse_covariances.values()
                )
            ),
            "ca1_updates": readout.update_count,
            "ca1_acquisition_seconds": write_seconds,
        }
    return {"seed": seed, "levels": results}


def _observation_evidence(
    memory: NeuroRAGMemory,
    observation: MultimodalObservation,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return memory._evidence_inputs(observation)


def _projected_residual(
    memory: NeuroRAGMemory,
    state: np.ndarray,
    evidence: np.ndarray,
    mask: np.ndarray,
    reliability: np.ndarray,
    groups: np.ndarray,
    *,
    evidence_weight: float,
    sparsity_weight: float,
) -> float:
    ca3 = memory.ca3
    decoder = memory.ca3_decoder
    if (
        evidence.size != decoder.shape[0]
        or mask.size != decoder.shape[0]
        or reliability.size != decoder.shape[0]
        or groups.size != decoder.shape[0]
        or state.size != ca3.output_dim
    ):
        raise ValueError("projected residual inputs have incompatible shapes")
    symmetric = 0.5 * (ca3.recurrent_weights + ca3.recurrent_weights.T)
    weighted = mask.astype(np.float64) * reliability
    curvature = decoder.T @ (weighted[:, None] * decoder)
    step = min(
        0.2,
        1.0 / (
            1.0
            + float(np.linalg.norm(symmetric, ord=2))
            + evidence_weight
            / memory.config.observation_noise_variance
            * float(np.linalg.norm(curvature, ord=2))
        ),
    )
    _loss, evidence_gradient = ca3._evidence_loss_and_gradient(
        decoder @ state,
        evidence,
        mask,
        reliability,
        memory.config.observation_noise_variance,
        memory.config.observation_sign_flip_probability,
        memory.config.ca3_corruption_likelihood,
        groups,
    )
    gradient = -symmetric @ state + evidence_weight * decoder.T @ evidence_gradient
    proximal = np.maximum(state - step * gradient - step * sparsity_weight, 0.0)
    keep = np.argsort(proximal)[-min(ca3.k, proximal.size):]
    selected = np.zeros_like(proximal)
    selected[keep] = proximal[keep]
    radius = max(float(np.linalg.norm(state)), 1.0)
    norm = float(np.linalg.norm(selected))
    if norm > radius:
        selected *= radius / norm
    return float(np.linalg.norm(state - selected) / step)


def _mask_aware_initialization(
    memory: NeuroRAGMemory,
    evidence: np.ndarray,
    mask: np.ndarray,
    reliability: np.ndarray,
) -> np.ndarray:
    decoder = memory.ca3_decoder
    weights = mask.astype(np.float64) * reliability
    normal = decoder.T @ (weights[:, None] * decoder) + 1e-3 * np.eye(decoder.shape[1])
    return np.linalg.solve(normal, decoder.T @ (weights * evidence))


def _project_ca3_feasible(
    state: np.ndarray,
    *,
    active_limit: int,
    radius: float,
) -> np.ndarray:
    value = np.maximum(np.asarray(state, dtype=np.float64).reshape(-1), 0.0)
    if active_limit < 1 or active_limit > value.size or radius <= 0.0:
        raise ValueError("invalid CA3 feasibility constraint")
    keep = np.argsort(value)[-active_limit:]
    projected = np.zeros_like(value)
    projected[keep] = value[keep]
    norm = float(np.linalg.norm(projected))
    if norm > radius:
        projected *= radius / norm
    return projected


def _acquire_canonical_memory(
    seed: int,
    spiking: bool,
    observations: list[MultimodalObservation],
    payloads: list[np.ndarray],
) -> tuple[NeuroRAGMemory, float, dict[str, object]]:
    config = V3Config(
        sql_dim=16,
        graph_dim=16,
        text_dim=16,
        context_dim=16,
        dg_dim=64,
        dg_sparsity=0.125,
        ca3_dim=64,
        ca3_sparsity=0.125,
        payload_dims=(("episodic", 8),),
        seed=seed,
        enable_recurrence=False,
        ca1_acquisition="rls_full",
        ca1_regularization=1e-3,
        ca3_completion_method="random_features",
        ca3_completion_feature_scale=0.75,
        ca3_corruption_likelihood="fixed_count",
        observation_sign_flip_probability=0.15,
    )
    memory = NeuroRAGMemory(config)
    dg_development = _train_dg_on_development(
        memory,
        seed=seed + 100_000,
        corruption=0.15,
        spiking=spiking,
    )
    ca1_development = _tune_ca1_learning_rate(
        memory,
        seed=seed + 200_000,
        corruption=0.15,
        spiking=spiking,
    )
    verification_development = _calibrate_verifier(
        memory,
        seed=seed + 300_000,
        corruption=0.15,
        spiking=spiking,
    )
    memory.dg_frozen = True
    started = time.perf_counter()
    for observation, payload in zip(observations, payloads):
        memory.encode_episode(
            observation,
            {"episodic": payload},
            spiking=spiking,
        )
    acquisition_seconds = time.perf_counter() - started
    memory._pass_information_gate()
    memory.ca3.enable_recurrence()
    memory.recurrence_enabled = True
    return memory, acquisition_seconds, {
        "dg_development": dg_development,
        "ca1_development": ca1_development,
        "verification_development": verification_development,
    }


def _complementary_inference(
    seed: int,
    rows: list[dict],
    observations: list[MultimodalObservation],
    payloads: list[np.ndarray],
    corrupted_queries: list[MultimodalObservation],
) -> dict[str, object]:
    negative_rng = np.random.default_rng(seed * 6571 + 503)
    negatives: dict[str, list[MultimodalObservation]] = {
        name: [] for name in (
            "valid_unstored",
            "corrupted_unstored",
            "partial_unstored",
            "unseen_mask_unstored",
            "near_duplicate_unstored",
            "conflicting",
        )
    }
    for index, row in enumerate(rows):
        random_row = {
            name: negative_rng.normal(size=16) for name in MODALITIES
        }
        random_row["context"] = row["context"]
        random_observation = _observation(random_row)
        negatives["valid_unstored"].append(random_observation)
        negatives["corrupted_unstored"].append(
            _corrupt(random_observation, negative_rng, 0.15)
        )
        negatives["partial_unstored"].append(
            _observation(random_row, omit="graph")
        )
        negatives["unseen_mask_unstored"].append(
            _observation(random_row, omit="sql")
        )
        negatives["near_duplicate_unstored"].append(
            _near_duplicate(row, negative_rng)
        )
        negatives["conflicting"].append(MultimodalObservation({
            "sql": row["sql"],
            "graph": None,
            "text": rows[(index + 1) % len(rows)]["text"],
        }, context=row["context"]))
    negatives["ambiguous"] = [MultimodalObservation({
        "sql": rows[1]["sql"],
        "graph": rows[1]["graph"],
        "text": None,
    })]
    results = {}
    for spiking in (False, True):
        memory, acquisition_seconds, development = _acquire_canonical_memory(
            seed,
            spiking,
            observations,
            payloads,
        )
        recall_seconds = 0.0
        canonical_states = []
        for observation in observations:
            ec_state = memory.ec.encode(observation)
            dg_state = (
                memory.dg.spiking_encode(ec_state.vector, update_usage=False)
                if spiking
                else memory.dg.encode(ec_state.vector, update_usage=False)
            )
            canonical_states.append(memory.ca3.feedforward(dg_state))
        canonical_matrix = np.stack(canonical_states)
        cohort_results = {
            name: {
                initialization: {
                    key: []
                    for key in (
                        "payload_nre",
                        "identity_accuracy",
                        "projected_stationarity_residual",
                        "iterations",
                        "final_energy",
                        "sparse_constraint",
                    )
                }
                for initialization in (
                    "sparse_dg",
                    "precompetition_dg",
                    "mask_aware_ec",
                )
            }
            for name in ("complete", "identifying_partial", "unseen_mask", "corrupted")
        }
        selected_hypotheses = {name: [] for name in cohort_results}
        selected_results = {
            cohort: {
                key: []
                for key in (
                    "payload_nre",
                    "identity_accuracy",
                    "projected_stationarity_residual",
                    "iterations",
                    "final_energy",
                    "sparse_constraint",
                )
            }
            for cohort in cohort_results
        }
        for index, row in enumerate(rows):
            partial = _observation(row, omit="graph")
            unseen = _observation(row, omit="sql")
            corrupted = corrupted_queries[index]
            for cohort, query in (
                ("complete", observations[index]),
                ("identifying_partial", partial),
                ("unseen_mask", unseen),
                ("corrupted", corrupted),
            ):
                ec, dg_code, _ = memory._encode(
                    query,
                    spiking=spiking,
                    update_usage=False,
                    state_completion=False,
                    refine_recurrence=False,
                )
                sparse_start = memory.ca3.feedforward(dg_code)
                precompetition_start = memory.ca3.feedforward(
                    memory.dg.precompetition(ec.vector)
                )
                evidence, mask, reliability = _observation_evidence(memory, query)
                ec_start = _mask_aware_initialization(
                    memory,
                    evidence,
                    mask,
                    reliability,
                )
                starts = {
                    "sparse_dg": sparse_start,
                    "precompetition_dg": precompetition_start,
                    "mask_aware_ec": ec_start,
                }
                candidates = []
                groups = memory._evidence_group_ids(query)
                for name, initial in starts.items():
                    feasible_initial = _project_ca3_feasible(
                        initial,
                        active_limit=memory.ca3.k,
                        radius=max(float(np.linalg.norm(initial)), 1.0),
                    )
                    started = time.perf_counter()
                    completed = memory.ca3.complete(
                        feasible_initial,
                        evidence,
                        mask,
                        reliability,
                        memory.ca3_decoder,
                        evidence_weight=memory.config.evidence_weight,
                        observation_noise_variance=memory.config.observation_noise_variance,
                        sign_flip_probability=memory.config.observation_sign_flip_probability,
                        corruption_likelihood=memory.config.ca3_corruption_likelihood,
                        evidence_groups=groups,
                        sparsity_weight=0.01,
                        steps=memory.config.recurrent_steps,
                        enabled=True,
                    )
                    recall_seconds += time.perf_counter() - started
                    diagnostics = dict(memory.ca3.last_completion)
                    residual = _projected_residual(
                        memory,
                        completed,
                        evidence,
                        mask,
                        reliability,
                        groups,
                        evidence_weight=memory.config.evidence_weight,
                        sparsity_weight=0.01,
                    )
                    energy = memory.ca3.energy(
                        completed,
                        evidence,
                        mask,
                        reliability,
                        memory.ca3_decoder,
                        memory.config.evidence_weight,
                        0.01,
                        observation_noise_variance=memory.config.observation_noise_variance,
                        sign_flip_probability=memory.config.observation_sign_flip_probability,
                        corruption_likelihood=memory.config.ca3_corruption_likelihood,
                        evidence_groups=groups,
                    )
                    target = payloads[index]
                    prediction = memory.ca1.predict(completed)["payload/episodic"]
                    scores = (
                        canonical_matrix @ completed
                        / np.maximum(
                            np.linalg.norm(canonical_matrix, axis=1)
                            * np.linalg.norm(completed),
                            1e-12,
                        )
                    )
                    cohort_results[cohort][name]["payload_nre"].append(
                        normalized_error(prediction, target)
                    )
                    cohort_results[cohort][name]["identity_accuracy"].append(
                        float(int(np.argmax(scores)) == index)
                    )
                    cohort_results[cohort][name][
                        "projected_stationarity_residual"
                    ].append(residual)
                    cohort_results[cohort][name]["iterations"].append(
                        float(diagnostics["iterations"])
                    )
                    cohort_results[cohort][name]["final_energy"].append(
                        float(energy)
                    )
                    cohort_results[cohort][name]["sparse_constraint"].append(
                        float(np.count_nonzero(completed) <= memory.ca3.k)
                    )
                    candidates.append((energy, name))
                chosen_name = min(candidates, key=lambda candidate: candidate[0])[1]
                selected_hypotheses[cohort].append(chosen_name)
                for metric, values in cohort_results[cohort][chosen_name].items():
                    selected_results[cohort][metric].append(values[-1])
        results["spiking_dg" if spiking else "rate_dg"] = {
            cohort: {
                **{
                    initialization: {
                        key: statistics.mean(values) if values else 0.0
                        for key, values in metrics.items()
                    }
                    for initialization, metrics in cohort_metrics.items()
                },
                "energy_selected_multiple_hypotheses": {
                    key: statistics.mean(values) if values else 0.0
                    for key, values in selected_results[cohort].items()
                },
                "energy_selected_hypothesis_counts": {
                    name: selected_hypotheses[cohort].count(name)
                    for name in (
                        "sparse_dg",
                        "precompetition_dg",
                        "mask_aware_ec",
                    )
                },
            }
            for cohort, cohort_metrics in cohort_results.items()
        }
        results["spiking_dg" if spiking else "rate_dg"]["development_selection"] = {
            "retained_trained_encoder": development["dg_development"][
                "retained_trained_encoder"
            ],
            "selected_ca1_learning_rate": development["ca1_development"][
                "selected"
            ]["learning_rate"],
            "verification_non_reject_all": development[
                "verification_development"
            ]["calibration_non_reject_all"],
        }
        positive_queries = [
            _observation(row, omit="graph") for row in rows
        ]
        accepted_errors = []
        accepted_positive = 0
        for query, payload in zip(positive_queries, payloads):
            started = time.perf_counter()
            recalled = memory.retrieve(query, spiking=spiking)
            recall_seconds += time.perf_counter() - started
            if recalled.decision.value == "RECALL":
                accepted_positive += 1
                accepted_errors.append(
                    normalized_error(recalled.payloads["episodic"], payload)
                )
        false_acceptance = {}
        for cohort, cohort_queries in negatives.items():
            accepted = 0
            for query in cohort_queries:
                started = time.perf_counter()
                recalled = memory.retrieve(query, spiking=spiking)
                recall_seconds += time.perf_counter() - started
                accepted += int(recalled.decision.value == "RECALL")
            false_acceptance[cohort] = (
                accepted / len(cohort_queries) if cohort_queries else 0.0
            )
        results["spiking_dg" if spiking else "rate_dg"]["verification"] = {
            "identifying_coverage": accepted_positive / len(positive_queries),
            "accepted_payload_nre": (
                float(np.mean(accepted_errors)) if accepted_errors else None
            ),
            "false_acceptance_by_cohort": false_acceptance,
            "maximum_negative_false_acceptance": max(false_acceptance.values()),
        }
        results["spiking_dg" if spiking else "rate_dg"]["resources"] = {
            "total_persistent_bytes": memory.persistent_bytes,
            "inference_only_bytes": max(
                0,
                memory.persistent_bytes
                - memory.ca1.persistent_bytes
                + sum(
                    value.nbytes
                    for value in memory.ca1.inverse_covariances.values()
                )
                - memory.ca3.state_completion_persistent_bytes
                + memory.ca3.state_completion_inference_bytes,
            ),
            "continual_acquisition_state_bytes": int(
                sum(
                    value.nbytes
                    for value in memory.ca1.inverse_covariances.values()
                )
                + memory.ca3.state_completion_persistent_bytes
                - memory.ca3.state_completion_inference_bytes
            ),
            "ca3_completion_inference_bytes": memory.ca3.state_completion_inference_bytes,
            "ca3_completion_acquisition_bytes": (
                memory.ca3.state_completion_persistent_bytes
                - memory.ca3.state_completion_inference_bytes
            ),
            "ca1_weight_bytes": sum(
                value.nbytes for value in memory.ca1.weights.values()
            ),
            "ca1_acquisition_covariance_bytes": sum(
                value.nbytes for value in memory.ca1.inverse_covariances.values()
            ),
            "acquisition_seconds": acquisition_seconds,
            "three_hypothesis_recall_seconds": recall_seconds,
            "acquisition_updates": memory.acquisition_updates,
            "completion_view_updates": sum(memory.ca3.state_completion_updates.values()),
        }
    return {"seed": seed, "cohorts": results}


def _masked_observation_distance(
    query: MultimodalObservation,
    reference: MultimodalObservation,
) -> float:
    squared = 0.0
    width = 0
    for modality in MODALITIES:
        observed = query.values[modality]
        candidate = reference.values[modality]
        if observed is None:
            continue
        if candidate is None or candidate.shape != observed.shape:
            return float("inf")
        squared += float(np.sum((observed - candidate) ** 2))
        width += observed.size
    if query.context is not None:
        if reference.context is None or reference.context.shape != query.context.shape:
            return float("inf")
        squared += float(np.sum((query.context - reference.context) ** 2))
        width += query.context.size
    return math.sqrt(squared / max(width, 1))


def _conventional_baselines(
    seed: int,
    observations: list[MultimodalObservation],
    payloads: list[np.ndarray],
    queries_by_cohort: dict[str, list[MultimodalObservation]],
) -> dict[str, object]:
    config = V3Config(
        sql_dim=16,
        graph_dim=16,
        text_dim=16,
        context_dim=16,
        dg_dim=64,
        dg_sparsity=0.125,
        ca3_dim=64,
        ca3_sparsity=0.125,
        payload_dims=(("episodic", 8),),
        seed=seed,
        ca1_regularization=1e-3,
    )
    encoder = NeuroRAGMemory(config).ec
    keys = np.stack([encoder.encode(observation).vector for observation in observations])
    targets = np.stack(payloads)
    rls = SequentialRLS(keys.shape[1], targets.shape[1], regularization=1e-3)
    rls_started = time.perf_counter()
    for key, target in zip(keys, targets):
        rls.update(key, target)
    rls_acquisition_seconds = time.perf_counter() - rls_started
    kernel_started = time.perf_counter()
    kernel = kernel_ridge_fit(keys, targets, ridge=1e-3)
    kernel_fit_seconds = time.perf_counter() - kernel_started
    measurements: dict[str, object] = {
        "direct_mask_aware_rls": {
            "persistent_inference_bytes": rls.weights.nbytes,
            "persistent_acquisition_bytes": rls.covariance.nbytes,
            "acquisition_updates": rls.update_count,
            "acquisition_seconds": rls_acquisition_seconds,
            "recall_seconds_by_cohort": {},
            "payload_nre_by_cohort": {},
        },
        "kernel_associative_memory": {
            "persistent_inference_bytes": int(
                kernel[0].nbytes + kernel[1].nbytes + np.asarray(kernel[2]).nbytes
            ),
            "persistent_acquisition_bytes": 0,
            "acquisition_updates": 0,
            "fit_seconds_batch": kernel_fit_seconds,
            "recall_seconds_by_cohort": {},
            "payload_nre_by_cohort": {},
            "acquisition_protocol": "batch kernel ridge fit",
        },
        "masked_nearest_neighbor": {
            "persistent_inference_bytes": int(keys.nbytes + targets.nbytes),
            "persistent_acquisition_bytes": 0,
            "acquisition_updates": len(keys),
            "recall_seconds_by_cohort": {},
            "payload_nre_by_cohort": {},
            "inference_uses_candidate_memory": True,
        },
    }
    for cohort, queries in queries_by_cohort.items():
        direct_errors = []
        kernel_errors = []
        nearest_errors = []
        direct_seconds = 0.0
        kernel_seconds = 0.0
        nearest_seconds = 0.0
        for query in queries:
            query_key = encoder.encode(query).vector
            started = time.perf_counter()
            direct_prediction = rls.predict(query_key)
            direct_seconds += time.perf_counter() - started
            direct_errors.append(
                normalized_error(
                    direct_prediction,
                    targets[min(len(direct_errors), len(targets) - 1)],
                )
            )
            started = time.perf_counter()
            kernel_prediction = kernel_ridge_predict(kernel, query_key[None, :])[0]
            kernel_seconds += time.perf_counter() - started
            # Cohort queries are in episode order; targets are evaluation-only.
            target = targets[min(len(kernel_errors), len(targets) - 1)]
            kernel_errors.append(normalized_error(kernel_prediction, target))
            started = time.perf_counter()
            distances = np.asarray([
                _masked_observation_distance(query, reference)
                for reference in observations
            ])
            nearest = int(np.argmin(distances))
            nearest_seconds += time.perf_counter() - started
            nearest_errors.append(normalized_error(targets[nearest], target))
        measurements["direct_mask_aware_rls"]["payload_nre_by_cohort"][cohort] = (
            float(np.mean(direct_errors))
        )
        measurements["kernel_associative_memory"]["payload_nre_by_cohort"][cohort] = (
            float(np.mean(kernel_errors))
        )
        measurements["masked_nearest_neighbor"]["payload_nre_by_cohort"][cohort] = (
            float(np.mean(nearest_errors))
        )
        measurements["direct_mask_aware_rls"]["recall_seconds_by_cohort"][cohort] = direct_seconds
        measurements["kernel_associative_memory"]["recall_seconds_by_cohort"][cohort] = kernel_seconds
        measurements["masked_nearest_neighbor"]["recall_seconds_by_cohort"][cohort] = nearest_seconds
    return measurements


def _aggregate_tree(values: list[object]) -> object:
    if not values:
        return None
    if all(isinstance(value, dict) for value in values):
        common_keys = set.intersection(*(set(value) for value in values))
        return {
            key: _aggregate_tree([value[key] for value in values])
            for key in sorted(common_keys)
        }
    if all(isinstance(value, list) for value in values):
        lengths = {len(value) for value in values}
        if len(lengths) != 1:
            return None
        return [
            _aggregate_tree([value[index] for value in values])
            for index in range(next(iter(lengths)))
        ]
    if all(isinstance(value, bool) for value in values):
        return {"rate": float(np.mean(values))}
    if all(isinstance(value, (int, float, np.number)) for value in values):
        numeric = np.asarray(values, dtype=np.float64)
        return {
            "mean": float(np.mean(numeric)),
            "std": float(np.std(numeric)),
            "minimum": float(np.min(numeric)),
            "maximum": float(np.max(numeric)),
        }
    return None


def run_scientific_decision(
    *,
    seeds: tuple[int, ...] = EVALUATION_SEEDS,
    load: int = 24,
    output_root: str | Path = "outputs/neuro_rag_v3/scientific_decision_v1",
) -> dict[str, object]:
    if not seeds or load != 24:
        raise ValueError("the bounded scientific study is fixed to load 24 and nonempty seeds")
    rows_out = []
    for seed in seeds:
        rows, observations, payloads, rng = _stream(seed, load)
        oracle = _oracle_study(seed, rows, observations, payloads, rng)
        query_rng = np.random.default_rng(seed * 8191 + 101)
        corrupted_queries = [
            _corrupt(observation, query_rng, 0.15)
            for observation in observations
        ]
        queries_by_cohort = {
            "complete": observations,
            "identifying_partial": [
                _observation(row, omit="graph") for row in rows
            ],
            "unseen_mask": [
                _observation(row, omit="sql") for row in rows
            ],
            "corrupted": corrupted_queries,
        }
        sparsity = _sparsity_sweep(
            seed,
            rows,
            observations,
            payloads,
            corrupted_queries,
        )
        intervention = _complementary_inference(
            seed,
            rows,
            observations,
            payloads,
            corrupted_queries,
        )
        baselines = _conventional_baselines(
            seed,
            observations,
            payloads,
            queries_by_cohort,
        )
        digest = hashlib.sha256()
        for row, payload in zip(rows, payloads):
            for name in (*MODALITIES, "context"):
                value = row.get(name)
                if value is not None:
                    digest.update(np.ascontiguousarray(value).view(np.uint8))
            digest.update(np.ascontiguousarray(payload).view(np.uint8))
        rows_out.append({
            "seed": seed,
            "stream_sha256": digest.hexdigest(),
            "oracle": oracle,
            "sparsity_sweep": sparsity,
            "complementary_inference": intervention,
            "conventional_baselines": baselines,
        })
    rates = [
        row["complementary_inference"]["cohorts"]["rate_dg"]
        for row in rows_out
    ]
    spiking = [
        row["complementary_inference"]["cohorts"]["spiking_dg"]
        for row in rows_out
    ]
    oracle_gate_passes = []
    learned_gate_passes = {"rate_dg": [], "spiking_dg": []}
    for row, rate_result, spiking_result in zip(rows_out, rates, spiking):
        oracle_points = row["oracle"]["frontier"]
        oracle_best = max(
            oracle_points,
            key=lambda point: point["identifying_coverage"],
        )
        oracle_far = max(
            oracle_best["false_acceptance_by_cohort"].values(),
            default=0.0,
        )
        oracle_gate_passes.append(
            oracle_best["identifying_coverage"] >= 0.90 and oracle_far <= 0.05
        )
        for label, result in (
            ("rate_dg", rate_result),
            ("spiking_dg", spiking_result),
        ):
            identification = result["verification"]
            nre_pass = all(
                result[cohort][
                    "energy_selected_multiple_hypotheses"
                ]["payload_nre"] <= 0.20
                for cohort in ("complete", "identifying_partial", "unseen_mask")
            )
            learned_gate_passes[label].append(
                identification["identifying_coverage"] >= 0.90
                and identification["maximum_negative_false_acceptance"] <= 0.05
                and nre_pass
            )
    aggregates = {
        key: _aggregate_tree([row[key] for row in rows_out])
        for key in (
            "oracle",
            "sparsity_sweep",
            "complementary_inference",
            "conventional_baselines",
        )
    }
    oracle_feasible = bool(oracle_gate_passes) and all(oracle_gate_passes)
    any_learned_gate_pass = any(
        passes and all(passes) for passes in learned_gate_passes.values()
    )
    if any_learned_gate_pass:
        decision = "functional_gates_passed; proceed only to the authorized capacity and temporal-spiking experiments"
    else:
        decision = "functional_gates_failed; stop optimizing V3 as a superior memory system and report the measured failure modes"
    summary: dict[str, object] = {
        "protocol_version": PROTOCOL_VERSION,
        "seeds": list(seeds),
        "load": load,
        "frozen_reference": "v3-synthetic-16 random_features scale 0.75 fixed_count",
        "ca1_changed": False,
        "higher_loads_run": False,
        "selection": "fixed from independent development seeds 101 and 103; no sweep selection",
        "per_seed": rows_out,
        "aggregate": aggregates,
        "gates": {
            "oracle_feasible": oracle_feasible,
            "oracle_feasible_seed_fraction": float(np.mean(oracle_gate_passes)),
            "learned_gate_pass_fraction": {
                name: float(np.mean(passes))
                for name, passes in learned_gate_passes.items()
            },
            "functional_gates_passed": any_learned_gate_pass,
            "thresholds": {
                "identifying_coverage_minimum": 0.90,
                "maximum_false_acceptance": 0.05,
                "complete_partial_unseen_mask_payload_nre_maximum": 0.20,
            },
        },
        "decision": decision,
    }
    output = Path(output_root)
    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the bounded V3 oracle, sparsity, and EC-DG intervention study."
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=list(EVALUATION_SEEDS))
    parser.add_argument("--load", type=int, default=24)
    parser.add_argument(
        "--output-root",
        default="outputs/neuro_rag_v3/scientific_decision_v1",
    )
    args = parser.parse_args()
    print(json.dumps(
        run_scientific_decision(
            seeds=tuple(args.seeds),
            load=args.load,
            output_root=args.output_root,
        ),
        indent=2,
        sort_keys=True,
    ))


if __name__ == "__main__":
    main()
