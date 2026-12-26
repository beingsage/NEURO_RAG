#!/usr/bin/env python3
"""Audit cross-modal write/query alignment and hidden-payload retrieval."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.run_iteration013_ca1_learning_study import _RLS, _feature_vector, _ridge_fit  # noqa: E402
from tools.run_recurrence_identity_study import _make_rows, _new_memory  # noqa: E402

REPRESENTATIONS = (
    "ec",
    "dg",
    "ca3_rate",
    "ca3_binary_support",
    "ca3_temporal_active",
)
COMMON_FEATURE_BUDGET = 128
TRAINING_MODES = ("full_write", "masked_write")
METHODS = ("online_tuned", "batch_ridge", "rls", "static_association", "direct_cue")
HIDDEN_FIELDS = ("salary", "city", "dept")
VISIBLE_FIELDS = ("age", "role")
CITY_CATEGORIES = ("Delhi", "Pune", "Jaipur", "Kochi", "Indore")
ONLINE_LEARNING_RATES = (0.001, 0.003, 0.01, 0.03, 0.1, 0.3)
ONLINE_UPDATE_BUDGETS = (1, 4, 12, 32)
SALARY_MIN = 42_000.0
SALARY_MAX = 218_000.0
SALARY_TOLERANCES = (5_000.0, 10_000.0)
RIDGE_LAMBDA = 1e-2
RLS_INITIAL_RIDGE = 1.0


def _cosine(left: np.ndarray, right: np.ndarray) -> float:
    denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
    return float(left @ right / denominator) if denominator > 1e-12 else 0.0


def _normalize(vector: np.ndarray) -> np.ndarray:
    value = np.asarray(vector, dtype=np.float64).reshape(-1)
    return value / max(float(np.linalg.norm(value)), 1e-12)


def _sql_key(row: Mapping[str, object], graph_edge: Sequence[object]) -> tuple[object, ...]:
    return tuple(row.get(field) for field in VISIBLE_FIELDS) + tuple(graph_edge)


def _payload_targets(rows: Sequence[Mapping[str, object]]) -> tuple[np.ndarray, dict[str, object]]:
    cities = list(CITY_CATEGORIES)
    unexpected_cities = {
        str(row["sql_row"]["city"]) for row in rows
    } - set(cities)
    if unexpected_cities:
        raise ValueError(f"unrecognized city target category: {sorted(unexpected_cities)}")
    departments = sorted({str(row["sql_row"]["dept"]) for row in rows})
    city_offsets = {value: index for index, value in enumerate(cities)}
    dept_offsets = {value: len(cities) + index for index, value in enumerate(departments)}
    salary_offset = len(cities) + len(departments)
    targets = np.zeros((len(rows), salary_offset + 1), dtype=np.float64)
    for index, row in enumerate(rows):
        sql = row["sql_row"]
        targets[index, city_offsets[str(sql["city"])]] = 1.0
        targets[index, dept_offsets[str(sql["dept"])]] = 1.0
        targets[index, salary_offset] = np.clip(
            (float(sql["salary"]) - SALARY_MIN) / (SALARY_MAX - SALARY_MIN), 0.0, 1.0
        )
    return targets, {
        "city_categories": cities,
        "department_categories": departments,
        "salary_output_index": salary_offset,
        "hidden_fields": list(HIDDEN_FIELDS),
        "visible_fields": list(VISIBLE_FIELDS),
    }


def _payload_metrics(
    prediction: np.ndarray,
    target: np.ndarray,
    metadata: Mapping[str, object],
    sql_row: Mapping[str, object],
) -> dict[str, object]:
    value = np.asarray(prediction, dtype=np.float64)
    cities = list(metadata["city_categories"])
    departments = list(metadata["department_categories"])
    salary_index = int(metadata["salary_output_index"])
    city_prediction = cities[int(np.argmax(value[:len(cities)]))]
    dept_start = len(cities)
    dept_prediction = departments[int(np.argmax(value[dept_start:salary_index]))]
    salary = SALARY_MIN + np.clip(value[salary_index], 0.0, 1.0) * (SALARY_MAX - SALARY_MIN)
    salary_error = abs(float(salary) - float(sql_row["salary"]))
    categorical_errors = int(city_prediction != sql_row["city"]) + int(
        dept_prediction != sql_row["dept"]
    )
    normalized_salary_error = salary_error / (SALARY_MAX - SALARY_MIN)
    return {
        "city_exact": bool(city_prediction == sql_row["city"]),
        "department_exact": bool(dept_prediction == sql_row["dept"]),
        "salary_absolute_error": float(salary_error),
        "salary_within_5000": bool(salary_error <= 5_000.0),
        "salary_within_10000": bool(salary_error <= 10_000.0),
        "payload_balanced_loss": float(
            (categorical_errors / 2.0 + normalized_salary_error) / 2.0
        ),
        "output_mse": float(np.mean((value - target) ** 2)),
    }


def _feature_dropout(vector: np.ndarray, fraction: float, seed: int) -> np.ndarray:
    if fraction <= 0.0:
        return np.asarray(vector, dtype=np.float64).copy()
    rng = np.random.RandomState(seed)
    value = np.asarray(vector, dtype=np.float64).copy()
    active = np.flatnonzero(np.abs(value) > 1e-12)
    drop_count = min(len(active), int(round(len(active) * fraction)))
    if drop_count:
        value[rng.choice(active, size=drop_count, replace=False)] = 0.0
    return _normalize(value)


def _project_to_common_budget(
    vectors: np.ndarray, *, seed: int, output_dim: int = COMMON_FEATURE_BUDGET
) -> np.ndarray:
    values = np.asarray(vectors, dtype=np.float64)
    if values.ndim != 2 or output_dim <= 0:
        raise ValueError("feature projection requires a matrix and positive output dimension")
    rng = np.random.RandomState(seed)
    buckets = rng.randint(0, output_dim, size=values.shape[1])
    signs = rng.choice(np.asarray([-1.0, 1.0]), size=values.shape[1])
    projected = np.zeros((values.shape[0], output_dim), dtype=np.float64)
    for column, (bucket, sign) in enumerate(zip(buckets, signs)):
        projected[:, bucket] += sign * values[:, column]
    norms = np.linalg.norm(projected, axis=1, keepdims=True)
    return projected / np.maximum(norms, 1e-12)


def _online_update(
    weights: np.ndarray,
    bias: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    learning_rate: float,
) -> tuple[np.ndarray, np.ndarray]:
    error = y - (weights @ x + bias)
    weights = np.clip(
        weights + learning_rate * np.outer(error, x), -2.0, 2.0
    )
    bias = np.clip(bias + learning_rate * error, -1.0, 1.0)
    return weights, bias


def _predict_model(model: Mapping[str, object], x: np.ndarray) -> np.ndarray:
    method = str(model["method"])
    if method == "online_tuned":
        return np.asarray(model["weights"]) @ x + np.asarray(model["bias"])
    if method == "batch_ridge":
        return np.append(x, 1.0) @ np.asarray(model["coefficients"])
    if method == "rls":
        return model["state"].predict(x)
    if method == "static_association":
        stored_x = np.asarray(model["inputs"])
        stored_y = np.asarray(model["targets"])
        scores = stored_x @ _normalize(x)
        winners = np.flatnonzero(np.isclose(scores, np.max(scores), rtol=0.0, atol=1e-12))
        return stored_y[int(winners[0])]
    raise ValueError(f"unsupported learned model: {method}")


def _new_train_state(method: str, input_dim: int, output_dim: int) -> dict[str, object]:
    if method == "online_tuned":
        return {
            "method": method,
            "weights": np.zeros((output_dim, input_dim), dtype=np.float64),
            "bias": np.zeros(output_dim, dtype=np.float64),
        }
    if method == "rls":
        return {"method": method, "state": _RLS(input_dim, output_dim, RLS_INITIAL_RIDGE)}
    if method == "static_association":
        return {
            "method": method,
            "inputs": np.zeros((0, input_dim), dtype=np.float64),
            "targets": np.zeros((0, output_dim), dtype=np.float64),
        }
    if method == "batch_ridge":
        return {
            "method": method,
            "coefficients": np.zeros((input_dim + 1, output_dim), dtype=np.float64),
        }
    raise ValueError(f"unsupported training method: {method}")


def _train_step(
    model: dict[str, object],
    method: str,
    inputs: Sequence[np.ndarray],
    targets: Sequence[np.ndarray],
    index: int,
    *,
    learning_rate: float,
    update_budget: int,
) -> None:
    x, y = np.asarray(inputs[index]), np.asarray(targets[index])
    if method == "online_tuned":
        weights = np.asarray(model["weights"])
        bias = np.asarray(model["bias"])
        for _ in range(update_budget):
            weights, bias = _online_update(weights, bias, x, y, learning_rate)
        model["weights"], model["bias"] = weights, bias
    elif method == "rls":
        model["state"].update(x, y)
    elif method == "static_association":
        model["inputs"] = np.asarray(inputs[:index + 1], dtype=np.float64)
        model["targets"] = np.asarray(targets[:index + 1], dtype=np.float64)
    elif method == "batch_ridge":
        model["coefficients"] = _ridge_fit(
            np.asarray(inputs[:index + 1]), np.asarray(targets[:index + 1]), RIDGE_LAMBDA
        )


def _category_predicted(prediction: np.ndarray, metadata: Mapping[str, object]) -> tuple[str, str, float]:
    values = np.asarray(prediction, dtype=np.float64)
    cities = list(metadata["city_categories"])
    departments = list(metadata["department_categories"])
    salary_index = int(metadata["salary_output_index"])
    city = cities[int(np.argmax(values[:len(cities)]))]
    dept_start = len(cities)
    department = departments[int(np.argmax(values[dept_start:salary_index]))]
    salary = SALARY_MIN + np.clip(values[salary_index], 0.0, 1.0) * (SALARY_MAX - SALARY_MIN)
    return city, department, float(salary)


def _identity_scores(
    query: np.ndarray, candidates: Sequence[np.ndarray], target_index: int
) -> dict[str, object]:
    scores = np.asarray([_cosine(query, candidate) for candidate in candidates])
    order = np.argsort(-scores, kind="stable")
    top = int(order[0])
    target_score = float(scores[target_index])
    rival = float(np.max(np.delete(scores, target_index))) if len(scores) > 1 else 0.0
    top_tie = int(np.count_nonzero(np.isclose(scores, scores[top], rtol=0.0, atol=1e-12))) > 1
    return {
        "target_rank": int(1 + np.count_nonzero(scores > target_score + 1e-12)),
        "target_unique_win": bool(top == target_index and not top_tie),
        "target_tied_first": bool(top == target_index and top_tie),
        "top_candidate_index": top,
        "target_margin": float(target_score - rival),
        "top_margin": float(scores[top] - (scores[order[1]] if len(order) > 1 else 0.0)),
        "top_tie": bool(top_tie),
        "target_score": target_score,
    }


def _choose_rejection_threshold(dev_rows: Sequence[Mapping[str, object]]) -> float:
    margins = sorted({0.0, *[float(row["top_margin"]) for row in dev_rows]})
    best_threshold = 0.0
    best_score = -1.0
    for threshold in margins:
        correct = []
        for row in dev_rows:
            accepted = float(row["top_margin"]) >= threshold and not bool(row["top_tie"])
            expected_accept = row["condition"] != "hard_negative"
            correct.append(accepted == expected_accept and (
                not expected_accept or bool(row["target_unique_win"])
            ))
        score = float(np.mean(correct)) if correct else 0.0
        if score > best_score:
            best_score, best_threshold = score, threshold
    return float(best_threshold)


def _new_study_memory(seed: int):
    memory = _new_memory(seed, 0.0)
    memory.record_spike_traces = True
    memory.ca1_relation_lr = 0.0
    return memory


def _vectors_from_prepared(memory, prepared: Mapping[str, object], spikes, duration: float) -> dict[str, np.ndarray]:
    return {
        "ec": _normalize(np.asarray(prepared["x_ec"], dtype=np.float64)),
        "dg": _normalize(np.asarray(prepared["dg_activity"], dtype=np.float64)),
        "ca3_rate": _feature_vector(memory, spikes, duration, "normalized_rate"),
        "ca3_binary_support": _feature_vector(memory, spikes, duration, "binary_support"),
        "ca3_temporal_active": _feature_vector(
            memory, spikes, duration, "temporal_active_only"
        ),
    }


def _masked_sql(row: Mapping[str, object]) -> dict[str, object]:
    return {field: row[field] for field in VISIBLE_FIELDS}


def _hard_negative_edge(edge: Sequence[object]) -> tuple[object, ...]:
    relations = ("WORKS_AT", "MANAGES", "FRIENDS_WITH", "REPORTS_TO")
    replacement = next(relation for relation in relations if relation != edge[1])
    return (edge[0], replacement, edge[2])


def _corrupt_public_key(key: tuple[object, ...], seed: int) -> tuple[object, ...]:
    if not key:
        return key
    rng = np.random.RandomState(seed)
    corrupted = list(key)
    corrupted[int(rng.randint(0, len(corrupted)))] = None
    return tuple(corrupted)


def _collect_seed(
    seed: int,
    episode_count: int,
    split: str,
    query_loads: Sequence[int] | None = None,
) -> dict[str, object]:
    memory = _new_study_memory(seed)
    rows = _make_rows(seed, episode_count)
    targets, payload_metadata = _payload_targets(rows)
    full_vectors = {name: [] for name in REPRESENTATIONS}
    masked_vectors = {name: [] for name in REPRESENTATIONS}
    masked_keys = {name: [] for name in REPRESENTATIONS}
    masked_exact_keys = []
    requested_query_loads = sorted(set(query_loads or [episode_count]))
    if (
        not requested_query_loads
        or requested_query_loads[0] < 2
        or requested_query_loads[-1] > episode_count
    ):
        raise ValueError("query loads must be positive prefixes within episode_count")
    memory_snapshots = {}

    for index, row in enumerate(rows):
        sql_row = dict(row["sql_row"])
        edge = tuple(row["graph_edge"])
        visible = _masked_sql(sql_row)

        masked_prepared = memory._prepare_cues(
            sql_cue=visible, graph_cue=edge, duration=30.0, include_dg=True,
        )
        masked_retrieval = memory.retrieve(
            sql_cue=visible, graph_cue=edge, duration=30.0, use_dg=True,
        )
        masked = _vectors_from_prepared(
            memory, masked_prepared, masked_retrieval["ca3_spikes"],
            float(masked_retrieval["duration"]),
        )
        for name in REPRESENTATIONS:
            masked_vectors[name].append(masked[name])
            masked_keys[name].append(masked[name].copy())
        masked_exact_keys.append(_sql_key(visible, edge))

        full_prepared = memory._prepare_modalities(
            sql_row, edge, None, duration=10.0, update_novelty=False,
        )
        encoded = memory.encode_episode(
            sql_row,
            edge,
            episode_time=float(index),
            consolidate=False,
            _prepared=full_prepared,
            train_ca1=False,
        )
        record = memory.episode_records[-1]
        write = _vectors_from_prepared(
            memory, full_prepared, record.ca3_spikes, float(encoded.get("duration", 60.0))
        )
        for name in REPRESENTATIONS:
            full_vectors[name].append(write[name])
        if index + 1 in requested_query_loads:
            memory_snapshots[index + 1] = copy.deepcopy(memory)

    raw_query_vectors = {}
    query_vectors_by_load = {}
    query_keys_by_load = {}
    write_query_cosines_by_load = {}
    for load, query_memory in memory_snapshots.items():
        query_vectors = {
            name: {condition: [] for condition in ("clean", "corruption_20pct", "hard_negative")}
            for name in REPRESENTATIONS
        }
        query_keys = {
            condition: [] for condition in ("clean", "corruption_20pct", "hard_negative")
        }
        for index, row in enumerate(rows[:load]):
            sql = dict(row["sql_row"])
            visible = _masked_sql(sql)
            edge = tuple(row["graph_edge"])
            for condition, query_edge in (
                ("clean", edge),
                ("corruption_20pct", edge),
                ("hard_negative", _hard_negative_edge(edge)),
            ):
                prepared = query_memory._prepare_cues(
                    sql_cue=visible, graph_cue=query_edge, duration=30.0, include_dg=True,
                )
                retrieval = query_memory.retrieve(
                    sql_cue=visible,
                    graph_cue=query_edge,
                    duration=30.0,
                    use_dg=True,
                    input_spike_dropout=0.0,
                )
                vectors = _vectors_from_prepared(
                    query_memory, prepared, retrieval["ca3_spikes"],
                    float(retrieval["duration"]),
                )
                for name in REPRESENTATIONS:
                    query = vectors[name]
                    if condition == "corruption_20pct":
                        query = _feature_dropout(
                            query, 0.2,
                            seed * 100_003 + index * 31 + REPRESENTATIONS.index(name),
                        )
                    query_vectors[name][condition].append(query)
                key = _sql_key(visible, query_edge)
                if condition == "corruption_20pct":
                    key = _corrupt_public_key(key, seed * 100_003 + index * 31 + 17)
                query_keys[condition].append(key)
        raw_query_vectors[str(load)] = query_vectors
        query_keys_by_load[str(load)] = query_keys

    native_dimensions = {
        name: int(np.asarray(full_vectors[name]).shape[1]) for name in REPRESENTATIONS
    }
    for representation_index, name in enumerate(REPRESENTATIONS):
        projection_seed = seed * 1_000_003 + representation_index * 10_007 + 41
        full_vectors[name] = _project_to_common_budget(
            np.asarray(full_vectors[name]), seed=projection_seed
        )
        masked_vectors[name] = _project_to_common_budget(
            np.asarray(masked_vectors[name]), seed=projection_seed
        )
        masked_keys[name] = _project_to_common_budget(
            np.asarray(masked_keys[name]), seed=projection_seed
        )
        for load, vectors_by_representation in raw_query_vectors.items():
            query_vectors_by_load.setdefault(load, {})
            query_vectors_by_load[load][name] = {
                condition: _project_to_common_budget(
                    np.asarray(vectors), seed=projection_seed
                )
                for condition, vectors in vectors_by_representation[name].items()
            }
    for load, query_by_representation in query_vectors_by_load.items():
        write_query_cosines_by_load[load] = {
            name: float(np.mean([
                _cosine(full_vectors[name][index], query_by_representation[name]["clean"][index])
                for index in range(int(load))
            ]))
            for name in REPRESENTATIONS
        }
    final_load = str(max(requested_query_loads))

    return {
        "seed": int(seed),
        "split": split,
        "episode_count": len(rows),
        "rows": rows,
        "targets": targets,
        "payload_metadata": payload_metadata,
        "query_loads": requested_query_loads,
        "full_vectors": {name: np.asarray(values) for name, values in full_vectors.items()},
        "masked_vectors": {name: np.asarray(values) for name, values in masked_vectors.items()},
        "masked_keys": {name: np.asarray(values) for name, values in masked_keys.items()},
        "query_vectors_by_load": query_vectors_by_load,
        "query_vectors": query_vectors_by_load[final_load],
        "query_keys_by_load": query_keys_by_load,
        "query_keys": query_keys_by_load[final_load],
        "masked_exact_keys": masked_exact_keys,
        "write_query_mean_cosine_by_load": write_query_cosines_by_load,
        "write_query_mean_cosine_by_load": write_query_cosines_by_load,
        "representation_diagnostics": {
            name: {
                "write_query_mean_cosine": write_query_cosines_by_load[final_load][name],
                "input_dimension": COMMON_FEATURE_BUDGET,
                "native_input_dimension": native_dimensions[name],
                "write_vectors_sha256": hashlib.sha256(
                    np.asarray(full_vectors[name]).tobytes()
                ).hexdigest(),
                "masked_write_vectors_sha256": hashlib.sha256(
                    np.asarray(masked_vectors[name]).tobytes()
                ).hexdigest(),
                "query_vectors_sha256": hashlib.sha256(
                    np.asarray(query_vectors_by_load[final_load][name]["clean"]).tobytes()
                ).hexdigest(),
            }
            for name in REPRESENTATIONS
        },
    }


def _online_tuning_score(
    dataset: Mapping[str, object],
    representation: str,
    mode: str,
    learning_rate: float,
    budget: int,
) -> float:
    # full_write maps to full_vectors; masked_write maps to masked_vectors.
    inputs = np.asarray(dataset["full_vectors" if mode == "full_write" else "masked_vectors"][representation])
    targets = np.asarray(dataset["targets"])
    weights = np.zeros((targets.shape[1], inputs.shape[1]), dtype=np.float64)
    bias = np.zeros(targets.shape[1], dtype=np.float64)
    for x, y in zip(inputs, targets):
        for _ in range(budget):
            weights, bias = _online_update(weights, bias, x, y, learning_rate)
    predictions = np.asarray([
        weights @ query + bias
        for query in dataset["query_vectors"][representation]["clean"]
    ])
    metrics = [
        _payload_metrics(predictions[index], targets[index], dataset["payload_metadata"],
                         dataset["rows"][index]["sql_row"])["payload_balanced_loss"]
        for index in range(len(targets))
    ]
    return float(np.mean(metrics))


def _tune_online(dev_datasets: Sequence[Mapping[str, object]]) -> dict[str, dict[str, object]]:
    tuning = {}
    for representation in REPRESENTATIONS:
        for mode in TRAINING_MODES:
            candidates = []
            for learning_rate in ONLINE_LEARNING_RATES:
                for budget in ONLINE_UPDATE_BUDGETS:
                    loss = float(np.mean([
                        _online_tuning_score(
                            dataset, representation, mode, learning_rate, budget
                        )
                        for dataset in dev_datasets
                    ]))
                    candidates.append({
                        "learning_rate": learning_rate,
                        "update_budget": budget,
                        "dev_payload_loss": loss,
                    })
            best = min(candidates, key=lambda row: (row["dev_payload_loss"], row["learning_rate"], row["update_budget"]))
            tuning[f"{representation}/{mode}"] = {
                "selected": best,
                "development_candidates": candidates,
                "development_seeds": [int(item["seed"]) for item in dev_datasets],
            }
    return tuning


def _make_model_snapshots(
    dataset: Mapping[str, object],
    representation: str,
    mode: str,
    method: str,
    tuning: Mapping[str, object],
) -> list[dict[str, object]]:
    x_key = (
        "masked_vectors"
        if method == "static_association"
        else "full_vectors" if mode == "full_write" else "masked_vectors"
    )
    inputs = np.asarray(dataset[x_key][representation])
    targets = np.asarray(dataset["targets"])
    model = _new_train_state(method, inputs.shape[1], targets.shape[1])
    snapshots = []
    params = tuning[f"{representation}/{mode}"]["selected"]
    for index in range(len(inputs)):
        _train_step(
            model, method, inputs, targets, index,
            learning_rate=float(params["learning_rate"]),
            update_budget=int(params["update_budget"]),
        ) if method == "online_tuned" else _train_step(
            model, method, inputs, targets, index,
            learning_rate=0.0, update_budget=1,
        )
        snapshots.append(copy.deepcopy(model))
    return snapshots


def _direct_key_prediction(dataset: Mapping[str, object], query_key: tuple[object, ...],
                           candidate_count: int, targets: np.ndarray) -> tuple[np.ndarray, bool]:
    matches = [
        index for index, key in enumerate(dataset["masked_exact_keys"][:candidate_count])
        if len(key) == len(query_key)
        and all(query_value is None or query_value == key_value
                for query_value, key_value in zip(query_key, key))
    ]
    if len(matches) != 1:
        return np.zeros(targets.shape[1], dtype=np.float64), False
    return targets[matches[0]].copy(), True


def _evaluate_dataset(
    dataset: Mapping[str, object],
    tuning: Mapping[str, object],
    identity_thresholds: Mapping[str, float],
) -> dict[str, object]:
    targets = np.asarray(dataset["targets"])
    rows = dataset["rows"]
    query_vectors_by_load = dataset["query_vectors_by_load"]
    final_load = str(max(dataset["query_loads"]))
    final_query_vectors = query_vectors_by_load[final_load]
    retention_load = str(min(dataset["query_loads"]))
    retention_query_vectors = query_vectors_by_load[retention_load]
    output: dict[str, object] = {
        "seed": int(dataset["seed"]),
        "split": dataset["split"],
        "episode_count": int(dataset["episode_count"]),
        "write_query_mean_cosine_by_load": dataset["write_query_mean_cosine_by_load"],
        "representation_diagnostics": dataset["representation_diagnostics"],
        "models": {},
        "identity": {},
        "retention": {},
        "resource_estimates": {},
        "by_load": {},
    }
    checkpoint_payload = {}
    checkpoint_identity = {}
    for load in dataset["query_loads"]:
        checkpoint_payload[str(load)] = {}
        checkpoint_identity[str(load)] = {}
        for representation in REPRESENTATIONS:
            checkpoint_identity[str(load)][representation] = {}
            candidates = np.asarray(dataset["masked_keys"][representation][:load])
            for condition in ("clean", "corruption_20pct", "hard_negative"):
                identity_rows = []
                queries = query_vectors_by_load[str(load)][representation][condition]
                for index, query in enumerate(queries):
                    result = _identity_scores(query, candidates, index)
                    expected_accept = condition != "hard_negative"
                    accepted = (
                        float(result["top_margin"]) >= float(identity_thresholds[representation])
                        and not bool(result["top_tie"])
                    )
                    identity_rows.append({
                        **result,
                        "accepted": bool(accepted),
                        "correct_decision": bool(
                            (accepted and result["target_unique_win"]) if expected_accept
                            else not accepted
                        ),
                    })
                checkpoint_identity[str(load)][representation][condition] = identity_rows
    for representation in REPRESENTATIONS:
        candidates = np.asarray(dataset["masked_keys"][representation])
        identity_rows = {}
        for condition in ("clean", "corruption_20pct", "hard_negative"):
            queries = np.asarray(final_query_vectors[representation][condition])
            rows_for_condition = []
            for index, query in enumerate(queries):
                result = _identity_scores(query, candidates, index)
                expected_accept = condition != "hard_negative"
                accepted = (
                    float(result["top_margin"]) >= float(identity_thresholds[representation])
                    and not bool(result["top_tie"])
                )
                rows_for_condition.append({
                    **result,
                    "condition": condition,
                    "accepted": bool(accepted),
                    "expected_accept": bool(expected_accept),
                    "correct_decision": bool(
                        (accepted and result["target_unique_win"]) if expected_accept
                        else not accepted
                    ),
                })
            identity_rows[condition] = rows_for_condition
        output["identity"][representation] = identity_rows

        for mode in TRAINING_MODES:
            for method in ("online_tuned", "batch_ridge", "rls", "static_association"):
                snapshots = _make_model_snapshots(
                    dataset, representation, mode, method, tuning
                )
                model_key = f"{representation}/{mode}/{method}"
                condition_summary = {}
                retention = []
                model_checkpoints = {}
                training_vectors = np.asarray(
                    dataset["masked_vectors" if method == "static_association" or mode == "masked_write"
                            else "full_vectors"][representation]
                )
                stored_fit = []
                for index, vector in enumerate(training_vectors):
                    prediction = _predict_model(snapshots[-1], vector)
                    stored_fit.append(_payload_metrics(
                        prediction, targets[index], dataset["payload_metadata"],
                        rows[index]["sql_row"],
                    ))
                condition_summary["stored_example_fit"] = {
                    key: float(np.mean([row[key] for row in stored_fit]))
                    for key in (
                        "city_exact", "department_exact", "salary_absolute_error",
                        "salary_within_5000", "salary_within_10000",
                        "payload_balanced_loss", "output_mse",
                    )
                }
                condition_summary["stored_example_fit"]["query_count"] = len(stored_fit)
                for condition in ("clean", "corruption_20pct", "hard_negative"):
                    queries = np.asarray(final_query_vectors[representation][condition])
                    final_predictions = []
                    for query_index in range(len(queries)):
                        prediction = _predict_model(snapshots[-1], queries[query_index])
                        final_predictions.append(_payload_metrics(
                            prediction, targets[query_index], dataset["payload_metadata"],
                            rows[query_index]["sql_row"],
                        ))
                    condition_summary[condition] = {
                        key: float(np.mean([row[key] for row in final_predictions]))
                        for key in (
                            "city_exact", "department_exact", "salary_absolute_error",
                            "salary_within_5000", "salary_within_10000",
                            "payload_balanced_loss", "output_mse",
                        )
                    }
                    condition_summary[condition]["query_count"] = len(final_predictions)
                for checkpoint, snapshot in enumerate(snapshots, start=1):
                    older_errors = []
                    per_episode_errors = []
                    fixed_cohort_size = min(
                        len(retention_query_vectors[representation]["clean"]), checkpoint
                    )
                    for index in range(fixed_cohort_size):
                        query = retention_query_vectors[representation]["clean"][index]
                        prediction = _predict_model(snapshot, query)
                        episode_loss = _payload_metrics(
                            prediction, targets[index], dataset["payload_metadata"],
                            rows[index]["sql_row"],
                        )["payload_balanced_loss"]
                        older_errors.append(episode_loss)
                        per_episode_errors.append(float(episode_loss))
                    fixed_cohort_loss = None
                    if checkpoint >= min(8, len(retention_query_vectors[representation]["clean"])):
                        fixed_errors = []
                        for index in range(fixed_cohort_size):
                            query = retention_query_vectors[representation]["clean"][index]
                            prediction = _predict_model(snapshot, query)
                            fixed_errors.append(_payload_metrics(
                                prediction, targets[index], dataset["payload_metadata"],
                                rows[index]["sql_row"],
                            )["payload_balanced_loss"])
                        fixed_cohort_loss = float(np.mean(fixed_errors))
                    retention.append({
                        "checkpoint": checkpoint,
                        "fixed_cohort_size": fixed_cohort_size,
                        "old_clean_query_payload_loss": float(np.mean(older_errors)),
                        "old_episode_payload_losses": per_episode_errors,
                        "fixed_cohort_payload_loss": fixed_cohort_loss,
                    })
                    if str(checkpoint) in query_vectors_by_load:
                        model_checkpoints.setdefault(str(checkpoint), {})
                        for condition in ("clean", "corruption_20pct", "hard_negative"):
                            queries = query_vectors_by_load[str(checkpoint)][representation][condition]
                            metrics_for_condition = []
                            for query_index, query in enumerate(queries):
                                prediction = _predict_model(snapshot, query)
                                metrics_for_condition.append(_payload_metrics(
                                    prediction,
                                    targets[query_index],
                                    dataset["payload_metadata"],
                                    rows[query_index]["sql_row"],
                                ))
                            model_checkpoints[str(checkpoint)][condition] = {
                                metric: float(np.mean([row[metric] for row in metrics_for_condition]))
                                for metric in (
                                    "city_exact", "department_exact", "salary_absolute_error",
                                    "salary_within_5000", "salary_within_10000",
                                    "payload_balanced_loss", "output_mse",
                                )
                            }
                        fit_rows = []
                        for query_index, vector in enumerate(training_vectors[:checkpoint]):
                            prediction = _predict_model(snapshot, vector)
                            fit_rows.append(_payload_metrics(
                                prediction,
                                targets[query_index],
                                dataset["payload_metadata"],
                                rows[query_index]["sql_row"],
                            ))
                        model_checkpoints[str(checkpoint)]["stored_example_fit"] = {
                            metric: float(np.mean([row[metric] for row in fit_rows]))
                            for metric in (
                                "city_exact", "department_exact", "salary_absolute_error",
                                "salary_within_5000", "salary_within_10000",
                                "payload_balanced_loss", "output_mse",
                            )
                        }
                output["models"][model_key] = condition_summary
                output["retention"][model_key] = retention
                for checkpoint in model_checkpoints:
                    checkpoint_payload[checkpoint][model_key] = model_checkpoints[checkpoint]
                dim = int(dataset["full_vectors"][representation].shape[1])
                out_dim = int(targets.shape[1])
                output["resource_estimates"][model_key] = {
                    "input_dimension": dim,
                    "native_input_dimension": int(
                        dataset["representation_diagnostics"][representation]["native_input_dimension"]
                    ),
                    "feature_projection_parameter_scalars": 0,
                    "feature_projection_operations_per_query": int(
                        dataset["representation_diagnostics"][representation]["native_input_dimension"]
                    ),
                    "feature_projection_operations_per_write": int(
                        dataset["representation_diagnostics"][representation]["native_input_dimension"]
                    ),
                    "output_dimension": out_dim,
                    "stored_input_target_scalars": (
                        int(dataset["episode_count"] * (dim + out_dim))
                        if method in {"batch_ridge", "static_association"} else 0
                    ),
                    "persistent_parameter_scalars": (
                        int(out_dim * dim + out_dim) if method in {"online_tuned", "batch_ridge"}
                        else int((dim + 1) * out_dim + (dim + 1) ** 2)
                        if method == "rls" else 0
                    ),
                    "query_multiply_adds": (
                        int(dataset["episode_count"] * dim)
                        if method == "static_association" else int((dim + 1) * out_dim)
                    ),
                    "query_key_comparisons": 0,
                    "per_write_update_or_fit_cost": (
                        int((dim + 1) * out_dim * int(tuning[f"{representation}/{mode}"]["selected"]["update_budget"]))
                        if method == "online_tuned" else
                        int(
                            dataset["episode_count"] * (dim + 1) ** 2 + (dim + 1) ** 3
                        ) if method == "batch_ridge" else
                        int((dim + 1) ** 2) if method == "rls" else dim + out_dim
                    ),
                }

        direct_rows = {}
        for condition in ("clean", "corruption_20pct", "hard_negative"):
            query_metrics = []
            for index, query_key in enumerate(dataset["query_keys"][condition]):
                prediction, found = _direct_key_prediction(dataset, query_key, len(targets), targets)
                metrics = _payload_metrics(
                    prediction, targets[index], dataset["payload_metadata"], rows[index]["sql_row"]
                )
                query_metrics.append({**metrics, "key_match": found})
            direct_rows[condition] = {
                key: float(np.mean([row[key] for row in query_metrics]))
                for key in (
                    "city_exact", "department_exact", "salary_absolute_error",
                    "salary_within_5000", "salary_within_10000",
                    "payload_balanced_loss", "output_mse", "key_match",
                )
            }
            direct_rows[condition]["query_count"] = len(query_metrics)
        direct_key = f"{representation}/direct_cue"
        output["models"][direct_key] = direct_rows
        for load in dataset["query_loads"]:
            direct_by_load = {}
            load_query_keys = dataset["query_keys_by_load"][str(load)]
            for condition in ("clean", "corruption_20pct", "hard_negative"):
                query_metrics = []
                for index, query_key in enumerate(load_query_keys[condition]):
                    prediction, found = _direct_key_prediction(
                        dataset, query_key, load, targets[:load]
                    )
                    metrics = _payload_metrics(
                        prediction, targets[index], dataset["payload_metadata"], rows[index]["sql_row"]
                    )
                    query_metrics.append({**metrics, "key_match": found})
                direct_by_load[condition] = {
                    metric: float(np.mean([row[metric] for row in query_metrics]))
                    for metric in (
                        "city_exact", "department_exact", "salary_absolute_error",
                        "salary_within_5000", "salary_within_10000",
                        "payload_balanced_loss", "output_mse", "key_match",
                    )
                }
            checkpoint_payload[str(load)][direct_key] = direct_by_load
        output["resource_estimates"][direct_key] = {
            "input_dimension": len(VISIBLE_FIELDS) + 3,
            "native_input_dimension": len(VISIBLE_FIELDS) + 3,
            "feature_projection_parameter_scalars": 0,
            "feature_projection_operations_per_query": 0,
            "feature_projection_operations_per_write": 0,
            "output_dimension": int(targets.shape[1]),
            "stored_input_target_scalars": int(
                dataset["episode_count"] * (len(VISIBLE_FIELDS) + 3 + targets.shape[1])
            ),
            "persistent_parameter_scalars": 0,
            "query_multiply_adds": 0,
            "query_key_comparisons": int(dataset["episode_count"] * (len(VISIBLE_FIELDS) + 3)),
            "per_write_update_or_fit_cost": len(VISIBLE_FIELDS) + 3 + targets.shape[1],
        }
    output["by_load"] = {
        load: {
            "models": model_values,
            "identity": checkpoint_identity[load],
        }
        for load, model_values in checkpoint_payload.items()
        if load in {str(value) for value in dataset["query_loads"]}
    }
    return output


def _aggregate(results: Sequence[Mapping[str, object]], tuning: Mapping[str, object],
               thresholds: Mapping[str, float]) -> dict[str, object]:
    model_keys = sorted(results[0]["models"])
    models = {}
    for key in model_keys:
        conditions = {}
        for condition in (
            "stored_example_fit", "clean", "corruption_20pct", "hard_negative"
        ):
            rows = [
                result["models"][key][condition]
                for result in results if condition in result["models"][key]
            ]
            if not rows:
                continue
            metrics = set.intersection(*(set(row) for row in rows)) - {"query_count"}
            conditions[condition] = {
                metric: {
                    "mean": float(np.mean([float(row[metric]) for row in rows])),
                    "seed_values": [float(row[metric]) for row in rows],
                }
                for metric in sorted(metrics)
            }
        models[key] = {"conditions": conditions}
    identities = {}
    for representation in REPRESENTATIONS:
        identities[representation] = {}
        for condition in ("clean", "corruption_20pct", "hard_negative"):
            seed_results = []
            for result in results:
                rows = result["identity"][representation][condition]
                seed_results.append({
                    "unique_identity_rate": float(np.mean([row["target_unique_win"] for row in rows])),
                    "mean_target_rank": float(np.mean([row["target_rank"] for row in rows])),
                    "rejection_rate": float(np.mean([not row["accepted"] for row in rows])),
                    "decision_accuracy": float(np.mean([row["correct_decision"] for row in rows])),
                    "mean_target_margin": float(np.mean([row["target_margin"] for row in rows])),
                })
            identities[representation][condition] = {
                metric: {
                    "mean": float(np.mean([row[metric] for row in seed_results])),
                    "seed_values": [row[metric] for row in seed_results],
                }
                for metric in seed_results[0]
            }
    resources = {}
    for key in model_keys:
        rows = [result["resource_estimates"][key] for result in results]
        resources[key] = {
            metric: int(np.mean([int(row[metric]) for row in rows]))
            for metric in (
                "input_dimension", "native_input_dimension",
                "feature_projection_parameter_scalars", "feature_projection_operations_per_query",
                "feature_projection_operations_per_write",
                "output_dimension", "stored_input_target_scalars",
                "persistent_parameter_scalars", "query_multiply_adds",
                "query_key_comparisons",
                "per_write_update_or_fit_cost",
            )
        }
    retention_summary = {}
    for key in model_keys:
        seed_deltas = []
        seed_start = []
        seed_end = []
        for result in results:
            if key not in result["retention"]:
                continue
            checkpoints = result["retention"][key]
            load = int(result["episode_count"])
            fixed_size = min(8, load)
            start_row = next(
                row for row in checkpoints if int(row["checkpoint"]) == fixed_size
            )
            end_row = next(
                row for row in checkpoints if int(row["checkpoint"]) == load
            )
            start_loss = float(start_row["fixed_cohort_payload_loss"])
            end_loss = float(end_row["fixed_cohort_payload_loss"])
            seed_start.append(start_loss)
            seed_end.append(end_loss)
            seed_deltas.append(end_loss - start_loss)
        if seed_deltas:
            retention_summary[key] = {
                "fixed_cohort_size": min(8, int(results[0]["episode_count"])),
                "fixed_cohort_payload_loss_at_initial_load_mean": float(np.mean(seed_start)),
                "fixed_cohort_payload_loss_at_final_load_mean": float(np.mean(seed_end)),
                "fixed_cohort_payload_loss_change_mean": float(np.mean(seed_deltas)),
                "seed_changes": seed_deltas,
            }
    return {
        "seed_count": len(results),
        "models": models,
        "identity": identities,
        "resource_estimates_mean_scalars": resources,
        "fixed_cohort_retention": retention_summary,
        "online_tuning": tuning,
        "ambiguity_rejection_thresholds": dict(thresholds),
    }


def _render_summary(summary: Mapping[str, object]) -> str:
    lines = [
        "# Iteration 014 cross-modal alignment and hidden-payload audit",
        "",
        f"Run: `{summary['run_id']}`",
        f"Development seeds: `{summary['development_seeds']}`; fresh evaluation seeds: `{summary['evaluation_seeds']}`",
        f"Loads: `{summary['loads']}`",
        "",
        "Identity is ranked only from cue-side representations against stored cue-side keys. "
        "Payload predictions are scored after retrieval; hidden target values never select candidates.",
        "",
        "## Final-load payload metrics",
        "",
        "| Model | Condition | City exact | Department exact | Salary MAE | Within $10k | Balanced loss |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for model_key, model in sorted(summary["aggregate"]["models"].items()):
        for condition, metrics in model["conditions"].items():
            lines.append(
                f"| `{model_key}` | {condition} | "
                f"{metrics['city_exact']['mean']:.3f} | "
                f"{metrics['department_exact']['mean']:.3f} | "
                f"${metrics['salary_absolute_error']['mean']:,.0f} | "
                f"{metrics['salary_within_10000']['mean']:.3f} | "
                f"{metrics['payload_balanced_loss']['mean']:.3f} |"
            )
    lines.extend(["", "## Cue-side identity and ambiguity rejection", "",
                  "| Representation | Condition | Unique identity | Mean rank | Rejection rate | Decision accuracy |",
                  "|---|---|---:|---:|---:|---:|"])
    for representation, conditions in summary["aggregate"]["identity"].items():
        for condition, metrics in conditions.items():
            lines.append(
                f"| {representation} | {condition} | "
                f"{metrics['unique_identity_rate']['mean']:.3f} | "
                f"{metrics['mean_target_rank']['mean']:.2f} | "
                f"{metrics['rejection_rate']['mean']:.3f} | "
                f"{metrics['decision_accuracy']['mean']:.3f} |"
            )
    lines.extend(["", "## Fixed-cohort retention", "",
                  "| Model | Cohort size | Initial-load loss | Final-load loss | Change |",
                  "|---|---:|---:|---:|---:|"])
    for model_key, metrics in sorted(summary["aggregate"]["fixed_cohort_retention"].items()):
        lines.append(
            f"| `{model_key}` | {metrics['fixed_cohort_size']} | "
            f"{metrics['fixed_cohort_payload_loss_at_initial_load_mean']:.3f} | "
            f"{metrics['fixed_cohort_payload_loss_at_final_load_mean']:.3f} | "
            f"{metrics['fixed_cohort_payload_loss_change_mean']:+.3f} |"
        )
    lines.extend(["", "## Resource accounting", "",
              "All stage readouts use 128-dimensional signed-hash features and the same output layout; feature hashing is parameter-free and costs one accumulation per source feature. The table shows representative EC resources; stage-specific native dimensions and per-seed estimates are retained in the JSON.",
              "",
              "| Model | Parameters / covariance scalars | Stored input/target scalars | Projection ops/query | Readout multiply-adds/query | Key comparisons/query | Per-write update/fit estimate |",
              "|---|---:|---:|---:|---:|---:|---:|"])
    for model_key, metrics in sorted(summary["aggregate"]["resource_estimates_mean_scalars"].items()):
        if not (model_key.startswith("ec/full_write/") or model_key == "ec/direct_cue"):
            continue
        lines.append(
            f"| `{model_key}` | {metrics['persistent_parameter_scalars']:,} | "
            f"{metrics['stored_input_target_scalars']:,} | "
            f"{metrics['feature_projection_operations_per_query']:,} | "
            f"{metrics['query_multiply_adds']:,} | "
            f"{metrics['query_key_comparisons']:,} | "
            f"{metrics['per_write_update_or_fit_cost']:,} |"
        )
    lines.extend(["", "Detailed per-seed payload, fixed-cohort retention, alignment, and resource data are in `seed_*.json`."])
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development-seeds", nargs="+", type=int, default=[0, 1])
    parser.add_argument("--evaluation-seeds", nargs="+", type=int, default=[20, 21, 22])
    parser.add_argument("--loads", nargs="+", type=int, default=[8, 16])
    parser.add_argument("--output-root", type=Path, default=ROOT / "outputs/iteration014_alignment")
    parser.add_argument("--run-id", default=None)
    args = parser.parse_args()
    if not args.development_seeds or not args.evaluation_seeds:
        parser.error("development and evaluation seed lists must be nonempty")
    if set(args.development_seeds) & set(args.evaluation_seeds):
        parser.error("development and evaluation seeds must be disjoint")
    if not args.loads or any(load < 2 for load in args.loads):
        parser.error("loads must contain episode counts >= 2")
    maximum_load = max(args.loads)
    run_id = args.run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = args.output_root / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    print(f"building development streams: {args.development_seeds}", flush=True)
    development = [
        _collect_seed(seed, maximum_load, "development", args.loads)
        for seed in args.development_seeds
    ]
    tuning = _tune_online(development)

    threshold_rows = {name: [] for name in REPRESENTATIONS}
    for dataset in development:
        for name in REPRESENTATIONS:
            candidates = np.asarray(dataset["masked_keys"][name])
            for condition in ("clean", "corruption_20pct", "hard_negative"):
                queries = dataset["query_vectors"][name][condition]
                for index, query in enumerate(queries):
                    threshold_rows[name].append({
                        **_identity_scores(query, candidates, index),
                        "condition": condition,
                    })
    thresholds = {
        name: _choose_rejection_threshold(rows)
        for name, rows in threshold_rows.items()
    }
    _write_json(run_dir / "development_tuning.json", {
        "development_seeds": args.development_seeds,
        "learning_rate_and_update_budget_selection": tuning,
        "cue_only_ambiguity_thresholds": thresholds,
        "threshold_selection_source": "development identity labels only; no payload targets used",
    })

    results = []
    print(f"building fresh evaluation streams: {args.evaluation_seeds}", flush=True)
    for seed in args.evaluation_seeds:
        dataset = _collect_seed(seed, maximum_load, "evaluation", args.loads)
        result = _evaluate_dataset(dataset, tuning, thresholds)
        results.append(result)
        _write_json(run_dir / f"seed_{seed}.json", result)

    aggregate_by_load = {}
    for load in args.loads:
        prefix_results = []
        for result in results:
            prefix = copy.deepcopy(result)
            n = load
            prefix["episode_count"] = n
            prefix["models"] = result["by_load"][str(load)]["models"]
            prefix["identity"] = result["by_load"][str(load)]["identity"]
            for model_key, resources in prefix["resource_estimates"].items():
                dim = int(resources["input_dimension"])
                output_dim = int(resources["output_dimension"])
                if model_key.endswith("/static_association"):
                    resources["stored_input_target_scalars"] = int(n * (dim + output_dim))
                    resources["query_multiply_adds"] = int(n * dim)
                    resources["query_key_comparisons"] = 0
                    resources["per_write_update_or_fit_cost"] = dim + output_dim
                elif model_key.endswith("/batch_ridge"):
                    resources["stored_input_target_scalars"] = int(n * (dim + output_dim))
                    resources["query_multiply_adds"] = int((dim + 1) * output_dim)
                    resources["query_key_comparisons"] = 0
                    resources["per_write_update_or_fit_cost"] = int(
                        n * (dim + 1) ** 2 + (dim + 1) ** 3
                    )
                elif model_key.endswith("/direct_cue"):
                    key_dim = len(VISIBLE_FIELDS) + 3
                    resources["stored_input_target_scalars"] = int(n * (key_dim + output_dim))
                    resources["query_multiply_adds"] = 0
                    resources["query_key_comparisons"] = int(n * key_dim)
                    resources["per_write_update_or_fit_cost"] = key_dim + output_dim
                else:
                    resources["stored_input_target_scalars"] = 0
                    resources["query_key_comparisons"] = 0
                    resources["query_multiply_adds"] = int((dim + 1) * output_dim)
            prefix_results.append(prefix)
        aggregate_by_load[str(load)] = _aggregate(prefix_results, tuning, thresholds)

    summary = {
        "schema_version": 1,
        "status": "CROSS_MODAL_ALIGNMENT_HIDDEN_PAYLOAD_DIAGNOSTIC",
        "run_id": run_id,
        "task": "Cross-modal write/query alignment and hidden SQL payload recovery",
        "development_seeds": list(args.development_seeds),
        "evaluation_seeds": list(args.evaluation_seeds),
        "loads": list(args.loads),
        "episode_count": maximum_load,
        "query_conditions": ["clean", "corruption_20pct", "hard_negative"],
        "representations": list(REPRESENTATIONS),
        "training_modes": list(TRAINING_MODES),
        "methods": list(METHODS),
        "candidate_selection_policy": "Input-only cue cosine or exact public cue key; hidden SQL payload targets are never used to select candidates.",
        "leakage_controls": {
            "online_hyperparameters_tuned_on_development_seeds_only": True,
            "evaluation_seeds_disjoint": True,
            "no_evaluation_query_traces_used_for_training": True,
            "no_hidden_payload_used_for_candidate_selection": True,
            "rejection_threshold_tuned_on_development_identity_only": True,
        },
        "source_sha256": {
            "runner": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "core": hashlib.sha256((ROOT / "spiking_multimodal_memory.py").read_bytes()).hexdigest(),
        },
        "aggregate_by_load": aggregate_by_load,
    }
    summary["aggregate"] = aggregate_by_load[str(max(args.loads))]
    _write_json(run_dir / "summary.json", summary)
    (run_dir / "summary.md").write_text(_render_summary(summary), encoding="utf-8")
    print(f"saved {run_dir}", flush=True)


def _write_json(path: Path, value: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
