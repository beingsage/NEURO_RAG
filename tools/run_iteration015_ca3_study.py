#!/usr/bin/env python3
"""Causal representation, pathway, plasticity, and retrieval controls for CA3."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import platform
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.run_iteration013_ca1_learning_study import _RLS, _ridge_fit  # noqa: E402
from tools.run_iteration014_alignment_study import (  # noqa: E402
    _normalize,
    _payload_metrics,
    _payload_targets,
)
from tools.run_recurrence_identity_study import _make_rows, _new_memory  # noqa: E402

LOADS = (16, 32, 64, 128)
PROJECTION_DIMS = (32, 64, 128, 256)
REPRESENTATIONS = ("ec_native", "dg_native", "ca3_native")
RAW_VISIBLE_FIELDS = ("age", "role")
RECURRENT_ON_SCALE = 1.0
CORRUPTION_RATE = 0.20
PLASTICITY_RATES = (0.02, 0.05, 0.1)
PLASTICITY_FANOUTS = (2, 4, 8)
MATCHED_INPUT_EVENT_BUDGET = 8
MATCHED_ACTIVE_SYNAPSE_BUDGET = 16


def _write_json(path: Path, value: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _cosine(left: np.ndarray, right: np.ndarray) -> float:
    a = np.asarray(left, dtype=np.float64).reshape(-1)
    b = np.asarray(right, dtype=np.float64).reshape(-1)
    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(a @ b / denominator) if denominator > 1e-12 else 0.0


def _signed_hash(values: np.ndarray, output_dim: int, seed: int) -> np.ndarray:
    x = np.asarray(values, dtype=np.float64)
    rng = np.random.RandomState(seed)
    buckets = rng.randint(0, output_dim, size=x.shape[-1])
    signs = rng.choice(np.asarray([-1.0, 1.0]), size=x.shape[-1])
    out = np.zeros((*x.shape[:-1], output_dim), dtype=np.float64)
    for source, (bucket, sign) in enumerate(zip(buckets, signs)):
        out[..., bucket] += sign * x[..., source]
    return _unit_rows(out)


def _sparse_random_projection(
    values: np.ndarray, output_dim: int, seed: int, fan_in: int = 8
) -> np.ndarray:
    x = np.asarray(values, dtype=np.float64)
    rng = np.random.RandomState(seed)
    matrix = np.zeros((x.shape[-1], output_dim), dtype=np.float64)
    for output in range(output_dim):
        chosen = rng.choice(x.shape[-1], size=min(fan_in, x.shape[-1]), replace=False)
        matrix[chosen, output] = rng.choice([-1.0, 1.0], size=len(chosen))
    return _unit_rows(x @ matrix), int(np.count_nonzero(matrix))


def _unit_rows(values: np.ndarray) -> np.ndarray:
    x = np.asarray(values, dtype=np.float64)
    if x.ndim == 1:
        return x / max(float(np.linalg.norm(x)), 1e-12)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def _topk(values: np.ndarray, k: int) -> np.ndarray:
    x = np.asarray(values, dtype=np.float64).copy()
    if x.ndim != 1 or k <= 0:
        raise ValueError("competitive top-k requires a vector and positive k")
    keep = np.argsort(-x, kind="stable")[: min(k, len(x))]
    result = np.zeros_like(x)
    result[keep] = x[keep]
    return _unit_rows(result)


def _jaccard(left: np.ndarray, right: np.ndarray) -> float:
    a = set(np.flatnonzero(np.asarray(left) > 0.0).tolist())
    b = set(np.flatnonzero(np.asarray(right) > 0.0).tolist())
    union = a | b
    return float(len(a & b) / len(union)) if union else 1.0


def _excitatory_support(
    spikes: Mapping[int, Sequence[float]], excitatory_count: int
) -> np.ndarray:
    vector = np.zeros(excitatory_count, dtype=np.float64)
    for neuron, times in spikes.items():
        index = int(neuron)
        if times and 0 <= index < excitatory_count:
            vector[index] = 1.0
    return _unit_rows(vector)


def _rank(scores: Sequence[float], target_index: int) -> dict[str, object]:
    values = np.asarray(scores, dtype=np.float64)
    target = float(values[target_index])
    rival = float(np.max(np.delete(values, target_index))) if len(values) > 1 else 0.0
    top = float(np.max(values))
    ties = np.flatnonzero(np.isclose(values, top, rtol=0.0, atol=1e-12))
    rank = 1 + int(np.count_nonzero(values > target + 1e-12))
    return {
        "target_rank": rank,
        "unique_win": bool(rank == 1 and len(ties) == 1 and ties[0] == target_index),
        "tied_first": bool(rank == 1 and len(ties) > 1),
        "target_margin": float(target - rival),
    }


def _effective_rank(values: np.ndarray) -> float:
    matrix = np.asarray(values, dtype=np.float64)
    if matrix.ndim != 2 or not matrix.size:
        return 0.0
    singular = np.linalg.svd(matrix, compute_uv=False)
    power = singular**2
    total = float(power.sum())
    if total <= 1e-12:
        return 0.0
    probabilities = power / total
    entropy = -float(np.sum(probabilities[probabilities > 0.0] * np.log(probabilities[probabilities > 0.0])))
    return float(np.exp(entropy))


def _make_ambiguous_rows(seed: int, count: int) -> list[dict[str, object]]:
    rows = _make_rows(seed, count)
    for index, row in enumerate(rows):
        group = index // 4
        row["sql_row"]["age"] = 25 + group
        row["sql_row"]["role"] = "analyst"
        row["graph_edge"] = (group, "WORKS_AT", 100 + group)
    return rows


def _raw_corrupt(
    visible_sql: Mapping[str, object],
    edge: Sequence[object],
    seed: int,
) -> tuple[dict[str, object], tuple[object, ...] | None, str]:
    rng = np.random.RandomState(seed)
    sql = dict(visible_sql)
    mode = int(rng.randint(0, 3))
    if mode < len(RAW_VISIBLE_FIELDS):
        field = RAW_VISIBLE_FIELDS[mode]
        sql.pop(field, None)
        return sql, tuple(edge), f"missing_{field}"
    return sql, None, "missing_graph"


def _sample_query_indices(seed: int, load: int, count: int) -> list[int]:
    if load <= 0 or count <= 0:
        raise ValueError("load and query count must be positive")
    rng = np.random.RandomState(seed * 1_000_003 + load * 10_007 + 53)
    groups = [list(range(start, min(start + 4, load))) for start in range(0, load, 4)]
    if count <= len(groups):
        chosen_groups = rng.choice(len(groups), size=count, replace=False)
        selected = [int(rng.choice(groups[int(group)])) for group in chosen_groups]
    else:
        selected = [int(rng.choice(group)) for group in groups]
        remaining = sorted(set(range(load)) - set(selected))
        extra_count = min(count - len(selected), len(remaining))
        if extra_count:
            selected.extend(int(value) for value in rng.choice(
                remaining, size=extra_count, replace=False
            ))
    return sorted(selected)


def _input_keys(prepared: Mapping[str, object], pathway: str) -> dict[str, list[float]]:
    inputs = prepared["ca3_inputs"]
    prefix = "dg:" if pathway == "dg_ca3" else "ec_"
    selected = {
        str(key): list(times)
        for key, times in inputs.items()
        if str(key).startswith(prefix)
    }
    if not selected:
        raise ValueError(f"no {pathway} cue inputs were encoded")
    return selected


def _budget_events(inputs: Mapping[str, Sequence[float]], budget: int) -> dict[str, list[float]]:
    events = []
    for key, times in inputs.items():
        events.extend((str(key), float(time)) for time in times)
    events.sort(key=lambda pair: (pair[1], pair[0]))
    selected: dict[str, list[float]] = {}
    for key, time in events[:budget]:
        selected.setdefault(key, []).append(time)
    if not selected:
        raise ValueError("pathway produced no input events")
    return selected


def _run_ca3(
    memory,
    inputs: Mapping[str, Sequence[float]],
    recurrence_scale: float,
    active_synapse_budget: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int, int, str, str]:
    ca3 = memory.ca3
    original_input_synapses = ca3.input_synapses
    all_route_synapses = {
        key: list(original_input_synapses.get(key, ()))
        for key in inputs
    }
    synapses_by_source = {
        key: sorted(values, key=lambda synapse: (int(synapse.post), float(synapse.w)))
        for key, values in all_route_synapses.items()
    }
    selected_by_source = {key: [] for key in synapses_by_source}
    selected_count = 0
    for key in sorted(synapses_by_source):
        if synapses_by_source[key] and selected_count < active_synapse_budget:
            selected_by_source[key].append(synapses_by_source[key][0])
            selected_count += 1
    depth = 1
    while selected_count < active_synapse_budget:
        added = False
        for key in sorted(synapses_by_source):
            values = synapses_by_source[key]
            if depth < len(values) and selected_count < active_synapse_budget:
                selected_by_source[key].append(values[depth])
                selected_count += 1
                added = True
        if not added:
            break
        depth += 1
    if selected_count != active_synapse_budget:
        raise RuntimeError("CA3 pathway failed to meet the matched active-synapse budget")
    selected_feedforward_synapses = [
        synapse
        for selected in selected_by_source.values()
        for synapse in selected
    ]
    ca3.input_synapses = defaultdict(list, {
        key: selected for key, selected in selected_by_source.items() if selected
    })
    original_weights = [
        (synapse, float(synapse.w))
        for synapse in ca3.synapses
        if str(synapse.pre).isdigit()
    ]
    input_state = hashlib.sha256(
        json.dumps(
            {key: list(times) for key, times in sorted(inputs.items())},
            sort_keys=True,
        ).encode()
    ).hexdigest()
    try:
        ca3.reset()
        for synapse in selected_feedforward_synapses:
            synapse.reset()
        synapse_state = hashlib.sha256(repr({
            "recurrent": [
                (str(synapse.pre), int(synapse.post), weight)
                for synapse, weight in original_weights
            ],
            "active_feedforward": [
                (str(synapse.pre), int(synapse.post), float(synapse.w))
                for synapse in selected_feedforward_synapses
            ],
        }).encode()).hexdigest()
        for synapse, weight in original_weights:
            synapse.w = weight * recurrence_scale
        cue_duration = memory._cue_window_ms(dict(inputs))
        cue_spikes = ca3.run(cue_duration, dict(inputs), M=0.0, apply_homeostasis=False)
        cue_active = ca3.get_active_neurons(threshold=1)
        completion = ca3.run(20.0, {}, M=0.0, apply_homeostasis=False)
        completion_active = {
            neuron for neuron, times in completion.items() if times
        }
        full_spikes = dict(cue_spikes)
        for neuron, times in completion.items():
            full_spikes.setdefault(neuron, []).extend(times)
        vector = _excitatory_support(full_spikes, ca3.n_e)
        e_active = sum(1 for neuron in completion_active if neuron < ca3.n_e)
        i_spikes = sum(
            len(times) for neuron, times in full_spikes.items() if neuron >= ca3.n_e
        )
        return (
            vector,
            np.asarray(sorted(cue_active), dtype=np.int64),
            np.asarray(sorted(completion_active), dtype=np.int64),
            e_active,
            i_spikes,
            sum(len(selected) for selected in selected_by_source.values()),
            input_state,
            synapse_state,
        )
    finally:
        for synapse, weight in original_weights:
            synapse.w = weight
        ca3.input_synapses = original_input_synapses


def _pathway_synapse_counts(memory) -> dict[str, int]:
    counts = {"ec": 0, "dg": 0, "recurrent": 0, "inhibitory": 0}
    for synapse in memory.ca3.synapses:
        pre = str(synapse.pre)
        if pre.startswith("dg:"):
            counts["dg"] += 1
        elif pre.startswith("ec_"):
            counts["ec"] += 1
        elif pre.isdigit():
            counts["recurrent"] += 1
            if synapse.post >= memory.ca3.n_e:
                counts["inhibitory"] += 1
    return counts


def _graph_codebook_scalar_count(graph_encoder) -> int:
    return sum(len(code) for code in graph_encoder.node_codes.values()) + sum(
        len(code) for code in graph_encoder.relation_codes.values()
    )


def _collect_seed(seed: int, maximum_load: int, queries_per_load: int) -> dict[str, object]:
    memory = _new_memory(seed, RECURRENT_ON_SCALE)
    memory.record_spike_traces = True
    rows = _make_ambiguous_rows(seed, maximum_load)
    targets, payload_metadata = _payload_targets(rows)
    full_vectors = {name: [] for name in REPRESENTATIONS}
    assemblies: list[np.ndarray] = []
    masked_ec_vectors = []
    snapshots = {}
    for index, row in enumerate(rows):
        sql = dict(row["sql_row"])
        edge = tuple(row["graph_edge"])
        prepared = memory._prepare_modalities(sql, edge, None, duration=10.0, update_novelty=False)
        encoded = memory.encode_episode(
            sql, edge, episode_time=float(index), consolidate=False,
            _prepared=prepared, train_ca1=False,
        )
        record = memory.episode_records[-1]
        full_vectors["ec_native"].append(_normalize(prepared["x_ec"]))
        full_vectors["dg_native"].append(_normalize(prepared["dg_activity"]))
        full_vectors["ca3_native"].append(_excitatory_support(record.ca3_spikes, memory.ca3.n_e))
        assembly = np.zeros(memory.ca3.n_e, dtype=np.float64)
        for neuron in encoded["ca3_active"]:
            if int(neuron) < memory.ca3.n_e:
                assembly[int(neuron)] = 1.0
        assemblies.append(assembly)
        visible = {field: sql[field] for field in RAW_VISIBLE_FIELDS}
        masked_prepared = memory._prepare_cues(
            sql_cue=visible, graph_cue=edge, duration=30.0, include_dg=True,
        )
        masked_ec_vectors.append(_normalize(masked_prepared["x_ec"]))
        if index + 1 in LOADS:
            snapshots[index + 1] = copy.deepcopy(memory)

    return {
        "seed": seed,
        "rows": rows,
        "targets": targets,
        "payload_metadata": payload_metadata,
        "full_vectors": {key: np.asarray(value) for key, value in full_vectors.items()},
        "assemblies": np.asarray(assemblies),
        "masked_ec_vectors": np.asarray(masked_ec_vectors),
        "snapshots": snapshots,
        "pathway_synapse_counts": _pathway_synapse_counts(memory),
        "memory": memory,
    }


def _query_bank(
    dataset: Mapping[str, object], load: int, queries_per_load: int
) -> list[dict[str, object]]:
    rows = dataset["rows"][:load]
    count = min(load, queries_per_load)
    indices = _sample_query_indices(int(dataset["seed"]), load, count)
    bank = []
    for index in indices:
        row = rows[index]
        visible = {field: row["sql_row"][field] for field in RAW_VISIBLE_FIELDS}
        corrupt_sql, corrupt_edge, corruption = _raw_corrupt(
            visible, tuple(row["graph_edge"]), int(dataset["seed"]) * 100_003 + load * 101 + index
        )
        bank.append({
            "target_index": index,
            "clean_sql": visible,
            "clean_edge": tuple(row["graph_edge"]),
            "corrupt_sql": corrupt_sql,
            "corrupt_edge": corrupt_edge,
            "corruption": corruption,
            "key": (visible["age"], visible["role"], *tuple(row["graph_edge"])),
        })
    return bank


def _query_key(sql: Mapping[str, object], edge: Sequence[object] | None) -> tuple[object, ...]:
    return (
        sql.get("age"),
        sql.get("role"),
        *(tuple(edge) if edge is not None else (None, None, None)),
    )


def _unique_key_match(
    query_key: Sequence[object], candidate_keys: Sequence[Sequence[object]]
) -> tuple[str, int | None]:
    matches = [
        index for index, candidate in enumerate(candidate_keys)
        if tuple(candidate) == tuple(query_key)
    ]
    if len(matches) == 1:
        return "unique", matches[0]
    return ("ambiguous", None) if matches else ("missing", None)


def _query_representation(memory, cue: Mapping[str, object], pathway: str, recurrence: float):
    prepared = memory._prepare_cues(
        sql_cue=cue["sql"], graph_cue=cue["edge"], duration=30.0, include_dg=True,
    )
    route_inputs = {
        candidate: _budget_events(
            _input_keys(prepared, candidate), budget=MATCHED_INPUT_EVENT_BUDGET
        )
        for candidate in ("ec_ca3", "dg_ca3")
    }
    matched_event_count = min(
        sum(len(times) for times in inputs.values())
        for inputs in route_inputs.values()
    )
    route_inputs = {
        candidate: _budget_events(inputs, budget=matched_event_count)
        for candidate, inputs in route_inputs.items()
    }
    if len({
        sum(len(times) for times in inputs.values())
        for inputs in route_inputs.values()
    }) > 1:
        raise RuntimeError("EC and DG pathways failed to receive the matched input-event budget")
    route_capacities = {
        candidate: sum(
            len(memory.ca3.input_synapses.get(key, ()))
            for key in inputs
        )
        for candidate, inputs in route_inputs.items()
    }
    active_synapse_budget = min(
        MATCHED_ACTIVE_SYNAPSE_BUDGET, *route_capacities.values()
    )
    inputs = route_inputs[pathway]
    (
        vector,
        cue_active,
        completion_active,
        e_active,
        inhibitory_spikes,
        active_synapses,
        input_state,
        synapse_state,
    ) = _run_ca3(memory, inputs, recurrence, active_synapse_budget)
    return {
        "ec_native": _normalize(prepared["x_ec"]),
        "dg_native": _normalize(prepared["dg_activity"]),
        "ca3_native": vector,
        "cue_active": cue_active,
        "completion_active": completion_active,
        "e_active_count": e_active,
        "inhibitory_spike_count": inhibitory_spikes,
        "active_synapse_count": active_synapses,
        "input_event_count": sum(len(times) for times in inputs.values()),
        "input_state_sha256": input_state,
        "synapse_state_sha256": synapse_state,
    }


def _score_identity(
    stored: np.ndarray,
    query: np.ndarray,
    target_index: int,
    seed: int,
    label: str,
) -> dict[str, object]:
    results = {}
    candidates = np.asarray(stored, dtype=np.float64)
    query = np.asarray(query, dtype=np.float64)
    for scoring in ("cosine", "jaccard"):
        if scoring == "cosine":
            scores = [_cosine(query, candidate) for candidate in candidates]
        else:
            scores = [_jaccard(query, candidate) for candidate in candidates]
        results[scoring] = _rank(scores, target_index)
    return results


def _projected_identity(
    stored: np.ndarray, query: np.ndarray, target_index: int, seed: int
) -> dict[str, object]:
    output = {}
    for dim in PROJECTION_DIMS:
        projected = _signed_hash(stored, dim, seed + dim)
        query_projected = _signed_hash(query[None, :], dim, seed + dim)[0]
        output[f"signed_hash_{dim}"] = _rank(
            [_cosine(query_projected, candidate) for candidate in projected], target_index
        )
        sparse, _ = _sparse_random_projection(stored, dim, seed + dim * 7)
        sparse_query = _sparse_random_projection(query[None, :], dim, seed + dim * 7)[0][0]
        output[f"random_sparse_{dim}"] = _rank(
            [_cosine(sparse_query, candidate) for candidate in sparse], target_index
        )
    top_stored = np.asarray([_topk(row, 8) for row in stored])
    top_query = _topk(query, 8)
    output["competitive_topk_8"] = _rank(
        [_cosine(top_query, candidate) for candidate in top_stored], target_index
    )
    return output


def _train_sparse_plasticity(
    inputs: np.ndarray,
    targets: np.ndarray,
    learning_rate: float,
    fanout: int,
) -> np.ndarray:
    x = _unit_rows(inputs)
    output_dim = targets.shape[1]
    weights = np.zeros((x.shape[1], output_dim), dtype=np.float64)
    for episode_index, (pattern, target) in enumerate(zip(x, targets)):
        active = np.flatnonzero(pattern > 0.0)
        active_targets = np.flatnonzero(np.asarray(target) > 0.0)
        if len(active_targets) > fanout:
            rng = np.random.RandomState(episode_index * 104_729 + fanout)
            selected = np.sort(rng.choice(active_targets, size=fanout, replace=False))
        else:
            selected = active_targets
        if not len(selected):
            continue
        for feature in active:
            current = weights[feature, selected]
            weights[feature, selected] = np.clip(
                current + learning_rate * pattern[feature] * (1.0 - current),
                0.0,
                1.0,
            )
    return weights


def _plasticity_query(weights: np.ndarray, cue: np.ndarray, fanout: int) -> np.ndarray:
    activation = _normalize(cue) @ weights
    return _topk(activation, fanout)


def _hopfield_retrieve(patterns: np.ndarray, cue: np.ndarray, steps: int = 3) -> np.ndarray:
    patterns = np.asarray(patterns, dtype=np.float64)
    code = np.where(patterns > 0.0, 1.0, -1.0)
    weights = (code.T @ code) / max(1, code.shape[1])
    np.fill_diagonal(weights, 0.0)
    state = np.where(np.asarray(cue) > 0.0, 1.0, -1.0)
    for _ in range(steps):
        state = np.where(weights @ state >= 0.0, 1.0, -1.0)
    return (state > 0.0).astype(np.float64)


def _readout_resource_costs(
    full_vectors: Mapping[str, np.ndarray],
    load: int,
    output_dim: int,
    excitatory_count: int,
) -> dict[str, object]:
    costs = {}
    for representation, matrix in full_vectors.items():
        input_dim = int(np.asarray(matrix).shape[1])
        design_dim = input_dim + 1
        costs[representation] = {
            "native_input_dimension": input_dim,
            "output_dimension": int(output_dim),
            "batch_ridge": {
                "persistent_coefficients": int(design_dim * output_dim),
                "retained_training_input_target_scalars": int(load * (input_dim + output_dim)),
                "query_multiply_adds": int(design_dim * output_dim),
                "prefix_refit_upper_bound_operations": int(load * design_dim**2 + design_dim**3),
            },
            "rls": {
                "persistent_weight_and_bias_scalars": int(design_dim * output_dim),
                "persistent_covariance_scalars": int(design_dim**2),
                "retained_training_examples": 0,
                "query_multiply_adds": int(design_dim * output_dim),
                "per_write_covariance_update_upper_bound": int(design_dim**2),
            },
            "nearest_neighbor": {
                "persistent_candidate_feature_and_payload_scalars": int(load * (input_dim + output_dim)),
                "query_similarity_multiply_adds": int(load * input_dim),
            },
            "exact_public_key_lookup": {
                "stored_public_key_and_payload_scalars": int(load * (5 + output_dim)),
                "query_atom_comparisons": int(load * 5),
            },
            "projection_codebooks": {
                str(dimension): {
                    "signed_hash_bucket_and_sign_scalars": int(2 * input_dim),
                    "random_sparse_nonzero_weights": int(min(8, input_dim) * dimension),
                    "random_sparse_dense_allocation_upper_bound": int(input_dim * dimension),
                    "projected_candidate_buffer_scalars": int(load * dimension),
                }
                for dimension in PROJECTION_DIMS
            },
        }
    return {
        "readouts_and_projection_codebooks": costs,
        "hopfield_style": {
            "persistent_ca3_pattern_scalars": int(load * excitatory_count),
            "transient_hebbian_weight_matrix_scalars": int(excitatory_count**2),
            "per_iteration_matrix_multiply_upper_bound": int(excitatory_count**2),
            "iterations": 3,
        },
        "resource_units": "scalar weights/features and estimated multiply-adds/comparisons; not bytes, runtime, or energy",
    }


def _metrics_for_seed(dataset: Mapping[str, object], loads: Sequence[int], queries_per_load: int) -> dict[str, object]:
    full = dataset["full_vectors"]
    outputs: dict[str, object] = {
        "seed": int(dataset["seed"]),
        "by_load": {},
        "resource_accounting": {},
        "representation_diagnostics": {},
    }
    memory = dataset["memory"]
    synapses = dataset["pathway_synapse_counts"]
    for representation in REPRESENTATIONS:
        matrix = np.asarray(full[representation])[: max(loads)]
        active_density = float(np.mean(matrix > 0.0))
        outputs["representation_diagnostics"][representation] = {
            "dimension": int(matrix.shape[1]),
            "effective_rank": _effective_rank(matrix),
            "active_density": active_density,
            "unique_neuron_utilization": float(np.mean(np.any(matrix > 0.0, axis=0))),
            "mean_within_episode_query_similarity": None,
        }

    query_cache_by_load = {}
    for load in loads:
        snapshot = dataset["snapshots"][load]
        bank = _query_bank(dataset, load, queries_per_load)
        result_rows: dict[str, list[dict[str, object]]] = {}
        pairwise_by_pathway: dict[str, list[dict[str, object]]] = {}
        query_cache: dict[tuple[int, str, str, float], dict[str, object]] = {}
        for query in bank:
            index = int(query["target_index"])
            for condition in ("clean", "raw_corruption"):
                cue = {
                    "sql": query["clean_sql"] if condition == "clean" else query["corrupt_sql"],
                    "edge": query["clean_edge"] if condition == "clean" else query["corrupt_edge"],
                }
                for pathway in ("ec_ca3", "dg_ca3"):
                    paired = {}
                    for recurrence in (0.0, RECURRENT_ON_SCALE):
                        vectors = _query_representation(snapshot, cue, pathway, recurrence)
                        query_cache[(index, condition, pathway, recurrence)] = vectors
                        paired[str(recurrence)] = vectors
                        stored_prefix = np.asarray(full["ca3_native"])[:load]
                        identity = _score_identity(
                            stored_prefix, vectors["ca3_native"], index,
                            int(dataset["seed"]) * 1_000_003 + load,
                            f"{condition}/{pathway}/{recurrence}",
                        )
                        key = f"{condition}/{pathway}/recurrence_{recurrence}/ca3_native"
                        result_rows.setdefault(key, []).append({
                            **identity,
                            "same_episode_similarity": _cosine(
                                stored_prefix[index], vectors["ca3_native"]
                            ),
                            "e_active_count": vectors["e_active_count"],
                            "inhibitory_spike_count": vectors["inhibitory_spike_count"],
                            "input_event_count": vectors["input_event_count"],
                            "active_synapse_count": vectors["active_synapse_count"],
                        })
                        if recurrence == RECURRENT_ON_SCALE and condition == "clean":
                            for representation in ("ec_native", "dg_native"):
                                identity = _score_identity(
                                    np.asarray(full[representation])[:load],
                                    vectors[representation], index,
                                    int(dataset["seed"]) + load,
                                    f"{representation}/{pathway}",
                                )
                                result_rows.setdefault(
                                    f"{condition}/{pathway}/recurrence_{recurrence}/{representation}", []
                                ).append({
                                    **identity,
                                    "same_episode_similarity": _cosine(
                                        np.asarray(full[representation])[index],
                                        vectors[representation],
                                    ),
                                })
                            result_rows.setdefault(
                                f"{condition}/{pathway}/recurrence_{recurrence}/ca3_projections", []
                            ).append(_projected_identity(
                                stored_prefix, vectors["ca3_native"], index,
                                int(dataset["seed"]) * 17 + load,
                            ))
                            for representation in ("ec_native", "dg_native"):
                                result_rows.setdefault(
                                    f"{condition}/{pathway}/recurrence_{recurrence}/{representation}_projections", []
                                ).append(_projected_identity(
                                    np.asarray(full[representation])[:load],
                                    vectors[representation],
                                    index,
                                    int(dataset["seed"]) * 17 + load + len(representation),
                                ))
                    no_recurrence = paired["0.0"]
                    with_recurrence = paired[str(RECURRENT_ON_SCALE)]
                    target = np.asarray(dataset["assemblies"])[index]
                    completed = with_recurrence["completion_active"]
                    cue_set = set(int(cell) for cell in completed)
                    target_set = set(np.flatnonzero(target > 0.0).tolist())
                    overlap = len(cue_set & target_set)
                    distractor_overlap = max(
                        (len(cue_set & set(np.flatnonzero(row > 0.0).tolist()))
                         for candidate_index, row in enumerate(np.asarray(dataset["assemblies"])[:load])
                         if candidate_index != index),
                        default=0,
                    )
                    pairwise_by_pathway.setdefault(pathway, []).append({
                        "same_initial_state_and_input": bool(
                            no_recurrence["input_state_sha256"]
                            == with_recurrence["input_state_sha256"]
                            and no_recurrence["synapse_state_sha256"]
                            == with_recurrence["synapse_state_sha256"]
                        ),
                        "recurrent_off_completion_active_count": int(
                            len(no_recurrence["completion_active"])
                        ),
                        "recurrent_on_completion_active_count": int(
                            len(with_recurrence["completion_active"])
                        ),
                        "target_completion_recall": overlap / max(1, len(target_set)),
                        "target_completion_precision": overlap / max(1, len(cue_set)),
                        "best_distractor_overlap_count": distractor_overlap,
                        "recurrence_on_off_query_distance": float(
                            1.0 - _cosine(no_recurrence["ca3_native"], with_recurrence["ca3_native"])
                        ),
                        "inhibitory_spike_events": with_recurrence["inhibitory_spike_count"],
                    })

        model_results = {}
        for key, rows in result_rows.items():
            if key.endswith("_projections"):
                model_results[key] = {
                    method: {
                        "unique_win_rate": float(np.mean([row[method]["unique_win"] for row in rows])),
                        "tie_rate": float(np.mean([row[method]["tied_first"] for row in rows])),
                        "mean_target_rank": float(np.mean([row[method]["target_rank"] for row in rows])),
                        "mean_target_margin": float(np.mean([row[method]["target_margin"] for row in rows])),
                    }
                    for method in rows[0]
                }
            else:
                model_results[key] = {
                    scorer: {
                        "unique_win_rate": float(np.mean([row[scorer]["unique_win"] for row in rows])),
                        "tie_rate": float(np.mean([row[scorer]["tied_first"] for row in rows])),
                        "mean_target_rank": float(np.mean([row[scorer]["target_rank"] for row in rows])),
                        "mean_target_margin": float(np.mean([row[scorer]["target_margin"] for row in rows])),
                        **(
                            {"same_episode_similarity": float(np.mean([
                                row["same_episode_similarity"] for row in rows
                            ]))}
                            if "same_episode_similarity" in rows[0] else {}
                        ),
                    }
                    for scorer in ("cosine", "jaccard")
                }
                if "e_active_count" in rows[0]:
                    model_results[key]["activity"] = {
                        metric: float(np.mean([row[metric] for row in rows]))
                        for metric in (
                            "e_active_count", "inhibitory_spike_count", "input_event_count",
                            "active_synapse_count",
                        )
                    }

        # Cue-only identity baselines. Exact lookup rejects repeated keys.
        keys = [_query_key(row["sql_row"], row["graph_edge"]) for row in dataset["rows"][:load]]
        key_metrics = {"exact_unique_recovery": 0, "ambiguous_rejection": 0, "query_count": 0}
        temporal_context = {"unique_win": 0, "tied_or_missing": 0, "query_count": 0}
        direct_payload_metrics = {"clean": [], "raw_corruption": []}
        for query in bank:
            for condition in ("clean", "raw_corruption"):
                sql = query["clean_sql"] if condition == "clean" else query["corrupt_sql"]
                edge = query["clean_edge"] if condition == "clean" else query["corrupt_edge"]
                match_status, match_index = _unique_key_match(_query_key(sql, edge), keys)
                is_unique = match_status == "unique" and match_index is not None
                key_metrics["query_count"] += int(condition == "clean")
                key_metrics["exact_unique_recovery"] += int(
                    condition == "clean" and match_index == int(query["target_index"])
                )
                key_metrics["ambiguous_rejection"] += int(
                    condition == "clean" and match_status == "ambiguous"
                )
                direct_row = {"accepted": is_unique}
                if is_unique:
                    target_index = int(query["target_index"])
                    direct_row.update(_payload_metrics(
                        np.asarray(dataset["targets"])[match_index],
                        np.asarray(dataset["targets"])[target_index],
                        dataset["payload_metadata"],
                        dataset["rows"][target_index]["sql_row"],
                    ))
                direct_payload_metrics[condition].append(direct_row)
            target_index = int(query["target_index"])
            current_key = _query_key(query["clean_sql"], query["clean_edge"])
            previous_key = keys[target_index - 1] if target_index > 0 else None
            context_matches = [
                candidate
                for candidate, candidate_key in enumerate(keys)
                if candidate_key == current_key
                and (keys[candidate - 1] if candidate > 0 else None) == previous_key
            ]
            temporal_context["query_count"] += 1
            temporal_context["unique_win"] += int(context_matches == [target_index])
            temporal_context["tied_or_missing"] += int(context_matches != [target_index])

        # A local, bounded Hebbian branch maps masked EC activity onto stored
        # CA3 assemblies. The cue at retrieval contains no episode label.
        masked_inputs = np.asarray(dataset["masked_ec_vectors"])[:load]
        assemblies = np.asarray(dataset["assemblies"])[:load]
        plasticity_results = {}
        for learning_rate in PLASTICITY_RATES:
            for fanout in PLASTICITY_FANOUTS:
                weights = _train_sparse_plasticity(
                    masked_inputs, assemblies, learning_rate, fanout
                )
                scores = []
                for query in bank:
                    query_vector = _normalize(
                        snapshot._prepare_cues(
                            sql_cue=query["clean_sql"], graph_cue=query["clean_edge"],
                            duration=30.0, include_dg=True,
                        )["x_ec"]
                    )
                    recovered = _plasticity_query(weights, query_vector, fanout)
                    scores.append(_rank(
                        [_cosine(recovered, row) for row in assemblies],
                        int(query["target_index"]),
                    ))
                plasticity_results[f"lr={learning_rate}/fanout={fanout}"] = {
                    "unique_win_rate": float(np.mean([row["unique_win"] for row in scores])),
                    "tie_rate": float(np.mean([row["tied_first"] for row in scores])),
                    "mean_rank": float(np.mean([row["target_rank"] for row in scores])),
                    "persistent_nonzero_synapses": int(np.count_nonzero(weights)),
                    "dense_parameter_upper_bound": int(weights.size),
                }

        # Readout controls fit only stored write representations and are
        # evaluated on an independently encoded cue (never on query labels).
        targets = np.asarray(dataset["targets"])[:load]
        payload_metrics = {}
        for representation in REPRESENTATIONS:
            x = np.asarray(full[representation])[:load]
            ridge = _ridge_fit(x, targets, 1e-2)
            rls = _RLS(x.shape[1], targets.shape[1], 1.0)
            for feature, target in zip(x, targets):
                rls.update(feature, target)
            payload_metrics[representation] = {}
            for condition in ("clean", "raw_corruption"):
                method_rows = {"batch_ridge": [], "rls": [], "nearest_neighbor": []}
                for query in bank:
                    sql = query["clean_sql"] if condition == "clean" else query["corrupt_sql"]
                    edge = query["clean_edge"] if condition == "clean" else query["corrupt_edge"]
                    if representation == "ec_native":
                        query_feature = _normalize(snapshot._prepare_cues(
                            sql_cue=sql, graph_cue=edge, duration=30.0, include_dg=True,
                        )["x_ec"])
                    elif representation == "dg_native":
                        query_feature = _normalize(snapshot._prepare_cues(
                            sql_cue=sql, graph_cue=edge, duration=30.0, include_dg=True,
                        )["dg_activity"])
                    else:
                        query_feature = query_cache[
                            (int(query["target_index"]), condition, "dg_ca3", 0.0)
                        ]["ca3_native"]
                    target_index = int(query["target_index"])
                    target = targets[target_index]
                    sql_target = dataset["rows"][target_index]["sql_row"]
                    nearest = int(np.argmax([_cosine(query_feature, candidate) for candidate in x]))
                    predictions = {
                        "batch_ridge": np.append(query_feature, 1.0) @ ridge,
                        "rls": rls.predict(query_feature),
                        "nearest_neighbor": targets[nearest],
                    }
                    for method, prediction in predictions.items():
                        method_rows[method].append(_payload_metrics(
                            prediction, target, dataset["payload_metadata"], sql_target
                        ))
                payload_metrics[representation][condition] = {
                    method: {
                        metric: float(np.mean([row[metric] for row in rows]))
                        for metric in (
                            "city_exact", "department_exact", "salary_absolute_error",
                            "payload_balanced_loss",
                        )
                    }
                    for method, rows in method_rows.items()
                }

        # Hopfield control uses only the stored CA3 patterns; its input is a
        # cue-derived sparse CA3 response and can therefore fail or settle to
        # a distractor. It is not counted as deployable biological dynamics.
        hopfield = []
        ca3_patterns = np.asarray(dataset["assemblies"])[:load]
        for query in bank:
            cue = {"sql": query["clean_sql"], "edge": query["clean_edge"]}
            observed = query_cache[
                (int(query["target_index"]), "clean", "dg_ca3", 0.0)
            ]["ca3_native"]
            completed = _hopfield_retrieve(ca3_patterns, observed)
            hopfield.append(_rank(
                [_cosine(completed, pattern) for pattern in ca3_patterns],
                int(query["target_index"]),
            ))

        completion = {}
        for pathway, rows in pairwise_by_pathway.items():
            completion[pathway] = {
                metric: float(np.mean([row[metric] for row in rows]))
                for metric in (
                    "target_completion_recall", "target_completion_precision",
                    "best_distractor_overlap_count", "recurrence_on_off_query_distance",
                    "inhibitory_spike_events",
                )
            }
            completion[pathway]["paired_state_and_input_match_rate"] = float(np.mean([
                row["same_initial_state_and_input"] for row in rows
            ]))
        # Descriptive representation diagnostics over the stored prefix.
        overlap = []
        for left in range(load):
            for right in range(left + 1, load):
                overlap.append(_jaccard(assemblies[left], assemblies[right]))
        outputs["by_load"][str(load)] = {
            "query_count": len(bank),
            "identity": model_results,
            "exact_lookup": key_metrics,
            "temporal_context_identity": {
                **temporal_context,
                "unique_win_rate": temporal_context["unique_win"] / max(1, temporal_context["query_count"]),
            },
            "exact_lookup_payload": {
                condition: {
                    "coverage": float(np.mean([row["accepted"] for row in rows])),
                    "accepted_query_count": int(sum(row["accepted"] for row in rows)),
                    "rejected_query_count": int(sum(not row["accepted"] for row in rows)),
                    "accepted_metrics": {
                        metric: (
                            float(np.mean([row[metric] for row in rows if row["accepted"]]))
                            if any(row["accepted"] for row in rows) else None
                        )
                        for metric in (
                            "city_exact", "department_exact", "salary_absolute_error",
                            "payload_balanced_loss",
                        )
                    },
                }
                for condition, rows in direct_payload_metrics.items()
            },
            "sparse_plasticity_branch": plasticity_results,
            "payload_readout": payload_metrics,
            "hopfield_control": {
                "unique_win_rate": float(np.mean([row["unique_win"] for row in hopfield])),
                "tie_rate": float(np.mean([row["tied_first"] for row in hopfield])),
                "mean_target_rank": float(np.mean([row["target_rank"] for row in hopfield])),
            },
            "completion": completion,
            "method_resource_estimates": _readout_resource_costs(
                full, load, targets.shape[1], memory.ca3.n_e
            ),
            "assembly_overlap": {
                "mean_pairwise_jaccard": float(np.mean(overlap)) if overlap else 0.0,
                "max_pairwise_jaccard": float(np.max(overlap)) if overlap else 0.0,
                "mean_active_cells": float(np.mean(np.sum(assemblies, axis=1))),
                "mean_inhibitory_spike_events_per_query": float(np.mean([
                    row["inhibitory_spike_events"] for rows in pairwise_by_pathway.values() for row in rows
                ])),
            },
        }
        query_cache_by_load[load] = query_cache
    fixed_cohort = _query_bank(dataset, min(loads), queries_per_load)
    retention = {}
    for load in loads:
        snapshot = dataset["snapshots"][load]
        rows = []
        for query in fixed_cohort:
            target_index = int(query["target_index"])
            cue = {"sql": query["clean_sql"], "edge": query["clean_edge"]}
            vectors = query_cache_by_load[load].get(
                (target_index, "clean", "dg_ca3", RECURRENT_ON_SCALE)
            )
            if vectors is None:
                vectors = _query_representation(
                    snapshot, cue, "dg_ca3", RECURRENT_ON_SCALE
                )
            metrics = _score_identity(
                np.asarray(full["ca3_native"])[:load],
                vectors["ca3_native"],
                target_index,
                int(dataset["seed"]) + load,
                "fixed_cohort_retention",
            )["cosine"]
            rows.append(metrics)
        retention[str(load)] = {
            "fixed_cohort_size": len(fixed_cohort),
            "unique_win_rate": float(np.mean([row["unique_win"] for row in rows])),
            "mean_target_rank": float(np.mean([row["target_rank"] for row in rows])),
            "mean_target_margin": float(np.mean([row["target_margin"] for row in rows])),
            "target_indices": [int(query["target_index"]) for query in fixed_cohort],
        }
    outputs["fixed_cohort_identity_retention"] = retention
    ca3 = memory.ca3
    outputs["resource_accounting"] = {
        "ca3_excitatory_neurons": int(ca3.n_e),
        "ca3_inhibitory_neurons": int(ca3.n_i),
        "ca3_recurrent_synapses": int(synapses["recurrent"]),
        "ec_ca3_synapses": int(synapses["ec"]),
        "dg_ca3_synapses": int(synapses["dg"]),
        "feedforward_synapses_total": int(synapses["ec"] + synapses["dg"]),
        "inhibitory_outgoing_synapses": int(synapses["inhibitory"]),
        "all_ca3_synapses": int(len(ca3.synapses) + sum(
            len(values) for values in ca3.input_synapses.values()
        )),
        "episode_records_at_max_load": int(len(memory.episode_records)),
        "stored_assembly_bits": int(np.asarray(dataset["assemblies"]).size),
        "episode_record_spike_events": int(sum(
            sum(len(times) for times in record.ca3_spikes.values())
            for record in memory.episode_records
        )),
        "episode_record_approx_scalar_count": int(
            len(memory.episode_records) * 8 + np.asarray(dataset["assemblies"]).size
        ),
        "codebook_entity_records": int(len(memory.graph_enc.node_codes)),
        "codebook_relation_records": int(len(memory.graph_enc.relation_codes)),
        "codebook_stored_scalar_count": int(
            _graph_codebook_scalar_count(memory.graph_enc)
        ),
        "dg_dictionary_parameters": int(memory.dg.W.size),
        "ca1_readout_and_relation_state_scalars": int(
            memory.ca1.W.size + memory.ca1.bias.size + memory.ca1.relation_W.size
            + sum(value.size for value in memory.ca1.relation_prototypes.values())
        ),
        "matched_active_synapse_budget_per_cue": MATCHED_ACTIVE_SYNAPSE_BUDGET,
        "plasticity_branch_resources_at_max_load": {
            key: value["persistent_nonzero_synapses"]
            for key, value in outputs["by_load"][str(max(loads))]["sparse_plasticity_branch"].items()
        },
        "resource_caveat": (
            "The state counts include the fixed encoder/DG/CA3 model, graph codebooks, episode records, "
            "assembly bank, and experimental plasticity matrix. Counts are scalars/synapses, not bytes, "
            "runtime, or energy. EC/DG fanout differs; pathway event counts and synapse counts are reported "
            "rather than claiming equal biophysical budgets."
        ),
    }
    for representation in REPRESENTATIONS:
        matrix = np.asarray(full[representation])[:max(LOADS)]
        pairwise = [
            _cosine(matrix[left], matrix[right])
            for left in range(len(matrix)) for right in range(left + 1, len(matrix))
        ]
        outputs["representation_diagnostics"][representation].update({
            "mean_between_episode_similarity": float(np.mean(pairwise)) if pairwise else 0.0,
            "effective_rank": _effective_rank(matrix),
        })
        if representation in {"ec_native", "dg_native"}:
            identity_key_suffix = f"/{representation}"
        else:
            identity_key_suffix = "/ca3_native"
        similarities = [
            values["cosine"]["same_episode_similarity"]
            for key, values in outputs["by_load"][str(max(loads))]["identity"].items()
            if key.startswith("clean/")
            and key.endswith(identity_key_suffix)
            and f"/recurrence_{RECURRENT_ON_SCALE}/" in key
            and "same_episode_similarity" in values["cosine"]
        ]
        outputs["representation_diagnostics"][representation][
            "mean_within_episode_query_similarity"
        ] = float(np.mean(similarities)) if similarities else None
    return outputs


def _aggregate(seeds: Sequence[Mapping[str, object]], loads: Sequence[int]) -> dict[str, object]:
    aggregate = {}
    for load in loads:
        entries = [seed["by_load"][str(load)] for seed in seeds]
        model_keys = sorted(set.intersection(*(set(entry["identity"]) for entry in entries)))
        identity = {}
        for model_key in model_keys:
            if model_key.endswith("_projections"):
                methods = entries[0]["identity"][model_key].keys()
                identity[model_key] = {
                    method: {
                        metric: _seed_stats([
                            entry["identity"][model_key][method][metric] for entry in entries
                        ])
                        for metric in ("unique_win_rate", "tie_rate", "mean_target_rank", "mean_target_margin")
                    }
                    for method in methods
                }
            else:
                scorers = ("cosine", "jaccard")
                identity[model_key] = {}
                for scorer in scorers:
                    all_metrics = {}
                    metric_names = (
                        "unique_win_rate", "tie_rate", "mean_target_rank",
                        "mean_target_margin", "same_episode_similarity",
                    )
                    for metric in metric_names:
                        values = [
                            entry["identity"][model_key][scorer][metric]
                            for entry in entries if scorer in entry["identity"][model_key]
                            and metric in entry["identity"][model_key][scorer]
                        ]
                        if values:
                            all_metrics[metric] = _seed_stats(values)
                    identity[model_key][scorer] = all_metrics
        plasticity_keys = entries[0]["sparse_plasticity_branch"].keys()
        plasticity = {
            key: {
                "unique_win_rate": _seed_stats([
                    entry["sparse_plasticity_branch"][key]["unique_win_rate"] for entry in entries
                ]),
                "tie_rate": _seed_stats([
                    entry["sparse_plasticity_branch"][key]["tie_rate"] for entry in entries
                ]),
                "mean_rank": _seed_stats([
                    entry["sparse_plasticity_branch"][key]["mean_rank"] for entry in entries
                ]),
                "persistent_nonzero_synapses_mean": float(np.mean([
                    entry["sparse_plasticity_branch"][key]["persistent_nonzero_synapses"] for entry in entries
                ])),
            }
            for key in plasticity_keys
        }
        exact_payload_aggregate = {}
        for condition in entries[0]["exact_lookup_payload"]:
            accepted_metrics = {}
            for metric in (
                "city_exact", "department_exact", "salary_absolute_error",
                "payload_balanced_loss",
            ):
                values = [
                    entry["exact_lookup_payload"][condition]["accepted_metrics"][metric]
                    for entry in entries
                    if entry["exact_lookup_payload"][condition]["accepted_metrics"][metric] is not None
                ]
                accepted_metrics[metric] = _seed_stats(values) if values else None
            exact_payload_aggregate[condition] = {
                "coverage": _seed_stats([
                    entry["exact_lookup_payload"][condition]["coverage"] for entry in entries
                ]),
                "accepted_query_count": _seed_stats([
                    entry["exact_lookup_payload"][condition]["accepted_query_count"] for entry in entries
                ]),
                "rejected_query_count": _seed_stats([
                    entry["exact_lookup_payload"][condition]["rejected_query_count"] for entry in entries
                ]),
                "accepted_metrics": accepted_metrics,
            }
        aggregate[str(load)] = {
            "seed_count": len(seeds),
            "identity": identity,
            "sparse_plasticity_branch": plasticity,
            "development_selected_plasticity_branch": seeds[0][
                "development_selected_plasticity_branch"
            ],
            "development_selected_plasticity_performance": {
                metric: _seed_stats([
                    seed["by_load"][str(load)]["sparse_plasticity_branch"][
                        seed["development_selected_plasticity_branch"]
                    ][metric]
                    for seed in seeds
                ])
                for metric in ("unique_win_rate", "tie_rate", "mean_rank")
            },
            "completion": {
                pathway: {
                    metric: _seed_stats([entry["completion"][pathway][metric] for entry in entries])
                    for metric in entries[0]["completion"][pathway]
                }
                for pathway in entries[0]["completion"]
            },
            "temporal_context_identity": {
                metric: _seed_stats([
                    entry["temporal_context_identity"][metric]
                    for entry in entries
                ])
                for metric in ("unique_win_rate", "query_count")
            },
            "exact_lookup": {
                metric: _seed_stats([entry["exact_lookup"][metric] for entry in entries])
                for metric in ("exact_unique_recovery", "ambiguous_rejection", "query_count")
            },
            "paired_recurrence_effects": {
                f"{condition}/{pathway}": {
                    "unique_win_rate_on_minus_off": _seed_stats([
                        seed["by_load"][str(load)]["identity"][
                            f"{condition}/{pathway}/recurrence_{RECURRENT_ON_SCALE}/ca3_native"
                        ]["cosine"]["unique_win_rate"]
                        - seed["by_load"][str(load)]["identity"][
                            f"{condition}/{pathway}/recurrence_0.0/ca3_native"
                        ]["cosine"]["unique_win_rate"]
                        for seed in seeds
                    ]),
                    "same_query_count_per_seed": [
                        seed["by_load"][str(load)]["query_count"] for seed in seeds
                    ],
                }
                for condition in ("clean", "raw_corruption")
                for pathway in ("ec_ca3", "dg_ca3")
            },
            "fixed_cohort_identity_retention": {
                metric: _seed_stats([
                    seed["fixed_cohort_identity_retention"][str(load)][metric]
                    for seed in seeds
                ])
                for metric in ("unique_win_rate", "mean_target_rank", "mean_target_margin")
            },
            "payload_readout": {
                representation: {
                    condition: {
                        method: {
                            metric: _seed_stats([
                                entry["payload_readout"][representation][condition][method][metric]
                                for entry in entries
                            ])
                            for metric in entries[0]["payload_readout"][representation][condition][method]
                        }
                        for method in entries[0]["payload_readout"][representation][condition]
                    }
                    for condition in entries[0]["payload_readout"][representation]
                }
                for representation in entries[0]["payload_readout"]
            },
            "exact_lookup_payload": exact_payload_aggregate,
            "hopfield_control": {
                metric: _seed_stats([entry["hopfield_control"][metric] for entry in entries])
                for metric in entries[0]["hopfield_control"]
            },
        }
    return aggregate


def _seed_stats(values: Sequence[float]) -> dict[str, object]:
    data = [float(value) for value in values]
    mean = float(np.mean(data)) if data else 0.0
    std = float(np.std(data, ddof=1)) if len(data) > 1 else 0.0
    half_width = 1.96 * std / np.sqrt(len(data)) if data else 0.0
    return {
        "mean": mean,
        "std_between_seeds": std,
        "ci95_normal_approx": [mean - half_width, mean + half_width],
        "seed_values": data,
    }


def _render_summary(summary: Mapping[str, object]) -> str:
    aggregate_by_load = summary["aggregate_by_load"]
    def mean(value: object, digits: int = 3) -> str:
        if isinstance(value, Mapping):
            value = value.get("mean")
        return f"{float(value):.{digits}f}" if isinstance(value, (int, float)) else "n/a"

    lines = [
        "# Iteration 015 — Causal CA3 information preservation",
        "",
        f"Run: `{summary['run_id']}`",
        f"Development seeds: `{summary['development_seeds']}`; independent evaluation seeds: `{summary['evaluation_seeds']}`.",
        "Default model architecture and learning rules were not modified. The sparse-plasticity condition is an external experimental branch.",
        "",
        "## Native identity",
        "",
        "| Load | Cue | Pathway | Representation | Recurrence | Scorer | Unique win | Mean rank | Margin |",
        "|---:|---|---|---|---:|---|---:|---:|---:|",
    ]
    for load, values in aggregate_by_load.items():
        for condition in ("clean", "raw_corruption"):
            for pathway in ("ec_ca3", "dg_ca3"):
                for representation in ("ca3_native", "ec_native", "dg_native"):
                    recurrences = ("0.0", "1.0") if representation == "ca3_native" else ("1.0",)
                    for recurrence in recurrences:
                        key = f"{condition}/{pathway}/recurrence_{recurrence}/{representation}"
                        scores = values["identity"].get(key, {})
                        for scorer in ("cosine", "jaccard"):
                            metrics = scores.get(scorer, {})
                            if not metrics:
                                continue
                            lines.append(
                                f"| {load} | {condition} | {pathway} | {representation} | {recurrence} | "
                                f"{scorer} | {mean(metrics.get('unique_win_rate'))} | "
                                f"{mean(metrics.get('mean_target_rank'), 2)} | "
                                f"{mean(metrics.get('mean_target_margin'))} |"
                            )
    lines.extend(["", "## CA3 projection controls (DG pathway, clean cues, recurrence on)", "",
                  "| Load | Projection | Unique win | Mean rank | Target margin |",
                  "|---:|---|---:|---:|---:|"])
    for load, values in aggregate_by_load.items():
        scores = values["identity"].get(
            "clean/dg_ca3/recurrence_1.0/ca3_projections", {}
        )
        for projection, metrics in sorted(scores.items()):
            lines.append(
                f"| {load} | {projection} | {mean(metrics.get('unique_win_rate'))} | "
                f"{mean(metrics.get('mean_target_rank'), 2)} | "
                f"{mean(metrics.get('mean_target_margin'))} |"
            )
    lines.extend(["", "## Recurrence, pathway and completion", "",
                  "| Load | Pathway | Target recall after cue removal | Target precision | Best distractor overlap | Recurrence-on/off CA3 distance | Paired state/input verified |",
                  "|---:|---|---:|---:|---:|---:|---:|"])
    for load, values in aggregate_by_load.items():
        for pathway, metrics in values["completion"].items():
            lines.append(
                f"| {load} | {pathway} | {mean(metrics['target_completion_recall'])} | "
                f"{mean(metrics['target_completion_precision'])} | "
                f"{mean(metrics['best_distractor_overlap_count'], 2)} | "
                f"{mean(metrics['recurrence_on_off_query_distance'])} | "
                f"{mean(metrics['paired_state_and_input_match_rate'])} |"
            )
    lines.extend(["", "## Hidden-payload baselines (largest load)", "",
                  "| Representation | Cue | Method | City exact | Department exact | Salary MAE | Balanced loss |",
                  "|---|---|---|---:|---:|---:|---:|"])
    final_load = str(max(int(load) for load in aggregate_by_load))
    for representation, conditions in aggregate_by_load[final_load]["payload_readout"].items():
        for condition, methods in conditions.items():
            for method, metrics in methods.items():
                lines.append(
                    f"| {representation} | {condition} | {method} | "
                    f"{mean(metrics['city_exact'])} | {mean(metrics['department_exact'])} | "
                    f"${mean(metrics['salary_absolute_error'], 0)} | "
                    f"{mean(metrics['payload_balanced_loss'])} |"
                )
    lines.extend(["", "## Ambiguity, retention, and experimental plasticity", "",
                  f"- Exact-key lookup clean-cue coverage: {mean(aggregate_by_load[final_load]['exact_lookup_payload']['clean']['coverage'])}; ambiguous keys are rejected, with no payload score assigned to rejected queries.",
                  f"- Temporal-context unique identification: {mean(aggregate_by_load[final_load]['temporal_context_identity']['unique_win_rate'])}; this requires the preceding public cue and does not apply to static cue-only retrieval.",
                  f"- Fixed-cohort CA3 identity retention, unique wins: {mean(aggregate_by_load[final_load]['fixed_cohort_identity_retention']['unique_win_rate'])}.",
                  f"- Development-selected masked-write sparse plasticity branch: `{aggregate_by_load[final_load]['development_selected_plasticity_branch']}`; held-out unique win rate {mean(aggregate_by_load[final_load]['development_selected_plasticity_performance']['unique_win_rate'])}.",
                  f"- Hopfield control unique-win rate at largest load: {mean(aggregate_by_load[final_load]['hopfield_control']['unique_win_rate'])}.",
                  "",
                  "Detailed per-seed resources, stream-level uncertainty, all projection variants, storage counts, codebook state, and full method metrics are in `seed_*.json` and `summary.json`."])
    lines.extend([
        "",
        "## Interpretation boundary",
        "",
        "The benchmark deliberately repeats public keys in groups of four, so exact lookup must reject ambiguity. Temporal-context scoring is reported separately from cue-only matching; it is valid only when query order is available. Each pathway comparison uses the same available cue-event count and active feedforward-synapse count (capped at 8 input events and 16 synapses). Persistent EC and DG route synapse totals still differ and are reported, so matched active input does not imply equal total stored parameter state. Spike counts are not energy measurements.",
    ])
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development-seeds", nargs="+", type=int, default=[0, 1])
    parser.add_argument("--evaluation-seeds", nargs="+", type=int, default=[20, 21, 22])
    parser.add_argument("--loads", nargs="+", type=int, default=list(LOADS))
    parser.add_argument("--queries-per-load", type=int, default=8)
    parser.add_argument("--output-root", type=Path, default=ROOT / "outputs/iteration015_ca3")
    parser.add_argument("--run-id", default=None)
    args = parser.parse_args(argv)
    if set(args.development_seeds) & set(args.evaluation_seeds):
        parser.error("development and evaluation seeds must be disjoint")
    if not args.development_seeds or not args.evaluation_seeds:
        parser.error("development and evaluation seed lists must be nonempty")
    if not args.loads or any(load not in LOADS for load in args.loads):
        parser.error(f"loads must be selected from {LOADS}")
    if args.queries_per_load <= 0:
        parser.error("--queries-per-load must be positive")
    args.loads = sorted(set(args.loads))
    maximum_load = max(args.loads)
    run_id = args.run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = args.output_root / run_id
    run_dir.mkdir(parents=True, exist_ok=False)

    development = []
    for offset, seed in enumerate(args.development_seeds, start=1):
        print(f"building development stream {offset}/{len(args.development_seeds)} seed={seed}", flush=True)
        development.append(_collect_seed(seed, maximum_load, args.queries_per_load))
    # Development is a separate stream family. It is used to report the
    # experimental branch grid; evaluation metrics are never used to choose it.
    tuning = {}
    for rate in PLASTICITY_RATES:
        for fanout in PLASTICITY_FANOUTS:
            outcomes = []
            for data in development:
                load = maximum_load
                weights = _train_sparse_plasticity(
                    data["masked_ec_vectors"][:load], data["assemblies"][:load], rate, fanout
                )
                memory = data["snapshots"][load]
                bank = _query_bank(data, load, args.queries_per_load)
                assembly_matrix = data["assemblies"][:load]
                for query in bank:
                    prepared = memory._prepare_cues(
                        sql_cue=query["clean_sql"], graph_cue=query["clean_edge"],
                        duration=30.0, include_dg=True,
                    )
                    recovered = _plasticity_query(weights, _normalize(prepared["x_ec"]), fanout)
                    outcomes.append(_rank(
                        [_cosine(recovered, row) for row in assembly_matrix],
                        int(query["target_index"]),
                    )["unique_win"])
            tuning[f"lr={rate}/fanout={fanout}"] = float(np.mean(outcomes)) if outcomes else 0.0
    selected_plasticity = max(tuning, key=lambda key: (tuning[key], key))
    _write_json(run_dir / "development_tuning.json", {
        "development_seeds": list(args.development_seeds),
        "plasticity_grid_unique_win_rate": tuning,
        "selected_experimental_branch": selected_plasticity,
        "selection_policy": "development streams only; no evaluation stream is used for branch selection",
    })
    results = []
    for offset, seed in enumerate(args.evaluation_seeds, start=1):
        print(f"building independent evaluation stream {offset}/{len(args.evaluation_seeds)} seed={seed}", flush=True)
        data = _collect_seed(seed, maximum_load, args.queries_per_load)
        result = _metrics_for_seed(data, args.loads, args.queries_per_load)
        # Report the selected dev branch explicitly alongside the full grid.
        result["development_selected_plasticity_branch"] = selected_plasticity
        result["development_selected_plasticity_metrics"] = result["by_load"][
            str(max(args.loads))
        ]["sparse_plasticity_branch"][selected_plasticity]
        result["seed"] = seed
        results.append(result)
        _write_json(run_dir / f"seed_{seed}.json", result)

    aggregate = _aggregate(results, args.loads)
    summary = {
        "schema_version": 1,
        "status": "CA3_CAUSAL_INFORMATION_PRESERVATION_DIAGNOSTIC",
        "run_id": run_id,
        "task": "CA3 causal representation, raw-input robustness, sparse plasticity and completion",
        "development_seeds": args.development_seeds,
        "evaluation_seeds": args.evaluation_seeds,
        "loads": args.loads,
        "queries_per_load": args.queries_per_load,
        "representations": list(REPRESENTATIONS),
        "projection_dimensions": list(PROJECTION_DIMS),
        "baseline_methods": ["exact_lookup_with_ambiguity_rejection", "native_nearest_neighbor", "sparse_plasticity", "Hopfield_Hebbian"],
        "leakage_controls": {
            "development_and_evaluation_seeds_disjoint": True,
            "evaluation_query_traces_used_for_training": False,
            "target_identity_injected_during_retrieval": False,
            "hidden_payload_used_for_candidate_selection": False,
            "raw_corruption_applied_before_modality_encoding": True,
        },
        "source_sha256": {
            "runner": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "core": hashlib.sha256((ROOT / "spiking_multimodal_memory.py").read_bytes()).hexdigest(),
        },
        "aggregate_by_load": aggregate,
        "aggregate": aggregate[str(max(args.loads))],
        "per_seed": results,
        "status_caveat": (
            "This initial controlled study does not implement every requested conventional readout or all resource-matched pathway variants. "
            "See report and per-seed JSON for measured conditions and unresolved requirements."
        ),
        "environment": {"platform": platform.platform(), "python": sys.version},
    }
    _write_json(run_dir / "summary.json", summary)
    (run_dir / "summary.md").write_text(_render_summary(summary), encoding="utf-8")
    print(json.dumps({"run_dir": str(run_dir.resolve()), "status": summary["status"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
