#!/usr/bin/env python3
"""Measure exact-model episodic retrieval as the stored corpus grows.

Unlike ``tools/run_capacity_scaling.py``, this runner always encodes and queries
the full ``MultiModalMemory`` network. It samples query episodes at each
checkpoint but ranks against every CA3 engram currently stored by the model.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import resource
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from run_experiments import (
    EpisodeSpec,
    _iter_capacity_corpus,
    _iter_corpus,
    _memory_kwargs,
    _parse_overrides,
    build_memory,
)
from tools.retrieval_schema import episode_record, query_record, write_dataset_jsonl
from tools.feature_metrics import expected_target_ranking


DEFAULT_OUTPUT_ROOT = ROOT / "outputs" / "full_capacity_runs"
CUE_CONDITIONS = (
    "full_multimodal",
    "partial_sql_40",
    "partial_sql_40_plus_graph",
    "graph_only",
    "text_only",
)
QUERY_METRICS = (
    "recall_at_1",
    "recall_at_5",
    "recall_at_10",
    "precision_at_1",
    "precision_at_5",
    "precision_at_10",
    "mrr",
    "retrieval_accuracy",
    "mean_target_jaccard",
    "mean_margin",
    "mean_retrieved_active_neurons",
    "mean_ca3_spike_events",
    "mean_synaptic_current_evaluations",
    "mean_synaptic_spike_propagations",
    "mean_ca3_active_neuron_count",
    "mean_ca3_population_sparsity",
    "mean_query_latency_ms",
    "p95_query_latency_ms",
)


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_jsonable(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _git_sha() -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=ROOT,
            check=False,
            capture_output=True,
            text=True,
        )
        return result.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def _source_sha256() -> str:
    digest = hashlib.sha256()
    for relative_path in (
        "spiking_multimodal_memory.py",
        "run_experiments.py",
        "tools/run_full_capacity_scaling.py",
    ):
        path = ROOT / relative_path
        digest.update(relative_path.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _run_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")


def _peak_rss_mb() -> float:
    if platform.system() == "Darwin":
        return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / (1024.0 * 1024.0)
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def _stratified_indices(size: int, sample_size: int, seed: int) -> List[int]:
    if size <= 0:
        return []
    count = min(max(1, int(sample_size)), size)
    if count == size:
        return list(range(size))

    rng = np.random.RandomState(seed)
    boundaries = np.linspace(0, size, count + 1, dtype=int)
    selected = []
    for left, right in zip(boundaries[:-1], boundaries[1:]):
        if right > left:
            selected.append(int(rng.randint(left, right)))
    return sorted(set(selected))


def _assembly_matrix(engrams: Sequence[set[int]], n_neurons: int) -> Tuple[np.ndarray, np.ndarray]:
    matrix = np.zeros((len(engrams), n_neurons), dtype=np.uint8)
    for row, assembly in enumerate(engrams):
        valid = [int(neuron) for neuron in assembly if 0 <= int(neuron) < n_neurons]
        if valid:
            matrix[row, valid] = 1
    return matrix, matrix.sum(axis=1, dtype=np.int32)


def _fano_identity_information_lower_bound(candidate_count: int, top1_accuracy: float) -> Dict[str, float]:
    """Estimate an identity-information lower bound from top-1 errors.

    This is not payload capacity. It assumes uniformly sampled target IDs and
    reports the plug-in Fano lower bound from the observed top-1 error rate.
    """
    count = max(1, int(candidate_count))
    accuracy = float(np.clip(top1_accuracy, 0.0, 1.0))
    error = 1.0 - accuracy
    entropy = float(np.log2(count))
    if count <= 1:
        bound = 0.0
    else:
        binary_entropy = 0.0
        if error > 0.0:
            binary_entropy -= error * float(np.log2(error))
        if error < 1.0:
            binary_entropy -= (1.0 - error) * float(np.log2(1.0 - error))
        bound = max(0.0, entropy - binary_entropy - error * float(np.log2(count - 1)))
    return {
        "candidate_identity_entropy_bits": entropy,
        "observed_top1_error_probability": float(error),
        "fano_lower_bound_identity_information_bits_per_query": float(bound),
    }


def _willshaw_mean_field_reference(
    n_units: int,
    active_units: float,
    target_false_positives: Sequence[float] = (0.01, 0.1, 1.0),
) -> Dict[str, Any]:
    """Estimate sparse Willshaw auto-associative capacity under a simple model.

    For uniformly sampled patterns with exactly k active units, an off-diagonal
    pair is co-active with probability k(k-1)/(N(N-1)); a pairwise binary
    synapse is set after M writes with probability 1-(1-p_pair)^M. A
    non-pattern unit receiving a full k-unit cue is therefore a false positive with approximate
    probability q^k. This returns the largest integer M for which the expected
    number of false-positive units is no greater than each requested target.
    It is a mean-field reference, not a bound for the simulator or measured
    payload capacity; correlations and nonuniform assemblies violate its
    assumptions.
    """
    n = max(1, int(n_units))
    activity = float(active_units)
    if not np.isfinite(activity) or activity <= 0.0:
        return {
            "status": "not_applicable_no_nonempty_patterns",
            "n_units": n,
            "active_units_assumed": None,
            "activity_probability": None,
            "patterns_by_expected_false_positives": {},
        }
    k = int(np.clip(round(activity), 1, n))
    p = k / float(n)
    if k >= n:
        return {
            "status": "not_applicable_dense_patterns",
            "n_units": n,
            "active_units_assumed": k,
            "activity_probability": p,
            "assumptions": "independent uniformly random binary patterns and pairwise OR storage",
            "patterns_by_expected_false_positives": {},
        }
    if k < 2:
        return {
            "status": "not_applicable_activity_below_associative_minimum",
            "n_units": n,
            "active_units_assumed": k,
            "activity_probability": p,
            "patterns_by_expected_false_positives": {},
        }

    results: Dict[str, Optional[int]] = {}
    pair_activation_probability = (k * (k - 1)) / float(n * (n - 1))
    for threshold in target_false_positives:
        threshold = float(threshold)
        if not np.isfinite(threshold) or threshold <= 0.0:
            raise ValueError("target_false_positives must contain finite positive values")
        # E[FP]=(N-k) * (1-(1-p_pair)^M)^k. Solve for M and round down,
        # then verify the integer result against the forward equation.
        probability = min(1.0, (threshold / float(n - k)) ** (1.0 / k))
        if probability >= 1.0:
            # The expected false-positive count asymptotes at N-k, so this
            # requested threshold never imposes a finite storage limit.
            results[f"expected_false_positives_le_{threshold:g}"] = None
            continue
        if pair_activation_probability <= 0.0:
            max_patterns = 0
        else:
            estimate = np.log1p(-probability) / np.log1p(-pair_activation_probability)
            max_patterns = max(0, int(np.floor(estimate + 1e-12)))
            while max_patterns > 0:
                connected = -np.expm1(max_patterns * np.log1p(-pair_activation_probability))
                expected = float(n - k) * float(connected ** k)
                if expected <= threshold:
                    break
                max_patterns -= 1
        results[f"expected_false_positives_le_{threshold:g}"] = int(max_patterns)
    return {
        "status": "mean_field_reference_only",
        "n_units": n,
        "active_units_assumed": k,
        "activity_probability": p,
        "patterns_by_expected_false_positives": results,
        "assumptions": (
            "uniform random binary patterns with fixed activity k; pairwise OR synapses; "
            "independent synapse occupancies; full k-unit cue; no synapse or neuron constraints"
        ),
        "interpretation": "analytic reference only; not a bound or capacity estimate for the spiking model",
    }


def _rank_engram(active: set[int], matrix: np.ndarray, assembly_sizes: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    n_neurons = matrix.shape[1]
    query = np.zeros(n_neurons, dtype=np.uint8)
    valid = [int(neuron) for neuron in active if 0 <= int(neuron) < n_neurons]
    if valid:
        query[valid] = 1

    intersections = matrix @ query.astype(np.int32)
    unions = assembly_sizes + int(query.sum()) - intersections
    scores = np.divide(
        intersections,
        unions,
        out=np.zeros(matrix.shape[0], dtype=float),
        where=unions > 0,
    )
    order = np.argsort(-scores, kind="stable")
    return order, scores


def _query_cues(memory: Any, episode: EpisodeSpec) -> Dict[str, Dict[str, Any]]:
    partial_sql = memory._partial_sql_row(episode.sql_row, 0.4)
    conditions = {
        "full_multimodal": {
            "sql_cue": dict(episode.sql_row),
            "graph_cue": tuple(episode.graph_edge),
            "text_cue": episode.text,
        },
        "partial_sql_40": {
            "sql_cue": dict(episode.sql_row),
            "sql_field_mask": list(partial_sql),
            "graph_cue": None,
            "text_cue": None,
        },
        "partial_sql_40_plus_graph": {
            "sql_cue": dict(episode.sql_row),
            "sql_field_mask": list(partial_sql),
            "graph_cue": tuple(episode.graph_edge),
            "text_cue": None,
        },
        "graph_only": {
            "sql_cue": None,
            "graph_cue": tuple(episode.graph_edge),
            "text_cue": None,
        },
    }
    if memory.use_text and episode.text:
        conditions["text_only"] = {
            "sql_cue": None,
            "graph_cue": None,
            "text_cue": episode.text,
        }
    return conditions


def _evaluate_checkpoint(memory: Any, anchors: Sequence[Dict[str, Any]],
                         noise_phase_diagram: bool = False) -> Dict[str, Any]:
    assemblies = [set(assembly) for assembly in memory.engrams]
    matrix, assembly_sizes = _assembly_matrix(assemblies, memory.ca3.n_e)
    rows: Dict[str, List[Dict[str, Any]]] = {condition: [] for condition in CUE_CONDITIONS}

    for anchor in anchors:
        episode = anchor["episode"]
        target_id = int(anchor["engram_id"])
        if target_id < 0 or target_id >= len(assemblies):
            continue

        for condition, cues in _query_cues(memory, episode).items():
            start = time.perf_counter()
            retrieved = memory.retrieve(**cues, duration=50.0)
            ranking, scores = _rank_engram(set(retrieved["ca3_active"]), matrix, assembly_sizes)
            positions = np.flatnonzero(ranking == target_id)
            if positions.size == 0:
                display_order_rank = len(ranking) + 1
            else:
                display_order_rank = int(positions[0]) + 1
            ranking_stats = expected_target_ranking(
                scores,
                target_id,
                silent=not bool(retrieved["ca3_active"]),
            )
            latency_ms = (time.perf_counter() - start) * 1000.0

            target_score = float(scores[target_id])
            non_target_scores = np.delete(scores, target_id)
            best_impostor = float(np.max(non_target_scores)) if non_target_scores.size else 0.0
            rows[condition].append({
                "episode_index": int(anchor["episode_index"]),
                "target_engram_id": target_id,
                "rank": float(ranking_stats["expected_rank"]),
                "display_order_rank": display_order_rank,
                "first_rank": int(ranking_stats["first_rank"]),
                "expected_rank": float(ranking_stats["expected_rank"]),
                "expected_reciprocal_rank": float(ranking_stats["expected_reciprocal_rank"]),
                "expected_recall_at_1": float(ranking_stats["expected_recall_at_1"]),
                "top_tie": bool(ranking_stats["top_tie"]),
                "tie_count": int(ranking_stats["tie_count"]),
                "silent_query": bool(ranking_stats["silent"]),
                "precision_at_1": float(ranking_stats["expected_recall_at_1"]),
                "precision_at_5": (
                    max(0, min(int(ranking_stats["tie_count"]),
                               5 - int(ranking_stats["first_rank"]) + 1))
                    / int(ranking_stats["tie_count"]) / 5.0
                    if not ranking_stats["silent"] and ranking_stats["first_rank"] <= 5 else 0.0
                ),
                "precision_at_10": (
                    max(0, min(int(ranking_stats["tie_count"]),
                               10 - int(ranking_stats["first_rank"]) + 1))
                    / int(ranking_stats["tie_count"]) / 10.0
                    if not ranking_stats["silent"] and ranking_stats["first_rank"] <= 10 else 0.0
                ),
                "reciprocal_rank": float(ranking_stats["expected_reciprocal_rank"]),
                "target_jaccard": target_score,
                "best_impostor_jaccard": best_impostor,
                "margin": target_score - best_impostor,
                "retrieved_active_neurons": int(len(retrieved["ca3_active"])),
                "latency_ms": latency_ms,
                "ca3_spike_events": int(retrieved.get("activity_stats", {}).get("ca3_spike_events", 0)),
                "synaptic_current_evaluations": int(retrieved.get("activity_stats", {}).get("synaptic_current_evaluations", 0)),
                "synaptic_spike_propagations": int(retrieved.get("activity_stats", {}).get("synaptic_spike_propagations", 0)),
                "simulated_duration_ms": float(retrieved.get("activity_stats", {}).get("simulated_duration_ms", 0.0)),
                "ca3_active_neuron_count": int(retrieved.get("activity_stats", {}).get("ca3_active_neuron_count", 0)),
                "ca3_population_sparsity": float(retrieved.get("activity_stats", {}).get("ca3_population_sparsity", 0.0)),
                "device_energy_measured": bool(retrieved.get("activity_stats", {}).get("device_energy_measured", False)),
            })

    condition_results: Dict[str, Any] = {}
    for condition, query_rows in rows.items():
        if not query_rows:
            continue
        latencies = np.asarray([row["latency_ms"] for row in query_rows], dtype=float)
        expected_recall_at_5 = [
            0.0 if row["silent_query"] else
            max(0, min(row["tie_count"], 5 - row["first_rank"] + 1)) / row["tie_count"]
            if row["first_rank"] <= 5 else 0.0
            for row in query_rows
        ]
        expected_recall_at_10 = [
            0.0 if row["silent_query"] else
            max(0, min(row["tie_count"], 10 - row["first_rank"] + 1)) / row["tie_count"]
            if row["first_rank"] <= 10 else 0.0
            for row in query_rows
        ]
        condition_results[condition] = {
            "query_count": int(len(query_rows)),
            "candidate_engram_count": int(len(assemblies)),
            "recall_at_1": float(np.mean([row["expected_recall_at_1"] for row in query_rows])),
            "recall_at_5": float(np.mean(expected_recall_at_5)),
            "recall_at_10": float(np.mean(expected_recall_at_10)),
            # Capacity probes have exactly one relevant target per query, so
            # Precision@K is hit@K divided by K (equal to Recall@K/K).
            "precision_at_1": float(np.mean([row["expected_recall_at_1"] for row in query_rows])),
            "precision_at_5": float(np.mean(expected_recall_at_5)) / 5.0,
            "precision_at_10": float(np.mean(expected_recall_at_10)) / 10.0,
            "mrr": float(np.mean([row["expected_reciprocal_rank"] for row in query_rows])),
            "retrieval_accuracy": float(np.mean([row["expected_recall_at_1"] for row in query_rows])),
            "top1_accuracy": float(np.mean([row["expected_recall_at_1"] for row in query_rows])),
            "false_retrieval_rate": float(1.0 - np.mean([row["expected_recall_at_1"] for row in query_rows])),
            "top_tie_count": int(sum(row["top_tie"] for row in query_rows)),
            "silent_query_count": int(sum(row["silent_query"] for row in query_rows)),
            "mean_target_jaccard": float(np.mean([row["target_jaccard"] for row in query_rows])),
            "mean_best_impostor_jaccard": float(np.mean([row["best_impostor_jaccard"] for row in query_rows])),
            "mean_margin": float(np.mean([row["margin"] for row in query_rows])),
            "mean_retrieved_active_neurons": float(np.mean([row["retrieved_active_neurons"] for row in query_rows])),
            "mean_ca3_spike_events": float(np.mean([row["ca3_spike_events"] for row in query_rows])),
            "mean_synaptic_current_evaluations": float(np.mean([row["synaptic_current_evaluations"] for row in query_rows])),
            "mean_synaptic_spike_propagations": float(np.mean([row["synaptic_spike_propagations"] for row in query_rows])),
            "mean_ca3_active_neuron_count": float(np.mean([row["ca3_active_neuron_count"] for row in query_rows])),
            "mean_ca3_population_sparsity": float(np.mean([row["ca3_population_sparsity"] for row in query_rows])),
            "mean_query_latency_ms": float(np.mean(latencies)),
            "p95_query_latency_ms": float(np.percentile(latencies, 95)),
            "per_query": query_rows,
        }

    noise_results: Dict[str, Any] = {}
    if noise_phase_diagram:
        value_noise_levels = (0.0, 0.05, 0.15, 0.30)
        spike_dropout_levels = (0.0, 0.10, 0.25, 0.40)
        cells: Dict[str, List[Dict[str, float]]] = {}
        for anchor in anchors:
            target_id = int(anchor["engram_id"])
            cue = _query_cues(memory, anchor["episode"])["partial_sql_40"]
            for value_noise in value_noise_levels:
                for dropout in spike_dropout_levels:
                    payload = f"noise-phase|{memory.seed}|{anchor['episode_index']}|{value_noise}|{dropout}".encode("utf-8")
                    noise_seed = int(hashlib.sha256(payload).hexdigest()[:8], 16)
                    retrieved = memory.retrieve(
                        **cue,
                        duration=50.0,
                        input_value_noise_std=value_noise,
                        input_spike_dropout=dropout,
                        noise_seed=noise_seed,
                    )
                    ranking, scores = _rank_engram(
                        set(retrieved["ca3_active"]), matrix, assembly_sizes
                    )
                    positions = np.flatnonzero(ranking == target_id)
                    rank = int(positions[0]) + 1 if positions.size else len(ranking) + 1
                    ranking_stats = expected_target_ranking(
                        scores,
                        target_id,
                        silent=not bool(retrieved["ca3_active"]),
                    )
                    key = f"value_noise={value_noise:.3f}|spike_dropout={dropout:.3f}"
                    cells.setdefault(key, []).append({
                        "recall_at_1": float(ranking_stats["expected_recall_at_1"]),
                        "reciprocal_rank": float(ranking_stats["expected_reciprocal_rank"]),
                        "target_jaccard": float(scores[target_id]),
                        "top_tie": bool(ranking_stats["top_tie"]),
                        "silent_query": bool(ranking_stats["silent"]),
                    })
        noise_results = {
            key: {
                "query_count": int(len(rows)),
                "recall_at_1": float(np.mean([row["recall_at_1"] for row in rows])),
                "mrr": float(np.mean([row["reciprocal_rank"] for row in rows])),
                "mean_target_jaccard": float(np.mean([row["target_jaccard"] for row in rows])),
                "top_tie_count": int(sum(row["top_tie"] for row in rows)),
                "silent_query_count": int(sum(row["silent_query"] for row in rows)),
            }
            for key, rows in cells.items()
        }

    return {
        "processed_episode_events": int(memory.episode_count),
        "stored_episode_records": int(len(memory.episode_records)),
        "source_history_retained": bool(memory.keep_episode_history),
        "unique_engram_count": int(len(memory.engrams)),
        "conditions": condition_results,
        "noise_phase_diagram": {
            "enabled": bool(noise_phase_diagram),
            "cue_condition": "partial_sql_40",
            "cells": noise_results,
            "protocol": "independent deterministic value-noise × spike-dropout grid; retrieval metrics only, no claim before multi-seed runs",
        },
    }


def _export_checkpoint_jsonl(
    memory: Any,
    anchors: Sequence[Dict[str, Any]],
    checkpoint_result: Mapping[str, Any],
    *,
    seed: int,
    checkpoint: int,
    output_root: Path,
) -> Dict[str, str]:
    """Export the exact neural candidate set and sampled cues using schema v1."""
    run_key = f"seed_{seed}_checkpoint_{checkpoint}"
    candidate_id_by_engram = {
        index: f"{run_key}:engram:{index}" for index in range(len(memory.engrams))
    }
    sources_by_engram: Dict[int, List[str]] = {index: [] for index in candidate_id_by_engram}
    for record in memory.episode_records:
        if record.engram_id is not None and int(record.engram_id) in sources_by_engram:
            sources_by_engram[int(record.engram_id)].append(str(record.episode_id))

    episode_records = []
    for engram_id, assembly in enumerate(memory.engrams):
        episode_records.append(episode_record(
            episode_id=candidate_id_by_engram[engram_id],
            dataset="synthetic-capacity",
            split=str(checkpoint),
            source_id=run_key,
            text="",
            modalities=("spiking_memory",),
            structured={"ca3_neurons": sorted(int(value) for value in assembly)},
            metadata={
                "candidate_type": "episode_ca3_assembly",
                "engram_id": int(engram_id),
                "source_episode_ids": sources_by_engram.get(engram_id, []),
                "source_record_history_retained": bool(memory.keep_episode_history),
            },
        ))

    query_records = []
    condition_rows = {
        condition: {int(row["episode_index"]): row for row in result.get("per_query", [])}
        for condition, result in (checkpoint_result.get("conditions") or {}).items()
    }
    for anchor in anchors:
        episode = anchor["episode"]
        episode_index = int(anchor["episode_index"])
        engram_id = int(anchor["engram_id"])
        target_id = candidate_id_by_engram.get(engram_id)
        if target_id is None:
            continue
        for condition, cues in _query_cues(memory, episode).items():
            observed = condition_rows.get(condition, {}).get(episode_index)
            graph_cue = cues.get("graph_cue")
            sql_cue = dict(cues.get("sql_cue") or {})
            field_mask = cues.get("sql_field_mask")
            if field_mask is not None:
                visible_fields = set(field_mask)
                sql_cue = {
                    field: value for field, value in sql_cue.items()
                    if field in visible_fields
                }
            text_cue = str(cues.get("text_cue") or "")
            query_records.append(query_record(
                query_id=f"{run_key}:episode:{episode_index}:cue:{condition}",
                dataset="synthetic-capacity",
                split=str(checkpoint),
                source_id=f"{run_key}:input:{episode_index}",
                query_type=condition,
                text=text_cue,
                relevant_episode_ids=[target_id],
                answerable=True,
                modalities=tuple(
                    modality for modality, present in (
                        ("text", bool(text_cue)),
                        ("structured", bool(sql_cue)),
                        ("graph", graph_cue is not None),
                    ) if present
                ),
                structured_cue=sql_cue,
                graph_cue=graph_cue,
                relevant_graph_triples=[graph_cue] if graph_cue is not None else (),
                metadata={
                    "input_episode_index": episode_index,
                    "target_engram_id": engram_id,
                    "observed_rank": float(observed["rank"]) if observed else None,
                    "evaluation_protocol": "exact CA3 activity Jaccard over all checkpoint engrams",
                    "retrieval_activity": ({
                        key: observed[key]
                        for key in (
                            "ca3_spike_events",
                            "synaptic_current_evaluations",
                            "synaptic_spike_propagations",
                            "ca3_active_neuron_count",
                            "ca3_population_sparsity",
                            "simulated_duration_ms",
                        )
                        if key in observed
                    } if observed else None),
                },
            ))

    episode_path, query_path = write_dataset_jsonl(output_root, episode_records, query_records)
    return {"episodes": str(episode_path), "queries": str(query_path)}


def run_seed(
    checkpoints: Sequence[int],
    seed: int,
    *,
    preset: str,
    sample_size: int,
    use_text: bool,
    text_use_pretrained: bool,
    consolidate: bool,
    replay_mode: str,
    replay_passes: int,
    replay_duration_ms: float,
    spontaneous_noise_std: float,
    corpus: str,
    ca3_capacity_only: bool,
    discard_source_history: bool,
    noise_phase_diagram: bool,
    memory_overrides: Mapping[str, Any],
    checkpoint_output: Optional[Path] = None,
) -> Dict[str, Any]:
    checkpoints = sorted(set(int(value) for value in checkpoints if int(value) > 0))
    if not checkpoints:
        raise ValueError("At least one positive checkpoint is required.")

    config = _memory_kwargs(preset)
    config.update(dict(memory_overrides))
    config.update({
        "seed": int(seed),
        "use_text": bool(use_text),
        "text_use_pretrained": bool(text_use_pretrained),
        # Optional streaming mode keeps source details only for sampled query
        # anchors; CA3 assemblies remain the complete candidate bank.
        "keep_episode_history": not discard_source_history,
        "record_spike_traces": False,
    })
    if ca3_capacity_only:
        # This profile measures CA3 assembly storage/retrieval only. Avoid
        # supervised CA1 fitting and relation probes, which do not alter CA3.
        config.update({
            "ca1_train_epochs": 1,
            "ca1_relation_lr": 0.0,
            "ca1_relation_train_cue_fraction": 0.0,
        })
    memory = build_memory(**config)
    if replay_mode == "record" and not memory.keep_episode_history:
        raise ValueError("Record-cued replay requires retained episode history; use spontaneous replay or retain history.")
    max_n = checkpoints[-1]
    sample_sets = {
        checkpoint: set(_stratified_indices(checkpoint, sample_size, seed + checkpoint))
        for checkpoint in checkpoints
    }
    anchor_banks: Dict[int, Dict[int, Dict[str, Any]]] = {checkpoint: {} for checkpoint in checkpoints}
    checkpoint_results: Dict[str, Any] = {}
    input_signatures: set[str] = set()
    graph_entities: set[Any] = set()
    graph_relations: set[str] = set()
    encoding_started = time.perf_counter()
    checkpoint_set = set(checkpoints)
    progress_interval = max(1, min(100, max_n // 10))

    corpus_factory = _iter_capacity_corpus if corpus == "diverse_entities" else _iter_corpus
    for index, episode in enumerate(corpus_factory(max_n, seed=seed, use_text=use_text)):
        signature_payload = json.dumps({
            "sql_row": episode.sql_row,
            "graph_edge": episode.graph_edge,
            "text": episode.text,
        }, sort_keys=True, separators=(",", ":"), default=str)
        input_signatures.add(hashlib.sha1(signature_payload.encode("utf-8")).hexdigest())
        graph_entities.update((episode.graph_edge[0], episode.graph_edge[2]))
        graph_relations.add(str(episode.graph_edge[1]))
        encoded = memory.encode_episode(
            episode.sql_row,
            episode.graph_edge,
            text=episode.text,
            episode_time=float(index),
            consolidate=consolidate,
            train_ca1=not ca3_capacity_only,
        )
        for checkpoint in checkpoints:
            if index in sample_sets[checkpoint]:
                anchor_banks[checkpoint][index] = {
                    "episode_index": index,
                    "episode": episode,
                    "engram_id": int(encoded["engram_id"]),
                }

        episode_count = index + 1
        if episode_count % progress_interval == 0 and episode_count not in checkpoint_set:
            elapsed = time.perf_counter() - encoding_started
            if checkpoint_output is not None:
                assembly_signatures = {tuple(sorted(set(assembly))) for assembly in memory.engrams}
                _write_json(checkpoint_output.parent / f"progress_seed_{seed}.json", {
                    "seed": int(seed),
                    "status": "encoding",
                    "processed_episode_events": int(episode_count),
                    "distinct_input_signatures": int(len(input_signatures)),
                    "unique_engram_count": int(len(memory.engrams)),
                    "distinct_ca3_assemblies": int(len(assembly_signatures)),
                    "nonempty_distinct_ca3_assemblies": int(sum(bool(sig) for sig in assembly_signatures)),
                    "encoding_wall_seconds": float(elapsed),
                })
            print(
                f"[progress] seed={seed} records={episode_count}/{max_n} "
                f"engrams={len(memory.engrams)} encode_s={elapsed:.1f}",
                flush=True,
            )
        if episode_count in checkpoint_set:
            if memory.episode_count != episode_count:
                raise RuntimeError(
                    "Episode event counter mismatch: "
                    f"processed {episode_count} inputs but model counted {memory.episode_count}."
                )
            encoding_seconds = time.perf_counter() - encoding_started
            eval_started = time.perf_counter()
            replay_started = time.perf_counter()
            replay_report = None
            if replay_mode != "none":
                replay_report = memory.consolidate(
                    replay_passes=replay_passes,
                    replay_duration=replay_duration_ms,
                    replay_mode=replay_mode,
                    spontaneous_noise_std=spontaneous_noise_std,
                )
            replay_seconds = time.perf_counter() - replay_started
            anchors = [anchor_banks[episode_count][idx] for idx in sorted(anchor_banks[episode_count])]
            checkpoint_result = _evaluate_checkpoint(memory, anchors, noise_phase_diagram)
            assembly_signatures = {tuple(sorted(set(assembly))) for assembly in memory.engrams}
            synapse_count = int(len(memory.ca3.synapses))
            effective_synapse_count = int(sum(abs(float(synapse.w)) > 1e-8 for synapse in memory.ca3.synapses))
            identity_bits = float(np.log2(max(1, len(memory.engrams))))
            full_cue_accuracy = float(
                checkpoint_result.get("conditions", {}).get("full_multimodal", {}).get("retrieval_accuracy", 0.0)
            )
            identity_information = _fano_identity_information_lower_bound(
                len(memory.engrams), full_cue_accuracy
            )
            checkpoint_result.update({
                "seed": int(seed),
                "corpus": corpus,
                "source_history_retained": bool(memory.keep_episode_history),
                "stored_episode_records": int(len(memory.episode_records)),
                "distinct_input_signatures": int(len(input_signatures)),
                "distinct_graph_entities": int(len(graph_entities)),
                "distinct_graph_relations": int(len(graph_relations)),
                "distinct_ca3_assemblies": int(len(assembly_signatures)),
                "nonempty_distinct_ca3_assemblies": int(sum(bool(signature) for signature in assembly_signatures)),
                "mean_ca3_assembly_size": float(np.mean([len(assembly) for assembly in memory.engrams])) if memory.engrams else 0.0,
                "engram_fraction": float(len(memory.engrams) / max(1, memory.episode_count)),
                "capacity_information": {
                    "stored_episode_identity_bits_log2_engram_count": identity_bits,
                    **identity_information,
                    "willshaw_mean_field_reference": _willshaw_mean_field_reference(
                        memory.ca3.n_e,
                        float(np.mean([len(assembly) for assembly in memory.engrams if assembly]))
                        if any(memory.engrams) else 0.0,
                    ),
                    "ca3_synapse_count": synapse_count,
                    "nonzero_ca3_synapse_count": effective_synapse_count,
                    "episode_identity_bits_per_ca3_synapse": float(identity_bits / max(1, synapse_count)),
                    "dense_random_hopfield_low_error_reference_patterns": float(0.138 * memory.ca3.n_e),
                    "hopfield_reference_assumptions": "classical dense random uncorrelated patterns near the low-error threshold; not a directly comparable bound for this sparse, heterogeneous, online-trained network",
                    "interpretation": "identity entropy and the sampled Fano lower bound concern episode identity under a uniform-target assumption; neither measures recoverable payload bits; report alongside retrieval accuracy and noise curves",
                },
                "encoding_wall_seconds": float(encoding_seconds),
                "checkpoint_replay": replay_report,
                "checkpoint_replay_wall_seconds": float(replay_seconds),
                "evaluation_wall_seconds": float(time.perf_counter() - eval_started),
                "episodes_per_second": float(episode_count / max(encoding_seconds, 1e-9)),
                "peak_rss_mb": _peak_rss_mb(),
            })
            checkpoint_results[str(episode_count)] = checkpoint_result
            if checkpoint_output is not None:
                export_paths = _export_checkpoint_jsonl(
                    memory,
                    anchors,
                    checkpoint_result,
                    seed=int(seed),
                    checkpoint=episode_count,
                    output_root=checkpoint_output.parent / "schema" / f"seed_{seed}" / f"checkpoint_{episode_count}",
                )
                checkpoint_result["schema_jsonl"] = export_paths
                _write_json(checkpoint_output, {"seed": int(seed), "checkpoints": checkpoint_results})
            print(
                f"[checkpoint] seed={seed} processed={memory.episode_count} retained_records={len(memory.episode_records)} "
                f"engrams={len(memory.engrams)} "
                f"distinct_inputs={len(input_signatures)} "
                f"encode_s={encoding_seconds:.1f} eval_s={checkpoint_result['evaluation_wall_seconds']:.1f}",
                flush=True,
            )

    return {"seed": int(seed), "checkpoints": checkpoint_results}


def _bootstrap_ci(values: Sequence[float], *, seed: int, resamples: int = 5000) -> Optional[List[float]]:
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return [0.0, 0.0]
    if arr.size == 1:
        return None
    rng = np.random.RandomState(seed)
    sampled_means = np.empty(resamples, dtype=float)
    for idx in range(resamples):
        sampled_means[idx] = float(np.mean(rng.choice(arr, size=arr.size, replace=True)))
    return [float(np.percentile(sampled_means, 2.5)), float(np.percentile(sampled_means, 97.5))]


def _summarize_values(values: Sequence[float], *, seed: int) -> Dict[str, Any]:
    arr = np.asarray(values, dtype=float)
    return {
        "per_seed": [float(value) for value in arr],
        "mean": float(np.mean(arr)) if arr.size else 0.0,
        "std": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
        "bootstrap_ci95": _bootstrap_ci(arr, seed=seed),
    }


def _paired_delta(values: Sequence[float], baseline: Sequence[float], *, seed: int) -> Dict[str, Any]:
    current = np.asarray(values, dtype=float)
    base = np.asarray(baseline, dtype=float)
    count = min(current.size, base.size)
    if count == 0:
        return {"mean_delta": 0.0, "bootstrap_ci95": None}
    deltas = current[:count] - base[:count]
    result = {
        "per_seed_delta": [float(value) for value in deltas],
        "mean_delta": float(np.mean(deltas)),
        "bootstrap_ci95": _bootstrap_ci(deltas, seed=seed),
    }
    try:
        from scipy import stats

        if count >= 2:
            test = stats.ttest_rel(current[:count], base[:count], nan_policy="omit")
            result["paired_t_stat"] = float(test.statistic) if np.isfinite(test.statistic) else 0.0
            result["paired_t_p"] = float(test.pvalue) if np.isfinite(test.pvalue) else 1.0
    except Exception:
        pass
    return result


def _capacity_metric_value(row: Mapping[str, Any], metric: str) -> float:
    if metric.startswith("precision_at_"):
        k = int(metric.rsplit("_", 1)[1])
        # Older run artifacts store recall@K but not precision@K. For the
        # single-target capacity task, P@K is exactly R@K / K.
        if metric in row:
            return float(row[metric])
        return float(row[f"recall_at_{k}"]) / float(k)
    return float(row[metric])


def aggregate_runs(runs: Sequence[Dict[str, Any]], checkpoints: Sequence[int]) -> Dict[str, Any]:
    results: Dict[str, Any] = {}
    baseline_n = min(int(value) for value in checkpoints)
    for checkpoint in sorted(int(value) for value in checkpoints):
        key = str(checkpoint)
        seed_rows = [run["checkpoints"][key] for run in runs]
        condition_summary: Dict[str, Any] = {}
        for condition in CUE_CONDITIONS:
            rows = [row["conditions"].get(condition) for row in seed_rows]
            rows = [row for row in rows if row is not None]
            if not rows:
                continue
            available_metrics = [
                metric for metric in QUERY_METRICS
                if all(metric in row for row in rows)
            ]
            metric_summary = {
                metric: _summarize_values(
                    [_capacity_metric_value(row, metric) for row in rows],
                    seed=checkpoint + (index + 1) * 997,
                )
                for index, metric in enumerate(available_metrics)
            }
            metric_summary.update({
                "per_seed_query_count": [int(row["query_count"]) for row in rows],
                "per_seed_candidate_engram_count": [int(row["candidate_engram_count"]) for row in rows],
                "per_seed_top1_accuracy": [float(row["top1_accuracy"]) for row in rows],
                "per_seed_false_retrieval_rate": [float(row["false_retrieval_rate"]) for row in rows],
            })
            condition_summary[condition] = metric_summary

        resource_summary = {
            metric: _summarize_values(
                [
                    float(row[metric]) if metric != "engram_fraction"
                    else float(row["unique_engram_count"] / max(1, row["processed_episode_events"]))
                    for row in seed_rows
                ],
                seed=checkpoint + index * 313,
            )
            for index, metric in enumerate((
                "processed_episode_events",
                "stored_episode_records",
                "unique_engram_count",
                "engram_fraction",
                "distinct_input_signatures",
                "distinct_graph_entities",
                "distinct_graph_relations",
                "distinct_ca3_assemblies",
                "nonempty_distinct_ca3_assemblies",
                "mean_ca3_assembly_size",
                "encoding_wall_seconds",
                "evaluation_wall_seconds",
                "episodes_per_second",
                "peak_rss_mb",
            ))
        }
        willshaw_rows = [
            row.get("capacity_information", {}).get("willshaw_mean_field_reference", {})
            for row in seed_rows
        ]
        thresholds = sorted({
            threshold
            for row in willshaw_rows
            for threshold in row.get("patterns_by_expected_false_positives", {})
        })
        willshaw_summary = {}
        for threshold in thresholds:
            values = [
                float(row["patterns_by_expected_false_positives"][threshold])
                for row in willshaw_rows
                if threshold in row.get("patterns_by_expected_false_positives", {})
                and row["patterns_by_expected_false_positives"][threshold] is not None
            ]
            willshaw_summary[threshold] = (
                _summarize_values(values, seed=checkpoint + sum(ord(char) for char in threshold))
                if values else {"per_seed": [], "mean": None, "std": None, "bootstrap_ci95": None}
            )
        results[key] = {
            "conditions": condition_summary,
            "resources": resource_summary,
            "willshaw_mean_field_reference": {
                "per_seed": willshaw_rows,
                "patterns_by_expected_false_positives": willshaw_summary,
                "interpretation": "mean-field reference only; not a bound for this model",
            },
            "seed_runs": seed_rows,
        }

    baseline_key = str(baseline_n)
    baseline_seed_rows = [run["checkpoints"][baseline_key] for run in runs]
    for checkpoint in sorted(int(value) for value in checkpoints):
        if checkpoint == baseline_n:
            continue
        current_rows = [run["checkpoints"][str(checkpoint)] for run in runs]
        results[str(checkpoint)]["vs_smallest_checkpoint"] = {}
        for condition in CUE_CONDITIONS:
            if condition not in results[str(checkpoint)]["conditions"]:
                continue
            if condition not in results[baseline_key]["conditions"]:
                continue
            results[str(checkpoint)]["vs_smallest_checkpoint"][condition] = {
                metric: _paired_delta(
                    [float(row["conditions"][condition][metric]) for row in current_rows],
                    [float(row["conditions"][condition][metric]) for row in baseline_seed_rows],
                    seed=checkpoint + len(condition),
                )
                for metric in ("recall_at_1", "recall_at_5", "mrr")
            }
    return results


def _format_summary(summary: Dict[str, Any]) -> str:
    lines = [
        "# Full-Model Capacity Scaling",
        "",
        f"- Run ID: `{summary['run_id']}`",
        f"- Git SHA: `{summary['git_sha']}`",
        f"- Seeds: `{summary['seeds']}`",
        f"- Model path: `{summary['model_path']}`",
        f"- Preset: `{summary['preset']}`",
        f"- Query sample size per checkpoint and seed: `{summary['sample_size']}`",
        f"- Text enabled: `{summary['use_text']}`",
        f"- Synthetic corpus: `{summary['corpus']}`",
        "",
        "## Retrieval and resource results",
        "",
        "Single-answer Recall@K is the fraction of sampled queries whose target episode engram appears in the first K ranked candidates. Since each query has one target, Precision@K is Recall@K/K. MRR uses the target engram rank. Candidate ranking uses Jaccard overlap between CA3 activity after cue retrieval and each stored episode assembly. Every processed event gets a separate engram ID, while identical CA3 assembly signatures are counted separately as patterns. Source history can be discarded; streaming mode keeps input details only for sampled query anchors while scoring against the complete CA3 engram bank. Spike traces are disabled.",
        "",
        "Retrieval table entries are mean ± sample standard deviation across seeds. Paired bootstrap intervals and paired t-tests use seed-level results; with three seeds, treat these inferential statistics as exploratory. Per-query values are preserved in `summary.json`.",
        "",
        "| Processed / retained records | Distinct inputs | Graph entities / relations | Engrams / unique CA3 patterns (% processed) | Mean assembly size | Cue condition | Top-1 / R@1 / P@1 | R@5 | P@5 | R@10 | P@10 | MRR | Target Jaccard | Retrieved active neurons | Spikes/query | Synaptic current evaluations/query | Recurrent spike propagations/query | CA3 sparsity | Mean query ms | Encoding seconds | Peak RSS MB |",
        "| ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    if summary.get("merged_source_runs"):
        source_text = "; ".join(str(path) for path in summary["merged_source_runs"])
        insert_at = lines.index("## Retrieval and resource results")
        lines.insert(insert_at, f"- Composite report sources: `{source_text}`")
        lines.insert(insert_at + 1, "")
    for checkpoint in summary["checkpoints"]:
        entry = summary["results"][str(checkpoint)]
        for condition, metrics in entry["conditions"].items():
            def display(name: str) -> str:
                values = metrics[name]
                if len(values["per_seed"]) < 2:
                    return f"{values['mean']:.3f} (1 seed)"
                return f"{values['mean']:.3f} ± {values['std']:.3f}"

            lines.append(
                f"| {entry['resources']['processed_episode_events']['mean']:.0f} / {entry['resources']['stored_episode_records']['mean']:.0f} | "
                f"{entry['resources']['distinct_input_signatures']['mean']:.0f} | "
                f"{entry['resources']['distinct_graph_entities']['mean']:.0f} / "
                f"{entry['resources']['distinct_graph_relations']['mean']:.0f} | "
                f"{entry['resources']['unique_engram_count']['mean']:.1f} "
                f"/ {entry['resources']['distinct_ca3_assemblies']['mean']:.1f} "
                f"({entry['resources']['engram_fraction']['mean'] * 100:.1f}%) | "
                f"{entry['resources']['mean_ca3_assembly_size']['mean']:.1f} | `{condition}` | "
                f"{display('recall_at_1')} / {display('precision_at_1')} | "
                f"{display('recall_at_5')} | {display('precision_at_5')} | "
                f"{display('recall_at_10')} | {display('precision_at_10')} | {display('mrr')} | {display('mean_target_jaccard')} | "
                f"{display('mean_retrieved_active_neurons')} | "
                f"{display('mean_ca3_spike_events') if 'mean_ca3_spike_events' in metrics else 'n/a'} | "
                f"{display('mean_synaptic_current_evaluations') if 'mean_synaptic_current_evaluations' in metrics else 'n/a'} | "
                f"{display('mean_synaptic_spike_propagations') if 'mean_synaptic_spike_propagations' in metrics else 'n/a'} | "
                f"{display('mean_ca3_population_sparsity') if 'mean_ca3_population_sparsity' in metrics else 'n/a'} | "
                f"{display('mean_query_latency_ms')} | "
                f"{entry['resources']['encoding_wall_seconds']['mean']:.1f} | "
                f"{entry['resources']['peak_rss_mb']['mean']:.1f} |"
            )
    lines.extend([
        "",
        "## Sparse Willshaw mean-field reference",
        "",
        "This analytic reference assumes uniformly random fixed-sparsity binary patterns, pairwise OR storage, independent synapse occupancy, and a complete cue. The CA3 mean assembly size is rounded to the assumed pattern activity. These values are not capacity bounds for this simulator and do not measure payload information.",
        "",
        "| Processed / retained records | Assumed active units | Max random patterns at expected FP ≤ 0.01 | ≤ 0.1 | ≤ 1.0 |",
        "| ---: | ---: | ---: | ---: | ---: |",
    ])
    for checkpoint in summary["checkpoints"]:
        entry = summary["results"][str(checkpoint)]
        theory = entry.get("willshaw_mean_field_reference", {})
        references = theory.get("patterns_by_expected_false_positives", {})
        per_seed = theory.get("per_seed", [])
        assumed_k = [row.get("active_units_assumed") for row in per_seed if row.get("active_units_assumed") is not None]
        mean_k = f"{float(np.mean(assumed_k)):.1f}" if assumed_k else "n/a"
        def theory_mean(threshold: str) -> str:
            value = references.get(threshold, {}).get("mean")
            return f"{float(value):.0f}" if value is not None else "n/a"
        lines.append(
            f"| {entry['resources']['processed_episode_events']['mean']:.0f} / {entry['resources']['stored_episode_records']['mean']:.0f} | {mean_k} | "
            f"{theory_mean('expected_false_positives_le_0.01')} | "
            f"{theory_mean('expected_false_positives_le_0.1')} | "
            f"{theory_mean('expected_false_positives_le_1')} |"
        )
    lines.extend([
        "",
        "## Paired changes from the smallest checkpoint",
        "",
        "Intervals are paired bootstrap 95% confidence intervals across matched seeds. A single seed does not provide an interval or a significance test. Query-level scores are also retained in `summary.json`.",
        "",
        "| Processed episodes | Cue condition | Metric | Mean delta | Bootstrap 95% CI | Paired t p |",
        "| ---: | --- | --- | ---: | ---: | ---: |",
    ])
    for checkpoint in summary["checkpoints"]:
        paired = summary["results"][str(checkpoint)].get("vs_smallest_checkpoint", {})
        for condition, metrics in paired.items():
            for metric, stat in metrics.items():
                interval = stat["bootstrap_ci95"]
                p_value = stat.get("paired_t_p", "n/a")
                p_display = f"{p_value:.4g}" if isinstance(p_value, (float, int)) else p_value
                interval_display = f"[{interval[0]:.3f}, {interval[1]:.3f}]" if interval else "n/a"
                lines.append(
                    f"| {checkpoint:,} | `{condition}` | `{metric}` | {stat['mean_delta']:.3f} | "
                    f"{interval_display} | {p_display} |"
                )
    lines.extend([
        "",
        "Proxy capacity results are not included in this report. This run encodes episodes and performs cue retrieval with the full `MultiModalMemory` implementation.",
        "CA3 capacity-only mode disables CA1 relation-head training because this report measures CA3 assemblies; CA3 encoding, STDP, predictor-error novelty modulation, and cue retrieval stay on the exact model path.",
        "",
    ])
    return "\n".join(lines)


def _plot_results(summary: Dict[str, Any], output_path: Path) -> None:
    checkpoints = summary["checkpoints"]
    conditions = [condition for condition in CUE_CONDITIONS if any(
        condition in summary["results"][str(checkpoint)]["conditions"] for checkpoint in checkpoints
    )]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for condition in conditions:
        means = [summary["results"][str(n)]["conditions"][condition]["mrr"]["mean"] for n in checkpoints]
        errors = [summary["results"][str(n)]["conditions"][condition]["mrr"]["std"] for n in checkpoints]
        axes[0].errorbar(checkpoints, means, yerr=errors, marker="o", capsize=3, label=condition)
    axes[0].set_xscale("log")
    axes[0].set_xlabel("Stored episode records")
    axes[0].set_ylabel("MRR")
    axes[0].set_title("Full-model retrieval as memory grows")
    axes[0].grid(True, alpha=0.25)
    axes[0].legend(fontsize=8)

    encode_means = [summary["results"][str(n)]["resources"]["encoding_wall_seconds"]["mean"] for n in checkpoints]
    rss_means = [summary["results"][str(n)]["resources"]["peak_rss_mb"]["mean"] for n in checkpoints]
    axes[1].plot(checkpoints, encode_means, marker="o", label="Cumulative encode seconds")
    axes[1].set_xscale("log")
    axes[1].set_xlabel("Stored episode records")
    axes[1].set_ylabel("Cumulative encoding seconds")
    axes[1].grid(True, alpha=0.25)
    second = axes[1].twinx()
    second.plot(checkpoints, rss_means, marker="s", color="tab:red", label="Peak RSS")
    second.set_ylabel("Peak process RSS (MB)")
    axes[1].set_title("Resource growth")
    lines_a, labels_a = axes[1].get_legend_handles_labels()
    lines_b, labels_b = second.get_legend_handles_labels()
    axes[1].legend(lines_a + lines_b, labels_a + labels_b, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def _parse_int_list(raw: str) -> List[int]:
    try:
        values = [int(value.strip()) for value in raw.split(",") if value.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc
    if not values or any(value <= 0 for value in values):
        raise argparse.ArgumentTypeError("expected comma-separated positive integers")
    return values


def _parse_seed_list(raw: str) -> List[int]:
    try:
        values = [int(value.strip()) for value in raw.split(",") if value.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc
    if not values or any(value < 0 for value in values):
        raise argparse.ArgumentTypeError("expected comma-separated nonnegative seeds")
    return values


def main() -> None:
    parser = argparse.ArgumentParser(description="Scale full-model episodic retrieval across corpus sizes.")
    parser.add_argument("--sizes", type=_parse_int_list, default=[100, 500, 1000],
                        help="Comma-separated stored episode checkpoints.")
    parser.add_argument("--seeds", type=_parse_seed_list, default=[0, 1, 2, 3, 4],
                        help="Comma-separated random seeds.")
    parser.add_argument("--sample-size", type=int, default=64,
                        help="Stratified retrieval queries per checkpoint and seed.")
    parser.add_argument("--preset", choices=("baseline", "tuned", "fast"),
                        default="fast", help="Memory population/training preset.")
    parser.add_argument("--no-text", action="store_true", help="Disable text cues and the text encoder.")
    parser.add_argument("--text-pretrained", action="store_true", help="Use the optional pretrained text encoder.")
    parser.add_argument("--consolidate", action="store_true", help="Enable per-episode replay consolidation.")
    parser.add_argument("--replay-mode", choices=("none", "record", "spontaneous"), default="none",
                        help="Run explicit checkpoint replay from episode records or noise-driven CA3 activity.")
    parser.add_argument("--replay-passes", type=int, default=1)
    parser.add_argument("--replay-duration-ms", type=float, default=5.0)
    parser.add_argument("--spontaneous-noise-std", type=float, default=0.5)
    parser.add_argument("--ca3-capacity-only", action="store_true",
                        help="Skip CA1 training during CA3 assembly-capacity measurements.")
    parser.add_argument("--discard-source-history", action="store_true",
                        help="Stream storage without EpisodeRecords; sampled query anchors are still cached for evaluation.")
    parser.add_argument("--noise-phase-diagram", action="store_true",
                        help="At each checkpoint, add a partial-SQL value-noise × spike-dropout retrieval grid.")
    parser.add_argument("--corpus", choices=("diverse_entities", "compact"), default="diverse_entities",
                        help="Synthetic corpus profile for exact capacity runs.")
    parser.add_argument("--override", action="append", default=[], metavar="KEY=VALUE",
                        help="Override a MultiModalMemory setting, e.g. ca3_exc=240.")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    args = parser.parse_args()
    if args.sample_size <= 0:
        parser.error("--sample-size must be positive")
    if args.replay_passes <= 0 or args.replay_duration_ms <= 0 or args.spontaneous_noise_std < 0:
        parser.error("replay passes/duration must be positive and spontaneous noise must be nonnegative")
    checkpoints = sorted(set(args.sizes))
    seeds = list(args.seeds)
    use_text = not args.no_text
    memory_overrides = _parse_overrides(args.override)
    source_history_enabled = not bool(
        args.discard_source_history or memory_overrides.get("neural_only", False)
    )
    if args.replay_mode == "record" and not source_history_enabled:
        parser.error("--replay-mode record requires EpisodeRecord history; use spontaneous replay or retain source history")
    run_id = _run_id()
    run_dir = args.output_root / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    manifest = {
        "run_id": run_id,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_sha": _git_sha(),
        "source_sha256": _source_sha256(),
        "model_path": "full_multimodal_memory_exact",
        "preset": args.preset,
        "sizes": checkpoints,
        "seeds": seeds,
        "sample_size": int(args.sample_size),
        "use_text": use_text,
        "text_use_pretrained": bool(args.text_pretrained),
        "consolidate": bool(args.consolidate),
        "checkpoint_replay": {
            "mode": args.replay_mode,
            "passes": int(args.replay_passes),
            "duration_ms": float(args.replay_duration_ms),
            "spontaneous_noise_std": float(args.spontaneous_noise_std),
            "biological_swr_validated": False,
        },
        "ca3_capacity_only": bool(args.ca3_capacity_only),
        "noise_phase_diagram": bool(args.noise_phase_diagram),
        "corpus": args.corpus,
        "episode_history_enabled": source_history_enabled,
        "sampled_query_anchor_history_enabled": True,
        "spike_trace_storage_enabled": False,
        "memory_overrides": memory_overrides,
        "shared_retrieval_schema": "schema v1 JSONL; one episodes.jsonl and queries.jsonl pair per seed/checkpoint under schema/",
    }
    _write_json(run_dir / "manifest.json", manifest)

    seed_runs = []
    for seed in seeds:
        print(f"[full-capacity] seed={seed} checkpoints={checkpoints}", flush=True)
        seed_output = run_dir / f"seed_{seed}.json"
        seed_result = run_seed(
            checkpoints,
            seed,
            preset=args.preset,
            sample_size=args.sample_size,
            use_text=use_text,
            text_use_pretrained=bool(args.text_pretrained),
            consolidate=bool(args.consolidate),
            replay_mode=args.replay_mode,
            replay_passes=int(args.replay_passes),
            replay_duration_ms=float(args.replay_duration_ms),
            spontaneous_noise_std=float(args.spontaneous_noise_std),
            corpus=args.corpus,
            ca3_capacity_only=bool(args.ca3_capacity_only),
            discard_source_history=bool(args.discard_source_history),
            noise_phase_diagram=bool(args.noise_phase_diagram),
            memory_overrides=memory_overrides,
            checkpoint_output=seed_output,
        )
        seed_runs.append(seed_result)

    summary = {
        "run_id": run_id,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_sha": _git_sha(),
        "source_sha256": _source_sha256(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "model_path": "full_multimodal_memory_exact",
        "preset": args.preset,
        "sizes": checkpoints,
        "checkpoints": checkpoints,
        "seeds": seeds,
        "sample_size": int(args.sample_size),
        "use_text": use_text,
        "text_use_pretrained": bool(args.text_pretrained),
        "consolidate": bool(args.consolidate),
        "checkpoint_replay": {
            "mode": args.replay_mode,
            "passes": int(args.replay_passes),
            "duration_ms": float(args.replay_duration_ms),
            "spontaneous_noise_std": float(args.spontaneous_noise_std),
            "biological_swr_validated": False,
        },
        "ca3_capacity_only": bool(args.ca3_capacity_only),
        "noise_phase_diagram": bool(args.noise_phase_diagram),
        "corpus": args.corpus,
        "episode_history_enabled": source_history_enabled,
        "sampled_query_anchor_history_enabled": True,
        "spike_trace_storage_enabled": False,
        "memory_overrides": memory_overrides,
        "shared_retrieval_schema": "schema v1 JSONL; exact CA3 engrams are candidate records and sampled cue conditions are queries",
        "cue_conditions": list(CUE_CONDITIONS if use_text else CUE_CONDITIONS[:-1]),
        "run_wall_seconds": float(time.perf_counter() - started),
        "seed_runs": seed_runs,
    }
    summary["results"] = aggregate_runs(seed_runs, checkpoints)
    _write_json(run_dir / "summary.json", summary)
    (run_dir / "summary.md").write_text(_format_summary(summary), encoding="utf-8")
    _plot_results(summary, run_dir / "capacity_scaling.png")
    print(json.dumps({
        "run_dir": str(run_dir.resolve()),
        "summary": str((run_dir / "summary.md").resolve()),
        "plot": str((run_dir / "capacity_scaling.png").resolve()),
        "sizes": checkpoints,
        "seeds": seeds,
    }, indent=2))


if __name__ == "__main__":
    main()
