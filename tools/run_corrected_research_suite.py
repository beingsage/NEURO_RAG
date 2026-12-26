#!/usr/bin/env python3
"""Run matched, multi-seed episodic retrieval and mechanistic controls."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import subprocess
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from spiking_multimodal_memory import MultiModalMemory
from tools.feature_metrics import expected_target_ranking

SOURCES = (
    "spiking_multimodal_memory.py",
    "tools/feature_metrics.py",
    "tools/run_corrected_research_suite.py",
    "tools/analyze_paired_synthetic_run.py",
)
METRICS = (
    "expected_recall_at_1",
    "expected_reciprocal_rank",
    "expected_rank",
    "target_margin",
    "query_latency_ms",
)


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)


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


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _source_hashes() -> Dict[str, str]:
    return {relative: _sha256_file(ROOT / relative) for relative in SOURCES}


def _git_revision() -> str:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip() or "unknown"


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_jsonable(value), indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_jsonl(path: Path, records: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(_canonical_json(_jsonable(dict(record))) + "\n")


def _generate_split(
    *,
    split: str,
    seed: int,
    group_count: int,
    group_size: int,
) -> List[Dict[str, Any]]:
    split_offsets = {"train": 10_000_000, "development": 20_000_000, "test": 30_000_000}
    if split not in split_offsets:
        raise ValueError(f"Unknown corpus split: {split}")
    rng = np.random.RandomState(seed * 1009 + split_offsets[split])
    relation_names = ("WORKS_AT", "MANAGES", "REPORTS_TO", "FRIENDS_WITH")
    cities = ("NYC", "Seattle", "Austin", "Boston", "Denver", "Miami")
    roles = ("Engineer", "Manager", "Analyst", "Designer", "Scientist")
    departments = ("AI", "Search", "Cloud", "Research", "Operations")
    rows: List[Dict[str, Any]] = []
    for group_index in range(group_count):
        source_id = split_offsets[split] + seed * 100_000 + group_index * 100
        relation = relation_names[group_index % len(relation_names)]
        city = cities[int(rng.randint(0, len(cities)))]
        role = roles[int(rng.randint(0, len(roles)))]
        department = departments[int(rng.randint(0, len(departments)))]
        for member_index in range(group_size):
            target_id = source_id + member_index + 1
            age = int(rng.randint(21, 66))
            salary = int(rng.randint(45_000, 240_001))
            record_id = f"{split}-s{seed}-g{group_index}-e{member_index}"
            rows.append({
                "episode_id": record_id,
                "split": split,
                "source_group": f"{split}-s{seed}-g{group_index}",
                "sql_row": {
                    "age": age,
                    "salary": salary,
                    "city": city,
                    "role": role,
                    "dept": department,
                },
                "graph_edge": (source_id, relation, target_id),
                "text": (
                    f"Entity {source_id} {relation.lower()} entity {target_id} "
                    f"in {city} as a {role}."
                ),
            })
    return rows


class GraphNearestNeighborControl:
    """Cosine nearest-neighbor control over graph-cue encoder features."""

    def __init__(self) -> None:
        self.candidate_features: List[np.ndarray] = []

    def fit(self, candidate_features: Sequence[np.ndarray]) -> None:
        features = [np.asarray(feature, dtype=np.float64) for feature in candidate_features]
        if not features:
            raise ValueError("At least one candidate is required")
        width = features[0].size
        if any(feature.size != width for feature in features):
            raise ValueError("Candidate feature widths must match")
        norms = np.asarray([np.linalg.norm(feature) for feature in features], dtype=np.float64)
        if np.any(norms <= 1e-12):
            raise ValueError("Candidate graph features must be nonzero")
        self.candidate_features = [feature / norm for feature, norm in zip(features, norms)]

    def scores(self, query_features: np.ndarray) -> np.ndarray:
        if not self.candidate_features:
            raise RuntimeError("Control must be fit before scoring")
        query = np.asarray(query_features, dtype=np.float64)
        query_norm = float(np.linalg.norm(query))
        if query_norm <= 1e-12:
            return np.zeros(len(self.candidate_features), dtype=np.float64)
        query = query / query_norm
        matrix = np.stack(self.candidate_features)
        if query.size != matrix.shape[1]:
            raise ValueError("Query and candidate feature widths must match")
        return matrix @ query


class HebbianAssociativeControl:
    """One-shot linear heteroassociative map over the same graph cue features."""

    def __init__(self, input_dim: int, output_dim: int):
        self.weights = np.zeros((input_dim, output_dim), dtype=np.float64)
        self.presentations = 0
        self.weight_updates = 0

    def learn(self, cue: np.ndarray, target: np.ndarray, presentations: int = 1) -> None:
        active = np.flatnonzero(cue)
        output = np.flatnonzero(target)
        for _ in range(int(presentations)):
            self.presentations += 1
            if active.size and output.size:
                before = self.weights[np.ix_(active, output)].copy()
                self.weights[np.ix_(active, output)] += 1.0
                self.weight_updates += int(np.count_nonzero(
                    self.weights[np.ix_(active, output)] != before
                ))

    def scores(self, cue: np.ndarray, candidate_assemblies: Sequence[set[int]]) -> np.ndarray:
        prediction = np.asarray(cue, dtype=np.float64) @ self.weights
        prediction_norm = float(np.linalg.norm(prediction))
        if prediction_norm <= 1e-12:
            return np.zeros(len(candidate_assemblies), dtype=np.float64)
        scores = []
        for assembly in candidate_assemblies:
            candidate = np.zeros(self.weights.shape[1], dtype=np.float64)
            valid = [index for index in assembly if 0 <= int(index) < candidate.size]
            if valid:
                candidate[valid] = 1.0
            denominator = prediction_norm * float(np.linalg.norm(candidate))
            scores.append(float(np.dot(prediction, candidate) / denominator) if denominator else 0.0)
        return np.asarray(scores, dtype=np.float64)


def _graph_features(memory: MultiModalMemory, record: Mapping[str, Any]) -> np.ndarray:
    spikes = memory.graph_enc.encode(tuple(record["graph_edge"]))
    vector = np.zeros(memory.graph_enc.TOTAL, dtype=np.float64)
    for index, times in spikes.items():
        if 0 <= int(index) < vector.size:
            vector[int(index)] = float(len(times))
    return vector


def _graph_query_features(memory: MultiModalMemory, record: Mapping[str, Any]) -> np.ndarray:
    vector = np.zeros(
        memory.sql_enc.TOTAL + memory.graph_enc.TOTAL + memory.text_enc.TOTAL,
        dtype=np.float64,
    )
    start = memory.sql_enc.TOTAL
    vector[start:start + memory.graph_enc.TOTAL] = _graph_features(memory, record)
    return vector


def _full_features(memory: MultiModalMemory, record: Mapping[str, Any]) -> np.ndarray:
    sql = memory.sql_enc.encode(dict(record["sql_row"]))
    graph = memory.graph_enc.encode(tuple(record["graph_edge"]))
    text = memory.text_enc.encode(str(record["text"]), update_state=False)

    def counts(spikes: Mapping[int, Sequence[float]], width: int) -> np.ndarray:
        result = np.zeros(width, dtype=np.float64)
        for index, times in spikes.items():
            if 0 <= int(index) < width:
                result[int(index)] = float(len(times))
        return result

    return np.concatenate((
        counts(sql, memory.sql_enc.TOTAL),
        counts(graph, memory.graph_enc.TOTAL),
        counts(text, memory.text_enc.TOTAL),
    ))


def _assemblies(memory: MultiModalMemory) -> List[set[int]]:
    return [set(record.ca3_assembly) for record in memory.episode_records]


def _new_memory(
    seed: int,
    *,
    replay: bool,
    recurrent_scale: float,
    replay_lr: float = 0.01,
) -> MultiModalMemory:
    return MultiModalMemory(
        use_text=True,
        seed=seed,
        ca3_exc=48,
        ca3_inh=12,
        dg_output_dim=160,
        dg_target_sparsity=0.05,
        dg_bridge_fanout=8,
        ca1_train_epochs=1,
        ca1_relation_lr=0.0,
        ca3_recurrent_scale=recurrent_scale,
        text_use_pretrained=False,
        keep_episode_history=True,
        record_spike_traces=False,
        masked_cue_replay_modality="graph" if replay else None,
        masked_cue_replay_lr=replay_lr,
    )


def _shuffle_timing(memory: MultiModalMemory, seed: int) -> Dict[str, Any]:
    rng = np.random.RandomState(seed + 61_927)
    relation_delays = memory.graph_enc.relation_delays
    names = sorted(relation_delays)
    original_relation = [float(relation_delays[name]) for name in names]
    shuffled_relation = rng.permutation(original_relation).tolist()
    for name, delay in zip(names, shuffled_relation):
        relation_delays[name] = float(delay)

    groups: Dict[str, List[Any]] = defaultdict(list)
    for pre_id, synapses in memory.ca3.input_synapses.items():
        key = str(pre_id)
        if key.startswith(("dg:", "ec_sql:", "ec_graph:", "ec_text:")):
            pathway = key.split(":", 1)[0]
            groups[pathway].extend(synapses)
    pathway_counts: Dict[str, int] = {}
    for pathway, synapses in sorted(groups.items()):
        delays = np.asarray([float(synapse.delay) for synapse in synapses], dtype=float)
        for synapse, delay in zip(synapses, rng.permutation(delays)):
            synapse.delay = float(delay)
        pathway_counts[pathway] = int(len(synapses))
    return {
        "relation_delay_before": original_relation,
        "relation_delay_after": shuffled_relation,
        "bridge_synapse_count_by_pathway": pathway_counts,
        "bridge_delay_multisets_preserved": True,
    }


def _all_synapses(memory: MultiModalMemory) -> List[Any]:
    found: Dict[int, Any] = {id(synapse): synapse for synapse in memory.ca3.synapses}
    for group in memory.ca3.input_synapses.values():
        for synapse in group:
            found[id(synapse)] = synapse
    return list(found.values())


def _weight_update_count(memory: MultiModalMemory) -> int:
    return int(sum(int(synapse.weight_update_count) for synapse in _all_synapses(memory)))


def _encode_corpora(
    memory: MultiModalMemory,
    splits: Mapping[str, Sequence[Mapping[str, Any]]],
) -> Dict[str, Dict[str, Any]]:
    timing: Dict[str, Any] = {}
    started = time.perf_counter()
    encoded_counts: Dict[str, int] = {}
    for split_name in ("train", "development", "test"):
        rows = splits[split_name]
        encoded_counts[split_name] = 0
        for index, row in enumerate(rows):
            memory.encode_episode(
                dict(row["sql_row"]),
                tuple(row["graph_edge"]),
                text=str(row["text"]),
                episode_time=float(index),
                consolidate=False,
                train_ca1=(split_name == "train"),
            )
            encoded_counts[split_name] += 1
        timing[split_name] = float(time.perf_counter() - started)
    return {
        "encoded_counts": encoded_counts,
        "split_cumulative_wall_seconds": timing,
        "total_wall_seconds": float(time.perf_counter() - started),
    }


def _score_query(
    memory: MultiModalMemory,
    query: Mapping[str, Any],
    candidates: Sequence[Mapping[str, Any]],
    candidate_assemblies: Sequence[set[int]],
    *,
    use_dg: bool,
    score_mode: str = "ca3_jaccard",
) -> Dict[str, Any]:
    target_index = next(
        index for index, candidate in enumerate(candidates)
        if candidate["episode_id"] == query["episode_id"]
    )
    started = time.perf_counter()
    retrieved = memory.retrieve(
        graph_cue=tuple(query["graph_edge"]),
        duration=30.0,
        use_dg=use_dg,
    )
    ca3_scores = np.asarray([
        memory._jaccard(retrieved.get("ca3_active", set()), assembly)
        for assembly in candidate_assemblies
    ], dtype=np.float64)

    def window_scores(spike_map: Mapping[int, Sequence[float]]) -> np.ndarray:
        active = {
            int(neuron)
            for neuron, times in spike_map.items()
            if any(float(time) >= 0.0 for time in times)
        }
        return np.asarray([
            memory._jaccard(active, assembly)
            for assembly in candidate_assemblies
        ], dtype=np.float64)

    ca3_cue_scores = window_scores(retrieved.get("ca3_cue_spikes", {}))
    ca3_early_scores = window_scores(retrieved.get("ca3_early_post_cue_spikes", {}))
    ca3_late_scores = window_scores(retrieved.get("ca3_late_post_cue_spikes", {}))
    candidate_dg_assemblies = [
        set(record.dg_assembly)
        for record in memory.episode_records[-len(candidate_assemblies):]
    ] if len(memory.episode_records) >= len(candidate_assemblies) else []
    dg_scores = np.asarray([
        memory._jaccard(retrieved.get("dg_active", set()), assembly)
        for assembly in candidate_dg_assemblies
    ], dtype=np.float64) if len(candidate_dg_assemblies) == len(candidate_assemblies) else None
    candidate_ca3 = np.zeros((memory.ca1.n_ca3, len(candidate_assemblies)), dtype=np.float64)
    for column, assembly in enumerate(candidate_assemblies):
        valid = [int(neuron) for neuron in assembly if 0 <= int(neuron) < candidate_ca3.shape[0]]
        if valid:
            candidate_ca3[valid, column] = 1.0
    candidate_ca3 /= np.maximum(1.0, np.linalg.norm(candidate_ca3, axis=0))[None, :]
    readout_dim = min(memory.ca1.feature_dim, memory.ca1.n_ca1)
    candidate_readouts = np.maximum(
        memory.ca1.W @ candidate_ca3 + memory.ca1.bias[:, None],
        0.0,
    )[:readout_dim]
    query_readout = np.zeros(readout_dim, dtype=np.float64)
    for modality in ("sql_reconstruction", "graph_reconstruction", "text_reconstruction"):
        for feature_id, value in retrieved.get(modality, {}).items():
            index = int(feature_id)
            if 0 <= index < query_readout.size:
                query_readout[index] = float(value)
    query_norm = float(np.linalg.norm(query_readout))
    candidate_norms = np.linalg.norm(candidate_readouts, axis=0)
    ca1_scores = (
        (query_readout @ candidate_readouts)
        / np.maximum(query_norm * candidate_norms, 1e-12)
        if query_norm > 1e-12 else np.zeros(len(candidate_assemblies), dtype=np.float64)
    )
    if score_mode not in {"ca3_jaccard", "ca1_readout_cosine"}:
        raise ValueError(f"Unknown candidate score mode: {score_mode}")
    scores = ca3_scores if score_mode == "ca3_jaccard" else ca1_scores
    ranking = expected_target_ranking(scores, target_index, silent=not bool(np.any(scores)))
    ca3_ranking = expected_target_ranking(
        ca3_scores, target_index, silent=not bool(retrieved.get("ca3_active"))
    )
    ca3_cue_ranking = expected_target_ranking(
        ca3_cue_scores, target_index,
        silent=not bool(retrieved.get("ca3_cue_spikes")),
    )
    ca3_early_ranking = expected_target_ranking(
        ca3_early_scores, target_index,
        silent=not bool(retrieved.get("ca3_early_post_cue_spikes")),
    )
    ca3_late_ranking = expected_target_ranking(
        ca3_late_scores, target_index,
        silent=not bool(retrieved.get("ca3_late_post_cue_spikes")),
    )
    ca1_ranking = expected_target_ranking(
        ca1_scores, target_index, silent=query_norm <= 1e-12
    )
    dg_ranking = (
        expected_target_ranking(
            dg_scores, target_index,
            silent=not bool(retrieved.get("dg_active")),
        )
        if dg_scores is not None else None
    )
    latency_ms = (time.perf_counter() - started) * 1000.0
    wrong_scores = np.delete(scores, target_index)
    ca3_wrong_scores = np.delete(ca3_scores, target_index)
    ca1_wrong_scores = np.delete(ca1_scores, target_index)
    activity = retrieved.get("activity_stats", {})
    return {
        "episode_id": str(query["episode_id"]),
        "source_group": str(query["source_group"]),
        "candidate_count": int(len(candidates)),
        "expected_recall_at_1": float(ranking["expected_recall_at_1"]),
        "expected_reciprocal_rank": float(ranking["expected_reciprocal_rank"]),
        "expected_rank": float(ranking["expected_rank"]),
        "first_rank": int(ranking["first_rank"]),
        "target_score": float(scores[target_index]),
        "target_margin": float(scores[target_index] - (float(wrong_scores.max()) if wrong_scores.size else 0.0)),
        "selected_scoring_mode": score_mode,
        "ca3_expected_recall_at_1": float(ca3_ranking["expected_recall_at_1"]),
        "ca3_expected_reciprocal_rank": float(ca3_ranking["expected_reciprocal_rank"]),
        "ca3_target_margin": float(
            ca3_scores[target_index] - (float(ca3_wrong_scores.max()) if ca3_wrong_scores.size else 0.0)
        ),
        "ca3_cue_expected_recall_at_1": float(ca3_cue_ranking["expected_recall_at_1"]),
        "ca3_cue_expected_reciprocal_rank": float(ca3_cue_ranking["expected_reciprocal_rank"]),
        "ca3_cue_target_margin": float(
            ca3_cue_scores[target_index]
            - (float(np.delete(ca3_cue_scores, target_index).max())
               if len(ca3_cue_scores) > 1 else 0.0)
        ),
        "ca3_early_expected_recall_at_1": float(ca3_early_ranking["expected_recall_at_1"]),
        "ca3_early_expected_reciprocal_rank": float(ca3_early_ranking["expected_reciprocal_rank"]),
        "ca3_early_post_cue_target_margin": float(
            ca3_early_scores[target_index]
            - (float(np.delete(ca3_early_scores, target_index).max())
               if len(ca3_early_scores) > 1 else 0.0)
        ),
        "ca3_late_expected_recall_at_1": float(ca3_late_ranking["expected_recall_at_1"]),
        "ca3_late_expected_reciprocal_rank": float(ca3_late_ranking["expected_reciprocal_rank"]),
        "ca3_late_post_cue_target_margin": float(
            ca3_late_scores[target_index]
            - (float(np.delete(ca3_late_scores, target_index).max())
               if len(ca3_late_scores) > 1 else 0.0)
        ),
        **({
            "dg_expected_recall_at_1": float(dg_ranking["expected_recall_at_1"]),
            "dg_expected_reciprocal_rank": float(dg_ranking["expected_reciprocal_rank"]),
            "dg_target_margin": float(
                dg_scores[target_index]
                - (float(np.delete(dg_scores, target_index).max())
                   if len(dg_scores) > 1 else 0.0)
            ),
        } if dg_ranking is not None else {}),
        "ca1_expected_recall_at_1": float(ca1_ranking["expected_recall_at_1"]),
        "ca1_expected_reciprocal_rank": float(ca1_ranking["expected_reciprocal_rank"]),
        "ca1_target_margin": float(
            ca1_scores[target_index] - (float(ca1_wrong_scores.max()) if ca1_wrong_scores.size else 0.0)
        ),
        "ca1_top_score_spread": float(
            np.sort(ca1_scores)[-1] - np.sort(ca1_scores)[-min(10, len(ca1_scores))]
        ) if len(ca1_scores) else 0.0,
        "top_tie": bool(ranking["top_tie"]),
        "ambiguous_cue": bool(ranking["top_tie"]),
        "silent": bool(ranking["silent"]),
        "query_latency_ms": float(latency_ms),
        "ca3_spike_events": int(activity.get("ca3_spike_events", 0)),
        "synaptic_current_evaluations": int(activity.get("synaptic_current_evaluations", 0)),
        "synaptic_spike_propagations": int(activity.get("synaptic_spike_propagations", 0)),
    }


def _nearest_neighbor_query(
    baseline: GraphNearestNeighborControl,
    memory: MultiModalMemory,
    query: Mapping[str, Any],
    candidates: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    target_index = next(
        index for index, candidate in enumerate(candidates)
        if candidate["episode_id"] == query["episode_id"]
    )
    started = time.perf_counter()
    cue = _graph_features(memory, query)
    scores = baseline.scores(cue)
    ranking = expected_target_ranking(scores, target_index, silent=not bool(np.any(scores)))
    latency_ms = (time.perf_counter() - started) * 1000.0
    wrong_scores = np.delete(scores, target_index)
    return {
        "episode_id": str(query["episode_id"]),
        "source_group": str(query["source_group"]),
        "candidate_count": int(len(candidates)),
        "expected_recall_at_1": float(ranking["expected_recall_at_1"]),
        "expected_reciprocal_rank": float(ranking["expected_reciprocal_rank"]),
        "expected_rank": float(ranking["expected_rank"]),
        "first_rank": int(ranking["first_rank"]),
        "target_score": float(scores[target_index]),
        "target_margin": float(scores[target_index] - (float(wrong_scores.max()) if wrong_scores.size else 0.0)),
        "top_tie": bool(ranking["top_tie"]),
        "silent": bool(ranking["silent"]),
        "query_latency_ms": float(latency_ms),
        "ca3_spike_events": 0,
        "synaptic_current_evaluations": 0,
        "synaptic_spike_propagations": 0,
    }


def _assoc_query(
    baseline: HebbianAssociativeControl,
    memory: MultiModalMemory,
    query: Mapping[str, Any],
    candidates: Sequence[Mapping[str, Any]],
    candidate_assemblies: Sequence[set[int]],
) -> Dict[str, Any]:
    target_index = next(
        index for index, candidate in enumerate(candidates)
        if candidate["episode_id"] == query["episode_id"]
    )
    started = time.perf_counter()
    cue = _graph_query_features(memory, query)
    scores = baseline.scores(cue, candidate_assemblies)
    ranking = expected_target_ranking(scores, target_index, silent=not bool(np.any(scores)))
    latency_ms = (time.perf_counter() - started) * 1000.0
    wrong_scores = np.delete(scores, target_index)
    return {
        "episode_id": str(query["episode_id"]),
        "source_group": str(query["source_group"]),
        "candidate_count": int(len(candidates)),
        "expected_recall_at_1": float(ranking["expected_recall_at_1"]),
        "expected_reciprocal_rank": float(ranking["expected_reciprocal_rank"]),
        "expected_rank": float(ranking["expected_rank"]),
        "first_rank": int(ranking["first_rank"]),
        "target_score": float(scores[target_index]),
        "target_margin": float(scores[target_index] - (float(wrong_scores.max()) if wrong_scores.size else 0.0)),
        "top_tie": bool(ranking["top_tie"]),
        "silent": bool(ranking["silent"]),
        "query_latency_ms": float(latency_ms),
        "ca3_spike_events": 0,
        "synaptic_current_evaluations": 0,
        "synaptic_spike_propagations": 0,
    }


def _bootstrap_ci(values: Sequence[float], seed: int, samples: int = 4000) -> List[float] | None:
    vector = np.asarray(values, dtype=float)
    if vector.size < 2:
        return None
    rng = np.random.RandomState(seed)
    indices = rng.randint(0, vector.size, size=(samples, vector.size))
    means = vector[indices].mean(axis=1)
    return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]


def _cluster_bootstrap_ci(
    rows: Sequence[Mapping[str, Any]],
    metric: str,
    seed: int,
    samples: int = 4000,
) -> List[float] | None:
    by_seed_group: Dict[Tuple[int, str], List[float]] = defaultdict(list)
    for row in rows:
        by_seed_group[(int(row["seed"]), str(row["source_group"]))].append(float(row[metric]))
    by_seed: Dict[int, Dict[str, List[float]]] = defaultdict(dict)
    for (run_seed, group), values in by_seed_group.items():
        by_seed[run_seed][group] = values
    if not by_seed:
        return None
    seeds = sorted(by_seed)
    rng = np.random.RandomState(seed)
    estimates = np.empty(samples, dtype=float)
    for sample_index in range(samples):
        sampled_seeds = rng.choice(seeds, size=len(seeds), replace=True)
        sampled_values: List[float] = []
        for run_seed in sampled_seeds:
            groups = sorted(by_seed[int(run_seed)])
            sampled_groups = rng.choice(groups, size=len(groups), replace=True)
            for group in sampled_groups:
                sampled_values.extend(by_seed[int(run_seed)][str(group)])
        estimates[sample_index] = float(np.mean(sampled_values)) if sampled_values else 0.0
    return [float(np.quantile(estimates, 0.025)), float(np.quantile(estimates, 0.975))]


def _aggregate(rows: Sequence[Mapping[str, Any]], seed: int) -> Dict[str, Any]:
    output: Dict[str, Any] = {}
    for metric in METRICS:
        values = [float(row[metric]) for row in rows]
        by_seed: Dict[int, List[float]] = defaultdict(list)
        for row in rows:
            by_seed[int(row["seed"])].append(float(row[metric]))
        seed_means = [float(np.mean(by_seed[item])) for item in sorted(by_seed)]
        output[metric] = {
            "mean": float(np.mean(values)) if values else 0.0,
            "query_bootstrap_ci95": _bootstrap_ci(values, seed + len(metric)),
            "source_group_hierarchical_ci95": _cluster_bootstrap_ci(
                rows, metric, seed + len(metric) + 1
            ),
            "seed_means": seed_means,
            "seed_bootstrap_ci95": _bootstrap_ci(seed_means, seed + len(metric) + 2),
        }
    return output


def _interference_probe(
    memory: MultiModalMemory,
    old_records: Sequence[Mapping[str, Any]],
    old_assemblies: Sequence[set[int]],
    candidate_records: Sequence[Mapping[str, Any]],
    candidate_assemblies: Sequence[set[int]],
    seed: int,
    condition: str,
) -> List[Dict[str, Any]]:
    probe_records = list(old_records[: min(12, len(old_records))])
    output = []
    for record in probe_records:
        query = _score_query(
            memory,
            record,
            candidate_records,
            candidate_assemblies,
            use_dg=False,
        )
        query["condition"] = condition
        query["seed"] = int(seed)
        output.append(query)
    return output


def _run_seed(
    seed: int,
    *,
    train_groups: int,
    development_groups: int,
    test_groups: int,
    group_size: int,
    replay_lr: float = 0.01,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any], Dict[str, List[Dict[str, Any]]]]:
    splits = {
        "train": _generate_split(split="train", seed=seed, group_count=train_groups, group_size=group_size),
        "development": _generate_split(split="development", seed=seed, group_count=development_groups, group_size=group_size),
        "test": _generate_split(split="test", seed=seed, group_count=test_groups, group_size=group_size),
    }
    groups_by_split = {
        name: {row["source_group"] for row in rows}
        for name, rows in splits.items()
    }
    if any(groups_by_split[left] & groups_by_split[right]
           for index, left in enumerate(groups_by_split)
           for right in list(groups_by_split)[index + 1:]):
        raise RuntimeError("Train, development, and test source groups overlap")

    configs = {
        "standard_ec_only": {"replay": False, "recurrent_scale": 1.0, "timing_shuffle": False},
        "no_ca3_recurrence": {"replay": False, "recurrent_scale": 0.0, "timing_shuffle": False},
        "count_preserving_timing_shuffle": {"replay": False, "recurrent_scale": 1.0, "timing_shuffle": True},
        "masked_graph_replay": {
            "replay": True,
            "recurrent_scale": 1.0,
            "timing_shuffle": False,
            "replay_lr": replay_lr,
        },
    }
    results: List[Dict[str, Any]] = []
    interference: List[Dict[str, Any]] = []
    run_metadata: Dict[str, Any] = {
        "seed": int(seed),
        "splits": {},
        "conditions": {},
        "associative_baselines": {},
        "development_selection": {},
    }
    by_condition: Dict[str, List[Dict[str, Any]]] = {}
    for split_name, rows in splits.items():
        payload = [_canonical_json(row) for row in rows]
        run_metadata["splits"][split_name] = {
            "episode_count": len(rows),
            "source_group_count": len(groups_by_split[split_name]),
            "source_groups": sorted(groups_by_split[split_name]),
            "sha256": hashlib.sha256(("\n".join(payload) + "\n").encode("utf-8")).hexdigest(),
        }
    run_metadata["source_group_disjoint"] = True
    run_metadata["candidate_count"] = len(splits["test"])
    run_metadata["test_source_group_count"] = len(groups_by_split["test"])

    for condition, config in configs.items():
        memory = _new_memory(
            seed,
            replay=bool(config["replay"]),
            recurrent_scale=float(config["recurrent_scale"]),
            replay_lr=float(config.get("replay_lr", 0.01)),
        )
        delay_metadata = (
            _shuffle_timing(memory, seed)
            if bool(config["timing_shuffle"]) else
            {"relation_delay_shuffle": False, "bridge_delay_shuffle": False}
        )
        training_updates_before = _weight_update_count(memory)
        train_end = 0
        # Capture old-memory quality after the train split and before later writes.
        started = time.perf_counter()
        for index, row in enumerate(splits["train"]):
            memory.encode_episode(
                dict(row["sql_row"]), tuple(row["graph_edge"]), text=row["text"],
                episode_time=float(index), consolidate=False, train_ca1=True,
            )
        train_encode_seconds = float(time.perf_counter() - started)
        train_end = len(memory.episode_records)
        train_records = list(splits["train"])
        train_assemblies = _assemblies(memory)
        initial_interference = _interference_probe(
            memory, train_records, train_assemblies, train_records, train_assemblies,
            seed, condition,
        )
        additional_encode_started = time.perf_counter()
        for split_name in ("development", "test"):
            for index, row in enumerate(splits[split_name]):
                memory.encode_episode(
                    dict(row["sql_row"]), tuple(row["graph_edge"]), text=row["text"],
                    episode_time=float(train_end + index), consolidate=False, train_ca1=False,
                )
        encode_seconds = train_encode_seconds + float(
            time.perf_counter() - additional_encode_started
        )
        all_assemblies = _assemblies(memory)
        test_offset = len(splits["train"]) + len(splits["development"])
        test_assemblies = all_assemblies[test_offset:]
        test_rows = splits["test"]
        rows_for_condition: List[Dict[str, Any]] = []
        if condition == "standard_ec_only":
            dev_offset = len(splits["train"])
            dev_assemblies = all_assemblies[dev_offset:test_offset]
            dev_scores = {}
            for mode in ("ca3_jaccard", "ca1_readout_cosine"):
                dev_rows = [
                    _score_query(
                        memory, query, splits["development"], dev_assemblies,
                        use_dg=False, score_mode=mode,
                    )
                    for query in splits["development"]
                ]
                dev_scores[mode] = float(np.mean([
                    row["expected_reciprocal_rank"] for row in dev_rows
                ]))
            selected_score_mode = max(
                ("ca3_jaccard", "ca1_readout_cosine"),
                key=lambda mode: (dev_scores[mode], mode == "ca3_jaccard"),
            )
            run_metadata["development_selection"] = {
                "candidate_scoring_modes": dev_scores,
                "selection_metric": "mean development expected reciprocal rank",
                "selected_mode": selected_score_mode,
                "test_used_for_selection": False,
            }
        else:
            selected_score_mode = str(
                run_metadata["development_selection"]["selected_mode"]
            )
        for cue_condition, use_dg in (("graph_only_ec", False), ("graph_only_read_only_dg", True)):
            if condition != "standard_ec_only" and cue_condition == "graph_only_read_only_dg":
                continue
            if condition == "standard_ec_only":
                label = cue_condition
            else:
                label = condition
                use_dg = False
            dg_state_before = None
            if use_dg:
                dg_state_before = {
                    "weights": memory.dg.W.copy(),
                    "usage": memory.dg.unit_usage.copy(),
                    "adaptation": memory.dg.winner_adaptation.copy(),
                    "allocation": memory.dg.allocated_units.copy(),
                }
            for query in test_rows:
                scored = _score_query(
                    memory, query, test_rows, test_assemblies,
                    use_dg=use_dg, score_mode=selected_score_mode,
                )
                scored.update({
                    "seed": int(seed),
                    "condition": label,
                    "cue_mask": "graph-only",
                    "source_split": "independent synthetic test corpus",
                })
                rows_for_condition.append(scored)
                results.append(scored)
            if use_dg:
                assert dg_state_before is not None
                if not (
                    np.array_equal(dg_state_before["weights"], memory.dg.W)
                    and np.array_equal(dg_state_before["usage"], memory.dg.unit_usage)
                    and np.array_equal(dg_state_before["adaptation"], memory.dg.winner_adaptation)
                    and np.array_equal(dg_state_before["allocation"], memory.dg.allocated_units)
                ):
                    raise RuntimeError("read-only DG retrieval changed learned dictionary state")
        by_condition[condition] = rows_for_condition

        final_interference = _interference_probe(
            memory,
            train_records,
            train_assemblies,
            [*splits["train"], *splits["development"], *splits["test"]],
            all_assemblies,
            seed,
            condition,
        )
        for row, final in zip(initial_interference, final_interference):
            interference.append({
                "seed": int(seed),
                "condition": condition,
                "episode_id": row["episode_id"],
                "source_group": row["source_group"],
                "initial_recall_at_1": row["expected_recall_at_1"],
                "final_recall_at_1": final["expected_recall_at_1"],
                "initial_target_margin": row["target_margin"],
                "final_target_margin": final["target_margin"],
                "target_margin_change": final["target_margin"] - row["target_margin"],
            })
        run_metadata["conditions"][condition] = {
            "recurrent_scale": float(config["recurrent_scale"]),
            "masked_cue_replay_enabled": bool(config["replay"]),
            "masked_cue_replay_modality": "graph" if config["replay"] else None,
            "timing_shuffle": delay_metadata,
            "encode_wall_seconds": encode_seconds,
            "stored_episode_count": len(memory.episode_records),
            "candidate_episode_count": len(test_rows),
            "masked_cue_replay_presentations": int(memory.masked_cue_replay_presentations),
            "masked_cue_replay_synaptic_updates": int(memory.masked_cue_replay_synaptic_updates),
            "all_synaptic_weight_update_events": int(_weight_update_count(memory) - training_updates_before),
            "ca3_synapse_count": len(_all_synapses(memory)),
            "dg_read_only_state_unchanged": True,
            "spike_traces_recorded": bool(memory.record_spike_traces),
            "training_budget": {
                "full_episode_presentations": len(memory.episode_records),
                "internal_replay_presentations": int(memory.masked_cue_replay_presentations),
                "replay_weight_updates": int(memory.masked_cue_replay_synaptic_updates),
            },
        }
        baseline_label = {
            "standard_ec_only": "hebbian_associative_baseline",
            "no_ca3_recurrence": "hebbian_baseline_no_ca3_recurrence",
            "count_preserving_timing_shuffle": "hebbian_baseline_timing_shuffle",
            "masked_graph_replay": "hebbian_baseline_masked_graph_replay",
        }[condition]
        baseline_started = time.perf_counter()
        baseline = HebbianAssociativeControl(
            memory.sql_enc.TOTAL + memory.graph_enc.TOTAL + memory.text_enc.TOTAL,
            memory.ca3.n_e,
        )
        all_records = [*splits["train"], *splits["development"], *splits["test"]]
        for index, row in enumerate(splits["train"]):
            target = np.zeros(memory.ca3.n_e, dtype=np.float64)
            valid = [neuron for neuron in train_assemblies[index] if 0 <= neuron < target.size]
            if valid:
                target[valid] = 1.0
            baseline.learn(_full_features(memory, row), target)
            if bool(config["replay"]):
                baseline.learn(_graph_query_features(memory, row), target)
        baseline_train_seconds = float(time.perf_counter() - baseline_started)
        baseline_initial = []
        for record in splits["train"][:min(12, len(splits["train"]))]:
            baseline_initial.append(_assoc_query(
                baseline, memory, record, splits["train"], train_assemblies
            ))
        baseline_additional_started = time.perf_counter()
        for index, row in enumerate(
            [*splits["development"], *splits["test"]],
            start=len(splits["train"]),
        ):
            target = np.zeros(memory.ca3.n_e, dtype=np.float64)
            valid = [neuron for neuron in all_assemblies[index] if 0 <= neuron < target.size]
            if valid:
                target[valid] = 1.0
            baseline.learn(_full_features(memory, row), target)
            if bool(config["replay"]):
                baseline.learn(_graph_query_features(memory, row), target)
        baseline_fit_seconds = baseline_train_seconds + float(
            time.perf_counter() - baseline_additional_started
        )

        baseline_rows = []
        for query in test_rows:
            scored = _assoc_query(
                baseline, memory, query, test_rows, test_assemblies
            )
            scored.update({
                "seed": int(seed),
                "condition": baseline_label,
                "cue_mask": "graph-only",
                "source_split": "independent synthetic test corpus",
            })
            baseline_rows.append(scored)
            results.append(scored)
        baseline_final = [
            _assoc_query(
                baseline,
                memory,
                record,
                [*splits["train"], *splits["development"], *splits["test"]],
                all_assemblies,
            )
            for record in splits["train"][:min(12, len(splits["train"]))]
        ]
        for initial, final in zip(baseline_initial, baseline_final):
            interference.append({
                "seed": int(seed),
                "condition": baseline_label,
                "episode_id": initial["episode_id"],
                "source_group": initial["source_group"],
                "initial_recall_at_1": initial["expected_recall_at_1"],
                "final_recall_at_1": final["expected_recall_at_1"],
                "initial_target_margin": initial["target_margin"],
                "final_target_margin": final["target_margin"],
                "target_margin_change": final["target_margin"] - initial["target_margin"],
            })
        baseline_data = {
            "kind": "linear one-shot Hebbian heteroassociative memory",
            "input_features": int(baseline.weights.shape[0]),
            "output_features": int(baseline.weights.shape[1]),
            "candidate_count": int(len(test_rows)),
            "cue_mask": "graph-only",
            "presentations": int(baseline.presentations),
            "weight_update_events": int(baseline.weight_updates),
            "training_episodes": int(len(all_records)),
            "training_budget_matched_in_encoded_presentations": True,
            "input_protocol": (
                "full SQL/graph/text episode per write"
                + (" plus one graph-only replay write per episode" if config["replay"] else "")
            ),
            "readout": "cosine similarity against condition-matched episode assemblies",
        }
        run_metadata["associative_baselines"][baseline_label] = baseline_data
        run_metadata["conditions"][baseline_label] = {
            "recurrent_scale": None,
            "masked_cue_replay_enabled": False,
            "timing_shuffle": {"not_applicable": True},
            "encode_wall_seconds": baseline_fit_seconds,
            "stored_episode_count": len(all_records),
            "candidate_episode_count": len(test_rows),
            "masked_cue_replay_presentations": 0,
            "masked_cue_replay_synaptic_updates": 0,
            "all_synaptic_weight_update_events": int(baseline.weight_updates),
            "ca3_synapse_count": 0,
            "dg_read_only_state_unchanged": True,
            "spike_traces_recorded": False,
            "training_budget": {
                "encoded_episode_presentations": int(baseline.presentations),
                "weight_update_events": int(baseline.weight_updates),
            },
        }
        by_condition[baseline_label] = baseline_rows

    nearest_neighbor = GraphNearestNeighborControl()
    nearest_neighbor.fit([_graph_features(memory, row) for row in test_rows])
    nearest_neighbor_rows = []
    for query in test_rows:
        scored = _nearest_neighbor_query(
            nearest_neighbor, memory, query, test_rows
        )
        scored.update({
            "seed": int(seed),
            "condition": "graph_cue_nearest_neighbor",
            "cue_mask": "graph-only",
            "source_split": "independent synthetic test corpus",
        })
        nearest_neighbor_rows.append(scored)
        results.append(scored)
    by_condition["graph_cue_nearest_neighbor"] = nearest_neighbor_rows

    return results, interference, run_metadata, by_condition


def _plot_results(summary: Mapping[str, Any], output_dir: Path) -> None:
    labels = list(summary["condition_order"])
    condition_stats = summary["condition_summary"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for axis, metric, title in (
        (axes[0], "expected_recall_at_1", "Held-out exact-episode Recall@1"),
        (axes[1], "target_margin", "Held-out target margin"),
    ):
        means, lower, upper = [], [], []
        for label in labels:
            metric_data = condition_stats[label][metric]
            mean = float(metric_data["mean"])
            interval = metric_data["source_group_hierarchical_ci95"] or [mean, mean]
            means.append(mean)
            lower.append(mean - float(interval[0]))
            upper.append(float(interval[1]) - mean)
        x = np.arange(len(labels))
        axis.errorbar(x, means, yerr=np.asarray([lower, upper]), fmt="o", capsize=4)
        axis.set_xticks(x, labels, rotation=35, ha="right")
        axis.set_title(title)
        axis.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("Expected Recall@1")
    axes[1].set_ylabel("Jaccard margin")
    fig.suptitle("Corrected synthetic episodic-memory controls (group-bootstrap 95% CI)")
    fig.tight_layout()
    fig.savefig(output_dir / "primary_comparison.png", dpi=180)
    plt.close(fig)

    interference = summary["interference_summary"]
    labels2 = sorted(interference)
    fig, axis = plt.subplots(figsize=(9, 4.5))
    means = [interference[label]["target_margin_change"]["mean"] for label in labels2]
    intervals = [
        interference[label]["target_margin_change"]["source_group_hierarchical_ci95"]
        or [means[index], means[index]]
        for index, label in enumerate(labels2)
    ]
    x = np.arange(len(labels2))
    yerr = np.asarray([
        [mean - interval[0] for mean, interval in zip(means, intervals)],
        [interval[1] - mean for mean, interval in zip(means, intervals)],
    ])
    axis.errorbar(x, means, yerr=yerr, fmt="o", capsize=4)
    axis.axhline(0.0, color="black", linewidth=1)
    axis.set_xticks(x, labels2, rotation=30, ha="right")
    axis.set_ylabel("Final minus initial target margin")
    axis.set_title("Interference after additional writes (negative = margin loss)")
    axis.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "interference.png", dpi=180)
    plt.close(fig)


def _format_report(summary: Mapping[str, Any]) -> str:
    lines = [
        "# Corrected episodic-memory evaluation",
        "",
        f"- Run: `{summary['run_id']}`",
        f"- Git revision: `{summary['git_revision']}`",
        f"- Seeds: `{summary['seeds']}`",
        f"- Independent synthetic test candidates per seed: `{summary['candidate_count']}`",
        f"- Test source groups per seed: `{summary['test_source_group_count']}`",
        f"- Train / development / test are generated from distinct source namespaces and independent seeds.",
        "- Each test group contains hard distractors sharing its source entity and relation.",
        "- All methods use graph-only query cues, the same test episode IDs, and the same candidate count.",
        "- The CA1 readout is trained on train episodes only; dev/test episodes are stored but withheld from CA1 supervision.",
        "- Synthetic results are diagnostics, not external benchmark evidence.",
        "",
        "## Matched retrieval results",
        "",
        "| Condition | Recall@1 mean | Source-group hierarchical 95% CI | Across-seed 95% CI | Mean target margin | Mean rank | Mean latency (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for condition in summary["condition_order"]:
        row = summary["condition_summary"][condition]
        def display(metric: str, interval_key: str) -> str:
            value = row[metric]["mean"]
            interval = row[metric].get(interval_key)
            return f"{value:.3f}" if not interval else f"{value:.3f} [{interval[0]:.3f}, {interval[1]:.3f}]"
        lines.append(
            f"| `{condition}` | {row['expected_recall_at_1']['mean']:.3f} | "
            f"{row['expected_recall_at_1']['source_group_hierarchical_ci95']} | "
            f"{row['expected_recall_at_1']['seed_bootstrap_ci95']} | "
            f"{row['target_margin']['mean']:.3f} | {row['expected_rank']['mean']:.2f} | "
            f"{row['query_latency_ms']['mean']:.3f} |"
        )
    lines.extend([
        "",
        "Each seed selects between CA3 assembly Jaccard and CA1 reconstructed-feature cosine using development mean reciprocal rank only. The selected scoring mode is then frozen for the corresponding test evaluation and reused for the matched DG and ablation comparisons.",
        "",
        "## Retrieval-stage diagnostics",
        "",
        "| Condition | CA3 MRR | CA3 target margin | CA1 MRR | CA1 target margin | CA1 top-10 score spread |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for condition in summary["condition_order"]:
        stage = summary["stage_diagnostics"][condition]
        if stage["ca3_expected_reciprocal_rank"]["mean"] is None:
            continue
        lines.append(
            f"| `{condition}` | {stage['ca3_expected_reciprocal_rank']['mean']:.3f} "
            f"{stage['ca3_expected_reciprocal_rank']['source_group_hierarchical_ci95']} | "
            f"{stage['ca3_target_margin']['mean']:.3f} | "
            f"{stage['ca1_expected_reciprocal_rank']['mean']:.3f} "
            f"{stage['ca1_expected_reciprocal_rank']['source_group_hierarchical_ci95']} | "
            f"{stage['ca1_target_margin']['mean']:.3f} | "
            f"{stage['ca1_top_score_spread']['mean']:.6f} |"
        )
    lines.extend([
        "",
        "## Cost and controls",
        "",
        "Read-only DG retrieval is compared with EC-only retrieval on the same standard memory state; DG dictionary arrays are checked before and after the read-only condition. The timing-shuffle condition permutes relation delays and input-bridge axonal delays within pathway while preserving their value multisets and spike counts. The recurrence control sets CA3 recurrent scale to zero. The opt-in masked graph replay condition records its replay presentations and direct weight-update events.",
        "",
        "| Condition | Storage / fit seconds | Replay presentations | Replay weight updates | Synaptic/associator parameter update events |",
        "|---|---:|---:|---:|---:|",
    ])
    condition_metadata: Dict[str, List[Mapping[str, Any]]] = defaultdict(list)
    for run in summary["runs"]:
        for condition, data in run["conditions"].items():
            condition_metadata[condition].append(data)
    for condition, rows in sorted(condition_metadata.items()):
        lines.append(
            f"| `{condition}` | {np.mean([r['encode_wall_seconds'] for r in rows]):.3f} | "
            f"{int(np.mean([r['masked_cue_replay_presentations'] for r in rows]))} | "
            f"{int(np.mean([r['masked_cue_replay_synaptic_updates'] for r in rows]))} | "
            f"{int(np.mean([r['all_synaptic_weight_update_events'] for r in rows]))} |"
        )
    baseline = summary["associative_baseline"]
    baseline_runs = baseline.get("per_condition_per_seed", {})
    standard_baseline = baseline_runs.get("hebbian_associative_baseline", [])
    writes_display = (
        str(int(round(float(np.mean([
            row["presentations"] for row in standard_baseline
        ])))))
        if standard_baseline else "n/a"
    )
    lines.extend([
        "",
        f"The simple associative baseline is a one-shot Hebbian matrix with `{writes_display}` full-episode writes per seed. It uses the same SQL/graph/text encoder features, candidate episode IDs, and graph-only query mask; each condition-specific baseline is scored against that condition's stored CA3 assemblies. The masked-replay baseline also receives the same additional graph-only cue presentation. These controls match encoded presentations and candidate sets, not simulator FLOPs or wall-clock compute.",
        "",
        "## Reproducibility and interpretation",
        "",
        f"- Source SHA-256 values are in `manifest.json`; generated split SHA-256 values are in `summary.json`.",
        "- Per-query rows, including source-group IDs and latency/operation counters, are in `per_query.jsonl`.",
        "- `primary_comparison.png` and `interference.png` are generated from this run only.",
        "- Query intervals resample queries; hierarchical intervals resample source groups within seed; seed intervals resample seed-level means.",
        f"- This run uses {len(summary['seeds'])} seeds and synthetic source groups. Confidence intervals are exploratory; do not treat them as external generalization or proof of a timing/recurrent mechanism.",
        "",
    ])
    return "\n".join(lines)


def run(
    *,
    seeds: Sequence[int] = (0, 1, 2, 3, 4),
    train_groups: int = 4,
    development_groups: int = 4,
    test_groups: int = 12,
    group_size: int = 8,
    replay_lr: float = 0.01,
    output_root: Path = ROOT / "outputs" / "corrected_research_runs",
) -> Dict[str, Any]:
    if len(seeds) < 2 or len(set(seeds)) != len(seeds):
        raise ValueError("Provide at least two unique seeds")
    if min(train_groups, development_groups, test_groups, group_size) <= 0:
        raise ValueError("All group counts and group_size must be positive")
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    run_dir = Path(output_root) / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    all_results: List[Dict[str, Any]] = []
    all_interference: List[Dict[str, Any]] = []
    run_metadata: List[Dict[str, Any]] = []
    condition_order = [
        "graph_only_ec",
        "graph_cue_nearest_neighbor",
        "graph_only_read_only_dg",
        "hebbian_associative_baseline",
        "no_ca3_recurrence",
        "hebbian_baseline_no_ca3_recurrence",
        "count_preserving_timing_shuffle",
        "hebbian_baseline_timing_shuffle",
        "masked_graph_replay",
        "hebbian_baseline_masked_graph_replay",
    ]
    for seed in seeds:
        results, interference, metadata, _condition_rows = _run_seed(
            int(seed),
            train_groups=train_groups,
            development_groups=development_groups,
            test_groups=test_groups,
            group_size=group_size,
            replay_lr=replay_lr,
        )
        all_results.extend(results)
        all_interference.extend(interference)
        run_metadata.append(metadata)
        for split in ("train", "development", "test"):
            split_rows = _generate_split(
                split=split,
                seed=int(seed),
                group_count={
                    "train": train_groups,
                    "development": development_groups,
                    "test": test_groups,
                }[split],
                group_size=group_size,
            )
            _write_jsonl(run_dir / "splits" / f"{split}_seed_{int(seed)}.jsonl", split_rows)

    condition_summary: Dict[str, Any] = {}
    for index, condition in enumerate(condition_order):
        rows = [row for row in all_results if row["condition"] == condition]
        condition_summary[condition] = _aggregate(rows, 33001 + index)
    stage_diagnostics: Dict[str, Any] = {}
    for index, condition in enumerate(condition_order):
        rows = [row for row in all_results if row["condition"] == condition and "ca3_expected_recall_at_1" in row]
        stage_diagnostics[condition] = {}
        for metric_index, metric in enumerate((
            "ca3_expected_recall_at_1",
            "ca3_expected_reciprocal_rank",
            "ca3_target_margin",
            "ca3_cue_expected_recall_at_1",
            "ca3_cue_expected_reciprocal_rank",
            "ca3_cue_target_margin",
            "ca3_early_expected_recall_at_1",
            "ca3_early_expected_reciprocal_rank",
            "ca3_early_post_cue_target_margin",
            "ca3_late_expected_recall_at_1",
            "ca3_late_expected_reciprocal_rank",
            "ca3_late_post_cue_target_margin",
            "dg_expected_recall_at_1",
            "dg_expected_reciprocal_rank",
            "dg_target_margin",
            "ca1_expected_recall_at_1",
            "ca1_expected_reciprocal_rank",
            "ca1_target_margin",
            "ca1_top_score_spread",
        )):
            values = [float(row.get(metric, 0.0)) for row in rows]
            stage_diagnostics[condition][metric] = {
                "mean": float(np.mean(values)) if values else None,
                "source_group_hierarchical_ci95": _cluster_bootstrap_ci(
                    rows, metric, 36001 + index * 10 + metric_index
                ) if rows else None,
            }
    interference_summary: Dict[str, Any] = {}
    for index, condition in enumerate(sorted({row["condition"] for row in all_interference})):
        rows = [row for row in all_interference if row["condition"] == condition]
        interference_summary[condition] = {
            metric: {
                "mean": float(np.mean([row[metric] for row in rows])),
                "source_group_hierarchical_ci95": _cluster_bootstrap_ci(
                    rows, metric, 41001 + index
                ),
            }
            for metric in (
                "initial_recall_at_1",
                "final_recall_at_1",
                "initial_target_margin",
                "final_target_margin",
                "target_margin_change",
            )
        }
    baseline_meta = {
        "kind": "linear one-shot Hebbian heteroassociative memory",
        "same_full_encoder_features": True,
        "same_query_mask": "graph-only",
        "same_candidate_episode_ids": True,
        "per_condition_per_seed": {
            condition: [
                run["associative_baselines"][condition]
                for run in run_metadata
                if condition in run["associative_baselines"]
            ]
            for condition in condition_order
            if any(condition in run["associative_baselines"] for run in run_metadata)
        },
    }
    summary = {
        "run_id": run_id,
        "git_revision": _git_revision(),
        "python": sys.version,
        "platform": platform.platform(),
        "seeds": [int(seed) for seed in seeds],
        "train_groups": int(train_groups),
        "development_groups": int(development_groups),
        "development_source_group_count": int(development_groups),
        "test_groups": int(test_groups),
        "test_source_group_count": int(test_groups),
        "group_size": int(group_size),
        "candidate_count": int(test_groups * group_size),
        "condition_order": condition_order,
        "condition_summary": condition_summary,
        "stage_diagnostics": stage_diagnostics,
        "development_selection": [
            {
                "seed": run["seed"],
                **run["development_selection"],
            }
            for run in run_metadata
        ],
        "interference_summary": interference_summary,
        "associative_baseline": baseline_meta,
        "runs": run_metadata,
        "interference_query_rows": all_interference,
        "uncertainty_protocol": {
            "query_bootstrap": "resample query rows with replacement",
            "source_group_hierarchical_bootstrap": "resample seeds, then source groups within each sampled seed",
            "seed_bootstrap": "resample independent seed-level means",
            "bootstrap_samples": 4000,
        },
        "status": "SYNTHETIC_DIAGNOSTIC",
        "scientific_claim_limit": "The data are synthetic. These results do not establish external generalization or causal benefit of timing, recurrence, or masked replay.",
    }
    _write_json(run_dir / "summary.json", summary)
    _write_json(run_dir / "manifest.json", {
        "run_id": run_id,
        "git_revision": summary["git_revision"],
        "source_sha256": _source_hashes(),
        "command": {
            "seeds": list(map(int, seeds)),
            "train_groups": train_groups,
            "development_groups": development_groups,
            "test_groups": test_groups,
            "group_size": group_size,
        },
        "synthetic_data": {
            "source": "tools/run_corrected_research_suite.py",
            "split_policy": "independent random seeds, disjoint source namespaces, hard distractor groups",
            "license": "synthetic generated for this repository",
        },
        "outputs": [
            "summary.json",
            "summary.md",
            "manifest.json",
            "per_query.jsonl",
            "interference.csv",
            "primary_comparison.png",
            "interference.png",
            "splits/",
        ],
    })
    _write_jsonl(run_dir / "per_query.jsonl", all_results)
    with (run_dir / "interference.csv").open("w", newline="", encoding="utf-8") as handle:
        fields = sorted({key for row in all_interference for key in row})
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(all_interference)
    (run_dir / "summary.md").write_text(_format_report(summary), encoding="utf-8")
    _plot_results(summary, run_dir)
    subprocess.run(
        [sys.executable, str(ROOT / "tools" / "analyze_paired_synthetic_run.py"), str(run_dir)],
        cwd=ROOT,
        check=True,
    )
    return {"run_dir": str(run_dir.resolve()), "summary": summary}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--train-groups", type=int, default=4)
    parser.add_argument("--development-groups", type=int, default=4)
    parser.add_argument("--test-groups", type=int, default=12)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--replay-lr", type=float, default=0.01)
    parser.add_argument("--output-root", type=Path, default=ROOT / "outputs" / "corrected_research_runs")
    args = parser.parse_args()
    result = run(
        seeds=args.seeds,
        train_groups=args.train_groups,
        development_groups=args.development_groups,
        test_groups=args.test_groups,
        group_size=args.group_size,
        replay_lr=args.replay_lr,
        output_root=args.output_root,
    )
    print(json.dumps({"run_dir": result["run_dir"], "status": result["summary"]["status"]}, indent=2))


if __name__ == "__main__":
    main()
