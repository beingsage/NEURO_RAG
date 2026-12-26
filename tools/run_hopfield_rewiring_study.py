#!/usr/bin/env python3
"""Run the first fixed-budget associative-memory rewiring study.

The experiment uses the repository's spiking memory to write complete SQL and
graph episodes, then probes them with graph-only cues. Four matched conditions
are reported: existing masked-cue replay, a 16-cell assembly readout, random
fixed-budget connection swaps, and margin-selected swaps with a 16-cue
protection buffer.

The candidate search scores direct EC-to-CA3 access in batches. ``--device
cuda`` runs that batched score search on a Kaggle GPU; the event-driven CA3
simulator and the final retrieval measurements still use the repository's
NumPy/Python implementation.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

try:  # Torch is optional for CPU runs and is already present in Kaggle GPU images.
    import torch
except Exception:  # pragma: no cover - depends on environment
    torch = None

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from spiking_multimodal_memory import MultiModalMemory


CONDITIONS = ("current_replay", "assembly_16", "random_swaps", "targeted_swaps")
RELATIONS = ("WORKS_AT", "MANAGES", "FRIENDS_WITH", "REPORTS_TO")
SQL_CITIES = ("Delhi", "Pune", "Jaipur", "Kochi", "Indore", "Mysuru", "Surat", "Patna")
SQL_ROLES = ("analyst", "engineer", "manager", "designer", "scientist", "planner")


def _utc_run_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_jsonable(value), indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(_jsonable(dict(row)), sort_keys=True) + "\n")


def _bootstrap_ci(values: Sequence[float], seed: int, samples: int = 10_000) -> list[float] | None:
    vector = np.asarray(values, dtype=np.float64)
    if vector.size < 2:
        return None
    rng = np.random.RandomState(seed)
    indices = rng.randint(0, vector.size, size=(samples, vector.size))
    means = vector[indices].mean(axis=1)
    return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]


def _make_stream(seed: int, count: int) -> list[dict[str, Any]]:
    """Make unique person-organization graph edges and randomized SQL payloads."""
    rng = np.random.RandomState(seed * 104_729 + 8_071)
    edges = [
        (person, RELATIONS[relation_index], 4 + organization)
        for person in range(4)
        for organization in range(4)
        for relation_index in (0, 1)
    ]
    if count > len(edges):
        raise ValueError(f"The four-person/four-organization generator supports at most {len(edges)} episodes")
    order = rng.permutation(len(edges))[:count]
    rows = []
    for index, edge_index in enumerate(order):
        source, relation, target = edges[int(edge_index)]
        sql = {
            "age": int(rng.randint(21, 67)),
            "salary": int(rng.randint(42_000, 218_000)),
            "city": str(rng.choice(SQL_CITIES)),
            "role": str(rng.choice(SQL_ROLES)),
            "dept": f"dept-{seed:02d}-{index:02d}",
        }
        rows.append({
            "episode_id": f"s{seed}-e{index:03d}",
            "stream_index": index,
            "sql_row": sql,
            "graph_edge": (source, relation, target),
            "text": None,
        })
    return rows


def _new_memory(seed: int, *, replay: bool) -> MultiModalMemory:
    return MultiModalMemory(
        use_text=False,
        seed=int(seed),
        ca3_exc=128,
        ca3_inh=32,
        dg_output_dim=256,
        dg_target_sparsity=0.05,
        dg_bridge_fanout=8,
        ca1_train_epochs=1,
        ca1_relation_lr=0.0,
        text_use_pretrained=False,
        keep_episode_history=True,
        record_spike_traces=True,
        masked_cue_replay_modality="graph" if replay else None,
        ca3_neuron_backend="numpy",
    )


def _assembly_top_k(memory: MultiModalMemory, assembly: set[int], episode_index: int, k: int) -> set[int]:
    record = memory.episode_records[episode_index]
    counts = {int(neuron): len(times) for neuron, times in record.ca3_spikes.items()}
    ordered = sorted((int(neuron) for neuron in assembly), key=lambda neuron: (-counts.get(neuron, 0), neuron))
    return set(ordered[:k])


def _cue_feature_matrix(memory: MultiModalMemory, rows: Sequence[Mapping[str, Any]]) -> np.ndarray:
    cues = np.zeros((len(rows), memory.graph_enc.TOTAL), dtype=np.float32)
    for row_index, row in enumerate(rows):
        for feature_index, times in memory.graph_enc.encode(tuple(row["graph_edge"])).items():
            if times:
                cues[row_index, int(feature_index)] = 1.0
    return cues


def _assembly_matrix(assemblies: Sequence[set[int]], n_e: int) -> np.ndarray:
    matrix = np.zeros((n_e, len(assemblies)), dtype=np.float32)
    for column, assembly in enumerate(assemblies):
        valid = [int(neuron) for neuron in assembly if 0 <= int(neuron) < n_e]
        if valid:
            matrix[valid, column] = 1.0
    return matrix


def _graph_connectivity(memory: MultiModalMemory) -> np.ndarray:
    weights = np.zeros((memory.graph_enc.TOTAL, memory.ca3.n_e), dtype=np.float32)
    for feature_index in range(memory.graph_enc.TOTAL):
        for synapse in memory.ca3.input_synapses.get(f"ec_graph:{feature_index}", ()):
            if 0 <= int(synapse.post) < memory.ca3.n_e and float(synapse.w) > 0.0:
                weights[feature_index, int(synapse.post)] += float(synapse.w)
    return weights


def _resolve_device(requested: str) -> str:
    if requested == "cpu":
        return "cpu"
    available = torch is not None and torch.cuda.is_available()
    if requested == "cuda" and not available:
        raise RuntimeError("--device cuda was requested, but PyTorch cannot see a CUDA device")
    if requested == "auto":
        return "cuda:0" if available else "cpu"
    if requested.startswith("cuda") and not available:
        raise RuntimeError(f"{requested} was requested, but PyTorch cannot see a CUDA device")
    if requested.startswith("cuda:"):
        index = int(requested.split(":", 1)[1])
        if index < 0 or index >= int(torch.cuda.device_count()):
            raise RuntimeError(f"{requested} was requested, but only {torch.cuda.device_count()} CUDA device(s) are visible")
    return requested


def _direct_scores(cues: np.ndarray, connectivity: np.ndarray, assemblies: np.ndarray, device: str) -> np.ndarray:
    """Cosine score cue-driven direct CA3 input against each stored assembly."""
    if device.startswith("cuda"):
        q = torch.as_tensor(cues, dtype=torch.float32, device=device)
        w = torch.as_tensor(connectivity, dtype=torch.float32, device=device)
        a = torch.as_tensor(assemblies, dtype=torch.float32, device=device)
        cell_input = q @ w
        numerator = cell_input @ a
        denom = torch.linalg.vector_norm(cell_input, dim=1, keepdim=True) * torch.linalg.vector_norm(a, dim=0).unsqueeze(0)
        scores = torch.where(denom > 1e-12, numerator / torch.clamp(denom, min=1e-12), torch.zeros_like(numerator))
        return scores.detach().cpu().numpy().astype(np.float64)
    cell_input = np.asarray(cues, dtype=np.float32) @ np.asarray(connectivity, dtype=np.float32)
    numerator = cell_input @ np.asarray(assemblies, dtype=np.float32)
    denom = np.linalg.norm(cell_input, axis=1, keepdims=True) * np.linalg.norm(assemblies, axis=0, keepdims=True)
    return np.divide(numerator, denom, out=np.zeros_like(numerator, dtype=np.float64), where=denom > 1e-12)


def _winner_set(scores: np.ndarray, tolerance: float = 1e-10) -> set[int]:
    if scores.size == 0:
        return set()
    maximum = float(np.max(scores))
    return set(int(index) for index in np.flatnonzero(np.isclose(scores, maximum, rtol=0.0, atol=tolerance)))


def _margin(scores: np.ndarray, target: int) -> float:
    if len(scores) <= 1:
        return float(scores[target]) if len(scores) else 0.0
    wrong = np.delete(np.asarray(scores, dtype=np.float64), int(target))
    return float(scores[target] - float(np.max(wrong)))


def _rank_metrics(scores: np.ndarray, target: int, *, silent: bool = False) -> dict[str, Any]:
    values = np.asarray(scores, dtype=np.float64)
    if values.size == 0 or silent:
        return {"rank": int(values.size + 1), "expected_recall_at_1": 0.0, "expected_rank": float(values.size + 1), "top_tie": False}
    winners = _winner_set(values)
    greater = int(np.count_nonzero(values > values[target] + 1e-10))
    equal = int(np.count_nonzero(np.isclose(values, values[target], rtol=0.0, atol=1e-10)))
    target_top = int(target) in winners
    return {
        "rank": greater + 1,
        "expected_recall_at_1": float(1.0 / len(winners)) if target_top else 0.0,
        "expected_rank": float(greater + (equal + 1.0) / 2.0),
        "top_tie": bool(target_top and len(winners) > 1),
    }


def _direct_reach(cues: np.ndarray, connectivity: np.ndarray, assembly: set[int]) -> tuple[int, int, float]:
    if not assembly:
        return 0, 0, 0.0
    active_features = np.flatnonzero(np.asarray(cues) > 0)
    reached = np.any(connectivity[active_features] > 0.0, axis=0) if active_features.size else np.zeros(connectivity.shape[1], dtype=bool)
    count = int(sum(bool(reached[int(neuron)]) for neuron in assembly if 0 <= int(neuron) < connectivity.shape[1]))
    total = int(sum(0 <= int(neuron) < connectivity.shape[1] for neuron in assembly))
    return count, total, float(count / total) if total else 0.0


def _candidate_swaps(
    memory: MultiModalMemory,
    cue: np.ndarray,
    target_assembly: set[int],
    budget: int,
    rng: np.random.RandomState,
) -> list[dict[str, Any]]:
    connectivity = _graph_connectivity(memory)
    active_features = [int(index) for index in np.flatnonzero(cue)]
    reached = set(int(index) for index in np.flatnonzero(np.any(connectivity[active_features] > 0.0, axis=0))) if active_features else set()
    missed = sorted(int(neuron) for neuron in target_assembly if 0 <= int(neuron) < memory.ca3.n_e and int(neuron) not in reached)
    if not active_features or not missed:
        return []

    proposals: list[dict[str, Any]] = []
    eligible = []
    for feature in active_features:
        source = f"ec_graph:{feature}"
        existing_posts = {
            int(synapse.post)
            for synapse in memory.ca3.input_synapses.get(source, ())
            if 0 <= int(synapse.post) < memory.ca3.n_e and float(synapse.w) > 0.0
        }
        for synapse in memory.ca3.input_synapses.get(source, ()):
            old_post = int(synapse.post)
            if old_post >= memory.ca3.n_e or float(synapse.w) <= 0.0 or old_post in target_assembly:
                continue
            for new_post in missed:
                if new_post not in existing_posts:
                    eligible.append({
                        "feature": feature,
                        "old_post": old_post,
                        "new_post": int(new_post),
                        "weight": float(synapse.w),
                        "pre": source,
                    })
    if not eligible:
        return []
    chosen = rng.choice(len(eligible), size=min(int(budget), len(eligible)), replace=False)
    for index in np.asarray(chosen).reshape(-1):
        proposals.append(dict(eligible[int(index)]))
    return proposals


def _apply_swap(memory: MultiModalMemory, proposal: Mapping[str, Any]) -> None:
    source = str(proposal["pre"])
    old_post = int(proposal["old_post"])
    new_post = int(proposal["new_post"])
    synapse = next(
        (item for item in memory.ca3.input_synapses.get(source, ())
         if int(item.post) == old_post and float(item.w) > 0.0),
        None,
    )
    if synapse is None:
        raise RuntimeError("The selected connection no longer exists")
    if any(int(item.post) == new_post and float(item.w) > 0.0 for item in memory.ca3.input_synapses.get(source, ())):
        raise RuntimeError("The selected swap would create a duplicate source-target connection")
    old_incoming = memory.ca3.incoming[old_post]
    for index, item in enumerate(old_incoming):
        if item is synapse:
            del old_incoming[index]
            break
    else:
        raise RuntimeError("Synapse is missing from its CA3 incoming index")
    synapse.post = new_post
    memory.ca3.incoming[new_post].append(synapse)


def _swap_count(memory: MultiModalMemory) -> int:
    return int(sum(
        1 for feature in range(memory.graph_enc.TOTAL)
        for synapse in memory.ca3.input_synapses.get(f"ec_graph:{feature}", ())
        if 0 <= int(synapse.post) < memory.ca3.n_e and float(synapse.w) > 0.0
    ))


def _search_and_rewire(
    memory: MultiModalMemory,
    rows: Sequence[Mapping[str, Any]],
    cue_matrix: np.ndarray,
    assemblies: Sequence[set[int]],
    *,
    strategy: str,
    candidate_budget: int,
    buffer_size: int,
    margin_threshold: float,
    seed: int,
    device: str,
    target_indices: Sequence[int] | None = None,
) -> list[dict[str, Any]]:
    rng = np.random.RandomState(seed)
    assembly_vectors = _assembly_matrix(assemblies, memory.ca3.n_e)
    audit_rows: list[dict[str, Any]] = []
    indices = range(len(rows)) if target_indices is None else target_indices
    for target_index in indices:
        search_started = time.perf_counter()
        row = rows[target_index]
        before_connectivity = _graph_connectivity(memory)
        before_scores = _direct_scores(cue_matrix, before_connectivity, assembly_vectors, device)
        initial_margin = _margin(before_scores[target_index], target_index)
        reached, target_size, reach_fraction = _direct_reach(cue_matrix[target_index], before_connectivity, assemblies[target_index])
        candidate_proposals: list[dict[str, Any]] = []
        buffer_queries_scored = 0
        target_proposals_scored = 0
        selected: dict[str, Any] | None = None
        selected_margin: float | None = None
        preserved = True
        reason = "margin_above_threshold"

        if initial_margin <= margin_threshold:
            reason = "no_valid_candidate"
            candidate_proposals = _candidate_swaps(
                memory, cue_matrix[target_index], assemblies[target_index], candidate_budget, rng
            )
            if strategy == "random" and candidate_proposals:
                selected = candidate_proposals[int(rng.randint(0, len(candidate_proposals)))]
                reason = "random_candidate_selected"
            elif strategy == "targeted" and candidate_proposals:
                previous = list(range(max(0, target_index - buffer_size), target_index))
                previous_winners = {
                    index: _winner_set(before_scores[index]) for index in previous
                }
                cue_indices = [target_index, *previous]
                target_proposals_scored = len(candidate_proposals)
                buffer_queries_scored = len(previous) * len(candidate_proposals)
                proposal_weights = []
                for proposal in candidate_proposals:
                    candidate = before_connectivity.copy()
                    feature = int(proposal["feature"])
                    candidate[feature, int(proposal["old_post"])] -= float(proposal["weight"])
                    candidate[feature, int(proposal["new_post"])] += float(proposal["weight"])
                    proposal_weights.append(candidate)
                if device.startswith("cuda"):
                    proposal_tensor = torch.as_tensor(np.stack(proposal_weights), dtype=torch.float32, device=device)
                    cue_tensor = torch.as_tensor(cue_matrix[cue_indices], dtype=torch.float32, device=device)
                    assembly_tensor = torch.as_tensor(assembly_vectors, dtype=torch.float32, device=device)
                    cell_input = torch.einsum("qf,kfn->kqn", cue_tensor, proposal_tensor)
                    candidate_numerator = torch.einsum("kqn,nc->kqc", cell_input, assembly_tensor)
                    denom = torch.linalg.vector_norm(cell_input, dim=2, keepdim=True) * torch.linalg.vector_norm(assembly_tensor, dim=0)[None, None, :]
                    candidate_score_batch = torch.where(denom > 1e-12, candidate_numerator / torch.clamp(denom, min=1e-12), torch.zeros_like(candidate_numerator)).detach().cpu().numpy()
                else:
                    candidate_score_batch = np.stack([
                        _direct_scores(cue_matrix[cue_indices], candidate, assembly_vectors, "cpu")
                        for candidate in proposal_weights
                    ])
                valid: list[tuple[float, int, bool]] = []
                for proposal_index, proposal_scores in enumerate(candidate_score_batch):
                    candidate_margin = _margin(proposal_scores[0], target_index)
                    buffer_preserved = all(
                        _winner_set(proposal_scores[buffer_index + 1]) == previous_winners[query_index]
                        for buffer_index, query_index in enumerate(previous)
                    )
                    if buffer_preserved and candidate_margin > initial_margin + 1e-12:
                        valid.append((candidate_margin, proposal_index, buffer_preserved))
                if valid:
                    candidate_margin, candidate_index, preserved = max(valid, key=lambda item: (item[0], -item[1]))
                    selected = candidate_proposals[candidate_index]
                    selected_margin = float(candidate_margin)
                    reason = "best_margin_with_buffer_preserved"
                else:
                    reason = "no_improving_buffer_safe_candidate"

        before_edges = _swap_count(memory)
        if selected is not None:
            _apply_swap(memory, selected)
        after_edges = _swap_count(memory)
        if before_edges != after_edges:
            raise RuntimeError(f"Connection count changed during swap: {before_edges} -> {after_edges}")
        final_connectivity = _graph_connectivity(memory)
        final_scores = _direct_scores(
            cue_matrix[target_index:target_index + 1], final_connectivity,
            assembly_vectors, device,
        )[0]
        final_margin = _margin(final_scores, target_index)
        audit_rows.append({
            "episode_id": str(row["episode_id"]),
            "strategy": strategy,
            "initial_direct_margin": float(initial_margin),
            "final_direct_margin": float(final_margin),
            "selected_candidate_predicted_margin": (
                float(selected_margin) if selected_margin is not None else None
            ),
            "direct_reach_before": int(reached),
            "target_assembly_size": int(target_size),
            "direct_reach_fraction_before": float(reach_fraction),
            "triggered": bool(initial_margin <= margin_threshold),
            "candidate_budget": int(candidate_budget),
            "candidate_proposals_generated": int(len(candidate_proposals)),
            "candidate_proposals_scored": int(target_proposals_scored),
            "buffer_cues_scored": int(buffer_queries_scored),
            "selected": bool(selected is not None),
            "selected_connection": (
                {key: selected[key] for key in ("feature", "old_post", "new_post", "weight")}
                if selected is not None else None
            ),
            "buffer_size": int(min(buffer_size, target_index)) if strategy == "targeted" else 0,
            "buffer_winners_preserved": bool(preserved),
            "reason": reason,
            "graph_connection_count_before": int(before_edges),
            "graph_connection_count_after": int(after_edges),
            "online_search_wall_seconds": float(time.perf_counter() - search_started),
        })
    return audit_rows


def _encoder_ranks(memory: MultiModalMemory, rows: Sequence[Mapping[str, Any]], cue_matrix: np.ndarray) -> list[dict[str, Any]]:
    norms = np.linalg.norm(cue_matrix, axis=1, keepdims=True)
    candidates = cue_matrix / np.maximum(np.linalg.norm(cue_matrix, axis=1, keepdims=True), 1e-12)
    scores = (cue_matrix / np.maximum(norms, 1e-12)) @ candidates.T
    ranks = []
    for index, row in enumerate(rows):
        rank = _rank_metrics(scores[index], index)
        ranks.append({"episode_id": str(row["episode_id"]), "graph_encoder_rank": rank["rank"], "graph_encoder_expected_recall_at_1": rank["expected_recall_at_1"]})
    return ranks


def _retrieve_metrics(
    memory: MultiModalMemory,
    rows: Sequence[Mapping[str, Any]],
    cue_matrix: np.ndarray,
    candidate_assemblies: Sequence[set[int]],
    direct_assemblies: Sequence[set[int]],
    connectivity: np.ndarray,
    *,
    seed: int,
    condition: str,
) -> list[dict[str, Any]]:
    rows_out = []
    for target_index, row in enumerate(rows):
        started = time.perf_counter()
        retrieved = memory.retrieve(graph_cue=tuple(row["graph_edge"]), duration=30.0, use_dg=False)
        active = set(int(neuron) for neuron in retrieved.get("ca3_active", set()))
        scores = np.asarray([
            memory._jaccard(active, assembly) for assembly in candidate_assemblies
        ], dtype=np.float64)
        rank = _rank_metrics(scores, target_index, silent=not bool(active))
        target_margin = _margin(scores, target_index)
        direct_count, direct_size, direct_fraction = _direct_reach(
            cue_matrix[target_index], connectivity, direct_assemblies[target_index]
        )
        direct_scores = _direct_scores(cue_matrix[target_index:target_index + 1], connectivity,
                                       _assembly_matrix(direct_assemblies, memory.ca3.n_e), "cpu")[0]
        direct_rank = _rank_metrics(direct_scores, target_index)
        rows_out.append({
            "seed": int(seed),
            "condition": condition,
            "episode_id": str(row["episode_id"]),
            "target_index": int(target_index),
            "candidate_count": int(len(candidate_assemblies)),
            "graph_encoder_rank": 1,
            "graph_encoder_expected_recall_at_1": 1.0,
            "direct_access_rank": int(direct_rank["rank"]),
            "direct_access_expected_recall_at_1": float(direct_rank["expected_recall_at_1"]),
            "ca3_rank": int(rank["rank"]),
            "ca3_expected_recall_at_1": float(rank["expected_recall_at_1"]),
            "ca3_expected_rank": float(rank["expected_rank"]),
            "ca3_target_margin": float(target_margin),
            "direct_access_target_margin": float(_margin(direct_scores, target_index)),
            "directly_reached_target_cells": int(direct_count),
            "target_assembly_size": int(direct_size),
            "direct_reach_fraction": float(direct_fraction),
            "ca3_active_cell_count": int(len(active)),
            "target_assembly_candidate_size": int(len(candidate_assemblies[target_index])),
            "top_tie": bool(rank["top_tie"]),
            "silent": not bool(active),
            "query_latency_ms": float((time.perf_counter() - started) * 1000.0),
        })
    return rows_out


def _mean_metrics(rows: Sequence[Mapping[str, Any]], metric: str) -> float:
    values = [float(row[metric]) for row in rows]
    return float(np.mean(values)) if values else 0.0


def _summarize(rows: Sequence[Mapping[str, Any]], stream_count: int) -> dict[str, Any]:
    result: dict[str, Any] = {}
    metrics = (
        "graph_encoder_expected_recall_at_1",
        "direct_access_expected_recall_at_1",
        "ca3_expected_recall_at_1",
        "ca3_expected_rank",
        "ca3_target_margin",
        "direct_access_target_margin",
        "direct_reach_fraction",
        "query_latency_ms",
    )
    for condition in CONDITIONS:
        condition_rows = [row for row in rows if row["condition"] == condition]
        condition_result: dict[str, Any] = {"query_count": len(condition_rows)}
        for metric_index, metric in enumerate(metrics):
            by_stream = [
                float(np.mean([float(row[metric]) for row in condition_rows if int(row["seed"]) == seed]))
                for seed in sorted({int(row["seed"]) for row in condition_rows})
            ]
            values = [float(row[metric]) for row in condition_rows]
            condition_result[metric] = {
                "mean": float(np.mean(values)) if values else 0.0,
                "stream_mean_std": float(np.std(by_stream, ddof=1)) if len(by_stream) > 1 else 0.0,
                "stream_bootstrap_ci95": _bootstrap_ci(by_stream, 81_301 + metric_index * 17 + CONDITIONS.index(condition)),
                "stream_means": by_stream,
            }
        condition_result["p95_query_latency_ms"] = float(np.percentile([float(row["query_latency_ms"]) for row in condition_rows], 95)) if condition_rows else 0.0
        result[condition] = condition_result
    result["stream_count"] = int(stream_count)
    paired: dict[str, Any] = {}
    for condition_index, condition in enumerate(CONDITIONS[1:]):
        paired[condition] = {}
        for metric_index, metric in enumerate((
            "ca3_expected_recall_at_1",
            "direct_access_expected_recall_at_1",
            "ca3_target_margin",
            "direct_reach_fraction",
        )):
            deltas = []
            for seed in sorted({int(row["seed"]) for row in rows}):
                treated = [float(row[metric]) for row in rows if row["condition"] == condition and int(row["seed"]) == seed]
                baseline = [float(row[metric]) for row in rows if row["condition"] == "current_replay" and int(row["seed"]) == seed]
                if treated and baseline:
                    deltas.append(float(np.mean(treated) - np.mean(baseline)))
            paired[condition][metric] = {
                "reference_condition": "current_replay",
                "mean_paired_stream_difference": float(np.mean(deltas)) if deltas else 0.0,
                "stream_bootstrap_ci95": _bootstrap_ci(
                    deltas, 92_117 + condition_index * 29 + metric_index
                ),
                "stream_differences": deltas,
            }
    result["paired_differences_vs_current_replay"] = paired
    return result


def _plot(path: Path, summary: Mapping[str, Any]) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:  # pragma: no cover - plotting is optional for minimal installs
        return
    labels = ("Replay", "Top 16", "Random swaps", "Targeted swaps")
    conditions = list(CONDITIONS)
    figure, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    specs = (
        ("ca3_expected_recall_at_1", "CA3 Recall@1"),
        ("direct_reach_fraction", "Direct target-cell reach"),
        ("ca3_target_margin", "CA3 target margin"),
    )
    for axis, (metric, title) in zip(axes, specs):
        means = [float(summary[condition][metric]["mean"]) for condition in conditions]
        lows, highs = [], []
        for condition in conditions:
            ci = summary[condition][metric]["stream_bootstrap_ci95"]
            mean = float(summary[condition][metric]["mean"])
            lows.append(max(0.0, mean - float(ci[0])) if ci else 0.0)
            highs.append(max(0.0, float(ci[1]) - mean) if ci else 0.0)
        axis.bar(np.arange(len(conditions)), means, color=("#5077aa", "#bc813d", "#668d73", "#a6504d"))
        axis.errorbar(np.arange(len(conditions)), means, yerr=np.asarray([lows, highs]), fmt="none", ecolor="#222222", capsize=3)
        axis.set_xticks(np.arange(len(conditions)), labels, rotation=24, ha="right")
        axis.set_title(title)
        axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def _run_stream(
    seed: int,
    *,
    episode_count: int,
    candidate_budget: int,
    buffer_size: int,
    margin_threshold: float,
    device: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    rows = _make_stream(seed, episode_count)
    memory = _new_memory(seed, replay=True)
    random_memory = _new_memory(seed, replay=True)
    targeted_memory = _new_memory(seed, replay=True)
    random_audit: list[dict[str, Any]] = []
    targeted_audit: list[dict[str, Any]] = []
    write_seconds_by_arm = {"current_replay": 0.0, "random_swaps": 0.0, "targeted_swaps": 0.0}
    started = time.perf_counter()
    for index, row in enumerate(rows):
        for arm_name, arm_memory in (
            ("current_replay", memory),
            ("random_swaps", random_memory),
            ("targeted_swaps", targeted_memory),
        ):
            write_started = time.perf_counter()
            arm_memory.encode_episode(
                dict(row["sql_row"]), tuple(row["graph_edge"]), text=None,
                episode_time=float(index), consolidate=False, train_ca1=False,
            )
            write_seconds_by_arm[arm_name] += float(time.perf_counter() - write_started)
        prefix_rows = rows[:index + 1]
        prefix_cues = _cue_feature_matrix(memory, prefix_rows)
        random_assemblies_now = [set(record.ca3_assembly) for record in random_memory.episode_records]
        targeted_assemblies_now = [set(record.ca3_assembly) for record in targeted_memory.episode_records]
        random_audit.extend(_search_and_rewire(
            random_memory, prefix_rows, prefix_cues, random_assemblies_now,
            strategy="random", candidate_budget=candidate_budget,
            buffer_size=buffer_size, margin_threshold=margin_threshold,
            seed=seed * 7919 + 101 + index, device=device,
            target_indices=(index,),
        ))
        targeted_audit.extend(_search_and_rewire(
            targeted_memory, prefix_rows, prefix_cues, targeted_assemblies_now,
            strategy="targeted", candidate_budget=candidate_budget,
            buffer_size=buffer_size, margin_threshold=margin_threshold,
            seed=seed * 7919 + 211 + index, device=device,
            target_indices=(index,),
        ))
    encoding_seconds = float(time.perf_counter() - started)
    full_assemblies = [set(record.ca3_assembly) for record in memory.episode_records]
    cue_matrix = _cue_feature_matrix(memory, rows)
    encoder_rows = _encoder_ranks(memory, rows, cue_matrix)
    top16_assemblies = [
        _assembly_top_k(memory, assembly, index, 16)
        for index, assembly in enumerate(full_assemblies)
    ]
    random_full_assemblies = [set(record.ca3_assembly) for record in random_memory.episode_records]
    targeted_full_assemblies = [set(record.ca3_assembly) for record in targeted_memory.episode_records]
    base_connection_count = _swap_count(memory)

    arm_specs = (
        ("current_replay", memory, full_assemblies, full_assemblies),
        ("assembly_16", memory, top16_assemblies, full_assemblies),
        ("random_swaps", random_memory, random_full_assemblies, random_full_assemblies),
        ("targeted_swaps", targeted_memory, targeted_full_assemblies, targeted_full_assemblies),
    )
    query_rows: list[dict[str, Any]] = []
    arm_timing: dict[str, float] = {}
    for condition, arm_memory, scored_assemblies, direct_assemblies in arm_specs:
        arm_started = time.perf_counter()
        connectivity = _graph_connectivity(arm_memory)
        arm_rows = _retrieve_metrics(
            arm_memory, rows, cue_matrix, scored_assemblies, direct_assemblies,
            connectivity, seed=seed, condition=condition,
        )
        query_rows.extend(arm_rows)
        arm_timing[condition] = float(time.perf_counter() - arm_started)
    for row in query_rows:
        encoder = encoder_rows[int(row["target_index"])]
        row["graph_encoder_rank"] = int(encoder["graph_encoder_rank"])
        row["graph_encoder_expected_recall_at_1"] = float(encoder["graph_encoder_expected_recall_at_1"])

    adaptation_rows = [
        {"seed": int(seed), **row} for row in [*random_audit, *targeted_audit]
    ]
    metadata = {
        "seed": int(seed),
        "episode_count": int(episode_count),
        "stream_write_and_online_adaptation_wall_seconds": encoding_seconds,
        "write_wall_seconds_by_arm": write_seconds_by_arm,
        "online_search_wall_seconds_by_arm": {
            "random_swaps": float(sum(float(row["online_search_wall_seconds"]) for row in random_audit)),
            "targeted_swaps": float(sum(float(row["online_search_wall_seconds"]) for row in targeted_audit)),
        },
        "query_wall_seconds_by_condition": arm_timing,
        "graph_connection_count_before_swaps": int(base_connection_count),
        "graph_connection_count_after_random_swaps": int(_swap_count(random_memory)),
        "graph_connection_count_after_targeted_swaps": int(_swap_count(targeted_memory)),
        "existing_masked_replay_presentations": int(memory.masked_cue_replay_presentations),
        "existing_masked_replay_synaptic_updates": int(memory.masked_cue_replay_synaptic_updates),
        "random_swap_count": int(sum(bool(row["selected"]) for row in random_audit)),
        "targeted_swap_count": int(sum(bool(row["selected"]) for row in targeted_audit)),
        "random_candidate_proposals_generated": int(sum(int(row["candidate_proposals_generated"]) for row in random_audit)),
        "targeted_candidate_proposals_scored": int(sum(int(row["candidate_proposals_scored"]) for row in targeted_audit)),
        "targeted_buffer_cues_scored": int(sum(int(row["buffer_cues_scored"]) for row in targeted_audit)),
        "targeted_buffer_preservation_checks_passed": bool(all(
            row["buffer_winners_preserved"] for row in targeted_audit if row["selected"]
        )),
    }
    return query_rows, adaptation_rows, metadata


def _run_stream_job(job: tuple[int, int, int, int, float, str]) -> tuple[int, tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]]:
    seed, episode_count, candidate_budget, buffer_size, margin_threshold, device = job
    return seed, _run_stream(
        seed,
        episode_count=episode_count,
        candidate_budget=candidate_budget,
        buffer_size=buffer_size,
        margin_threshold=margin_threshold,
        device=device,
    )


def _render_markdown(summary: Mapping[str, Any], metadata: Sequence[Mapping[str, Any]], config: Mapping[str, Any], run_id: str) -> str:
    lines = [
        "# Fixed-budget associative-memory rewiring study",
        "",
        f"Run ID: `{run_id}`",
        "",
        "This is the first synthetic mechanism study. Each stream contains unique graph edges and randomized SQL payloads. The full SQL+graph episode is written once; retrieval uses graph-only cues and ranks the stored CA3 assemblies.",
        "",
        f"Protocol: {config['stream_count']} streams × {config['episodes']} episodes; up to {config['candidate_swaps']} possible swaps per failed cue; {config['buffer_size']} older partial cues protected by the targeted rule.",
        f"Swap failure threshold: direct-access target margin ≤ `{config['margin_threshold']}`. Candidate choice uses a cosine score between cue-driven EC→CA3 input and each stored assembly. Final recall is measured from spiking CA3 activity.",
        "",
        "## Results",
        "",
        "| Condition | Graph encoder Recall@1 | Direct access Recall@1 | CA3 Recall@1 | CA3 margin | Direct reach | P95 query ms |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    short = {
        "current_replay": "Current graph replay",
        "assembly_16": "Top 16 assembly cells",
        "random_swaps": "Random swaps",
        "targeted_swaps": "Targeted swaps",
    }
    for condition in CONDITIONS:
        row = summary[condition]
        lines.append(
            f"| {short[condition]} | {row['graph_encoder_expected_recall_at_1']['mean']:.3f} | "
            f"{row['direct_access_expected_recall_at_1']['mean']:.3f} | "
            f"{row['ca3_expected_recall_at_1']['mean']:.3f} | "
            f"{row['ca3_target_margin']['mean']:.4f} | "
            f"{row['direct_reach_fraction']['mean']:.3f} | {row['p95_query_latency_ms']:.2f} |"
        )
    lines.extend([
        "",
        "The confidence intervals below resample the independent streams, not individual queries:",
        "",
        "| Condition | CA3 Recall@1 across-stream 95% bootstrap CI |",
        "|---|---|",
    ])
    for condition in CONDITIONS:
        ci = summary[condition]["ca3_expected_recall_at_1"]["stream_bootstrap_ci95"]
        lines.append(f"| {short[condition]} | `{ci}` |")
    lines.extend([
        "",
        "Paired stream differences from the current replay arm:",
        "",
        "| Condition | Metric | Mean paired difference | Across-stream 95% bootstrap CI |",
        "|---|---|---:|---|",
    ])
    for condition in CONDITIONS[1:]:
        for metric in ("ca3_expected_recall_at_1", "direct_access_expected_recall_at_1", "ca3_target_margin", "direct_reach_fraction"):
            comparison = summary["paired_differences_vs_current_replay"][condition][metric]
            lines.append(
                f"| {short[condition]} | `{metric}` | "
                f"{comparison['mean_paired_stream_difference']:.4f} | "
                f"`{comparison['stream_bootstrap_ci95']}` |"
            )
    best_condition = max(
        CONDITIONS,
        key=lambda condition: float(summary[condition]["ca3_expected_recall_at_1"]["mean"]),
    )
    lines.extend([
        "",
        f"The mechanism-stage gate is 0.80 mean CA3 Recall@1 on these unique cues. Best condition: `{short[best_condition]}` at `{summary[best_condition]['ca3_expected_recall_at_1']['mean']:.3f}` ({'met' if summary[best_condition]['ca3_expected_recall_at_1']['mean'] >= 0.80 else 'not met'}).",
        "",
        "## Intervention cost and checks",
        "",
        "| Stream | Random swaps | Targeted swaps | Candidate scores | Buffer cue scores | Search seconds | Buffer preserved |",
        "|---:|---:|---:|---:|---:|---:|---|",
    ])
    for row in metadata:
        lines.append(
            f"| {row['seed']} | {row['random_swap_count']} | {row['targeted_swap_count']} | "
            f"{row['targeted_candidate_proposals_scored']} | {row['targeted_buffer_cues_scored']} | "
            f"{row['online_search_wall_seconds_by_arm']['targeted_swaps']:.3f} | "
            f"{row['targeted_buffer_preservation_checks_passed']} |"
        )
    lines.extend([
        "",
        "## Interpretation boundary",
        "",
        "All conditions use identical initialization and episode order, with existing graph-only replay during each write. The 16-cell condition changes only the candidate assemblies; random and targeted rewiring evolve in separate memory instances and each makes at most one topology swap per failed cue. These generated development streams test the mechanism and implementation. They do not establish a publication result or external generalization. The direct-access score guides swaps; the final CA3 score includes recurrent dynamics. Review `adaptations.jsonl` for per-cue candidate counts, selected connections, margins, and buffer checks.",
        "",
        "The existing spiking simulator uses NumPy/Python. CUDA accelerates the batched fixed-budget proposal scoring only; reported CA3 retrieval queries run on CPU.",
    ])
    return "\n".join(lines) + "\n"


def run(args: argparse.Namespace) -> Path:
    device = _resolve_device(args.device)
    if args.streams < 2:
        raise ValueError("At least two independent streams are required for across-stream intervals")
    if not 1 <= args.episodes <= 32:
        raise ValueError("--episodes must be between 1 and 32 for the four-person/four-organization generator")
    if args.candidate_swaps < 1 or args.buffer_size < 0:
        raise ValueError("candidate swap budget must be positive and buffer size non-negative")
    if args.workers < 1:
        raise ValueError("--workers must be positive")
    if args.workers > 1 and device.startswith("cuda"):
        raise ValueError("Use --workers 1 with a CUDA device; CUDA stream parallelism is not enabled")
    run_id = _utc_run_id()
    output_dir = args.output_dir or (args.output_root / run_id)
    output_dir.mkdir(parents=True, exist_ok=False)
    config = {
        "study": "first fixed-budget associative-memory rewiring mechanism study",
        "stream_count": int(args.streams),
        "stream_worker_count": int(min(args.workers, args.streams)),
        "episodes": int(args.episodes),
        "candidate_swaps": int(args.candidate_swaps),
        "buffer_size": int(args.buffer_size),
        "margin_threshold": float(args.margin_threshold),
        "seed_start": int(args.seed_start),
        "device": device,
        "ca3_query_device": "cpu",
        "conditions": list(CONDITIONS),
        "matched_state_protocol": "identical initialization and episode order; each arm receives graph-only replay at every write; rewiring arms evolve separate memory instances",
        "query_candidates": int(args.episodes),
        "random_rule": "on a non-positive direct-access margin, choose one uniformly from up to K valid connection swaps",
        "targeted_rule": "on a non-positive direct-access margin, score up to K connection swaps and keep the one with the largest positive margin increase that preserves the winners of the most recent B older cues",
        "swap_budget_counts_candidates": True,
        "connection_count_must_remain_fixed": True,
        "swap_modifies": "one active ec_graph input synapse target; weight and delay are preserved",
        "primary_endpoint": "tie-aware CA3 Recall@1 after all online rewiring decisions",
    }
    _write_json(output_dir / "config.json", config)
    completed: dict[int, tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]] = {}

    def record_completion(seed: int, result: tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]) -> None:
        completed[int(seed)] = result
        completed_seeds = sorted(completed)
        all_queries = [row for item_seed in completed_seeds for row in completed[item_seed][0]]
        all_adaptations = [row for item_seed in completed_seeds for row in completed[item_seed][1]]
        stream_metadata = [completed[item_seed][2] for item_seed in completed_seeds]
        _write_jsonl(output_dir / "per_query.jsonl", all_queries)
        _write_jsonl(output_dir / "adaptations.jsonl", all_adaptations)
        _write_json(output_dir / "progress.json", {
            "completed_streams": len(completed),
            "requested_streams": int(args.streams),
            "completed_seeds": completed_seeds,
            "last_completed_seed": int(seed),
            "stream_metadata": stream_metadata,
        })
        metadata = result[2]
        print(
            f"stream {len(completed)}/{args.streams} seed={seed} "
            f"targeted_swaps={metadata['targeted_swap_count']} "
            f"queries={len(result[0])}",
            flush=True,
        )

    jobs = [
        (int(args.seed_start + offset), int(args.episodes), int(args.candidate_swaps),
         int(args.buffer_size), float(args.margin_threshold), device)
        for offset in range(args.streams)
    ]
    if args.workers == 1:
        for job in jobs:
            seed, result = _run_stream_job(job)
            record_completion(seed, result)
    else:
        with ProcessPoolExecutor(max_workers=min(args.workers, args.streams)) as executor:
            futures = {executor.submit(_run_stream_job, job): job[0] for job in jobs}
            for future in as_completed(futures):
                seed, result = future.result()
                record_completion(seed, result)

    stream_metadata = [completed[seed][2] for seed in sorted(completed)]
    all_queries = [row for seed in sorted(completed) for row in completed[seed][0]]
    all_adaptations = [row for seed in sorted(completed) for row in completed[seed][1]]

    summary = _summarize(all_queries, args.streams)
    best_condition = max(
        CONDITIONS,
        key=lambda condition: float(summary[condition]["ca3_expected_recall_at_1"]["mean"]),
    )
    development_gate = {
        "endpoint": "mean tie-aware CA3 Recall@1 on unique graph cues",
        "threshold": 0.80,
        "best_condition": best_condition,
        "best_mean": float(summary[best_condition]["ca3_expected_recall_at_1"]["mean"]),
        "met": bool(summary[best_condition]["ca3_expected_recall_at_1"]["mean"] >= 0.80),
    }
    metadata_summary = {
        "streams": stream_metadata,
        "mean_targeted_swaps_per_stream": float(np.mean([row["targeted_swap_count"] for row in stream_metadata])),
        "mean_random_swaps_per_stream": float(np.mean([row["random_swap_count"] for row in stream_metadata])),
        "all_connection_counts_fixed": bool(all(
            row["graph_connection_count_before_swaps"] == row["graph_connection_count_after_random_swaps"] == row["graph_connection_count_after_targeted_swaps"]
            for row in stream_metadata
        )),
        "all_selected_targeted_swaps_preserved_buffer": bool(all(
            row["targeted_buffer_preservation_checks_passed"] for row in stream_metadata
        )),
    }
    _write_json(output_dir / "summary.json", {
        "run_id": run_id,
        "config": config,
        "conditions": summary,
        "development_gate": development_gate,
        "intervention_summary": metadata_summary,
    })
    _write_jsonl(output_dir / "per_query.jsonl", all_queries)
    _write_jsonl(output_dir / "adaptations.jsonl", all_adaptations)
    _plot(output_dir / "study_summary.png", summary)
    (output_dir / "summary.md").write_text(
        _render_markdown(summary, stream_metadata, config, run_id), encoding="utf-8"
    )
    environment = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "torch": getattr(torch, "__version__", None) if torch is not None else None,
        "cuda_available": bool(torch is not None and torch.cuda.is_available()),
        "cuda_device_count": int(torch.cuda.device_count()) if torch is not None and torch.cuda.is_available() else 0,
        "selected_device": device,
        "selected_device_name": (
            torch.cuda.get_device_name(torch.device(device))
            if device.startswith("cuda") and torch is not None else "CPU"
        ),
        "platform": platform.platform(),
        "random_seed_start": int(args.seed_start),
    }
    _write_json(output_dir / "manifest.json", {
        "run_id": run_id,
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source_sha256": {
            str(Path(__file__).resolve().relative_to(ROOT)): _sha256(Path(__file__).resolve()),
            "spiking_multimodal_memory.py": _sha256(ROOT / "spiking_multimodal_memory.py"),
        },
        "environment": environment,
        "outputs": ["config.json", "progress.json", "summary.json", "summary.md", "per_query.jsonl", "adaptations.jsonl", "study_summary.png"],
    })
    print(f"saved {output_dir}", flush=True)
    return output_dir


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--streams", type=int, default=8, help="number of independent development streams")
    parser.add_argument("--episodes", type=int, default=32, help="episodes per stream (maximum 32)")
    parser.add_argument("--candidate-swaps", type=int, default=8, help="fixed candidate proposal budget per failed cue")
    parser.add_argument("--buffer-size", type=int, default=16, help="older graph-only cues protected during targeted selection")
    parser.add_argument("--margin-threshold", type=float, default=0.0, help="run the swap search when direct-access target margin is at or below this value")
    parser.add_argument("--seed-start", type=int, default=101, help="first independent stream seed")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "cuda:0", "cuda:1"), default="auto", help="device for batched proposal scoring")
    parser.add_argument("--workers", type=int, default=1, help="independent CPU stream workers; keep at 1 for CUDA")
    kaggle_working = Path("/kaggle/working")
    default_output_root = (
        kaggle_working / "hopfield_rewiring_study"
        if kaggle_working.is_dir() and "/kaggle/input/" in str(ROOT)
        else ROOT / "outputs" / "hopfield_rewiring_study"
    )
    parser.add_argument("--output-root", type=Path, default=default_output_root)
    parser.add_argument("--output-dir", type=Path, default=None, help="write to this new, non-existing directory")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        output_dir = run(args)
    except Exception as exc:
        parser.error(str(exc))
        return 2
    print((output_dir / "summary.md").read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
