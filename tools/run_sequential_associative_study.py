#!/usr/bin/env python3
"""Run matched sequential-retention and capacity studies for sparse association.

This is a deliberately small, explicit memory model for the Stage 1/2 protocol
in ``roadmapcodex.md``. It has sparse fixed-degree feature-to-payload
connections, weight-only learning, random rewiring, buffer-protected targeted
rewiring, a static no-repair control, and a gradient-ranked sparse rewiring
control. Exact key-value and modern Hopfield readouts use the same patterns
and candidate pools.

The synthetic model is separate from the event-driven CA3 implementation. It
isolates the proposed fixed-connection rule at the 64–512 pair loads and makes
the candidate, old-memory, new-memory, and capacity measurements tractable.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
import math
import platform
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

try:
    import torch
except Exception:  # pragma: no cover - optional CPU-only environment
    torch = None

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

METHODS = (
    "key_value_nn",
    "modern_hopfield",
    "sparse_no_repair",
    "weight_only_replay",
    "random_swaps",
    "targeted_swaps",
    "gradient_rewiring",
)
NETWORK_METHODS = METHODS[2:]
FEATURE_DIM = 4096
OUTPUT_DIM = 512
KEY_SIZE = 16
BASE_WEIGHT = 0.075
WEIGHT_REPLAY_LR = 0.5


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")


def _bootstrap(values: Sequence[float], seed: int, samples: int = 20_000) -> list[float] | None:
    array = np.asarray(values, dtype=np.float64)
    if array.size < 2:
        return None
    rng = np.random.RandomState(seed)
    means = array[rng.randint(0, array.size, size=(samples, array.size))].mean(axis=1)
    return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]


def _query_patterns(
    seed: int,
    count: int,
    overlap_count: int,
    erased_count: int,
    *,
    feature_dim: int = FEATURE_DIM,
    key_size: int = KEY_SIZE,
) -> dict[str, Any]:
    if count < 4 or count % 2:
        raise ValueError("Episode count must be even and at least four")
    if not 0 <= overlap_count <= key_size:
        raise ValueError("overlap count must be in [0, key_size]")
    if not 0 <= erased_count < key_size:
        raise ValueError("erased count must be in [0, key_size)")
    rng = np.random.RandomState(int(seed) * 65_537 + count * 97 + overlap_count * 13 + erased_count)
    old_count = count // 2
    keys: list[tuple[int, ...]] = []
    seen: set[tuple[int, ...]] = set()
    for _ in range(old_count):
        while True:
            candidate = tuple(sorted(int(value) for value in rng.choice(feature_dim, key_size, replace=False)))
            if candidate not in seen:
                seen.add(candidate)
                keys.append(candidate)
                break
    partner_ids = [-1] * old_count
    for new_offset in range(old_count):
        old_index = int((new_offset * 37 + seed) % old_count)
        old_key = keys[old_index]
        shared = sorted(int(value) for value in rng.choice(old_key, overlap_count, replace=False)) if overlap_count else []
        old_set = set(old_key)
        fresh_pool = np.asarray([value for value in range(feature_dim) if value not in old_set], dtype=np.int32)
        while True:
            fresh = sorted(int(value) for value in rng.choice(fresh_pool, key_size - overlap_count, replace=False))
            candidate = tuple(sorted((*shared, *fresh)))
            if candidate not in seen:
                seen.add(candidate)
                break
        item_index = old_count + new_offset
        keys.append(candidate)
        partner_ids[old_index] = item_index
    payloads = [int(value) for value in rng.permutation(count)]
    keep_count = key_size - erased_count
    queries = []
    for item_index, key in enumerate(keys):
        retained = tuple(sorted(int(value) for value in rng.choice(key, keep_count, replace=False)))
        queries.append(retained)
    key_array = np.zeros((count, feature_dim), dtype=np.uint8)
    for item_index, key in enumerate(keys):
        key_array[item_index, list(key)] = 1
    query_array = np.zeros((count, feature_dim), dtype=np.uint8)
    for item_index, query in enumerate(queries):
        query_array[item_index, list(query)] = 1
    hasher = hashlib.sha256()
    hasher.update(key_array.tobytes())
    hasher.update(query_array.tobytes())
    hasher.update(np.asarray(payloads, dtype=np.int16).tobytes())
    return {
        "keys": key_array,
        "queries": query_array,
        "key_features": keys,
        "query_features": queries,
        "payloads": payloads,
        "partner_ids": partner_ids,
        "old_count": old_count,
        "data_sha256": hasher.hexdigest(),
    }


class SparseAssociativeStore:
    """Fixed fanout input-to-payload graph with nonnegative synaptic weights."""

    def __init__(self, feature_dim: int, output_dim: int, fanout: int, seed: int):
        if not 1 <= fanout <= output_dim:
            raise ValueError("fanout must be between 1 and output_dim")
        rng = np.random.RandomState(int(seed) * 8191 + fanout)
        self.feature_dim = int(feature_dim)
        self.output_dim = int(output_dim)
        self.fanout = int(fanout)
        self.mask = np.zeros((feature_dim, output_dim), dtype=bool)
        for feature in range(feature_dim):
            self.mask[feature, rng.choice(output_dim, fanout, replace=False)] = True
        self.weights = np.zeros((feature_dim, output_dim), dtype=np.float32)
        self.weights[self.mask] = rng.uniform(0.05, 0.10, size=int(self.mask.sum())).astype(np.float32)
        self.write_operations = 0
        self.weight_updates = 0
        self.connection_swaps = 0
        self.candidate_probes = 0
        self.buffer_query_scores = 0
        self.gradient_edge_scores = 0

    def copy(self) -> "SparseAssociativeStore":
        clone = object.__new__(SparseAssociativeStore)
        clone.feature_dim = self.feature_dim
        clone.output_dim = self.output_dim
        clone.fanout = self.fanout
        clone.mask = self.mask.copy()
        clone.weights = self.weights.copy()
        clone.write_operations = self.write_operations
        clone.weight_updates = self.weight_updates
        clone.connection_swaps = self.connection_swaps
        clone.candidate_probes = self.candidate_probes
        clone.buffer_query_scores = self.buffer_query_scores
        clone.gradient_edge_scores = self.gradient_edge_scores
        return clone

    def write(self, key_features: Sequence[int], payload: int) -> None:
        payload = int(payload)
        for feature in key_features:
            feature = int(feature)
            self.write_operations += 1
            if self.mask[feature, payload]:
                self.weights[feature, payload] += 1.0
                self.weight_updates += 1

    def score(self, query_features: Sequence[int]) -> np.ndarray:
        return self.weights[np.asarray(query_features, dtype=np.int32)].sum(axis=0)

    def connection_count(self) -> int:
        return int(np.count_nonzero(self.mask))

    def logical_storage_bytes(self) -> int:
        return int(self.feature_dim * self.fanout * (2 + 4))


def _candidate_values(scores: np.ndarray, candidate_payloads: Sequence[int]) -> np.ndarray:
    values = np.asarray(scores, dtype=np.float64)
    payloads = np.asarray(candidate_payloads, dtype=np.int64)
    if values.size == payloads.size:
        return values
    if values.ndim == 1 and values.size > payloads.size:
        return values[payloads]
    raise ValueError("scores cannot be matched to the candidate payload set")


def _margin(scores: np.ndarray, candidate_payloads: Sequence[int], target_payload: int) -> float:
    values = _candidate_values(scores, candidate_payloads)
    labels = np.asarray(candidate_payloads, dtype=np.int64)
    target_positions = np.flatnonzero(labels == int(target_payload))
    if target_positions.size == 0:
        raise ValueError("target payload is absent from candidate set")
    target_score = float(values[int(target_positions[0])])
    wrong = values[labels != int(target_payload)]
    return target_score - float(np.max(wrong)) if wrong.size else target_score


def _winner_set(scores: np.ndarray, labels: Sequence[int]) -> set[int]:
    values = _candidate_values(scores, labels)
    label_array = np.asarray(labels, dtype=np.int64)
    if not values.size:
        return set()
    best = float(values.max())
    return set(int(label_array[index]) for index in np.flatnonzero(np.isclose(values, best, rtol=0, atol=1e-9)))


def _rank(scores: Sequence[float], target_index: int, *, silent: bool = False) -> dict[str, Any]:
    values = np.asarray(scores, dtype=np.float64)
    if not values.size:
        return {"rank": 1, "expected_rank": 1.0, "recall_at_1": 0.0, "tie_count": 0, "silent": True}
    if silent:
        return {"rank": len(values) + 1, "expected_rank": float(len(values) + 1), "recall_at_1": 0.0, "tie_count": 0, "silent": True}
    target = float(values[int(target_index)])
    greater = int(np.count_nonzero(values > target + 1e-9))
    equal = int(np.count_nonzero(np.isclose(values, target, rtol=0, atol=1e-9)))
    top = np.isclose(target, float(values.max()), rtol=0, atol=1e-9)
    return {
        "rank": greater + 1,
        "expected_rank": float(greater + (equal + 1) / 2.0),
        "recall_at_1": float(1.0 / equal) if top else 0.0,
        "tie_count": int(equal if top else 0),
        "silent": False,
    }


def _online_replay(memory: SparseAssociativeStore, query: Sequence[int], target: int, wrong: int) -> int:
    updates = 0
    for feature in query:
        feature = int(feature)
        if memory.mask[feature, target]:
            memory.weights[feature, target] += WEIGHT_REPLAY_LR
            updates += 1
        if wrong >= 0 and memory.mask[feature, wrong]:
            updated = max(0.0, float(memory.weights[feature, wrong]) - WEIGHT_REPLAY_LR)
            if updated != float(memory.weights[feature, wrong]):
                memory.weights[feature, wrong] = updated
                updates += 1
    memory.weight_updates += updates
    return updates


def _eligible_swaps(memory: SparseAssociativeStore, query: Sequence[int], target: int) -> list[tuple[int, int, float]]:
    proposals = []
    for feature_value in query:
        feature = int(feature_value)
        if memory.mask[feature, target]:
            continue
        for old_payload in np.flatnonzero(memory.mask[feature]):
            old_payload = int(old_payload)
            if old_payload != int(target):
                proposals.append((feature, old_payload, float(memory.weights[feature, old_payload])))
    return proposals


def _apply_swap(memory: SparseAssociativeStore, proposal: tuple[int, int, float], target: int) -> None:
    feature, old_payload, weight = proposal
    if not memory.mask[feature, old_payload] or memory.mask[feature, target]:
        raise RuntimeError("Selected fixed-degree swap is no longer valid")
    memory.mask[feature, old_payload] = False
    memory.weights[feature, old_payload] = 0.0
    memory.mask[feature, target] = True
    memory.weights[feature, target] = float(weight)
    memory.connection_swaps += 1


def _try_random_swap(
    memory: SparseAssociativeStore,
    query: Sequence[int],
    target: int,
    candidate_payloads: Sequence[int],
    rng: np.random.RandomState,
    budget: int,
) -> dict[str, Any]:
    proposals = _eligible_swaps(memory, query, target)
    if not proposals:
        return {"generated": 0, "scored": 0, "selected": False, "margin_before": None, "margin_after": None}
    chosen = np.asarray(rng.choice(len(proposals), size=min(budget, len(proposals)), replace=False), dtype=int)
    proposed = [proposals[int(index)] for index in chosen]
    memory.candidate_probes += len(proposed)
    selected = proposed[int(rng.randint(0, len(proposed)))]
    before = _margin(memory.score(query), candidate_payloads, target)
    _apply_swap(memory, selected, target)
    after = _margin(memory.score(query), candidate_payloads, target)
    return {"generated": len(proposed), "scored": 0, "selected": True, "margin_before": before, "margin_after": after}


def _try_targeted_swap(
    memory: SparseAssociativeStore,
    query: Sequence[int],
    target: int,
    candidate_payloads: Sequence[int],
    buffer: Sequence[tuple[tuple[int, ...], int]],
    rng: np.random.RandomState,
    budget: int,
) -> dict[str, Any]:
    current_scores = memory.score(query)
    margin_before = _margin(current_scores, candidate_payloads, target)
    if margin_before > 0.0:
        return {"generated": 0, "scored": 0, "buffer_scores": 0, "selected": False, "margin_before": margin_before, "margin_after": margin_before}
    eligible = _eligible_swaps(memory, query, target)
    if not eligible:
        return {"generated": 0, "scored": 0, "buffer_scores": 0, "selected": False, "margin_before": margin_before, "margin_after": margin_before}
    indices = np.asarray(rng.choice(len(eligible), size=min(budget, len(eligible)), replace=False), dtype=int)
    proposals = [eligible[int(index)] for index in indices]
    memory.candidate_probes += len(proposals)
    memory.candidate_probes += 1
    old_winners = [_winner_set(memory.score(old_query), candidate_payloads) for old_query, _old_target in buffer]
    memory.buffer_query_scores += len(buffer) * len(proposals)
    best: tuple[float, int, tuple[int, int, float]] | None = None
    for proposal_index, proposal in enumerate(proposals):
        feature, old_payload, weight = proposal
        proposed_scores = current_scores.copy()
        proposed_scores[old_payload] -= weight
        proposed_scores[target] += weight
        proposed_margin = _margin(proposed_scores, candidate_payloads, target)
        preserves = True
        if proposed_margin > margin_before + 1e-12:
            for buffer_index, (old_query, _old_target) in enumerate(buffer):
                old_scores = memory.score(old_query)
                if feature in old_query:
                    old_scores[old_payload] -= weight
                    old_scores[target] += weight
                if _winner_set(old_scores, candidate_payloads) != old_winners[buffer_index]:
                    preserves = False
                    break
        else:
            preserves = False
        if preserves and (best is None or proposed_margin > best[0]):
            best = (proposed_margin, proposal_index, proposal)
    if best is None:
        return {"generated": len(proposals), "scored": len(proposals), "buffer_scores": len(buffer) * len(proposals), "selected": False, "margin_before": margin_before, "margin_after": margin_before}
    _apply_swap(memory, best[2], target)
    after = _margin(memory.score(query), candidate_payloads, target)
    return {"generated": len(proposals), "scored": len(proposals), "buffer_scores": len(buffer) * len(proposals), "selected": True, "margin_before": margin_before, "margin_after": after}


def _try_gradient_swap(
    memory: SparseAssociativeStore,
    query: Sequence[int],
    target: int,
    candidate_payloads: Sequence[int],
) -> dict[str, Any]:
    scores = memory.score(query)
    candidate = np.asarray(candidate_payloads, dtype=np.int64)
    logits = scores[candidate].astype(np.float64)
    logits -= logits.max(initial=0.0)
    probability = np.exp(np.clip(logits, -50.0, 50.0))
    probability /= max(float(probability.sum()), 1e-12)
    probability_by_payload = np.zeros(memory.output_dim, dtype=np.float64)
    probability_by_payload[candidate] = probability
    target_gradient = 1.0 - probability_by_payload[int(target)]
    eligible = _eligible_swaps(memory, query, target)
    memory.gradient_edge_scores += int(len(query) * memory.fanout)
    if not eligible:
        return {"generated": 0, "scored": 0, "selected": False, "margin_before": _margin(scores, candidate_payloads, target), "margin_after": _margin(scores, candidate_payloads, target)}
    # Cross-entropy gradient magnitude selects the edge to regrow toward the
    # target and the high-probability active edge to prune from the same input.
    ranked = []
    for feature, old_payload, weight in eligible:
        prune_gradient = float(probability_by_payload[old_payload])
        gradient_gain = target_gradient + prune_gradient * max(float(weight), 1e-6)
        ranked.append((gradient_gain, feature, old_payload, weight))
    _gradient, feature, old_payload, weight = max(ranked, key=lambda row: (row[0], row[3], -row[1], -row[2]))
    before = _margin(scores, candidate_payloads, target)
    _apply_swap(memory, (feature, old_payload, weight), target)
    after = _margin(memory.score(query), candidate_payloads, target)
    return {"generated": len(eligible), "scored": len(eligible), "selected": True, "margin_before": before, "margin_after": after}


def _make_networks(seed: int, fanout: int, feature_dim: int = FEATURE_DIM) -> dict[str, SparseAssociativeStore]:
    base = SparseAssociativeStore(feature_dim, OUTPUT_DIM, fanout, seed)
    return {method: base.copy() for method in NETWORK_METHODS}


def _cue_collision_count(query_features: Sequence[int], keys: np.ndarray, candidate_items: Sequence[int]) -> int:
    query = np.asarray(query_features, dtype=np.int32)
    if not query.size:
        return 0
    return int(np.count_nonzero(keys[np.asarray(candidate_items, dtype=np.int32)][:, query].sum(axis=1) == len(query)))


def _expected_metrics(scores: Sequence[float], target_index: int, *, silent: bool = False) -> dict[str, Any]:
    values = np.asarray(scores, dtype=np.float64)
    rank = _rank(values, target_index, silent=silent)
    wrong = np.delete(values, int(target_index))
    target_margin = float(values[target_index] - wrong.max()) if wrong.size else float(values[target_index])
    return {**rank, "target_margin": target_margin}


def _evaluate(
    *,
    method: str,
    network: SparseAssociativeStore | None,
    data: Mapping[str, Any],
    query_items: Sequence[int],
    candidate_items: Sequence[int],
    stage: str,
    condition: Mapping[str, Any],
    seed: int,
    beta: float,
    device: str,
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    keys = np.asarray(data["keys"], dtype=np.uint8)
    query_features = data["query_features"]
    payloads = np.asarray(data["payloads"], dtype=np.int64)
    candidates = np.asarray(candidate_items, dtype=np.int64)
    candidate_payloads = payloads[candidates]
    candidate_keys = keys[candidates] if method in {"key_value_nn", "modern_hopfield"} else None
    if method in NETWORK_METHODS and network is None:
        raise ValueError(f"Network state required for {method}")
    gpu_scores = None
    gpu_amortized_score_ms = 0.0
    if method in NETWORK_METHODS and device.startswith("cuda"):
        batch_started = time.perf_counter()
        query_dense = np.asarray(data["queries"][np.asarray(query_items, dtype=np.int64)], dtype=np.float32)
        query_tensor = torch.as_tensor(query_dense, device=device, dtype=torch.float32)
        weight_tensor = torch.as_tensor(network.weights, device=device, dtype=torch.float32)
        gpu_scores = (query_tensor @ weight_tensor).detach().cpu().numpy()[:, candidate_payloads]
        gpu_amortized_score_ms = (time.perf_counter() - batch_started) * 1000.0 / max(1, len(query_items))
    rows = []
    latencies = []
    for query_position, item_index in enumerate(query_items):
        started = time.perf_counter()
        if method in {"key_value_nn", "modern_hopfield"}:
            q = np.asarray(query_features[int(item_index)], dtype=np.int32)
            overlaps = candidate_keys[:, q].sum(axis=1).astype(np.float64)
            if method == "key_value_nn":
                values = overlaps
            else:
                logits = beta * overlaps / max(1, len(q))
                logits -= logits.max(initial=0.0)
                values = np.exp(np.clip(logits, -80.0, 80.0))
                values /= max(float(values.sum()), 1e-12)
        elif gpu_scores is not None:
            values = gpu_scores[query_position]
        else:
            values = network.score(query_features[int(item_index)])[candidate_payloads]
        target_position = int(np.flatnonzero(candidates == int(item_index))[0])
        silent = bool(method in NETWORK_METHODS and float(np.max(np.abs(values), initial=0.0)) <= 1e-12)
        metrics = _expected_metrics(values, target_position, silent=silent)
        query_latency = (time.perf_counter() - started) * 1000.0
        if gpu_scores is not None:
            query_latency += gpu_amortized_score_ms
        latencies.append(query_latency)
        query = query_features[int(item_index)]
        collision_count = _cue_collision_count(query, keys, candidates)
        rows.append({
            "stage": stage,
            "method": method,
            "seed": int(seed),
            "item_id": int(item_index),
            "target_payload": int(payloads[int(item_index)]),
            "candidate_count": int(len(candidates)),
            "query_feature_count": int(len(query)),
            "target_rank": int(metrics["rank"]),
            "expected_rank": float(metrics["expected_rank"]),
            "recall_at_1": float(metrics["recall_at_1"]),
            "target_margin": float(metrics["target_margin"]),
            "tie_count": int(metrics["tie_count"]),
            "silent": bool(metrics["silent"]),
            "cue_compatible_candidate_count": int(collision_count),
            "cue_ambiguous": bool(collision_count > 1),
            "query_latency_ms": float(latencies[-1]),
            "query_latency_measurement": "ranking plus amortized batch score time" if gpu_scores is not None else "query scoring and ranking",
            **{key: value for key, value in condition.items() if key in {"load", "overlap", "erasure", "fanout"}},
        })
    return rows, {"p95_query_latency_ms": float(np.percentile(latencies, 95)) if latencies else 0.0}


def _summarize_query_rows(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    keys = ("recall_at_1", "expected_rank", "target_margin", "cue_ambiguous", "silent", "query_latency_ms")
    result = {}
    for key in keys:
        vals = [float(row[key]) for row in rows]
        result[key] = float(np.mean(vals)) if vals else 0.0
    result["p95_query_latency_ms"] = float(np.percentile([float(row["query_latency_ms"]) for row in rows], 95)) if rows else 0.0
    return result


def _run_stream(
    *,
    seed: int,
    count: int,
    overlap_count: int,
    erased_count: int,
    fanout: int,
    candidate_budget: int,
    buffer_size: int,
    feature_dim: int = FEATURE_DIM,
    beta: float,
    device: str,
    stage: str,
    condition: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    data = _query_patterns(seed, count, overlap_count, erased_count, feature_dim=feature_dim)
    old_count = int(data["old_count"])
    networks = _make_networks(seed, fanout, feature_dim)
    timings = {method: {"write_seconds": 0.0, "repair_seconds": 0.0} for method in NETWORK_METHODS}
    for item_index in range(old_count):
        for method in NETWORK_METHODS:
            write_started = time.perf_counter()
            networks[method].write(data["key_features"][item_index], data["payloads"][item_index])
            timings[method]["write_seconds"] += time.perf_counter() - write_started
    old_items = list(range(old_count))
    all_old_payloads = [int(data["payloads"][index]) for index in old_items]
    query_rows: list[dict[str, Any]] = []
    metric_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for method in METHODS:
        arm_rows, _latency = _evaluate(
            method=method, network=networks.get(method), data=data,
            query_items=old_items, candidate_items=old_items,
            stage="old_before_new_writes", condition=condition,
            seed=seed, beta=beta, device=device,
        )
        query_rows.extend(arm_rows)
        metric_rows[f"{method}|old_before_old_pool"].extend(arm_rows)
    # The most recent old cue queries form the initial protected buffer.
    buffers: dict[str, list[tuple[tuple[int, ...], int]]] = {
        method: [
            (tuple(data["query_features"][index]), int(data["payloads"][index]))
            for index in old_items[-buffer_size:]
        ] if buffer_size else []
        for method in NETWORK_METHODS
    }
    adaptation: dict[str, list[dict[str, Any]]] = {method: [] for method in NETWORK_METHODS}
    rngs = {
        method: np.random.RandomState(seed * 9_973 + index * 101 + 31)
        for index, method in enumerate(NETWORK_METHODS)
    }
    for item_index in range(old_count, count):
        candidate_items = list(range(item_index + 1))
        candidate_payloads = [int(data["payloads"][index]) for index in candidate_items]
        query = data["query_features"][item_index]
        for method in NETWORK_METHODS:
            network = networks[method]
            write_started = time.perf_counter()
            network.write(data["key_features"][item_index], data["payloads"][item_index])
            timings[method]["write_seconds"] += time.perf_counter() - write_started
            scores = network.score(query)
            current_margin = _margin(scores, candidate_payloads, data["payloads"][item_index])
            details: dict[str, Any] = {
                "method": method,
                "seed": int(seed),
                "item_id": int(item_index),
                "margin_before_repair": float(current_margin),
                "triggered": bool(current_margin <= 0.0),
                "generated": 0,
                "scored": 0,
                "buffer_query_scores": 0,
                "selected": False,
                "margin_after_repair": float(current_margin),
            }
            if current_margin <= 0.0:
                repair_started = time.perf_counter()
                wrong_payloads = [payload for payload in candidate_payloads if payload != int(data["payloads"][item_index])]
                wrong = max(wrong_payloads, key=lambda payload: float(scores[payload])) if wrong_payloads else -1
                if method == "weight_only_replay":
                    updates = _online_replay(network, query, int(data["payloads"][item_index]), int(wrong))
                    after = _margin(network.score(query), candidate_payloads, data["payloads"][item_index])
                    details.update({"selected": updates > 0, "weight_updates": updates, "margin_after_repair": float(after)})
                elif method == "random_swaps":
                    result = _try_random_swap(
                        network, query, int(data["payloads"][item_index]),
                        candidate_payloads, rngs[method], candidate_budget,
                    )
                    details.update(result)
                elif method == "targeted_swaps":
                    result = _try_targeted_swap(
                        network, query, int(data["payloads"][item_index]),
                        candidate_payloads, buffers[method], rngs[method], candidate_budget,
                    )
                    details.update({
                        "generated": result["generated"], "scored": result["scored"],
                        "buffer_query_scores": result["buffer_scores"],
                        "selected": result["selected"],
                        "margin_before_repair": result["margin_before"],
                        "margin_after_repair": result["margin_after"],
                    })
                elif method == "gradient_rewiring":
                    details.update(_try_gradient_swap(network, query, int(data["payloads"][item_index]), candidate_payloads))
                    details["selected"] = bool(details.get("selected", False))
                timings[method]["repair_seconds"] += time.perf_counter() - repair_started
            adaptation[method].append(details)
            buffers[method].append((tuple(query), int(data["payloads"][item_index])))
            if len(buffers[method]) > buffer_size:
                buffers[method] = buffers[method][-buffer_size:] if buffer_size else []

    all_items = list(range(count))
    new_items = list(range(old_count, count))
    split_evaluations = (
        ("old_after_old_pool", old_items, old_items),
        ("old_after_all_pool", old_items, all_items),
        ("new_after_all_pool", new_items, all_items),
    )
    for method in METHODS:
        for stage_name, query_items, candidate_items in split_evaluations:
            arm_rows, _latency = _evaluate(
                method=method, network=networks.get(method), data=data,
                query_items=query_items, candidate_items=candidate_items,
                stage=stage_name, condition=condition,
                seed=seed, beta=beta, device=device,
            )
            query_rows.extend(arm_rows)
            metric_rows[f"{method}|{stage_name}"].extend(arm_rows)

    stream_summary = {
        "seed": int(seed),
        "count": int(count),
        "load": int(count),
        "overlap": float(overlap_count / KEY_SIZE),
        "erasure": float(erased_count / KEY_SIZE),
        "overlap_features": int(overlap_count),
        "erased_features": int(erased_count),
        "fanout": int(fanout),
        "feature_dim": int(feature_dim),
        "data_sha256": str(data["data_sha256"]),
        "methods": {},
        "repair": {},
    }
    for method in METHODS:
        method_metrics = {}
        for stage_name in ("old_before_old_pool", "old_after_old_pool", "old_after_all_pool", "new_after_all_pool"):
            method_metrics[stage_name] = _summarize_query_rows(metric_rows[f"{method}|{stage_name}"])
        method_metrics["memory_bytes"] = (
            int(networks[method].logical_storage_bytes())
            if method in NETWORK_METHODS
            else int(count * (KEY_SIZE * 2 + 2))
        )
        stream_summary["methods"][method] = method_metrics
        if method in NETWORK_METHODS:
            network = networks[method]
            method_adaptations = adaptation[method]
            stream_summary["repair"][method] = {
                "writes": int(network.write_operations),
                "weight_updates": int(network.weight_updates),
                "connection_swaps": int(network.connection_swaps),
                "candidate_probes": int(network.candidate_probes),
                "buffer_query_scores": int(network.buffer_query_scores),
                "gradient_edge_scores": int(network.gradient_edge_scores),
                "write_seconds": float(timings[method]["write_seconds"]),
                "repair_seconds": float(timings[method]["repair_seconds"]),
                "triggered_queries": int(sum(bool(row["triggered"]) for row in method_adaptations)),
                "repairs_selected": int(sum(bool(row["selected"]) for row in method_adaptations)),
                "connection_count": int(network.connection_count()),
                "fixed_connection_count_passed": bool(network.connection_count() == network.feature_dim * network.fanout),
            }
            if network.connection_count() != network.feature_dim * network.fanout:
                raise RuntimeError(f"Fixed connection budget changed for {method} in stream {seed}")
    stream_summary["targeted_adaptations"] = adaptation["targeted_swaps"]
    return query_rows, stream_summary, {"data": data, "adaptation": adaptation}


def _condition_key(row: Mapping[str, Any]) -> tuple[Any, ...]:
    return (int(row["load"]), float(row["overlap"]), float(row["erasure"]), int(row["fanout"]))


def _matched_feature_dim(load: int, fanout: int, minimum_dimension: int = KEY_SIZE + 1) -> int:
    if fanout < 1 or fanout > OUTPUT_DIM:
        raise ValueError(f"fanout must be between 1 and {OUTPUT_DIM}")
    budget_bytes = load * (KEY_SIZE * 2 + 2)
    budget_dimension = int(math.ceil(budget_bytes / (fanout * 6)))
    dimension = max(int(minimum_dimension), budget_dimension)
    if dimension <= KEY_SIZE:
        raise ValueError(
            f"load={load} and fanout={fanout} leave too little matched sparse storage "
            f"for {KEY_SIZE}-feature keys; reduce fanout to keep the connection budget matched"
        )
    if dimension * fanout * 6 > budget_bytes + fanout * 6:
        raise ValueError(
            f"load={load}, fanout={fanout}, and the required key universe need "
            f"{dimension * fanout * 6} sparse bytes, above the packed key-value budget "
            f"of {budget_bytes}; lower fanout to keep storage matched"
        )
    return dimension


def _run_stream_job(job: Mapping[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    return _run_stream(**job)


def _ordered_stream_results(jobs: Sequence[Mapping[str, Any]], workers: int):
    if workers == 1:
        for job in jobs:
            yield _run_stream_job(job)
        return
    with ProcessPoolExecutor(max_workers=min(int(workers), len(jobs))) as executor:
        yield from executor.map(_run_stream_job, jobs, chunksize=1)


def _aggregate_stage1(streams: Sequence[Mapping[str, Any]], dev_count: int) -> dict[str, Any]:
    dev = [row for row in streams if int(row["seed"]) < 20_000]
    test = [row for row in streams if int(row["seed"]) >= 20_000]
    dev_means = {
        method: float(np.mean([row["methods"][method]["old_after_all_pool"]["recall_at_1"] for row in dev]))
        for method in METHODS
    }
    selected_baseline = max((method for method in METHODS if method != "targeted_swaps"), key=lambda method: dev_means[method])
    test_means = {
        method: {
            stage: float(np.mean([row["methods"][method][stage]["recall_at_1"] for row in test]))
            for stage in ("old_before_old_pool", "old_after_old_pool", "old_after_all_pool", "new_after_all_pool")
        }
        for method in METHODS
    }
    old_deltas = [
        float(row["methods"]["targeted_swaps"]["old_after_all_pool"]["recall_at_1"]
              - row["methods"][selected_baseline]["old_after_all_pool"]["recall_at_1"])
        for row in test
    ]
    new_deltas = [
        float(row["methods"]["targeted_swaps"]["new_after_all_pool"]["recall_at_1"]
              - row["methods"][selected_baseline]["new_after_all_pool"]["recall_at_1"])
        for row in test
    ]
    return {
        "development_stream_count": int(len(dev)),
        "test_stream_count": int(len(test)),
        "selected_baseline_by_development_old_recall": selected_baseline,
        "development_old_recall_means": dev_means,
        "test_metrics": test_means,
        "targeted_minus_selected_baseline_old_recall": {
            "mean": float(np.mean(old_deltas)) if old_deltas else 0.0,
            "paired_stream_bootstrap_ci95": _bootstrap(old_deltas, 44_089),
            "per_stream": old_deltas,
        },
        "targeted_minus_selected_baseline_new_recall": {
            "mean": float(np.mean(new_deltas)) if new_deltas else 0.0,
            "paired_stream_bootstrap_ci95": _bootstrap(new_deltas, 44_091),
            "per_stream": new_deltas,
        },
        "old_gain_gate_met": bool(_bootstrap(old_deltas, 44_089) and _bootstrap(old_deltas, 44_089)[0] > 0.0 and np.mean(old_deltas) >= 0.05),
        "new_noninferiority_gate_met": bool(_bootstrap(new_deltas, 44_091) and _bootstrap(new_deltas, 44_091)[0] > -0.02),
    }


def _binomial_probabilities(n: int, p: float) -> np.ndarray:
    return np.asarray([math.comb(n, k) * p**k * (1.0 - p) ** (n - k) for k in range(n + 1)], dtype=np.float64)


def _distractor_score_distribution(kept: int, feature_dim: int, p_edge: float) -> dict[float, float]:
    """Marginal score law for an unrelated stored key with random feature overlap."""
    result: dict[float, float] = defaultdict(float)
    key_count = KEY_SIZE
    denominator = math.comb(feature_dim, key_count)
    for shared_count in range(max(0, key_count - (feature_dim - kept)), min(kept, key_count) + 1):
        key_overlap = (
            math.comb(kept, shared_count)
            * math.comb(feature_dim - kept, key_count - shared_count)
            / denominator
        )
        reinforced_hits = _binomial_probabilities(shared_count, p_edge)
        base_hits = _binomial_probabilities(kept - shared_count, p_edge)
        for reinforced_count, reinforced_prob in enumerate(reinforced_hits):
            for base_count, base_prob in enumerate(base_hits):
                score = reinforced_count * (1.0 + BASE_WEIGHT) + base_count * BASE_WEIGHT
                result[float(score)] += float(key_overlap * reinforced_prob * base_prob)
    return result


def _frozen_access_prediction(
    load: int,
    overlap_count: int,
    erased_count: int,
    fanout: int,
    feature_dim: int,
) -> dict[str, float]:
    """Mean-field prediction for one reinforced target and one correlated foil.

    Each query feature has a target connection with probability fanout/output.
    Target edges are strengthened once on storage (score multiplier 1+BASE),
    unrelated keys have random feature overlap and one designated foil shares
    ``overlap_count`` key features. Query masking is uniform. This is a frozen
    mean-field prediction for the sparse feedforward model, not for spiking CA3.
    """
    kept = KEY_SIZE - erased_count
    p_edge = fanout / OUTPUT_DIM
    overlap_prob = math.comb(overlap_count, kept) / math.comb(KEY_SIZE, kept) if kept <= overlap_count else 0.0
    target_probs = _binomial_probabilities(kept, p_edge)
    target_boost = 1.0 + BASE_WEIGHT
    baseline_scale = BASE_WEIGHT
    distractor_distribution = _distractor_score_distribution(kept, feature_dim, p_edge)
    predicted_recall = 0.0
    unrelated_count = max(0, load - 2)
    tie_counts = np.arange(unrelated_count + 1, dtype=np.int64)
    unrelated_tie_expectations = []
    for target_hits in range(kept + 1):
        target_score = target_hits * target_boost
        p_lt = float(sum(probability for score, probability in distractor_distribution.items() if score < target_score - 1e-12))
        p_eq = float(sum(probability for score, probability in distractor_distribution.items() if abs(score - target_score) <= 1e-12))
        probabilities = np.asarray([
            math.comb(unrelated_count, int(tied_others))
            * p_eq ** int(tied_others)
            * p_lt ** (unrelated_count - int(tied_others))
            for tied_others in tie_counts
        ], dtype=np.float64)
        unrelated_tie_expectations.append((
            float(np.sum(probabilities / (1.0 + tie_counts))),
            float(np.sum(probabilities / (2.0 + tie_counts))),
        ))
    for shared_kept in range(max(0, kept - (KEY_SIZE - overlap_count)), min(kept, overlap_count) + 1):
        hypergeom = (
            math.comb(overlap_count, shared_kept)
            * math.comb(KEY_SIZE - overlap_count, kept - shared_kept)
            / math.comb(KEY_SIZE, kept)
        )
        foil_distribution: dict[float, float] = defaultdict(float)
        shared_probs = _binomial_probabilities(shared_kept, p_edge)
        nonshared_probs = _binomial_probabilities(kept - shared_kept, p_edge)
        for shared_hits, shared_probability in enumerate(shared_probs):
            for other_hits, other_probability in enumerate(nonshared_probs):
                foil_score = shared_hits * target_boost + other_hits * baseline_scale
                foil_distribution[float(foil_score)] += float(shared_probability * other_probability)
        for target_hits, target_probability in enumerate(target_probs):
            target_score = target_hits * target_boost
            for foil_score, foil_probability in foil_distribution.items():
                if foil_probability <= 0.0:
                    continue
                if foil_score > target_score + 1e-12:
                    continue
                p_foil_tie = int(abs(foil_score - target_score) <= 1e-12)
                local = unrelated_tie_expectations[target_hits][p_foil_tie]
                predicted_recall += hypergeom * float(target_probability) * foil_probability * local
    return {
        "predicted_recall_at_1": float(predicted_recall),
        "cue_ambiguity_probability": float(overlap_prob),
        "direct_target_access_probability": float(1.0 - (1.0 - p_edge) ** kept),
        "fanout": int(fanout),
        "load": int(load),
        "overlap_count": int(overlap_count),
        "erased_count": int(erased_count),
        "feature_dim": int(feature_dim),
    }


def _stage1(args: argparse.Namespace, device: str) -> Path:
    if args.development_streams < 1 or args.test_streams < 2:
        raise ValueError("Stage 1 requires at least one development and two test streams")
    if args.candidate_budget < 1 or args.buffer_size < 0:
        raise ValueError("candidate budget must be positive and buffer size nonnegative")
    if not np.isfinite(args.hopfield_beta) or args.hopfield_beta <= 0.0:
        raise ValueError("Hopfield beta must be finite and positive")
    matched_feature_dim = _matched_feature_dim(256, args.fanout, 2 * KEY_SIZE - 12)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    run_dir = args.output_root / "sequential" / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    config = {
        "stage": "stage1_sequential_retention",
        "development_streams": int(args.development_streams),
        "test_streams": int(args.test_streams),
        "old_items": 128,
        "new_items": 128,
        "key_size": KEY_SIZE,
        "feature_dim": matched_feature_dim,
        "budget_policy": "sparse graph logical bytes (feature_dim*fanout*6) matched to packed key-value bytes (items*(16*uint16+int16)); ceiling may add fewer than fanout*6 bytes",
        "overlap_count": 12,
        "erased_count": 8,
        "fanout": int(args.fanout),
        "candidate_budget": int(args.candidate_budget),
        "buffer_size": int(args.buffer_size),
        "modern_hopfield_beta": float(args.hopfield_beta),
        "selected_score_device": device,
        "methods": list(METHODS),
        "selection_protocol": "choose strongest non-target baseline using development-stream final old Recall@1; freeze for test streams",
    }
    _write_json(run_dir / "config.json", config)
    stream_rows = []
    progress = {"completed_streams": 0, "requested_streams": args.development_streams + args.test_streams}
    with gzip.open(run_dir / "per_query.jsonl.gz", "wt", encoding="utf-8") as query_handle:
        for offset in range(args.development_streams + args.test_streams):
            split = "development" if offset < args.development_streams else "test"
            seed = (10_000 if split == "development" else 20_000) + offset
            rows, stream, _state = _run_stream(
                seed=seed, count=256, overlap_count=12, erased_count=8,
                fanout=args.fanout, candidate_budget=args.candidate_budget,
                buffer_size=args.buffer_size, feature_dim=matched_feature_dim,
                beta=args.hopfield_beta, device=device,
                stage=split, condition={"load": 256, "overlap": 0.75, "erasure": 0.5, "fanout": args.fanout},
            )
            stream["split"] = split
            stream_rows.append(stream)
            for row in rows:
                query_handle.write(json.dumps(row, sort_keys=True) + "\n")
            progress["completed_streams"] = offset + 1
            progress["last_completed_seed"] = seed
            _write_json(run_dir / "progress.json", progress)
            with (run_dir / "stream_summaries.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(stream, sort_keys=True) + "\n")
            print(f"stage1 stream {offset + 1}/{progress['requested_streams']} ({split}, seed={seed})", flush=True)
    result = _aggregate_stage1(stream_rows, args.development_streams)
    _write_json(run_dir / "summary.json", {"run_id": run_id, "config": config, "result": result, "stream_summaries": stream_rows})
    lines = [
        "# Sequential retention study",
        "",
        f"Run `{run_id}`; {args.test_streams} independent test streams; 128 old then 128 new items.",
        "",
        f"Development selected `{result['selected_baseline_by_development_old_recall']}` as the strongest non-target baseline.",
        "",
        "| Method | Old before (128 pool) | Old after (128 pool) | Old after (256 pool) | New after (256 pool) |",
        "|---|---:|---:|---:|---:|",
    ]
    for method in METHODS:
        metric = result["test_metrics"][method]
        lines.append(
            f"| `{method}` | {metric['old_before_old_pool']:.4f} | {metric['old_after_old_pool']:.4f} | "
            f"{metric['old_after_all_pool']:.4f} | {metric['new_after_all_pool']:.4f} |"
        )
    old_gate = result["targeted_minus_selected_baseline_old_recall"]
    new_gate = result["targeted_minus_selected_baseline_new_recall"]
    lines.extend([
        "",
        f"Targeted minus selected baseline, old Recall@1: `{old_gate['mean']:.4f}`, paired stream CI `{old_gate['paired_stream_bootstrap_ci95']}`.",
        f"Targeted minus selected baseline, new Recall@1: `{new_gate['mean']:.4f}`, paired stream CI `{new_gate['paired_stream_bootstrap_ci95']}`.",
        f"Old gain gate met: `{result['old_gain_gate_met']}`. New-item noninferiority gate met: `{result['new_noninferiority_gate_met']}`.",
        "",
        "Each payload is a random unique label. Queries retain 8 of 16 active key features. The modern Hopfield control applies softmax to the same overlap scores, so its Recall@1 ordering matches key–value nearest-neighbor while score weights differ. This is a sparse feedforward mechanism benchmark, not a CA3 simulation.",
    ])
    (run_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    _write_json(run_dir / "manifest.json", {
        "run_id": run_id,
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "environment": {"python": platform.python_version(), "numpy": np.__version__, "torch": getattr(torch, "__version__", None), "device": device},
        "source_sha256": {"tools/run_sequential_associative_study.py": _sha256(Path(__file__).resolve())},
        "outputs": ["config.json", "summary.json", "summary.md", "stream_summaries.jsonl", "per_query.jsonl.gz", "progress.json"],
    })
    return run_dir


def _aggregate_stage2(stream_rows: Sequence[Mapping[str, Any]], prediction_rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    grouped: dict[tuple[Any, ...], list[Mapping[str, Any]]] = defaultdict(list)
    for row in stream_rows:
        grouped[_condition_key(row)].append(row)
    conditions = []
    for key, rows in sorted(grouped.items()):
        load, overlap, erasure, fanout = key
        method_rows = {}
        for method in METHODS:
            recall_values = [float(row["methods"][method]["old_after_all_pool"]["recall_at_1"]) for row in rows]
            new_values = [float(row["methods"][method]["new_after_all_pool"]["recall_at_1"]) for row in rows]
            retention_values = [float(row["methods"][method]["old_before_old_pool"]["recall_at_1"] - row["methods"][method]["old_after_old_pool"]["recall_at_1"]) for row in rows]
            method_rows[method] = {
                "final_old_recall_at_1": {"mean": float(np.mean(recall_values)), "stream_bootstrap_ci95": _bootstrap(recall_values, 81_000 + int(load) + METHODS.index(method))},
                "new_recall_at_1": {"mean": float(np.mean(new_values)), "stream_bootstrap_ci95": _bootstrap(new_values, 82_000 + int(load) + METHODS.index(method))},
                "old_pool_forgetting": {"mean": float(np.mean(retention_values)), "stream_bootstrap_ci95": _bootstrap(retention_values, 83_000 + int(load) + METHODS.index(method))},
                "memory_bytes": int(np.mean([row["methods"][method]["memory_bytes"] for row in rows])),
                "mean_query_latency_ms": float(np.mean([row["methods"][method]["new_after_all_pool"]["query_latency_ms"] for row in rows])),
            }
        prediction = next(
            row for row in prediction_rows
            if int(row["load"]) == load and float(row["overlap"]) == overlap
            and float(row["erasure"]) == erasure and int(row["fanout"]) == fanout
        )
        conditions.append({
            "load": load, "overlap": overlap, "erasure": erasure,
            "fanout": fanout, "stream_count": len(rows),
            "frozen_prediction": prediction,
            "methods": method_rows,
        })
    capacity = {}
    for method in METHODS:
        capacity[method] = {}
        for overlap in sorted({float(row["overlap"]) for row in stream_rows}):
            for erasure in sorted({float(row["erasure"]) for row in stream_rows}):
                for fanout in sorted({int(row["fanout"]) for row in stream_rows}):
                    eligible = [row for row in conditions if row["overlap"] == overlap and row["erasure"] == erasure and row["fanout"] == fanout]
                    passes = [row["load"] for row in eligible if row["methods"][method]["final_old_recall_at_1"]["mean"] >= 0.80]
                    capacity[method][f"o={overlap:.2f}|e={erasure:.2f}|f={fanout}"] = max(passes) if passes else None
    prediction_errors = []
    for condition in conditions:
        observed = condition["methods"]["sparse_no_repair"]["final_old_recall_at_1"]["mean"]
        predicted = condition["frozen_prediction"]["predicted_recall_at_1"]
        prediction_errors.append({
            "load": condition["load"], "overlap": condition["overlap"],
            "erasure": condition["erasure"], "fanout": condition["fanout"],
            "predicted": predicted, "observed_static_sparse": observed,
            "absolute_error": abs(predicted - observed),
            "held_out_load": bool(condition["load"] == max(row["load"] for row in conditions)),
        })
    return {"condition_count": len(conditions), "conditions": conditions, "largest_load_at_80_percent": capacity, "frozen_prediction_errors": prediction_errors}


def _stage2(args: argparse.Namespace, device: str) -> Path:
    if args.candidate_budget < 1 or args.buffer_size < 0:
        raise ValueError("candidate budget must be positive and buffer size nonnegative")
    if not np.isfinite(args.hopfield_beta) or args.hopfield_beta <= 0.0:
        raise ValueError("Hopfield beta must be finite and positive")
    loads = [int(value) for value in args.loads]
    overlaps = [float(value) for value in args.overlaps]
    erasures = [float(value) for value in args.erasures]
    fanouts = [int(value) for value in args.fanouts]
    if any(load < 4 or load % 2 for load in loads):
        raise ValueError("All loads must be even and at least four")
    if any(not 0.0 <= value <= 0.75 for value in overlaps):
        raise ValueError("Overlap fractions must be in [0, 0.75]")
    if any(not 0.0 <= value <= 0.5 for value in erasures):
        raise ValueError("Erasure fractions must be in [0, 0.5]")
    if any(not 1 <= value <= OUTPUT_DIM for value in fanouts):
        raise ValueError("Fanout values must be between 1 and output dimension")
    if args.capacity_streams < 2:
        raise ValueError("Stage 2 needs at least two independent streams per condition")
    if any(len(values) != len(set(values)) for values in (loads, overlaps, erasures, fanouts)):
        raise ValueError("Stage 2 condition values must be unique")
    configs = [
        {
            "load": load,
            "overlap": overlap,
            "erasure": erasure,
            "fanout": fanout,
            "feature_dim": _matched_feature_dim(
                load, fanout, 2 * KEY_SIZE - int(round(overlap * KEY_SIZE))
            ),
        }
        for load in loads for overlap in overlaps for erasure in erasures for fanout in fanouts
    ]
    prediction_rows = [
        _frozen_access_prediction(
            int(condition["load"]), int(round(condition["overlap"] * KEY_SIZE)),
            int(round(condition["erasure"] * KEY_SIZE)), int(condition["fanout"]),
            int(condition["feature_dim"]),
        ) | condition
        for condition in configs
    ]
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    run_dir = args.output_root / "capacity_surface" / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    config = {
        "stage": "stage2_capacity_surface",
        "loads": loads, "overlaps": overlaps, "erasures": erasures,
        "fanouts": fanouts, "streams_per_condition": int(args.capacity_streams),
        "candidate_budget": int(args.candidate_budget), "buffer_size": int(args.buffer_size),
        "output_dim": OUTPUT_DIM,
        "feature_dimension_policy": "max(ceil(load*(16*uint16+int16)/(fanout*6)), 32-overlap_count); rejects settings whose fresh-feature universe cannot fit the matched byte budget",
        "key_size": KEY_SIZE, "modern_hopfield_beta": float(args.hopfield_beta),
        "selected_score_device": device,
        "frozen_prediction": "fixed-fanout no-repair model with paired and random feature overlap and tie-aware expected Recall@1",
        "held_out_load": max(loads),
    }
    _write_json(run_dir / "config.json", config)
    _write_json(run_dir / "prediction.json", {
        "frozen_before_outcomes": True,
        "config_sha256": hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest(),
        "formula": "R = E over hypergeometric paired-key and unrelated-key cue overlap, binomial target/foil contacts, and tie-aware ranks against load-2 distractors",
        "assumptions": [
            "independent fixed-degree edges approximated as Bernoulli(fanout/output_dim)",
            "initial edge weights are approximated by BASE_WEIGHT; any edge on a stored key feature receives one additive storage update",
            "independent distractor keys have uniform key_size-feature sets over feature_dim; their accidental cue overlap can also reinforce distractor contacts",
            "one designated foil shares exactly overlap_count of key_size features",
            "query erasure uniformly retains key_size-erased_count features",
            "independent output contacts across features and distractor payloads",
        ],
        "conditions": prediction_rows,
    })
    stream_rows = []
    query_path = run_dir / "per_query.jsonl.gz"
    total_streams = len(configs) * int(args.capacity_streams)
    stream_index = 0
    with gzip.open(query_path, "wt", encoding="utf-8") as query_handle:
        for condition_index, condition in enumerate(configs):
            overlap_count = int(round(condition["overlap"] * KEY_SIZE))
            erased_count = int(round(condition["erasure"] * KEY_SIZE))
            for replicate in range(args.capacity_streams):
                stream_index += 1
                seed = 30_000 + condition_index * 101 + replicate
                rows, stream, _state = _run_stream(
                    seed=seed, count=int(condition["load"]),
                    overlap_count=overlap_count, erased_count=erased_count,
                    fanout=int(condition["fanout"]), candidate_budget=args.candidate_budget,
                    buffer_size=args.buffer_size, feature_dim=int(condition["feature_dim"]),
                    beta=args.hopfield_beta,
                    device=device, stage="capacity_surface", condition=condition,
                )
                stream_rows.append(stream)
                for row in rows:
                    query_handle.write(json.dumps(row, sort_keys=True) + "\n")
                with (run_dir / "stream_summaries.jsonl").open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(stream, sort_keys=True) + "\n")
                _write_json(run_dir / "progress.json", {
                    "completed_streams": stream_index,
                    "requested_streams": total_streams,
                    "last_condition": condition,
                    "last_seed": seed,
                })
                print(f"capacity stream {stream_index}/{total_streams} {condition} seed={seed}", flush=True)
    result = _aggregate_stage2(stream_rows, prediction_rows)
    _write_json(run_dir / "summary.json", {"run_id": run_id, "config": config, "result": result})
    lines = [
        "# Capacity and failure-boundary study", "",
        f"Run `{run_id}`; {len(configs)} conditions × {args.capacity_streams} streams.",
        "", "Frozen prediction: no-repair fixed-fanout model with paired and incidental key overlap. See `prediction.json` for assumptions and pre-run predictions.",
        "", "| Load | Overlap | Erasure | Fanout | Prediction | Static sparse R@1 | Weight replay R@1 | Targeted R@1 | Exact key-value R@1 |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for condition in result["conditions"]:
        lines.append(
            f"| {condition['load']} | {condition['overlap']:.0%} | {condition['erasure']:.0%} | {condition['fanout']} | "
            f"{condition['frozen_prediction']['predicted_recall_at_1']:.3f} | "
            f"{condition['methods']['sparse_no_repair']['final_old_recall_at_1']['mean']:.3f} | "
            f"{condition['methods']['weight_only_replay']['final_old_recall_at_1']['mean']:.3f} | "
            f"{condition['methods']['targeted_swaps']['final_old_recall_at_1']['mean']:.3f} | "
            f"{condition['methods']['key_value_nn']['final_old_recall_at_1']['mean']:.3f} |"
        )
    lines.extend([
        "", "Largest tested load at 80% Recall@1 is recorded per method/overlap/erasure/fanout in `summary.json`.",
        f"The held-out prediction load is `{max(loads)}`. Prediction error for every condition is included in `frozen_prediction_errors`.",
        "", "This model measures a sparse feedforward associative rule; results do not establish spiking CA3 performance.",
    ])
    (run_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    _write_json(run_dir / "manifest.json", {
        "run_id": run_id,
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "environment": {"python": platform.python_version(), "numpy": np.__version__, "torch": getattr(torch, "__version__", None), "device": device},
        "source_sha256": {"tools/run_sequential_associative_study.py": _sha256(Path(__file__).resolve())},
        "outputs": ["config.json", "prediction.json", "summary.json", "summary.md", "stream_summaries.jsonl", "per_query.jsonl.gz", "progress.json"],
    })
    return run_dir


def _resolve_device(requested: str) -> str:
    if requested == "cpu":
        return "cpu"
    available = bool(torch is not None and torch.cuda.is_available())
    if requested == "auto":
        return "cuda:0" if available else "cpu"
    if requested.startswith("cuda"):
        if not available:
            raise RuntimeError("CUDA requested but PyTorch reports no visible CUDA device")
        if ":" in requested:
            index = int(requested.split(":", 1)[1])
            if index >= int(torch.cuda.device_count()):
                raise RuntimeError(f"Requested {requested}, but only {torch.cuda.device_count()} CUDA devices are visible")
    return requested


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("stage1", "stage2"), required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda:0", "cuda:1"), default="auto")
    parser.add_argument("--output-root", type=Path, default=ROOT / "outputs" / "hopfield_roadmap")
    parser.add_argument("--fanout", type=int, default=8)
    parser.add_argument("--candidate-budget", type=int, default=8)
    parser.add_argument("--buffer-size", type=int, default=16)
    parser.add_argument("--hopfield-beta", type=float, default=8.0)
    parser.add_argument("--development-streams", type=int, default=8)
    parser.add_argument("--test-streams", type=int, default=32)
    parser.add_argument("--loads", nargs="+", type=int, default=[64, 128, 256, 512])
    parser.add_argument("--overlaps", nargs="+", type=float, default=[0.0, 0.5, 0.75])
    parser.add_argument("--erasures", nargs="+", type=float, default=[0.0, 0.25, 0.5])
    parser.add_argument("--fanouts", nargs="+", type=int, default=[4, 8, 11])
    parser.add_argument("--capacity-streams", type=int, default=5)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    device = _resolve_device(args.device)
    if args.stage == "stage1":
        run_dir = _stage1(args, device)
    else:
        run_dir = _stage2(args, device)
    print(f"saved {run_dir}", flush=True)
    print((run_dir / "summary.md").read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
