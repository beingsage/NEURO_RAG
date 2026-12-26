#!/usr/bin/env python3
"""Compare ordinary graph-cue and oracle target recruitment across retrieval stages."""
from __future__ import annotations

import argparse
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from spiking_multimodal_memory import MultiModalMemory

RELATIONS = ("WORKS_AT", "MANAGES", "FRIENDS_WITH", "REPORTS_TO")
CITIES = ("Delhi", "Pune", "Jaipur", "Kochi", "Indore")
ROLES = ("analyst", "engineer", "manager", "designer")


def _write_json(path: Path, value: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_jsonl(path: Path, rows: Iterable[Mapping[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")


def _jaccard(left: set[int], right: set[int]) -> float:
    union = left | right
    return float(len(left & right) / len(union)) if union else 1.0


def _make_rows(seed: int, count: int) -> list[dict[str, object]]:
    rng = np.random.RandomState(seed * 104729 + 8071)
    rows = []
    for index in range(count):
        rows.append({
            "episode_id": f"s{seed}-e{index:03d}",
            "sql_row": {
                "age": int(rng.randint(21, 67)),
                "salary": int(rng.randint(42000, 218001)),
                "city": CITIES[int(rng.randint(0, len(CITIES)))],
                "role": ROLES[int(rng.randint(0, len(ROLES)))],
                "dept": f"d{seed}-{index:03d}",
            },
            "graph_edge": (
                int(index // 4),
                RELATIONS[index % len(RELATIONS)],
                100 + int(index % 4),
            ),
        })
    return rows


def _new_memory(seed: int) -> MultiModalMemory:
    return MultiModalMemory(
        use_text=False,
        seed=seed,
        ca3_exc=128,
        ca3_inh=32,
        dg_output_dim=256,
        dg_target_sparsity=0.05,
        dg_bridge_fanout=8,
        ca1_train_epochs=1,
        ca1_relation_lr=0.0,
        text_use_pretrained=False,
        keep_episode_history=True,
        record_spike_traces=False,
        ca3_neuron_backend="numpy",
    )


def _rank_metrics(scores: np.ndarray, target: int) -> dict[str, float]:
    values = np.asarray(scores, dtype=np.float64)
    if values.size == 0:
        return {"recall_at_1": 0.0, "reciprocal_rank": 0.0, "margin": 0.0}
    maximum = float(np.max(values))
    winners = set(int(index) for index in np.flatnonzero(np.isclose(values, maximum, rtol=0.0, atol=1e-10)))
    greater = int(np.count_nonzero(values > values[target] + 1e-10))
    equal = int(np.count_nonzero(np.isclose(values, values[target], rtol=0.0, atol=1e-10)))
    recall = float(1.0 / len(winners)) if target in winners else 0.0
    reciprocal_rank = float(1.0 / (greater + (equal + 1.0) / 2.0))
    wrong = np.delete(values, target)
    margin = float(values[target] - (float(np.max(wrong)) if wrong.size else 0.0))
    return {"recall_at_1": recall, "reciprocal_rank": reciprocal_rank, "margin": margin}


def _stage_active_target_fraction(active: set[int], target: set[int]) -> float:
    return float(len(active & target) / len(target)) if target else 0.0


def _window_population(spike_map: Mapping[int, Sequence[float]], excitatory_count: int) -> tuple[set[int], int]:
    active = {int(neuron) for neuron, times in spike_map.items() if times}
    excitatory = {neuron for neuron in active if 0 <= neuron < excitatory_count}
    inhibitory_count = sum(1 for neuron in active if neuron >= excitatory_count)
    return excitatory, int(inhibitory_count)


def _inhibitory_union_count(
    retrieved: Mapping[str, object],
    excitatory_count: int,
) -> int:
    inhibitory = set()
    for key in ("ca3_cue_spikes", "ca3_early_post_cue_spikes", "ca3_late_post_cue_spikes"):
        spike_map = retrieved.get(key, {})
        if isinstance(spike_map, Mapping):
            inhibitory.update(
                int(neuron)
                for neuron, times in spike_map.items()
                if times and int(neuron) >= excitatory_count
            )
    return len(inhibitory)


def _window_metrics(active: set[int], target: set[int]) -> dict[str, float]:
    target_precision = float(len(active & target) / len(active)) if active else 0.0
    target_recall = _stage_active_target_fraction(active, target)
    target_jaccard = _jaccard(active, target)
    return {
        "target_precision": target_precision,
        "target_recall": target_recall,
        "target_jaccard": target_jaccard,
        "active_count": float(len(active)),
    }


def _dg_target_fraction(memory: MultiModalMemory, dg_active: set[int], target_dg: set[int]) -> float:
    return float(len(dg_active & target_dg) / len(target_dg)) if target_dg else 0.0


def _payload_vector(memory: MultiModalMemory, target: Mapping[str, object]) -> np.ndarray:
    vector = np.zeros(memory.ca1.feature_dim, dtype=np.float64)
    sql_support = target.get("sql_support")
    graph_support = target.get("graph_support")
    if sql_support is not None:
        values = np.asarray(sql_support, dtype=np.float64)
        vector[:min(len(values), memory.ca1.sql_dim)] = values[:memory.ca1.sql_dim]
    if graph_support is not None:
        values = np.asarray(graph_support, dtype=np.float64)
        start = memory.ca1.graph_offset
        width = min(len(values), memory.ca1.graph_dim, max(0, len(vector) - start))
        vector[start:start + width] = values[:width]
    text_support = target.get("text_support")
    if text_support is not None and memory.ca1.text_dim:
        values = np.asarray(text_support, dtype=np.float64)
        start = memory.ca1.text_offset
        width = min(len(values), memory.ca1.text_dim, max(0, len(vector) - start))
        vector[start:start + width] = values[:width]
    return vector


def _reconstruction_vector(memory: MultiModalMemory, retrieved: Mapping[str, object]) -> np.ndarray:
    vector = np.zeros(memory.ca1.feature_dim, dtype=np.float64)
    for name in ("sql_reconstruction", "graph_reconstruction", "text_reconstruction"):
        values = retrieved.get(name, {})
        if isinstance(values, Mapping):
            for feature, value in values.items():
                index = int(feature)
                if 0 <= index < len(vector):
                    vector[index] = float(value)
    return vector


def _cosine_scores(query: np.ndarray, candidates: np.ndarray) -> np.ndarray:
    query = np.asarray(query, dtype=np.float64)
    candidates = np.asarray(candidates, dtype=np.float64)
    query_norm = float(np.linalg.norm(query))
    candidate_norms = np.linalg.norm(candidates, axis=0)
    if query_norm <= 1e-12:
        return np.zeros(candidates.shape[1], dtype=np.float64)
    return np.divide(
        query @ candidates,
        np.maximum(query_norm * candidate_norms, 1e-12),
        out=np.zeros(candidates.shape[1], dtype=np.float64),
        where=candidate_norms > 1e-12,
    )


def _ec_direct_fraction(memory: MultiModalMemory, graph_edge: tuple, target_assembly: set[int]) -> float:
    if not target_assembly:
        return 0.0
    graph_spikes = memory.graph_enc.encode(graph_edge)
    active_features = {int(feature) for feature, times in graph_spikes.items() if times}
    reached = set()
    for feature in active_features:
        for synapse in memory.ca3.input_synapses.get(f"ec_graph:{feature}", ()):
            if float(synapse.w) > 0.0:
                reached.add(int(synapse.post))
    return float(len(reached & target_assembly) / len(target_assembly))


def _oracle_input(memory: MultiModalMemory, target: set[int], coverage: float, rng_seed: int) -> dict[str, list[float]]:
    rng = np.random.RandomState(rng_seed)
    ordered = sorted(int(neuron) for neuron in target if 0 <= int(neuron) < memory.ca3.n_e)
    count = max(1, int(round(len(ordered) * coverage)))
    stimulated = set(int(neuron) for neuron in rng.choice(ordered, size=count, replace=False))
    inputs: dict[str, list[float]] = {}
    for index, neuron in enumerate(sorted(stimulated)):
        pre_id = f"oracle:{rng_seed}:{index}"
        memory.ca3.add_input_synapse(pre_id, neuron, weight=2.0, delay=0.5, gain=60.0)
        inputs[pre_id] = [0.5]
    return inputs


def run_seed(seed: int, episode_count: int, coverages: Sequence[float]) -> dict[str, object]:
    memory = _new_memory(seed)
    rows = _make_rows(seed, episode_count)
    assemblies: list[set[int]] = []
    dg_assemblies: list[set[int]] = []
    payload_vectors: list[np.ndarray] = []
    for index, row in enumerate(rows):
        encoded = memory.encode_episode(
            dict(row["sql_row"]),
            tuple(row["graph_edge"]),
            episode_time=float(index),
            consolidate=False,
            train_ca1=True,
        )
        assemblies.append(set(encoded["ca3_active"]))
        dg_assemblies.append(set(encoded["dg_active"]))
        payload_vectors.append(_payload_vector(memory, memory.episode_targets[int(encoded["engram_id"])]))

    candidate_assemblies = np.zeros((memory.ca3.n_e, episode_count), dtype=np.float32)
    candidate_dg = np.zeros((memory.dg.output_dim, episode_count), dtype=np.float32)
    for index, assembly in enumerate(assemblies):
        candidate_assemblies[list(assembly), index] = 1.0
    for index, assembly in enumerate(dg_assemblies):
        candidate_dg[list(assembly), index] = 1.0

    rows_out: list[dict[str, object]] = []
    for target_index, row in enumerate(rows):
        target = assemblies[target_index]
        target_dg = dg_assemblies[target_index]
        retrieved = memory.retrieve(graph_cue=tuple(row["graph_edge"]), duration=30.0, use_dg=True)

        cue_active, cue_inhibitory_count = _window_population(retrieved["ca3_cue_spikes"], memory.ca3.n_e)
        early_active, early_inhibitory_count = _window_population(retrieved["ca3_early_post_cue_spikes"], memory.ca3.n_e)
        late_active, late_inhibitory_count = _window_population(retrieved["ca3_late_post_cue_spikes"], memory.ca3.n_e)
        ever_active = set(retrieved["ca3_active"])

        cue_metrics = _window_metrics(cue_active, target)
        early_metrics = _window_metrics(early_active, target)
        late_metrics = _window_metrics(late_active, target)
        final_window_metrics = late_metrics
        cumulative_active = cue_active | early_active | late_active
        cumulative_metrics = _window_metrics(cumulative_active, target)
        ever_metrics = _window_metrics(ever_active, target)

        ordinary: dict[str, object] = {
            "episode_id": str(row["episode_id"]),
            "seed": seed,
            "target_index": target_index,
            "condition": "ordinary_graph_cue",
            "ec_target_fraction": _ec_direct_fraction(memory, tuple(row["graph_edge"]), target),
            "dg_target_fraction": _dg_target_fraction(memory, set(retrieved["dg_active"]), target_dg),
            "ca3_cue_target_fraction": _stage_active_target_fraction(cue_active, target),
            "ca3_early_target_fraction": _stage_active_target_fraction(early_active, target),
            "ca3_late_target_fraction": _stage_active_target_fraction(late_active, target),
            "ca3_active_target_fraction": _stage_active_target_fraction(ever_active, target),
            "ca3_cue_target_precision": cue_metrics["target_precision"],
            "ca3_cue_target_recall": cue_metrics["target_recall"],
            "ca3_cue_target_jaccard": cue_metrics["target_jaccard"],
            "ca3_cue_active_count": cue_metrics["active_count"],
            "ca3_cue_inhibitory_active_count": float(cue_inhibitory_count),
            "ca3_early_target_precision": early_metrics["target_precision"],
            "ca3_early_target_recall": early_metrics["target_recall"],
            "ca3_early_target_jaccard": early_metrics["target_jaccard"],
            "ca3_early_active_count": early_metrics["active_count"],
            "ca3_early_inhibitory_active_count": float(early_inhibitory_count),
            "ca3_late_target_precision": late_metrics["target_precision"],
            "ca3_late_target_recall": late_metrics["target_recall"],
            "ca3_late_target_jaccard": late_metrics["target_jaccard"],
            "ca3_late_active_count": late_metrics["active_count"],
            "ca3_late_inhibitory_active_count": float(late_inhibitory_count),
            "ca3_final_window_target_precision": final_window_metrics["target_precision"],
            "ca3_final_window_target_recall": final_window_metrics["target_recall"],
            "ca3_final_window_target_jaccard": final_window_metrics["target_jaccard"],
            "ca3_final_window_active_count": final_window_metrics["active_count"],
            "ca3_ever_target_precision": ever_metrics["target_precision"],
            "ca3_ever_target_recall": ever_metrics["target_recall"],
            "ca3_ever_target_jaccard": ever_metrics["target_jaccard"],
            "ca3_ever_active_count": ever_metrics["active_count"],
            "ca3_ever_inhibitory_active_count": float(
                _inhibitory_union_count(retrieved, memory.ca3.n_e)
            ),
            "ca3_cumulative_target_precision": cumulative_metrics["target_precision"],
            "ca3_cumulative_target_recall": cumulative_metrics["target_recall"],
            "ca3_cumulative_target_jaccard": cumulative_metrics["target_jaccard"],
            "ca3_cumulative_active_count": cumulative_metrics["active_count"],
            "ca3_cumulative_inhibitory_active_count": float(
                _inhibitory_union_count(retrieved, memory.ca3.n_e)
            ),
        }

        ca3_scores = np.asarray([memory._jaccard(set(retrieved["ca3_active"]), assembly) for assembly in assemblies], dtype=np.float64)
        ordinary.update({"ca3_" + key: value for key, value in _rank_metrics(ca3_scores, target_index).items()})

        candidate_payloads = np.stack(payload_vectors, axis=1)
        query_readout = _reconstruction_vector(memory, retrieved)
        ca1_scores = _cosine_scores(query_readout, candidate_payloads)
        ordinary.update({"ca1_" + key: value for key, value in _rank_metrics(ca1_scores, target_index).items()})
        rows_out.append(ordinary)

        for coverage in coverages:
            inputs = _oracle_input(memory, target, coverage, seed * 100000 + target_index)
            memory.ca3.reset()
            memory.ca3.run(10.0, inputs, M=0.0)
            memory.ca3.run(10.0, {}, M=0.0)
            memory.ca3.run(10.0, {}, M=0.0)
            oracle_all_spikes = {
                index: neuron.spike_times[:]
                for index, neuron in enumerate(memory.ca3.neurons)
            }
            oracle_spikes = {index: times for index, times in oracle_all_spikes.items() if index < memory.ca3.n_e}
            oracle_cue_all = {int(n) for n, times in oracle_all_spikes.items() if any(0.0 <= float(t) < 10.0 for t in times)}
            oracle_early_all = {int(n) for n, times in oracle_all_spikes.items() if any(10.0 <= float(t) < 20.0 for t in times)}
            oracle_late_all = {int(n) for n, times in oracle_all_spikes.items() if any(20.0 <= float(t) < 30.0 for t in times)}
            oracle_cue_active = {int(n) for n, times in oracle_spikes.items() if any(0.0 <= float(t) < 10.0 for t in times)}
            oracle_early_active = {int(n) for n, times in oracle_spikes.items() if any(10.0 <= float(t) < 20.0 for t in times)}
            oracle_late_active = {int(n) for n, times in oracle_spikes.items() if any(20.0 <= float(t) < 30.0 for t in times)}
            oracle_cue_inhibitory = sum(1 for n in oracle_cue_all if n >= memory.ca3.n_e)
            oracle_early_inhibitory = sum(1 for n in oracle_early_all if n >= memory.ca3.n_e)
            oracle_late_inhibitory = sum(1 for n in oracle_late_all if n >= memory.ca3.n_e)
            oracle_ever_inhibitory = len({
                n for n, times in oracle_all_spikes.items()
                if n >= memory.ca3.n_e and times
            })
            oracle_active = memory.ca3.get_active_neurons(threshold=1)
            oracle_cumulative_active = oracle_cue_active | oracle_early_active | oracle_late_active
            oracle_cue_metrics = _window_metrics(oracle_cue_active, target)
            oracle_early_metrics = _window_metrics(oracle_early_active, target)
            oracle_late_metrics = _window_metrics(oracle_late_active, target)
            oracle_metrics = _window_metrics(oracle_active, target)
            oracle_cumulative_metrics = _window_metrics(oracle_cumulative_active, target)
            oracle_ca1 = memory.ca1.decode(oracle_spikes, duration=30.0)[:memory.ca1.feature_dim]
            oracle_ca1_scores = _cosine_scores(oracle_ca1, candidate_payloads)
            oracle_ca1_rank = _rank_metrics(oracle_ca1_scores, target_index)
            oracle_row = {
                "episode_id": str(row["episode_id"]),
                "seed": seed,
                "target_index": target_index,
                "condition": "oracle_stimulation",
                "coverage": float(coverage),
                "ec_target_fraction": float(coverage),
                "dg_target_fraction": float(coverage),
                "ca3_cue_target_fraction": oracle_cue_metrics["target_recall"],
                "ca3_early_target_fraction": oracle_early_metrics["target_recall"],
                "ca3_late_target_fraction": oracle_late_metrics["target_recall"],
                "ca3_active_target_fraction": float(len(oracle_active & target) / len(target)) if target else 0.0,
                "ca3_cumulative_target_fraction": oracle_cumulative_metrics["target_recall"],
                "ca3_cue_target_precision": oracle_cue_metrics["target_precision"],
                "ca3_cue_target_recall": oracle_cue_metrics["target_recall"],
                "ca3_cue_target_jaccard": oracle_cue_metrics["target_jaccard"],
                "ca3_cue_active_count": oracle_cue_metrics["active_count"],
                "ca3_cue_inhibitory_active_count": float(oracle_cue_inhibitory),
                "ca3_early_target_precision": oracle_early_metrics["target_precision"],
                "ca3_early_target_recall": oracle_early_metrics["target_recall"],
                "ca3_early_target_jaccard": oracle_early_metrics["target_jaccard"],
                "ca3_early_active_count": oracle_early_metrics["active_count"],
                "ca3_early_inhibitory_active_count": float(oracle_early_inhibitory),
                "ca3_late_target_precision": oracle_late_metrics["target_precision"],
                "ca3_late_target_recall": oracle_late_metrics["target_recall"],
                "ca3_late_target_jaccard": oracle_late_metrics["target_jaccard"],
                "ca3_late_active_count": oracle_late_metrics["active_count"],
                "ca3_late_inhibitory_active_count": float(oracle_late_inhibitory),
                "ca3_final_window_target_precision": oracle_late_metrics["target_precision"],
                "ca3_final_window_target_recall": oracle_late_metrics["target_recall"],
                "ca3_final_window_target_jaccard": oracle_late_metrics["target_jaccard"],
                "ca3_final_window_active_count": oracle_late_metrics["active_count"],
                "ca3_ever_target_precision": oracle_metrics["target_precision"],
                "ca3_ever_target_recall": oracle_metrics["target_recall"],
                "ca3_ever_target_jaccard": oracle_metrics["target_jaccard"],
                "ca3_ever_active_count": oracle_metrics["active_count"],
                "ca3_ever_inhibitory_active_count": float(oracle_ever_inhibitory),
                "ca3_cumulative_target_precision": oracle_cumulative_metrics["target_precision"],
                "ca3_cumulative_target_recall": oracle_cumulative_metrics["target_recall"],
                "ca3_cumulative_target_jaccard": oracle_cumulative_metrics["target_jaccard"],
                "ca3_cumulative_active_count": oracle_cumulative_metrics["active_count"],
                "ca3_cumulative_inhibitory_active_count": float(oracle_ever_inhibitory),
                "ca3_recall_at_1": _rank_metrics(np.asarray([memory._jaccard(oracle_active, assembly) for assembly in assemblies]), target_index)["recall_at_1"],
                "ca3_margin": _rank_metrics(np.asarray([memory._jaccard(oracle_active, assembly) for assembly in assemblies]), target_index)["margin"],
                "ca1_recall_at_1": oracle_ca1_rank["recall_at_1"],
                "ca1_reciprocal_rank": oracle_ca1_rank["reciprocal_rank"],
                "ca1_margin": oracle_ca1_rank["margin"],
            }
            rows_out.append(oracle_row)
    return {"seed": seed, "episode_count": episode_count, "rows": rows_out}


def aggregate(seed_results: Sequence[Mapping[str, object]]) -> dict[str, object]:
    ordinary = [row for result in seed_results for row in result["rows"] if row["condition"] == "ordinary_graph_cue"]
    oracle = [row for result in seed_results for row in result["rows"] if row["condition"] == "oracle_stimulation"]
    stages = (
        "ec_target_fraction",
        "ca1_recall_at_1",
        "ca1_reciprocal_rank",
        "ca1_margin",
        "dg_target_fraction",
        "ca3_cue_target_fraction",
        "ca3_cue_target_precision",
        "ca3_cue_target_recall",
        "ca3_cue_target_jaccard",
        "ca3_cue_active_count",
        "ca3_cue_inhibitory_active_count",
        "ca3_early_target_fraction",
        "ca3_early_target_precision",
        "ca3_early_target_recall",
        "ca3_early_target_jaccard",
        "ca3_early_active_count",
        "ca3_early_inhibitory_active_count",
        "ca3_late_target_fraction",
        "ca3_late_target_precision",
        "ca3_late_target_recall",
        "ca3_late_target_jaccard",
        "ca3_late_active_count",
        "ca3_late_inhibitory_active_count",
        "ca3_active_target_fraction",
        "ca3_final_window_target_recall",
        "ca3_final_window_target_precision",
        "ca3_final_window_target_jaccard",
        "ca3_final_window_active_count",
        "ca3_ever_target_precision",
        "ca3_ever_target_recall",
        "ca3_ever_target_jaccard",
        "ca3_ever_active_count",
        "ca3_ever_inhibitory_active_count",
        "ca3_cumulative_target_precision",
        "ca3_cumulative_target_recall",
        "ca3_cumulative_target_jaccard",
        "ca3_cumulative_active_count",
        "ca3_cumulative_inhibitory_active_count",
        "ca3_recall_at_1",
        "ca3_margin",
    )
    summary = {"ordinary": {}, "oracle_by_coverage": {}}
    for stage in stages:
        summary["ordinary"][stage] = float(np.mean([float(row[stage]) for row in ordinary]))
    coverages = sorted({float(row["coverage"]) for row in oracle})
    for coverage in coverages:
        subset = [row for row in oracle if float(row["coverage"]) == coverage]
        summary["oracle_by_coverage"][str(coverage)] = {
            stage: float(np.mean([float(row[stage]) for row in subset]))
            for stage in stages
        }
    ordinary_rows = [row for result in seed_results for row in result["rows"] if row["condition"] == "ordinary_graph_cue"]
    if ordinary_rows:
        for metric in (
            "ca3_cue_target_precision", "ca3_cue_target_recall", "ca3_cue_target_jaccard", "ca3_cue_active_count",
            "ca3_final_window_target_precision", "ca3_final_window_target_recall", "ca3_final_window_target_jaccard", "ca3_final_window_active_count",
            "ca3_ever_target_precision", "ca3_ever_target_recall", "ca3_ever_target_jaccard", "ca3_ever_active_count",
            "ca3_ever_inhibitory_active_count",
            "ca3_cumulative_target_precision", "ca3_cumulative_target_recall", "ca3_cumulative_target_jaccard", "ca3_cumulative_active_count",
            "ca3_cumulative_inhibitory_active_count",
        ):
            summary["ordinary"][metric] = float(np.mean([float(row[metric]) for row in ordinary_rows]))
        summary["ordinary"]["ca1_recall_at_1"] = float(np.mean([float(row["ca1_recall_at_1"]) for row in ordinary_rows]))
        summary["ordinary"]["ca1_reciprocal_rank"] = float(np.mean([float(row["ca1_reciprocal_rank"]) for row in ordinary_rows]))
        summary["ordinary"]["ca1_margin"] = float(np.mean([float(row["ca1_margin"]) for row in ordinary_rows]))
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--episodes", type=int, default=8)
    parser.add_argument("--coverages", nargs="+", type=float, default=[0.25, 0.50, 0.75, 1.00])
    parser.add_argument("--output-root", type=Path, default=ROOT / "outputs" / "stage_recruitment_study")
    parser.add_argument("--aggregate-run-dir", type=Path, default=None,
                        help="Finalize summary/report from existing seed_*.json checkpoints without rerunning simulations.")
    args = parser.parse_args(argv)

    if args.aggregate_run_dir is None:
        run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
        run_dir = args.output_root / run_id
        run_dir.mkdir(parents=True, exist_ok=False)
    else:
        run_dir = args.aggregate_run_dir.resolve()
        run_id = run_dir.name
    seed_results = []
    all_rows = []
    if args.aggregate_run_dir is None:
        for seed_index, seed in enumerate(args.seeds):
            result = run_seed(seed, args.episodes, args.coverages)
            seed_results.append(result)
            all_rows.extend(result["rows"])
            _write_json(run_dir / f"seed_{seed}.json", result)
            print(f"stage seed {seed_index + 1}/{len(args.seeds)} complete", flush=True)
    else:
        for seed in args.seeds:
            checkpoint = run_dir / f"seed_{seed}.json"
            if not checkpoint.is_file():
                raise FileNotFoundError(checkpoint)
            result = json.loads(checkpoint.read_text(encoding="utf-8"))
            seed_results.append(result)
            all_rows.extend(result["rows"])

    summary = {
        "run_id": run_id,
        "platform": platform.platform(),
        "python": sys.version,
        "seeds": args.seeds,
        "episode_count": args.episodes,
        "coverages": args.coverages,
        "status": "COVERAGE_CONTROLLED_DIAGNOSTIC",
        "aggregate": aggregate(seed_results),
        "seed_results": seed_results,
    }
    _write_json(run_dir / "summary.json", summary)
    _write_jsonl(run_dir / "per_query.jsonl", all_rows)

    aggregate_data = summary["aggregate"]
    lines = [
        "# Ordinary cue versus coverage-matched oracle recruitment",
        "",
        "Target recall is the fraction of target excitatory cells active. Precision is target-active/total-active and Jaccard is active intersection/union, both computed over excitatory CA3 cells only. Inhibitory active-cell counts are reported separately; these are coverage/selectivity metrics, not exact-episode Recall@1.",
        "",
        "| Condition | EC reach | DG reach | Cue E/I active | Cue recall/precision/Jaccard | Early E/I active | Early recall/precision/Jaccard | Late E/I active | Late recall/precision/Jaccard | Ever E/I active | Ever recall/precision/Jaccard | CA1 Recall@1 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    ordinary = aggregate_data["ordinary"]
    lines.append(
        f"| Ordinary graph cue | {ordinary['ec_target_fraction']:.4f} | {ordinary['dg_target_fraction']:.4f} | "
        f"{ordinary['ca3_cue_active_count']:.2f}/{ordinary['ca3_cue_inhibitory_active_count']:.2f} | "
        f"{ordinary.get('ca3_cue_target_recall', ordinary['ca3_cue_target_fraction']):.4f}/"
        f"{ordinary.get('ca3_cue_target_precision', 0.0):.4f}/"
        f"{ordinary.get('ca3_cue_target_jaccard', 0.0):.4f} | "
        f"{ordinary['ca3_early_active_count']:.2f}/{ordinary['ca3_early_inhibitory_active_count']:.2f} | "
        f"{ordinary['ca3_early_target_recall']:.4f}/{ordinary['ca3_early_target_precision']:.4f}/{ordinary['ca3_early_target_jaccard']:.4f} | "
        f"{ordinary['ca3_final_window_active_count']:.2f}/{ordinary['ca3_late_inhibitory_active_count']:.2f} | "
        f"{ordinary['ca3_final_window_target_recall']:.4f}/{ordinary['ca3_final_window_target_precision']:.4f}/{ordinary['ca3_final_window_target_jaccard']:.4f} | "
        f"{ordinary['ca3_ever_active_count']:.2f}/{ordinary['ca3_ever_inhibitory_active_count']:.2f} | "
        f"{ordinary['ca3_ever_target_recall']:.4f}/{ordinary['ca3_ever_target_precision']:.4f}/{ordinary['ca3_ever_target_jaccard']:.4f} | "
        f"{ordinary.get('ca1_recall_at_1', 0.0):.4f} |"
    )
    for coverage in args.coverages:
        oracle = aggregate_data["oracle_by_coverage"][str(coverage)]
        lines.append(
            f"| Oracle {coverage:.0%} | {oracle['ec_target_fraction']:.4f} | {oracle['dg_target_fraction']:.4f} | "
            f"{oracle['ca3_cue_active_count']:.2f}/{oracle['ca3_cue_inhibitory_active_count']:.2f} | "
            f"{oracle['ca3_cue_target_fraction']:.4f}/{oracle['ca3_cue_target_precision']:.4f}/{oracle['ca3_cue_target_jaccard']:.4f} | "
            f"{oracle['ca3_early_active_count']:.2f}/{oracle['ca3_early_inhibitory_active_count']:.2f} | "
            f"{oracle['ca3_early_target_fraction']:.4f}/{oracle['ca3_early_target_precision']:.4f}/{oracle['ca3_early_target_jaccard']:.4f} | "
            f"{oracle['ca3_final_window_active_count']:.2f}/{oracle['ca3_late_inhibitory_active_count']:.2f} | "
            f"{oracle['ca3_final_window_target_recall']:.4f}/{oracle['ca3_final_window_target_precision']:.4f}/{oracle['ca3_final_window_target_jaccard']:.4f} | "
            f"{oracle['ca3_ever_active_count']:.2f}/{oracle['ca3_ever_inhibitory_active_count']:.2f} | "
            f"{oracle['ca3_ever_target_recall']:.4f}/{oracle['ca3_ever_target_precision']:.4f}/{oracle['ca3_ever_target_jaccard']:.4f} | "
            f"{oracle.get('ca1_recall_at_1', 0.0):.4f} |"
        )
    (run_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"run_dir": str(run_dir.resolve()), "status": summary["status"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
