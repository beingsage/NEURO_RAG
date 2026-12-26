#!/usr/bin/env python3
"""Compare target/distractor identity across recurrence scales from identical initial states."""
from __future__ import annotations

import argparse
import copy
import hashlib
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
            "graph_edge": (int(index // 4), RELATIONS[index % len(RELATIONS)], 100 + int(index % 4)),
        })
    return rows


def _new_memory(seed: int, recurrent_scale: float) -> MultiModalMemory:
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
        ca3_recurrent_scale=recurrent_scale,
        ca3_neuron_backend="numpy",
        keep_episode_history=True,
        record_spike_traces=False,
    )


def _scale_recurrent_synapses(memory: MultiModalMemory, scale: float) -> None:
    """Scale only CA3 neuron-to-neuron weights, preserving stored/feedforward state."""
    value = float(scale)
    if not 0.0 <= value <= 1.0:
        raise ValueError("recurrent scales must be in [0, 1]")
    for synapse in memory.ca3.synapses:
        if str(synapse.pre).isdigit():
            synapse.w = float(synapse.w * value)
    memory.ca3.recurrent_scale = value


def _active_between(spikes: Mapping[int, Sequence[float]], start: float, end: float) -> set[int]:
    return {
        int(neuron)
        for neuron, times in spikes.items()
        if any(float(time) >= start and float(time) < end for time in times)
    }


def _candidate_score_rank(scores: np.ndarray, target_index: int) -> dict[str, float]:
    values = np.asarray(scores, dtype=np.float64)
    if not values.size or float(np.max(np.abs(values), initial=0.0)) <= 1e-12:
        return {"rank": float(values.size + 1), "recall_at_1": 0.0, "mrr": 0.0, "target_score": 0.0, "distractor_score": 0.0, "target_margin": 0.0, "silent": 1.0}
    target_score = float(values[target_index])
    wrong = np.delete(values, target_index)
    greater = int(np.count_nonzero(values > target_score + 1e-10))
    equal = int(np.count_nonzero(np.isclose(values, target_score, rtol=0.0, atol=1e-10)))
    ties = max(1, equal)
    rank = float(greater + (ties + 1.0) / 2.0)
    distractor_score = float(np.max(wrong)) if wrong.size else 0.0
    return {
        "rank": rank,
        "recall_at_1": float(1.0 / ties) if greater == 0 else 0.0,
        "mrr": float(1.0 / rank),
        "target_score": target_score,
        "distractor_score": distractor_score,
        "target_margin": target_score - distractor_score,
        "silent": 0.0,
    }


def _payload_vector(memory: MultiModalMemory, target: Mapping[str, object]) -> np.ndarray:
    vector = np.zeros(memory.ca1.feature_dim, dtype=np.float64)
    for key, start, width in (
        ("sql_support", 0, memory.ca1.sql_dim),
        ("graph_support", memory.ca1.graph_offset, memory.ca1.graph_dim),
        ("text_support", memory.ca1.text_offset, memory.ca1.text_dim),
    ):
        values = target.get(key)
        if values is None:
            continue
        values = np.asarray(values, dtype=np.float64)
        count = min(len(values), width, max(0, len(vector) - start))
        vector[start:start + count] = values[:count]
    return vector


def _reconstruction_vector(memory: MultiModalMemory, retrieved: Mapping[str, object]) -> np.ndarray:
    query = np.zeros(memory.ca1.feature_dim, dtype=np.float64)
    for name in ("sql_reconstruction", "graph_reconstruction", "text_reconstruction"):
        values = retrieved.get(name, {})
        if isinstance(values, Mapping):
            for feature, value in values.items():
                index = int(feature)
                if 0 <= index < len(query):
                    query[index] = float(value)
    return query


def _cosine_candidates(query: np.ndarray, candidates: np.ndarray) -> np.ndarray:
    query = np.asarray(query, dtype=np.float64)
    candidates = np.asarray(candidates, dtype=np.float64)
    query_norm = float(np.linalg.norm(query))
    norms = np.linalg.norm(candidates, axis=0)
    if query_norm <= 1e-12:
        return np.zeros(candidates.shape[1], dtype=np.float64)
    return np.divide(query @ candidates, np.maximum(query_norm * norms, 1e-12),
                     out=np.zeros(candidates.shape[1], dtype=np.float64), where=norms > 1e-12)


def _oracle_retrieval(memory: MultiModalMemory, target: set[int], coverage: float, seed: int) -> dict[str, object]:
    rng = np.random.RandomState(seed)
    target_cells = sorted(int(cell) for cell in target if 0 <= int(cell) < memory.ca3.n_e)
    if not target_cells:
        return {"spikes": {}, "stages": {name: set() for name in ("cue", "early", "late", "final_window", "ever")}}
    count = max(1, int(round(len(target_cells) * coverage)))
    selected = set(int(cell) for cell in rng.choice(target_cells, size=count, replace=False))
    inputs = {}
    for offset, neuron in enumerate(sorted(selected)):
        pre_id = f"oracle:{seed}:{offset}"
        memory.ca3.add_input_synapse(pre_id, neuron, weight=2.0, delay=0.5, gain=60.0)
        inputs[pre_id] = [0.5]
    memory.ca3.reset()
    memory.ca3.run(10.0, inputs, M=0.0)
    memory.ca3.run(10.0, {}, M=0.0)
    memory.ca3.run(10.0, {}, M=0.0)
    # The public spike history is retained on LIFNeuron records across run windows.
    all_spike_history = {index: neuron.spike_times[:] for index, neuron in enumerate(memory.ca3.neurons)}
    spike_history = {index: times for index, times in all_spike_history.items() if index < memory.ca3.n_e}
    late = _active_between(spike_history, 20.0, 30.0)
    early = _active_between(spike_history, 10.0, 20.0)
    cue = _active_between(spike_history, 0.0, 10.0)
    inhibitory_counts = {
        "cue": sum(1 for neuron, times in all_spike_history.items() if neuron >= memory.ca3.n_e and any(0.0 <= float(t) < 10.0 for t in times)),
        "early": sum(1 for neuron, times in all_spike_history.items() if neuron >= memory.ca3.n_e and any(10.0 <= float(t) < 20.0 for t in times)),
        "late": sum(1 for neuron, times in all_spike_history.items() if neuron >= memory.ca3.n_e and any(20.0 <= float(t) < 30.0 for t in times)),
        "ever": sum(1 for neuron, times in all_spike_history.items() if neuron >= memory.ca3.n_e and times),
    }
    final = memory.ca3.get_active_neurons(threshold=1)
    return {"spikes": spike_history, "stages": {"cue": cue, "early": early, "late": late, "final_window": late, "ever": set(final)}, "inhibitory_counts": inhibitory_counts}


def _margin(active: set[int], target: set[int], competitors: Sequence[set[int]]) -> dict[str, float]:
    target_score = _jaccard(active, target)
    if competitors:
        distractor_score = max(_jaccard(active, assembly) for assembly in competitors)
    else:
        distractor_score = 0.0
    return {
        "target_score": target_score,
        "distractor_score": distractor_score,
        "target_margin": target_score - distractor_score,
    }


def _assembly_candidate_rank(active: set[int], assemblies: Sequence[set[int]], target_index: int) -> dict[str, float]:
    if not active:
        return {"rank": float(len(assemblies) + 1), "recall_at_1": 0.0, "mrr": 0.0, "silent": 1.0}
    scores = np.asarray([_jaccard(active, assembly) for assembly in assemblies], dtype=np.float64)
    if not scores.size:
        return {"rank": 0.0, "recall_at_1": 0.0, "mrr": 0.0}
    target_score = float(scores[target_index])
    greater = int(np.count_nonzero(scores > target_score + 1e-10))
    tied = int(np.count_nonzero(np.isclose(scores, target_score, rtol=0.0, atol=1e-10)))
    expected_rank = float(greater + (tied + 1.0) / 2.0)
    return {
        "rank": expected_rank,
        "recall_at_1": float(1.0 / tied) if greater == 0 else 0.0,
        "mrr": float(1.0 / expected_rank),
        "silent": 0.0,
    }


def _window_spikes(retrieved: Mapping[str, object], key: str, excitatory_count: int) -> set[int]:
    value = retrieved.get(key, {})
    if not isinstance(value, Mapping):
        return set()
    return {int(neuron) for neuron, times in value.items() if times and 0 <= int(neuron) < excitatory_count}


def _window_inhibitory_count(retrieved: Mapping[str, object], key: str, excitatory_count: int) -> int:
    value = retrieved.get(key, {})
    if not isinstance(value, Mapping):
        return 0
    return sum(1 for neuron, times in value.items() if times and int(neuron) >= excitatory_count)


def _ever_inhibitory_count(retrieved: Mapping[str, object], excitatory_count: int) -> int:
    active = set()
    for key in ("ca3_cue_spikes", "ca3_early_post_cue_spikes", "ca3_late_post_cue_spikes"):
        value = retrieved.get(key, {})
        if isinstance(value, Mapping):
            active.update(
                int(neuron)
                for neuron, times in value.items()
                if times and int(neuron) >= excitatory_count
            )
    return len(active)


def run_seed(seed: int, episode_count: int, recurrent_scales: Sequence[float]) -> dict[str, object]:
    base_memory = _new_memory(seed, 1.0)
    rows = _make_rows(seed, episode_count)
    assemblies: list[set[int]] = []
    payload_vectors: list[np.ndarray] = []
    for index, row in enumerate(rows):
        encoded = base_memory.encode_episode(
            dict(row["sql_row"]), tuple(row["graph_edge"]), episode_time=float(index),
            consolidate=False, train_ca1=True,
        )
        assemblies.append(set(encoded["ca3_active"]))
        payload_vectors.append(_payload_vector(base_memory, base_memory.episode_targets[int(encoded["engram_id"])]))
    candidate_payloads = np.stack(payload_vectors, axis=1)
    assembly_hash = hashlib.sha256(json.dumps([sorted(value) for value in assemblies]).encode()).hexdigest()
    memories = {float(scale): copy.deepcopy(base_memory) for scale in recurrent_scales}
    for scale, memory in memories.items():
        _scale_recurrent_synapses(memory, scale)

    per_query = []
    for target_index, row in enumerate(rows):
        target = assemblies[target_index]
        competitors = [assembly for index, assembly in enumerate(assemblies) if index != target_index]
        for scale in recurrent_scales:
            memory = memories[scale]
            ordinary = memory.retrieve(graph_cue=tuple(row["graph_edge"]), duration=30.0, use_dg=False)
            ordinary_cue_active = _window_spikes(ordinary, "ca3_cue_spikes", memory.ca3.n_e)
            oracle_coverage = min(1.0, float(len(ordinary_cue_active & target) / max(1, len(target))))
            # Apply the same recurrence scale to the oracle clone; stored weights and assemblies remain identical.
            oracle_memory = copy.deepcopy(base_memory)
            _scale_recurrent_synapses(oracle_memory, scale)
            oracle = _oracle_retrieval(oracle_memory, target, oracle_coverage, seed * 100000 + target_index)
            stages = {
                "cue": _window_spikes(ordinary, "ca3_cue_spikes", memory.ca3.n_e),
                "early": _window_spikes(ordinary, "ca3_early_post_cue_spikes", memory.ca3.n_e),
                "late": _window_spikes(ordinary, "ca3_late_post_cue_spikes", memory.ca3.n_e),
                "final_window": _window_spikes(ordinary, "ca3_late_post_cue_spikes", memory.ca3.n_e),
                "ever": set(ordinary["ca3_active"]),
            }
            inhibitory_counts = {
                "cue": _window_inhibitory_count(ordinary, "ca3_cue_spikes", memory.ca3.n_e),
                "early": _window_inhibitory_count(ordinary, "ca3_early_post_cue_spikes", memory.ca3.n_e),
                "late": _window_inhibitory_count(ordinary, "ca3_late_post_cue_spikes", memory.ca3.n_e),
                "ever": _ever_inhibitory_count(ordinary, memory.ca3.n_e),
            }
            stage_metrics = {}
            for stage_name, active in {**stages, **{"oracle_" + name: value for name, value in oracle["stages"].items()}}.items():
                rank = _assembly_candidate_rank(active, assemblies, target_index)
                stage_metrics[stage_name] = {
                    "active_count": float(len(active)),
                    "inhibitory_active_count": float(
                        oracle.get("inhibitory_counts", {}).get(
                            "late" if stage_name == "oracle_final_window"
                            else stage_name.removeprefix("oracle_"),
                            0,
                        )
                        if stage_name.startswith("oracle_")
                        else inhibitory_counts.get(
                            "late" if stage_name == "final_window" else stage_name,
                            0,
                        )
                    ),
                    "target_recall": float(len(active & target) / len(target)) if target else 0.0,
                    "target_precision": float(len(active & target) / len(active)) if active else 0.0,
                    "target_jaccard": _jaccard(active, target),
                    **rank,
                    **_margin(active, target, competitors),
                }
            oracle_readout = oracle_memory.ca1.decode(oracle["spikes"], duration=30.0)
            oracle_readout = oracle_readout[:min(oracle_memory.ca1.feature_dim, oracle_memory.ca1.n_ca1)]
            oracle_ca1_scores = _cosine_candidates(oracle_readout, candidate_payloads)
            per_query.append({
                "seed": seed,
                "episode_id": str(row["episode_id"]),
                "target_index": target_index,
                "recurrent_scale": float(scale),
                "stored_assembly_sha256": assembly_hash,
                "oracle_coverage_matched_to_cue_window": oracle_coverage,
                "ca1_scores": _candidate_score_rank(
                    _cosine_candidates(_reconstruction_vector(memory, ordinary), candidate_payloads),
                    target_index,
                ),
                "oracle_ca1_scores": _candidate_score_rank(oracle_ca1_scores, target_index),
                "stages": stage_metrics,
            })

    return {"seed": seed, "episode_count": episode_count, "stored_assembly_sha256": assembly_hash, "per_query": per_query}


def aggregate(seed_results: Sequence[Mapping[str, object]]) -> dict[str, object]:
    aggregate_result: dict[str, object] = {}
    scales = sorted({float(row["recurrent_scale"]) for seed in seed_results for row in seed["per_query"]})
    stages = (
        "cue", "early", "late", "final_window", "ever",
        "oracle_cue", "oracle_early", "oracle_late", "oracle_final_window", "oracle_ever",
    )
    for scale in scales:
        scale_result = {}
        rows = [row for seed in seed_results for row in seed["per_query"] if float(row["recurrent_scale"]) == scale]
        for stage in stages:
            metric_names = ("active_count", "inhibitory_active_count", "target_recall", "target_precision", "target_jaccard", "target_score", "distractor_score", "target_margin", "rank", "recall_at_1", "mrr")
            scale_result[stage] = {
                metric: float(np.mean([float(row["stages"][stage][metric]) for row in rows]))
                for metric in metric_names
            }
        scale_result["ca1_readout"] = {
            metric: float(np.mean([float(row["ca1_scores"][metric]) for row in rows]))
            for metric in ("rank", "recall_at_1", "mrr", "target_margin", "target_score", "distractor_score")
        }
        scale_result["oracle_ca1_readout"] = {
            metric: float(np.mean([float(row["oracle_ca1_scores"][metric]) for row in rows]))
            for metric in ("rank", "recall_at_1", "mrr", "target_margin", "target_score", "distractor_score")
        }
        aggregate_result[str(scale)] = scale_result
    return aggregate_result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--episodes", type=int, default=8)
    parser.add_argument("--recurrent-scales", nargs="+", type=float, default=[0.0, 0.25, 0.5, 1.0])
    parser.add_argument("--output-root", type=Path, default=ROOT / "outputs" / "recurrence_identity_study")
    args = parser.parse_args(argv)

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    run_dir = args.output_root / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    seed_results = []
    all_rows = []
    for seed_index, seed in enumerate(args.seeds):
        result = run_seed(seed, args.episodes, args.recurrent_scales)
        seed_results.append(result)
        all_rows.extend(result["per_query"])
        _write_json(run_dir / f"seed_{seed}.json", result)
        print(f"recurrence seed {seed_index + 1}/{len(args.seeds)} complete", flush=True)

    summary = {
        "run_id": run_id,
        "platform": platform.platform(),
        "python": sys.version,
        "seeds": args.seeds,
        "episode_count": args.episodes,
        "recurrent_scales": args.recurrent_scales,
        "aggregate": aggregate(seed_results),
        "status": "IDENTITY_RECURRENT_DIAGNOSTIC",
        "claim_limit": "This study compares target/distractor identity across recurrent scales; it is not a mechanism proposal.",
    }
    _write_json(run_dir / "summary.json", summary)
    _write_jsonl(run_dir / "per_query.jsonl", all_rows)

    lines = [
        "# Recurrent identity preservation study",
        "",
        "## CA3 stages",
        "",
        "Target identity metrics use excitatory CA3 cells only; inhibitory active-cell counts are shown separately.",
        "",
        "| Recurrent scale | Stage | E active cells | I active cells | Target recall | Target precision | Target Jaccard | Target margin | Candidate R@1 | Candidate MRR |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for scale, scale_result in summary["aggregate"].items():
        for stage, metrics in scale_result.items():
            if stage in {"ca1_readout", "oracle_ca1_readout"}:
                continue
            lines.append(
                f"| {float(scale):.2f} | {stage} | {metrics['active_count']:.2f} | "
                f"{metrics['inhibitory_active_count']:.2f} | "
                f"{metrics['target_recall']:.4f} | {metrics['target_precision']:.4f} | "
                f"{metrics['target_jaccard']:.4f} | {metrics['target_margin']:.4f} | "
                f"{metrics['recall_at_1']:.4f} | {metrics['mrr']:.4f} |"
            )
    lines.extend([
        "",
        "## CA1 candidate readout",
        "",
        "| Recurrent scale | Readout source | Candidate Recall@1 | MRR | Target margin |",
        "|---:|---|---:|---:|---:|",
    ])
    for scale, scale_result in summary["aggregate"].items():
        for key, label in (("ca1_readout", "ordinary cue"), ("oracle_ca1_readout", "coverage-matched oracle")):
            metrics = scale_result[key]
            lines.append(
                f"| {float(scale):.2f} | {label} | {metrics['recall_at_1']:.4f} | "
                f"{metrics['mrr']:.4f} | {metrics['target_margin']:.4f} |"
            )
    (run_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"run_dir": str(run_dir.resolve()), "status": summary["status"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
