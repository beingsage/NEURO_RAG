#!/usr/bin/env python3
"""Compare recurrent CA3 identity margins with matched static associative readouts."""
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
    path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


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


def _graph_feature(memory: MultiModalMemory, graph_edge: tuple) -> np.ndarray:
    vector = np.zeros(memory.graph_enc.TOTAL, dtype=np.float64)
    for neuron, times in memory.graph_enc.encode(graph_edge).items():
        if times:
            vector[int(neuron)] = float(len(times))
    return vector


def _margin(scores: np.ndarray, target: int) -> dict[str, float]:
    target_score = float(scores[target])
    wrong = np.delete(scores, target)
    distractor_score = float(np.max(wrong)) if wrong.size else 0.0
    return {
        "target_score": target_score,
        "distractor_score": distractor_score,
        "target_margin": target_score - distractor_score,
    }


def _rank(scores: np.ndarray, target: int) -> dict[str, float]:
    values = np.asarray(scores, dtype=np.float64)
    if not values.size or float(np.max(np.abs(values), initial=0.0)) <= 1e-12:
        return {"recall_at_1": 0.0, "mrr": 0.0}
    target_score = float(values[target])
    greater = int(np.count_nonzero(values > target_score + 1e-10))
    tied = max(1, int(np.count_nonzero(np.isclose(values, target_score, rtol=0.0, atol=1e-10))))
    expected_rank = greater + (tied + 1.0) / 2.0
    return {"recall_at_1": float(1.0 / tied) if greater == 0 else 0.0, "mrr": float(1.0 / expected_rank)}


def run_seed(seed: int, episode_count: int) -> dict[str, object]:
    memory = MultiModalMemory(
        use_text=False, seed=seed, ca3_exc=128, ca3_inh=32,
        dg_output_dim=256, dg_target_sparsity=0.05, dg_bridge_fanout=8,
        ca1_train_epochs=1, ca1_relation_lr=0.0,
        ca3_neuron_backend="numpy", keep_episode_history=True,
        record_spike_traces=False,
    )
    rows = _make_rows(seed, episode_count)
    assemblies = []
    for index, row in enumerate(rows):
        encoded = memory.encode_episode(
            dict(row["sql_row"]), tuple(row["graph_edge"]), episode_time=float(index),
            consolidate=False, train_ca1=True,
        )
        assemblies.append(set(encoded["ca3_active"]))

    cues = np.asarray([_graph_feature(memory, row["graph_edge"]) for row in rows], dtype=np.float64)
    assembly_matrix = np.zeros((memory.ca3.n_e, episode_count), dtype=np.float64)
    for column, assembly in enumerate(assemblies):
        for neuron in assembly:
            assembly_matrix[int(neuron), column] = 1.0

    nearest_scores = np.zeros((episode_count, episode_count), dtype=np.float64)
    for query_index, cue in enumerate(cues):
        cue_norm = float(np.linalg.norm(cue))
        for target_index, candidate in enumerate(cues):
            denominator = cue_norm * float(np.linalg.norm(candidate))
            nearest_scores[query_index, target_index] = float(cue @ candidate / denominator) if denominator else 0.0

    static_linear_kernel_scores = cues @ cues.T

    per_query = []
    for target_index in range(episode_count):
        nearest = _margin(nearest_scores[target_index], target_index)
        nearest_rank = _rank(nearest_scores[target_index], target_index)
        linear_kernel = _margin(static_linear_kernel_scores[target_index], target_index)
        linear_kernel_rank = _rank(static_linear_kernel_scores[target_index], target_index)
        retrieved = memory.retrieve(graph_cue=tuple(rows[target_index]["graph_edge"]), duration=30.0, use_dg=False)
        active = set(retrieved["ca3_active"])
        target = assemblies[target_index]
        recurrent_scores = np.asarray([
            memory._jaccard(active, assembly) for assembly in assemblies
        ], dtype=np.float64)
        recurrent_target_score = float(recurrent_scores[target_index])
        recurrent_distractor_score = float(
            np.max(np.delete(recurrent_scores, target_index), initial=0.0)
        )
        per_query.append({
            "seed": seed,
            "episode_id": str(rows[target_index]["episode_id"]),
            "nearest_neighbor": {**nearest, **nearest_rank},
            "static_linear_kernel": {**linear_kernel, **linear_kernel_rank},
            "recurrent": {
                "target_recall": float(len(active & target) / len(target)) if target else 0.0,
                "target_score": recurrent_target_score,
                "distractor_score": recurrent_distractor_score,
                "target_margin": recurrent_target_score - recurrent_distractor_score,
                "active_count": float(len(active)),
                **_rank(recurrent_scores, target_index),
            },
        })
    return {"seed": seed, "episode_count": episode_count, "per_query": per_query}


def aggregate(seed_results: Sequence[Mapping[str, object]]) -> dict[str, object]:
    methods = ("nearest_neighbor", "static_linear_kernel", "recurrent")
    output = {}
    all_rows = [row for seed in seed_results for row in seed["per_query"]]
    for method in methods:
        if method == "recurrent":
            output[method] = {
                "target_recall": float(np.mean([row[method]["target_recall"] for row in all_rows])),
                "target_score": float(np.mean([row[method]["target_score"] for row in all_rows])),
                "distractor_score": float(np.mean([row[method]["distractor_score"] for row in all_rows])),
                "target_margin": float(np.mean([row[method]["target_margin"] for row in all_rows])),
                "active_count": float(np.mean([row[method]["active_count"] for row in all_rows])),
            }
        else:
            output[method] = {
                "target_score": float(np.mean([row[method]["target_score"] for row in all_rows])),
                "distractor_score": float(np.mean([row[method]["distractor_score"] for row in all_rows])),
                "target_margin": float(np.mean([row[method]["target_margin"] for row in all_rows])),
                "recall_at_1": float(np.mean([row[method]["recall_at_1"] for row in all_rows])),
                "mrr": float(np.mean([row[method]["mrr"] for row in all_rows])),
            }
        if method == "recurrent":
            output[method]["recall_at_1"] = float(np.mean([row[method]["recall_at_1"] for row in all_rows]))
            output[method]["mrr"] = float(np.mean([row[method]["mrr"] for row in all_rows]))
    return output


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--episodes", type=int, default=8)
    parser.add_argument("--output-root", type=Path, default=ROOT / "outputs" / "static_identity_study")
    args = parser.parse_args(argv)

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    run_dir = args.output_root / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    seed_results = [run_seed(seed, args.episodes) for seed in args.seeds]
    summary = {
        "run_id": run_id,
        "seeds": args.seeds,
        "episode_count": args.episodes,
        "aggregate": aggregate(seed_results),
        "seed_results": seed_results,
        "status": "STATIC_IDENTITY_DIAGNOSTIC",
    }
    _write_json(run_dir / "summary.json", summary)
    all_rows = [row for result in seed_results for row in result["per_query"]]
    _write_jsonl(run_dir / "per_query.jsonl", all_rows)
    aggregate_data = summary["aggregate"]
    lines = [
        "# Static versus recurrent identity study",
        "",
        "The same episode cues and candidate set are scored by graph-cue nearest-neighbor (cosine), a static linear-kernel (dot product), and recurrent CA3 (assembly Jaccard). Recall@1 and MRR are comparable ranking metrics; score and margin units differ by method. The static methods have access to candidate cues and are not learned associative memories.",
        "",
        "| Method | Recall@1 | MRR | Mean target score | Mean strongest-distractor score | Mean target margin |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    methods = (
        ("nearest_neighbor", "Graph-cue nearest-neighbor"),
        ("static_linear_kernel", "Static linear kernel"),
        ("recurrent", "Recurrent CA3"),
    )
    for method, label in methods:
        metrics = aggregate_data[method]
        lines.append(
            f"| {label} | {metrics['recall_at_1']:.4f} | {metrics['mrr']:.4f} | "
            f"{metrics['target_score']:.4f} | {metrics['distractor_score']:.4f} | "
            f"{metrics['target_margin']:.4f} |"
        )
    lines.extend([
        "",
        "## Per-seed ranking results",
        "",
        "| Seed | Nearest-neighbor R@1/MRR | Static-kernel R@1/MRR | Recurrent CA3 R@1/MRR |",
        "|---:|---:|---:|---:|",
    ])
    for result in seed_results:
        metrics = aggregate([result])
        lines.append(
            f"| {result['seed']} | "
            f"{metrics['nearest_neighbor']['recall_at_1']:.4f}/{metrics['nearest_neighbor']['mrr']:.4f} | "
            f"{metrics['static_linear_kernel']['recall_at_1']:.4f}/{metrics['static_linear_kernel']['mrr']:.4f} | "
            f"{metrics['recurrent']['recall_at_1']:.4f}/{metrics['recurrent']['mrr']:.4f} |"
        )
    lines.extend([
        "",
        f"Seeds: {', '.join(str(seed) for seed in args.seeds)}; episodes per seed: {args.episodes}.",
        "This is a small synthetic identity diagnostic, not evidence that the recurrent architecture should be replaced.",
    ])
    (run_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"run_dir": str(run_dir.resolve()), "status": summary["status"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
