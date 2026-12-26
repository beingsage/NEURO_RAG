#!/usr/bin/env python3
"""Oracle-controlled CA3 attractor-basin diagnostic."""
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


def _jaccard(left: set[int], right: set[int]) -> float:
    if not left and not right:
        return 1.0
    union = left | right
    return float(len(left & right) / len(union)) if union else 0.0


def make_rows(seed: int, count: int) -> list[dict[str, object]]:
    rng = np.random.RandomState(seed * 104729 + 8071)
    rows = []
    for index in range(count):
        person = int(index // 4)
        organization = int(index % 4)
        rows.append({
            "episode_id": f"s{seed}-e{index:03d}",
            "sql_row": {
                "age": int(rng.randint(21, 67)),
                "salary": int(rng.randint(42000, 218001)),
                "city": CITIES[int(rng.randint(0, len(CITIES)))],
                "role": ROLES[int(rng.randint(0, len(ROLES)))],
                "dept": f"d{seed}-{index:03d}",
            },
            "graph_edge": (person, RELATIONS[index % len(RELATIONS)], 100 + organization),
        })
    return rows


def new_memory(seed: int) -> MultiModalMemory:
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


def oracle_probe(memory: MultiModalMemory, target: set[int], coverage: float, rng_seed: int) -> dict[str, float]:
    rng = np.random.RandomState(rng_seed)
    target = {int(neuron) for neuron in target if 0 <= int(neuron) < memory.ca3.n_e}
    if not target:
        return {"target_jaccard": 0.0, "target_overlap": 0.0, "coverage": float(coverage), "active_count": 0.0}
    count = max(1, int(round(len(target) * coverage)))
    stimulated = set(int(neuron) for neuron in rng.choice(sorted(target), size=count, replace=False))

    oracle_input: dict[str, list[float]] = {}
    for index, neuron in enumerate(sorted(stimulated)):
        pre_id = f"oracle:{rng_seed}:{index}"
        memory.ca3.add_input_synapse(pre_id, neuron, weight=2.0, delay=0.5, gain=60.0)
        oracle_input[pre_id] = [0.5]

    memory.ca3.reset()
    memory.ca3.run(10.0, oracle_input, M=0.0)
    active = memory.ca3.get_active_neurons(threshold=1)
    overlap = len(active & target)
    return {
        "target_jaccard": _jaccard(active, target),
        "target_overlap": float(overlap / len(target)),
        "coverage": float(coverage),
        "active_count": float(len(active)),
    }


def run_seed(seed: int, episode_count: int, coverages: Sequence[float]) -> dict[str, object]:
    memory = new_memory(seed)
    rows = make_rows(seed, episode_count)
    assemblies = []
    for index, row in enumerate(rows):
        encoded = memory.encode_episode(
            dict(row["sql_row"]),
            tuple(row["graph_edge"]),
            episode_time=float(index),
            consolidate=False,
            train_ca1=False,
        )
        assemblies.append(set(encoded["ca3_active"]))

    by_coverage: dict[str, list[dict[str, float]]] = {str(value): [] for value in coverages}
    for target_index, target in enumerate(assemblies):
        for coverage in coverages:
            result = oracle_probe(memory, target, coverage, seed * 100000 + target_index)
            by_coverage[str(coverage)].append(result)

    aggregated = {}
    for coverage, values in by_coverage.items():
        aggregated[coverage] = {
            "target_overlap_mean": float(np.mean([value["target_overlap"] for value in values])),
            "target_jaccard_mean": float(np.mean([value["target_jaccard"] for value in values])),
            "active_count_mean": float(np.mean([value["active_count"] for value in values])),
        }
    return {"seed": seed, "episode_count": episode_count, "coverages": aggregated}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--episodes", type=int, default=16)
    parser.add_argument("--coverages", nargs="+", type=float, default=[0.25, 0.50, 0.75, 1.00])
    parser.add_argument("--output-root", type=Path, default=ROOT / "outputs" / "ca3_attractor_study")
    args = parser.parse_args(argv)

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    run_dir = args.output_root / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    seed_results = []
    for seed_index, seed in enumerate(args.seeds):
        result = run_seed(seed, args.episodes, args.coverages)
        seed_results.append(result)
        _write_json(run_dir / f"seed_{seed}.json", result)
        print(f"basin seed {seed_index + 1}/{len(args.seeds)} complete", flush=True)
    coverage_summary = {}
    for coverage in args.coverages:
        key = str(coverage)
        rows = [seed["coverages"][key] for seed in seed_results]
        coverage_summary[key] = {
            "target_overlap_mean": float(np.mean([row["target_overlap_mean"] for row in rows])),
            "target_jaccard_mean": float(np.mean([row["target_jaccard_mean"] for row in rows])),
            "active_count_mean": float(np.mean([row["active_count_mean"] for row in rows])),
        }
    summary = {
        "run_id": run_id,
        "platform": platform.platform(),
        "python": sys.version,
        "seeds": args.seeds,
        "episode_count": args.episodes,
        "coverages": args.coverages,
        "seed_results": seed_results,
        "coverage_summary": coverage_summary,
        "status": "ORACLE_DIAGNOSTIC",
        "claim_limit": "Oracle stimulation measures basin behavior only; it is not deployable retrieval.",
    }
    _write_json(run_dir / "summary.json", summary)
    table = [
        "# CA3 oracle attractor-basin study",
        "",
        "Oracle stimulation measures attractor completion after cue removal; it is not deployable retrieval.",
        "",
        "| Target stimulated | Target overlap | Target Jaccard | Active neurons |",
        "|---:|---:|---:|---:|",
    ]
    for coverage in args.coverages:
        metrics = coverage_summary[str(coverage)]
        table.append(
            f"| {coverage:.0%} | {metrics['target_overlap_mean']:.4f} | "
            f"{metrics['target_jaccard_mean']:.4f} | {metrics['active_count_mean']:.2f} |"
        )
    (run_dir / "summary.md").write_text("\n".join(table) + "\n", encoding="utf-8")
    print(json.dumps({"run_dir": str(run_dir.resolve()), "status": summary["status"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
