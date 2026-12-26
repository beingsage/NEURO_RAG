#!/usr/bin/env python3
"""Compare CA1 target, write, query, oracle and bias-only readouts."""
from __future__ import annotations

import argparse
import copy
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.run_recurrence_identity_study import (  # noqa: E402
    _make_rows,
    _new_memory,
    _oracle_retrieval,
    _window_spikes,
)


def _target_vector(memory, target: Mapping[str, object]) -> np.ndarray:
    vector = np.zeros(memory.ca1.feature_dim, dtype=np.float64)
    sql = np.asarray(target["sql_support"], dtype=np.float64)
    graph = np.asarray(target["graph_support"], dtype=np.float64)
    sql_size = min(len(sql), memory.ca1.sql_dim, len(vector))
    graph_size = min(
        len(graph),
        memory.ca1.graph_dim,
        max(0, len(vector) - memory.ca1.graph_offset),
    )
    vector[:sql_size] = sql[:sql_size]
    start = memory.ca1.graph_offset
    vector[start:start + graph_size] = graph[:graph_size]
    text = np.asarray(target.get("text_support", ()), dtype=np.float64)
    text_start = memory.ca1.text_offset
    text_size = min(
        len(text),
        memory.ca1.text_dim,
        max(0, len(vector) - text_start),
    )
    if text_size:
        vector[text_start:text_start + text_size] = text[:text_size]
    return vector


def _readout_vector(memory, spikes: Mapping[int, Sequence[float]], duration: float) -> np.ndarray:
    return np.asarray(
        memory.ca1.decode(dict(spikes), float(duration))[:memory.ca1.feature_dim],
        dtype=np.float64,
    )


def _cosine(left: np.ndarray, right: np.ndarray) -> float:
    denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
    return float(left @ right / denominator) if denominator > 1e-12 else 0.0


def _score_all(query: np.ndarray, targets: Sequence[np.ndarray], target_index: int) -> dict[str, object]:
    scores = [_cosine(query, candidate) for candidate in targets]
    target_score = scores[target_index]
    best = max(scores, default=0.0)
    ties = [
        index for index, value in enumerate(scores)
        if np.isclose(value, best, rtol=0.0, atol=1e-12)
    ]
    greater = sum(value > target_score + 1e-12 for value in scores)
    target_tie_count = sum(
        np.isclose(value, target_score, rtol=0.0, atol=1e-12)
        for value in scores
    )
    silent = float(np.linalg.norm(query)) <= 1e-12
    return {
        "candidate_scores": [float(value) for value in scores],
        "target_score": float(target_score),
        "target_margin": float(target_score - max(
            (value for index, value in enumerate(scores) if index != target_index),
            default=0.0,
        )),
        "target_rank": int(greater + 1),
        "top_candidate_indices": ties,
        "target_unique_win": bool(not silent and ties == [target_index]),
        "target_ties_for_first": bool(not silent and target_index in ties and len(ties) > 1),
        "silent": bool(silent),
    }


def run_seed(seed: int, episode_count: int = 8) -> dict[str, object]:
    memory = _new_memory(seed, 0.0)
    memory.record_spike_traces = True
    rows = _make_rows(seed, episode_count)
    for index, row in enumerate(rows):
        memory.encode_episode(
            dict(row["sql_row"]),
            tuple(row["graph_edge"]),
            episode_time=float(index),
            consolidate=False,
            train_ca1=True,
        )

    records = memory.episode_records
    targets = [
        _target_vector(memory, memory.episode_targets[record.engram_id])
        for record in records
    ]
    if any(not record.ca3_spikes for record in records):
        raise RuntimeError("CA1 positive control requires recorded write-time CA3 traces")

    per_query = []
    for target_index, (row, record, target) in enumerate(zip(rows, records, targets)):
        conditions: dict[str, dict[str, object]] = {}
        conditions["stored_target"] = _score_all(target, targets, target_index)
        write_vector = _readout_vector(memory, record.ca3_spikes, 50.0)
        conditions["write_trace"] = _score_all(write_vector, targets, target_index)

        ordinary = memory.retrieve(
            graph_cue=tuple(row["graph_edge"]),
            duration=30.0,
            use_dg=False,
        )
        ordinary_vector = _readout_vector(
            memory, ordinary["ca3_spikes"], float(ordinary["duration"])
        )
        conditions["ordinary_graph_query"] = _score_all(
            ordinary_vector, targets, target_index
        )

        ordinary_active = _window_spikes(
            ordinary, "ca3_cue_spikes", memory.ca3.n_e
        )
        coverage = len(ordinary_active & record.ca3_assembly) / max(
            1, len(record.ca3_assembly)
        )
        oracle_memory = copy.deepcopy(memory)
        oracle = _oracle_retrieval(
            oracle_memory,
            record.ca3_assembly,
            coverage,
            seed * 100000 + target_index,
        )
        oracle_vector = _readout_vector(
            memory, oracle["spikes"], 30.0
        )
        conditions["coverage_matched_oracle"] = _score_all(
            oracle_vector, targets, target_index
        )
        conditions["bias_only"] = _score_all(
            _readout_vector(memory, {}, 30.0), targets, target_index
        )

        per_query.append({
            "seed": int(seed),
            "target_index": int(target_index),
            "episode_id": str(row["episode_id"]),
            "target_assembly_size": int(len(record.ca3_assembly)),
            "ordinary_target_coverage": float(coverage),
            "conditions": conditions,
        })

    summary = {}
    for condition in ("stored_target", "write_trace", "ordinary_graph_query",
                      "coverage_matched_oracle", "bias_only"):
        rows_for_condition = [row["conditions"][condition] for row in per_query]
        summary[condition] = {
            "query_count": len(rows_for_condition),
            "unique_target_wins": sum(bool(row["target_unique_win"]) for row in rows_for_condition),
            "target_ties_for_first": sum(bool(row["target_ties_for_first"]) for row in rows_for_condition),
            "target_losses": sum(
                not bool(row["target_unique_win"] or row["target_ties_for_first"])
                for row in rows_for_condition
            ),
            "silent_queries": sum(bool(row["silent"]) for row in rows_for_condition),
            "mean_target_margin": float(np.mean([
                float(row["target_margin"]) for row in rows_for_condition
            ])) if rows_for_condition else 0.0,
        }
    return {
        "seed": int(seed),
        "episode_count": len(rows),
        "readout_layout": {
            "sql_offset": 0,
            "sql_dim": int(memory.ca1.sql_dim),
            "graph_offset": int(memory.ca1.graph_offset),
            "graph_dim": int(memory.ca1.graph_dim),
            "text_offset": int(memory.ca1.text_offset),
            "text_dim": int(memory.ca1.text_dim),
            "scoring": "cosine on the configured CA1 feature vector",
        },
        "summary": summary,
        "per_query": per_query,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--episodes", type=int, default=8)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "iteration012_ca1_control")
    args = parser.parse_args()

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = args.output_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    seed_summaries = []
    for seed in args.seeds:
        result = run_seed(seed, args.episodes)
        seed_summaries.append(result["summary"])
        (run_dir / f"seed_{seed}.json").write_text(
            json.dumps(result, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        print(f"seed {seed}: {json.dumps(result['summary'], sort_keys=True)}", flush=True)

    aggregate = {
        "run_id": run_id,
        "seeds": [int(seed) for seed in args.seeds],
        "episodes_per_seed": int(args.episodes),
        "conditions": {},
    }
    for condition in seed_summaries[0]:
        rows = [summary[condition] for summary in seed_summaries]
        aggregate["conditions"][condition] = {
            "query_count": sum(int(row["query_count"]) for row in rows),
            "unique_target_wins": sum(int(row["unique_target_wins"]) for row in rows),
            "target_ties_for_first": sum(int(row["target_ties_for_first"]) for row in rows),
            "target_losses": sum(int(row["target_losses"]) for row in rows),
            "silent_queries": sum(int(row["silent_queries"]) for row in rows),
        }
    (run_dir / "summary.json").write_text(
        json.dumps(aggregate, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"saved {run_dir}", flush=True)


if __name__ == "__main__":
    main()
