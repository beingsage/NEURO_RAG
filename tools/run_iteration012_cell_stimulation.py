#!/usr/bin/env python3
"""Compare matched stimulation of shared, distinctive and random CA3 cells."""
from __future__ import annotations

import argparse
import copy
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.run_recurrence_identity_study import (  # noqa: E402
    _active_between,
    _jaccard,
    _make_rows,
    _new_memory,
)

GROUPS = (
    "shared_many",
    "distinctive_from_closest",
    "random_target",
    "ordinary_graph_query",
)


def _candidate_scores(active: set[int], assemblies: Sequence[set[int]],
                      target_index: int) -> dict[str, object]:
    candidates = []
    for candidate_index, assembly in enumerate(assemblies):
        shared = len(active & assembly)
        union = len(active | assembly)
        candidates.append({
            "candidate_index": candidate_index,
            "shared_cell_count": shared,
            "jaccard": float(shared / union) if union else 1.0,
        })
    result = {}
    for metric in ("shared_cell_count", "jaccard"):
        scores = [float(row[metric]) for row in candidates]
        best = max(scores, default=0.0)
        top = [index for index, value in enumerate(scores)
               if np.isclose(value, best, rtol=0.0, atol=1e-12)]
        target_score = scores[target_index]
        target_top = target_index in top
        silent = not active
        result[metric] = {
            "status": (
                "silent" if silent else
                "loss" if target_score < best - 1e-12 else
                "unique_win" if len(top) == 1 else
                "tie_for_first"
            ),
            "target_score": target_score,
            "best_distractor_score": max(
                (value for index, value in enumerate(scores) if index != target_index),
                default=0.0,
            ),
            "target_margin": target_score - max(
                (value for index, value in enumerate(scores) if index != target_index),
                default=0.0,
            ),
            "top_candidate_indices": top,
            "target_in_top": bool(target_top and not silent),
        }
    return result


def _stimulate(memory, cells: set[int], seed: int) -> dict[str, object]:
    input_spikes = {}
    for offset, neuron in enumerate(sorted(cells)):
        source = f"oracle:{seed}:{offset}"
        memory.ca3.add_input_synapse(
            source, int(neuron), weight=2.0, delay=0.5, gain=60.0
        )
        input_spikes[source] = [0.5]
    memory.ca3.reset()
    memory.ca3.run(
        10.0,
        input_spikes,
        M=0.0,
        record_pathway_currents=True,
    )
    direct_current = memory.ca3.last_run_stats[
        "input_pathway_current_time_integral"
    ].get("other", {})
    input_delivery = memory.ca3.last_input_delivery.get("other", {})
    memory.ca3.run(10.0, {}, M=0.0)
    memory.ca3.run(10.0, {}, M=0.0)
    spikes = {
        index: list(neuron.spike_times)
        for index, neuron in enumerate(memory.ca3.neurons[:memory.ca3.n_e])
        if neuron.spike_times
    }
    return {
        "spikes": spikes,
        "cue": _active_between(spikes, 0.0, 10.0),
        "early_post_cue": _active_between(spikes, 10.0, 20.0),
        "late_post_cue": _active_between(spikes, 20.0, 30.0),
        "inhibitory_spiking_cells": sum(
            bool(neuron.spike_times) for neuron in memory.ca3.neurons[memory.ca3.n_e:]
        ),
        "direct_current_time_integral": direct_current,
        "direct_input_delivery": input_delivery,
    }


def _matched_groups(
    rng: np.random.RandomState,
    shared_pool: set[int],
    distinctive_pool: set[int],
    target: set[int],
    count: int,
    propensities: Mapping[int, int],
    recurrent_degrees: Mapping[int, int],
) -> dict[str, set[int]]:
    def candidate_samples(pool: set[int]) -> list[set[int]]:
        if len(pool) == count:
            return [set(pool)]
        return [
            set(int(cell) for cell in rng.choice(sorted(pool), size=count, replace=False))
            for _ in range(64)
        ]

    pools = {
        "shared_many": candidate_samples(shared_pool),
        "distinctive_from_closest": candidate_samples(distinctive_pool),
        "random_target": candidate_samples(target),
    }

    target_activity = np.asarray([propensities.get(cell, 0) for cell in target], dtype=float)
    target_degrees = np.asarray([recurrent_degrees.get(cell, 0) for cell in target], dtype=float)
    scales = np.asarray([
        max(1.0, float(np.std(target_activity))),
        max(1.0, float(np.std(target_degrees))),
    ])

    def signature(cells: set[int]) -> np.ndarray:
        return np.asarray([
            float(np.mean([propensities.get(cell, 0) for cell in cells])),
            float(np.mean([recurrent_degrees.get(cell, 0) for cell in cells])),
        ])

    signatures = {
        group: [signature(cells) for cells in samples]
        for group, samples in pools.items()
    }
    best: tuple[float, int, int, int] | None = None
    for shared_index, shared in enumerate(signatures["shared_many"]):
        for distinctive_index, distinctive in enumerate(signatures["distinctive_from_closest"]):
            midpoint = (shared + distinctive) / 2.0
            random_index = min(
                range(len(signatures["random_target"])),
                key=lambda index: float(np.sum(
                    ((signatures["random_target"][index] - midpoint) / scales) ** 2
                )),
            )
            random_signature = signatures["random_target"][random_index]
            objective = sum(
                float(np.sum(((left - right) / scales) ** 2))
                for left, right in (
                    (shared, distinctive),
                    (shared, random_signature),
                    (distinctive, random_signature),
                )
            )
            candidate = (objective, shared_index, distinctive_index, random_index)
            if best is None or candidate < best:
                best = candidate
    if best is None:
        raise RuntimeError("no matched stimulation groups could be sampled")
    _, shared_index, distinctive_index, random_index = best
    return {
        "shared_many": pools["shared_many"][shared_index],
        "distinctive_from_closest": pools["distinctive_from_closest"][distinctive_index],
        "random_target": pools["random_target"][random_index],
    }


def run_seed(seed: int, episode_count: int = 8, draws: int = 3,
             recurrent_scale: float = 1.0) -> dict[str, object]:
    memory = _new_memory(seed, recurrent_scale)
    memory.record_spike_traces = True
    rows = _make_rows(seed, episode_count)
    assemblies: list[set[int]] = []
    for index, row in enumerate(rows):
        encoded = memory.encode_episode(
            dict(row["sql_row"]),
            tuple(row["graph_edge"]),
            episode_time=float(index),
            consolidate=False,
            train_ca1=False,
        )
        assemblies.append(set(int(cell) for cell in encoded["ca3_active"]))

    per_query = []
    propensities = Counter()
    for record in memory.episode_records:
        for neuron, times in record.ca3_spikes.items():
            propensities[int(neuron)] += len(times)
    recurrent_degrees = {
        neuron: sum(
            1 for synapse in memory.ca3.outgoing[neuron]
            if str(synapse.pre).isdigit() and 0 <= int(synapse.pre) < memory.ca3.n_e
        )
        for neuron in range(memory.ca3.n_e)
    }

    for target_index, row in enumerate(rows):
        target = assemblies[target_index]
        rival_scores = [
            (_jaccard(target, assembly), index)
            for index, assembly in enumerate(assemblies)
            if index != target_index
        ]
        closest_rival_similarity, closest_rival_index = max(
            rival_scores, default=(0.0, target_index)
        )
        closest_rival = assemblies[closest_rival_index]
        popularity = {
            cell: sum(cell in assembly for index, assembly in enumerate(assemblies)
                      if index != target_index)
            for cell in target
        }
        max_popularity = max(popularity.values(), default=0)
        shared_pool = {
            cell for cell, count in popularity.items()
            if count > 0 and count >= max(1, int(np.ceil(max_popularity / 2)))
        }
        distinctive_pool = target - closest_rival
        if not shared_pool:
            shared_pool = target & closest_rival
        group_size = min(8, len(shared_pool), len(distinctive_pool), len(target))
        if group_size < 1:
            per_query.append({
                "target_index": target_index,
                "episode_id": str(row["episode_id"]),
                "status": "ineligible_no_matched_shared_and_distinctive_cells",
                "target_assembly_size": len(target),
                "closest_rival_index": closest_rival_index,
                "closest_rival_jaccard": float(closest_rival_similarity),
            })
            continue

        draw_rows = []
        ordinary_result = memory.retrieve(
            graph_cue=tuple(row["graph_edge"]),
            duration=30.0,
            use_dg=False,
        )
        ordinary_stages = {
            "cue": {
                int(neuron) for neuron, times in ordinary_result.get("ca3_cue_spikes", {}).items()
                if 0 <= int(neuron) < memory.ca3.n_e and times
            },
            "early_post_cue": {
                int(neuron) for neuron, times in ordinary_result.get("ca3_early_post_cue_spikes", {}).items()
                if 0 <= int(neuron) < memory.ca3.n_e and times
            },
            "late_post_cue": {
                int(neuron) for neuron, times in ordinary_result.get("ca3_late_post_cue_spikes", {}).items()
                if 0 <= int(neuron) < memory.ca3.n_e and times
            },
        }
        for draw in range(draws):
            rng = np.random.RandomState(seed * 100000 + target_index * 100 + draw)
            selections = _matched_groups(
                rng,
                shared_pool,
                distinctive_pool,
                target,
                group_size,
                propensities,
                recurrent_degrees,
            )
            common_pool = set(range(memory.ca3.n_e)) - set().union(*selections.values())
            masked_assemblies = [assembly & common_pool for assembly in assemblies]
            conditions = {}
            for group_name in GROUPS:
                if group_name == "ordinary_graph_query":
                    stimulated = set()
                    trial = {
                        "inhibitory_spiking_cells": int(
                            ordinary_result.get("activity_stats", {}).get(
                                "inhibitory_spiking_cells", 0
                            )
                        )
                    }
                    trial_stages = ordinary_stages
                else:
                    stimulated = selections[group_name]
                    trial_memory = copy.deepcopy(memory)
                    trial = _stimulate(
                        trial_memory, stimulated,
                        seed * 100000 + target_index * 100 + draw,
                    )
                    trial_stages = trial
                stage_scores = {}
                for stage in ("cue", "early_post_cue", "late_post_cue"):
                    active = trial_stages[stage]
                    stage_scores[stage] = {
                        "full_population": _candidate_scores(active, assemblies, target_index),
                        "common_unstimulated_pool": _candidate_scores(
                            active & common_pool, masked_assemblies, target_index
                        ),
                        "active_cell_count": len(active),
                        "active_target_precision": (
                            len(active & target) / len(active) if active else 0.0
                        ),
                        "active_target_recall": (
                            len(active & target) / len(target) if target else 0.0
                        ),
                        "common_pool_active_cell_count": len(active & common_pool),
                    }
                conditions[group_name] = {
                    "stimulated_cells": sorted(stimulated),
                    "mean_prior_spikes": (
                        float(np.mean([propensities[cell] for cell in stimulated]))
                        if stimulated else None
                    ),
                    "mean_recurrent_out_degree": (
                        float(np.mean([recurrent_degrees[cell] for cell in stimulated]))
                        if stimulated else None
                    ),
                    "stage_scores": stage_scores,
                    "inhibitory_spiking_cells": int(trial["inhibitory_spiking_cells"]),
                    "direct_current_time_integral": trial.get(
                        "direct_current_time_integral"
                    ),
                    "direct_input_delivery": trial.get("direct_input_delivery"),
                    "equal_pulse_budget": len(stimulated) if group_name != "ordinary_graph_query" else None,
                    "pulse_times_ms": [0.5],
                    "pulse_weight": 2.0,
                    "pulse_delay_ms": 0.5,
                    "pulse_gain": 60.0,
                }
            draw_rows.append({
                "draw": draw,
                "common_unstimulated_pool_size": len(common_pool),
                "conditions": conditions,
            })
        per_query.append({
            "target_index": target_index,
            "episode_id": str(row["episode_id"]),
            "status": "measured",
            "target_assembly_size": len(target),
            "closest_rival_index": closest_rival_index,
            "closest_rival_jaccard": float(closest_rival_similarity),
            "stimulation_group_size": group_size,
            "shared_pool_size": len(shared_pool),
            "distinctive_pool_size": len(distinctive_pool),
            "draws": draw_rows,
        })
    result = {
        "seed": seed,
        "episode_count": len(rows),
        "draw_count": int(draws),
        "group_definitions": {
            "shared_many": "target cells occurring in many other stored assemblies",
            "distinctive_from_closest": "target cells absent from the closest rival selected by stored assembly Jaccard",
            "random_target": "uniform sample from the target assembly",
        },
        "ca3_recurrent_scale": float(recurrent_scale),
        "stimulus": {
            "pulses_per_cell": 1,
            "pulse_times_ms": [0.5],
            "synaptic_weight": 2.0,
            "delay_ms": 0.5,
            "gain": 60.0,
        },
        "per_query": per_query,
    }
    summary = {}
    for group_name in GROUPS:
        for stage in ("cue", "early_post_cue", "late_post_cue"):
            for pool_name in ("full_population", "common_unstimulated_pool"):
                observations = [
                    draw_row["conditions"][group_name]["stage_scores"][stage][pool_name]
                    for query in per_query
                    if query.get("status") == "measured"
                    for draw_row in query["draws"]
                ]
                for metric in ("shared_cell_count", "jaccard"):
                    metric_rows = [row[metric] for row in observations]
                    summary[f"{group_name}/{stage}/{pool_name}/{metric}"] = {
                        "trial_count": len(metric_rows),
                        "unique_wins": sum(row["status"] == "unique_win" for row in metric_rows),
                        "ties_for_first": sum(row["status"] == "tie_for_first" for row in metric_rows),
                        "losses": sum(row["status"] in {"loss", "silent"} for row in metric_rows),
                        "silent_trials": sum(row["status"] == "silent" for row in metric_rows),
                        "mean_target_margin": float(np.mean([
                            float(row["target_margin"]) for row in metric_rows
                        ])) if metric_rows else 0.0,
                    }
    result["summary"] = summary
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--episodes", type=int, default=8)
    parser.add_argument("--draws", type=int, default=3)
    parser.add_argument("--recurrent-scale", type=float, default=1.0)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "iteration012_cell_stimulation")
    args = parser.parse_args()

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = args.output_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    seed_summaries = {}
    for seed in args.seeds:
        result = run_seed(seed, args.episodes, args.draws, args.recurrent_scale)
        seed_summaries[str(seed)] = result["summary"]
        path = run_dir / f"seed_{seed}.json"
        path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        measured = sum(row.get("status") == "measured" for row in result["per_query"])
        print(f"seed {seed}: measured_queries={measured}/{len(result['per_query'])}", flush=True)
    (run_dir / "summary.json").write_text(
        json.dumps({
            "seeds": [int(seed) for seed in args.seeds],
            "episodes_per_seed": int(args.episodes),
            "draws_per_query": int(args.draws),
            "per_seed": seed_summaries,
        }, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"saved {run_dir}", flush=True)


if __name__ == "__main__":
    main()
