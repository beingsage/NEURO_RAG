#!/usr/bin/env python3
"""Measure EC fan-out versus total drive with identical graph-source spikes."""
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

from spiking_multimodal_memory import MultiModalMemory  # noqa: E402


def _new_memory(seed: int, fanout: int) -> MultiModalMemory:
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
        ca3_recurrent_scale=0.0,
        ca3_neuron_backend="numpy",
        keep_episode_history=False,
        record_spike_traces=False,
        ec_ca3_fanout=fanout,
    )


def _route_graph_spikes(
    memory: MultiModalMemory, edge: tuple[int, str, int]
) -> dict[str, list[float]]:
    return {
        f"ec_graph:{int(neuron)}": [float(time) for time in times]
        for neuron, times in memory.graph_enc.encode(edge).items()
    }


def _match_effective_drive(
    memory: MultiModalMemory,
    input_spikes: Mapping[str, Sequence[float]],
    baseline: Mapping[str, Mapping[str, float]],
) -> dict[str, float]:
    factors = {}
    for source in input_spikes:
        synapses = memory.ca3.input_synapses.get(source, ())
        target = float(baseline.get(source, {}).get("effective_weight_sum", 0.0))
        current = float(sum(synapse.w * synapse.gain for synapse in synapses))
        if current == 0.0 and target > 0.0:
            raise RuntimeError(f"cannot match drive for {source}: zero realized fan-out")
        factor = target / current if current else 1.0
        for synapse in synapses:
            synapse.w = float(synapse.w * factor)
        factors[source] = float(factor)
    return factors


def _scale_drive(memory: MultiModalMemory, input_spikes: Mapping[str, Sequence[float]],
                 factor: float) -> None:
    for source in input_spikes:
        for synapse in memory.ca3.input_synapses.get(source, ()):
            synapse.w = float(synapse.w * factor)


def _measure(memory: MultiModalMemory, input_spikes: dict[str, list[float]]) -> dict[str, object]:
    profile = memory.input_pathway_profile(input_spikes)
    memory.ca3.reset()
    memory.ca3.run(30.0, input_spikes, M=0.0, record_pathway_currents=True)
    current = memory.ca3.last_run_stats["input_pathway_current_time_integral"]
    return {
        "input_profile": profile,
        "delivered_current_time_integral": current,
        "active_ca3_excitatory_cells": sorted(memory.ca3.get_active_neurons()),
        "active_ca3_excitatory_count": len(memory.ca3.get_active_neurons()),
        "inhibitory_spike_count": int(sum(
            1 for neuron in memory.ca3.neurons[memory.ca3.n_e:]
            if neuron.spike_times
        )),
    }


def run_seed(seed: int, edge: tuple[int, str, int] = (0, "WORKS_AT", 100)) -> dict[str, object]:
    baseline_memory = _new_memory(seed, fanout=4)
    baseline_spikes = _route_graph_spikes(baseline_memory, edge)
    baseline_profile = baseline_memory.input_pathway_profile(baseline_spikes)

    degree_memory = _new_memory(seed, fanout=8)
    degree_spikes = _route_graph_spikes(degree_memory, edge)
    if degree_spikes != baseline_spikes:
        raise RuntimeError("graph source spikes differ across routing conditions")
    matched_factors = _match_effective_drive(
        degree_memory, degree_spikes, baseline_profile
    )

    drive_memory = copy.deepcopy(baseline_memory)
    drive_factor = 1.5
    _scale_drive(drive_memory, baseline_spikes, drive_factor)

    conditions = {
        "baseline_fanout4": _measure(baseline_memory, baseline_spikes),
        "degree_only_fanout8_matched_effective_weight": _measure(
            degree_memory, degree_spikes
        ),
        "drive_only_fanout4_x1_5": _measure(drive_memory, baseline_spikes),
    }
    return {
        "seed": int(seed),
        "edge": list(edge),
        "source_spikes": {
            source: list(times) for source, times in baseline_spikes.items()
        },
        "source_spike_event_count": int(sum(map(len, baseline_spikes.values()))),
        "drive_match_factors_by_source": matched_factors,
        "drive_only_multiplier": drive_factor,
        "conditions": conditions,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "iteration012_routing_control")
    args = parser.parse_args()

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = args.output_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    results = []
    for seed in args.seeds:
        result = run_seed(seed)
        results.append(result)
        (run_dir / f"seed_{seed}.json").write_text(
            json.dumps(result, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        print(
            f"seed {seed}: " + json.dumps({
                condition: {
                    "edges": sum(
                        int(row["realized_edge_count"])
                        for row in result["conditions"][condition]["input_profile"].values()
                    ),
                    "effective_weight": sum(
                        float(row["effective_weight_sum"])
                        for row in result["conditions"][condition]["input_profile"].values()
                    ),
                    "current_integral": result["conditions"][condition]["delivered_current_time_integral"],
                    "active": result["conditions"][condition]["active_ca3_excitatory_count"],
                }
                for condition in result["conditions"]
            }, sort_keys=True),
            flush=True,
        )
    (run_dir / "summary.json").write_text(
        json.dumps({
            "run_id": run_id,
            "seeds": [int(seed) for seed in args.seeds],
            "results": results,
            "interpretation_limit": (
                "effective weight is matched per active source before simulation; "
                "delivered current-time integral is reported, not assumed equal"
            ),
        }, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"saved {run_dir}", flush=True)


if __name__ == "__main__":
    main()
