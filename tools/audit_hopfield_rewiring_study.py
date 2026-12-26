#!/usr/bin/env python3
"""Validate a mechanism-pilot run and write a stage-gate decision report."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


CONDITIONS = ("current_replay", "assembly_16", "random_swaps", "targeted_swaps")
RECALL_METRIC = "ca3_expected_recall_at_1"


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if line.strip():
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise ValueError(f"Expected an object at {path}:{line_number}")
                rows.append(value)
    return rows


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _bootstrap_ci(values: Sequence[float], seed: int, samples: int = 20_000) -> list[float] | None:
    vector = np.asarray(values, dtype=np.float64)
    if vector.size < 2:
        return None
    rng = np.random.RandomState(seed)
    sampled = rng.randint(0, vector.size, size=(samples, vector.size))
    means = vector[sampled].mean(axis=1)
    return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]


def audit(run_dir: Path, *, recall_gate: float = 0.80) -> dict[str, Any]:
    config_path = run_dir / "config.json"
    summary_path = run_dir / "summary.json"
    manifest_path = run_dir / "manifest.json"
    query_path = run_dir / "per_query.jsonl"
    adaptation_path = run_dir / "adaptations.jsonl"
    for path in (config_path, summary_path, manifest_path, query_path, adaptation_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    config = _read_json(config_path)
    summary = _read_json(summary_path)
    manifest = _read_json(manifest_path)
    query_rows = _read_jsonl(query_path)
    adaptation_rows = _read_jsonl(adaptation_path)
    stream_count = int(config["stream_count"])
    episodes = int(config["episodes"])
    seeds = sorted({int(row["seed"]) for row in query_rows})
    expected_count = stream_count * episodes * len(CONDITIONS)
    counts = Counter((int(row["seed"]), str(row["condition"])) for row in query_rows)
    row_count_ok = len(query_rows) == expected_count and len(seeds) == stream_count
    per_arm_counts_ok = all(
        counts[(seed, condition)] == episodes
        for seed in seeds for condition in CONDITIONS
    )
    query_keys = {
        condition: {
            (int(row["seed"]), str(row["episode_id"]))
            for row in query_rows if row["condition"] == condition
        }
        for condition in CONDITIONS
    }
    matched_keys_ok = all(query_keys[condition] == query_keys[CONDITIONS[0]] for condition in CONDITIONS)
    unique_keys_ok = all(len(query_keys[condition]) == stream_count * episodes for condition in CONDITIONS)
    expected_adaptation_count = stream_count * episodes * 2
    adaptation_count_ok = (
        len(adaptation_rows) == expected_adaptation_count
        and all(row.get("strategy") in {"random", "targeted"} for row in adaptation_rows)
    )
    encoder_unique_ok = bool(query_rows) and all(int(row["graph_encoder_rank"]) == 1 for row in query_rows)
    finite_metrics_ok = bool(query_rows) and all(
        np.isfinite(float(row[metric]))
        for row in query_rows
        for metric in ("ca3_expected_recall_at_1", "ca3_target_margin", "direct_access_target_margin", "direct_reach_fraction")
    )

    intervention_summary = summary.get("intervention_summary", {})
    connections_fixed = bool(
        intervention_summary.get("all_connection_counts_fixed", False)
        and all(
            int(row.get("graph_connection_count_before", -1))
            == int(row.get("graph_connection_count_after", -2))
            for row in adaptation_rows
        )
    )
    buffers_preserved = bool(
        intervention_summary.get("all_selected_targeted_swaps_preserved_buffer", False)
        and all(
            bool(row.get("buffer_winners_preserved", False))
            for row in adaptation_rows
            if row.get("strategy") == "targeted" and row.get("selected")
        )
    )
    condition_means: dict[str, float] = {}
    stream_means: dict[str, dict[int, float]] = {}
    for condition in CONDITIONS:
        rows = [row for row in query_rows if row["condition"] == condition]
        condition_means[condition] = float(np.mean([float(row[RECALL_METRIC]) for row in rows])) if rows else 0.0
        stream_means[condition] = {
            seed: float(np.mean([
                float(row[RECALL_METRIC]) for row in rows if int(row["seed"]) == seed
            ]))
            for seed in seeds
        }
    simple_conditions = CONDITIONS[:3]
    strongest_simple = max(simple_conditions, key=lambda name: condition_means[name])
    targeted_differences = [
        stream_means["targeted_swaps"][seed] - stream_means[strongest_simple][seed]
        for seed in seeds
    ]
    targeted_difference = float(np.mean(targeted_differences)) if targeted_differences else 0.0
    targeted_ci = _bootstrap_ci(targeted_differences, seed=71_903)
    targeted_beats_simple = bool(
        targeted_ci is not None and targeted_ci[0] > 0.0
        and condition_means["targeted_swaps"] > condition_means[strongest_simple]
    )
    best_condition = max(CONDITIONS, key=lambda name: condition_means[name])
    recall_gate_met = bool(condition_means[best_condition] >= recall_gate)
    targeted_gate_met = bool(condition_means["targeted_swaps"] >= recall_gate)

    protocol_valid = bool(
        row_count_ok and per_arm_counts_ok and matched_keys_ok and unique_keys_ok
        and adaptation_count_ok and encoder_unique_ok and finite_metrics_ok
        and connections_fixed and buffers_preserved
    )
    if not protocol_valid:
        decision = "INVALID RUN: fix protocol or artifact issues before interpreting effects."
    elif targeted_gate_met and targeted_beats_simple:
        decision = "ADVANCE TARGETED REWIRING to the sequential-retention study."
    elif condition_means["assembly_16"] >= recall_gate and not targeted_beats_simple:
        decision = "PREFER THE 16-CELL EXPLANATION; test its capacity boundary before expanding rewiring."
    elif not recall_gate_met:
        decision = "REDESIGN OR STOP; no condition cleared the 0.80 mechanism-stage gate."
    else:
        decision = "INCONCLUSIVE; keep this as a development result and improve replication or the repair objective."

    stream_costs = intervention_summary.get("streams", [])
    search_seconds = {
        str(row["seed"]): float(row.get("online_search_wall_seconds_by_arm", {}).get("targeted_swaps", 0.0))
        for row in stream_costs
    }
    targeted_audits = [row for row in adaptation_rows if row.get("strategy") == "targeted"]
    result = {
        "audit": "fixed-budget associative-memory mechanism pilot",
        "run_id": summary.get("run_id", run_dir.name),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "gates": {
            "expected_query_count": expected_count,
            "actual_query_count": len(query_rows),
            "per_condition_stream_counts_ok": bool(per_arm_counts_ok),
            "candidate_sets_matched": bool(matched_keys_ok),
            "query_keys_unique": bool(unique_keys_ok),
            "adaptation_row_count_ok": bool(adaptation_count_ok),
            "unique_graph_encoder_rank_1": bool(encoder_unique_ok),
            "all_metrics_finite": bool(finite_metrics_ok),
            "connection_count_fixed": connections_fixed,
            "selected_targeted_swaps_preserved_buffer": buffers_preserved,
            "protocol_valid": protocol_valid,
            "ca3_recall_threshold": float(recall_gate),
            "any_condition_clears_recall_threshold": recall_gate_met,
            "targeted_clears_recall_threshold": targeted_gate_met,
            "strongest_simple_condition": strongest_simple,
            "targeted_minus_strongest_simple_mean": targeted_difference,
            "paired_stream_bootstrap_ci95": targeted_ci,
            "targeted_beats_strongest_simple": targeted_beats_simple,
            "best_condition": best_condition,
        },
        "condition_ca3_recall_at_1": condition_means,
        "targeted_search_seconds_by_seed": search_seconds,
        "targeted_candidates_scored": int(sum(int(row.get("candidate_proposals_scored", 0)) for row in targeted_audits)),
        "targeted_buffer_cue_scores": int(sum(int(row.get("buffer_cues_scored", 0)) for row in targeted_audits)),
        "decision": decision,
        "input_hashes": {
            "config.json": _sha256(config_path),
            "summary.json": _sha256(summary_path),
            "manifest.json": _sha256(manifest_path),
            "per_query.jsonl": _sha256(query_path),
            "adaptations.jsonl": _sha256(adaptation_path),
        },
        "source_run_manifest": manifest,
    }
    (run_dir / "decision.md").write_text(_render(result), encoding="utf-8")
    (run_dir / "audit.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


def _render(result: Mapping[str, Any]) -> str:
    gates = result["gates"]
    lines = [
        "# Mechanism pilot audit",
        "",
        f"Run: `{result['run_id']}`",
        "",
        f"**Decision: {result['decision']}**",
        "",
        "## CA3 Recall@1",
        "",
        "| Condition | Mean Recall@1 |",
        "|---|---:|",
    ]
    labels = {
        "current_replay": "Current replay",
        "assembly_16": "Top 16 assembly cells",
        "random_swaps": "Random swaps",
        "targeted_swaps": "Targeted swaps",
    }
    for condition in CONDITIONS:
        lines.append(f"| {labels[condition]} | {result['condition_ca3_recall_at_1'][condition]:.4f} |")
    lines.extend([
        "",
        f"Strongest simple arm: `{labels[gates['strongest_simple_condition']]}`.",
        f"Targeted minus strongest simple paired stream difference: `{gates['targeted_minus_strongest_simple_mean']:.4f}`; 95% bootstrap CI `{gates['paired_stream_bootstrap_ci95']}`.",
        "",
        "## Protocol checks",
        "",
        f"- Query rows: {gates['actual_query_count']} / {gates['expected_query_count']}",
        f"- Candidate keys matched across conditions: `{gates['candidate_sets_matched']}`",
        f"- Query keys unique in every condition: `{gates['query_keys_unique']}`",
        f"- Online adaptation rows complete: `{gates['adaptation_row_count_ok']}`",
        f"- Every graph encoder query ranked itself first: `{gates['unique_graph_encoder_rank_1']}`",
        f"- Fixed connection count: `{gates['connection_count_fixed']}`",
        f"- Selected targeted swaps passed buffer checks: `{gates['selected_targeted_swaps_preserved_buffer']}`",
        f"- Overall protocol valid: `{gates['protocol_valid']}`",
        f"- Targeted candidates scored: {result['targeted_candidates_scored']}",
        f"- Targeted older-cue scores: {result['targeted_buffer_cue_scores']}",
        "",
        "The 0.80 threshold and this decision are development gates. They do not establish a publication claim; inspect per-query results and the stream-level intervals before choosing the next experiment.",
    ])
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="completed hopfield rewiring run directory")
    parser.add_argument("--recall-gate", type=float, default=0.80)
    args = parser.parse_args(argv)
    result = audit(args.run_dir, recall_gate=args.recall_gate)
    print(result["decision"])
    print(args.run_dir / "decision.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
