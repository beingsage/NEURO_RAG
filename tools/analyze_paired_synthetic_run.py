#!/usr/bin/env python3
"""Add paired query/source-group comparisons to a completed synthetic run."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Mapping, Sequence

import numpy as np

PAIRS = {
    "ec_only_minus_associative": ("graph_only_ec", "hebbian_associative_baseline"),
    "ec_only_minus_nearest_neighbor": ("graph_only_ec", "graph_cue_nearest_neighbor"),
    "read_only_dg_minus_ec_only": ("graph_only_read_only_dg", "graph_only_ec"),
    "no_ca3_recurrence_minus_ec_only": ("no_ca3_recurrence", "graph_only_ec"),
    "timing_shuffle_minus_ec_only": ("count_preserving_timing_shuffle", "graph_only_ec"),
    "masked_replay_minus_ec_only": ("masked_graph_replay", "graph_only_ec"),
}
METRICS = (
    "expected_recall_at_1",
    "expected_reciprocal_rank",
    "expected_rank",
    "target_margin",
    "query_latency_ms",
    "ca3_expected_recall_at_1",
    "ca3_expected_reciprocal_rank",
    "ca3_target_margin",
    "ca3_cue_expected_recall_at_1",
    "ca3_cue_expected_reciprocal_rank",
    "ca3_cue_target_margin",
    "ca3_early_expected_recall_at_1",
    "ca3_early_expected_reciprocal_rank",
    "ca3_early_post_cue_target_margin",
    "ca3_late_expected_recall_at_1",
    "ca3_late_expected_reciprocal_rank",
    "ca3_late_post_cue_target_margin",
    "dg_expected_recall_at_1",
    "dg_expected_reciprocal_rank",
    "dg_target_margin",
    "ca1_expected_recall_at_1",
    "ca1_expected_reciprocal_rank",
    "ca1_target_margin",
    "ca1_top_score_spread",
)


def _read_json(path: Path) -> Dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return value


def _bootstrap_ci(values: Sequence[float], seed: int, samples: int = 4000) -> list[float] | None:
    vector = np.asarray(values, dtype=float)
    if not vector.size:
        return None
    rng = np.random.RandomState(seed)
    indices = rng.randint(0, vector.size, size=(samples, vector.size))
    means = vector[indices].mean(axis=1)
    return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]


def _source_group_ci(
    rows: Sequence[Mapping[str, Any]],
    metric: str,
    seed: int,
    samples: int = 4000,
) -> list[float] | None:
    by_seed_group: Dict[tuple[int, str], list[float]] = defaultdict(list)
    for row in rows:
        by_seed_group[(int(row["seed"]), str(row["source_group"]))].append(
            float(row[metric])
        )
    by_seed: Dict[int, Dict[str, list[float]]] = defaultdict(dict)
    for (run_seed, group), values in by_seed_group.items():
        by_seed[run_seed][group] = values
    if not by_seed:
        return None
    rng = np.random.RandomState(seed)
    seed_values = sorted(by_seed)
    estimates = np.empty(samples)
    for index in range(samples):
        sampled_seeds = rng.choice(seed_values, size=len(seed_values), replace=True)
        values = []
        for run_seed in sampled_seeds:
            groups = sorted(by_seed[int(run_seed)])
            for group in rng.choice(groups, size=len(groups), replace=True):
                values.extend(by_seed[int(run_seed)][str(group)])
        estimates[index] = float(np.mean(values))
    return [float(np.quantile(estimates, 0.025)), float(np.quantile(estimates, 0.975))]


def _row_key(row: Mapping[str, Any]) -> tuple[int, str, str]:
    return int(row["seed"]), str(row["source_group"]), str(row["episode_id"])


def analyze(run_dir: Path) -> Dict[str, Any]:
    summary_path = run_dir / "summary.json"
    manifest_path = run_dir / "manifest.json"
    query_path = run_dir / "per_query.jsonl"
    for path in (summary_path, manifest_path, query_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    summary = _read_json(summary_path)
    manifest = _read_json(manifest_path)
    rows = [
        json.loads(line)
        for line in query_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not rows:
        raise ValueError(f"No per-query rows in {query_path}")

    comparisons: Dict[str, Any] = {}
    for pair_index, (name, (left_name, right_name)) in enumerate(PAIRS.items()):
        left_source = [row for row in rows if row.get("condition") == left_name]
        right_source = [row for row in rows if row.get("condition") == right_name]
        left_rows = {
            _row_key(row): row for row in left_source
        }
        right_rows = {
            _row_key(row): row for row in right_source
        }
        if (
            not left_rows
            or len(left_rows) != len(left_source)
            or len(right_rows) != len(right_source)
            or set(left_rows) != set(right_rows)
        ):
            raise ValueError(
                f"Comparison {name} has unmatched query keys: "
                f"{len(left_rows)} vs {len(right_rows)}"
            )
        paired_rows = []
        for key in sorted(left_rows):
            left, right = left_rows[key], right_rows[key]
            row = {
                "seed": key[0],
                "source_group": key[1],
                "episode_id": key[2],
            }
            for metric in METRICS:
                if metric in left and metric in right:
                    row[metric] = float(left[metric]) - float(right[metric])
            paired_rows.append(row)
        metrics = {}
        for metric_index, metric in enumerate(METRICS):
            values = [row[metric] for row in paired_rows if metric in row]
            if not values:
                continue
            valid_rows = [row for row in paired_rows if metric in row]
            metrics[metric] = {
                "mean_difference": float(np.mean(values)),
                "paired_query_bootstrap_ci95": _bootstrap_ci(
                    values, 62001 + pair_index * 10 + metric_index
                ),
                "paired_source_group_hierarchical_ci95": _source_group_ci(
                    valid_rows, metric, 63001 + pair_index * 10 + metric_index
                ),
                "paired_query_count": len(values),
                "paired_source_group_count": len({
                    (row["seed"], row["source_group"]) for row in valid_rows
                }),
            }
        comparisons[name] = {
            "left_condition": left_name,
            "right_condition": right_name,
            "difference_direction": f"{left_name} minus {right_name}",
            "metrics": metrics,
        }

    result = {
        "analysis": "paired query-level differences with source-group hierarchical bootstrap",
        "run_id": summary.get("run_id", run_dir.name),
        "run_source_sha256": manifest.get("source_sha256", {}),
        "postprocessing_source_sha256": hashlib.sha256(
            Path(__file__).read_bytes()
        ).hexdigest(),
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "comparisons": comparisons,
    }
    paired_path = run_dir / "paired_comparisons.json"
    paired_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    summary["paired_comparisons"] = result
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    outputs = list(manifest.get("outputs", []))
    if "paired_comparisons.json" not in outputs:
        outputs.append("paired_comparisons.json")
    manifest["outputs"] = outputs
    manifest["paired_analysis"] = {
        "script": Path(__file__).name,
        "source_sha256": result["postprocessing_source_sha256"],
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    report_path = run_dir / "summary.md"
    if report_path.is_file():
        report = report_path.read_text(encoding="utf-8")
        marker = "\n## Paired comparisons\n"
        report = report.split(marker, 1)[0].rstrip()
        report += marker + "\n| Comparison | Metric | Mean paired difference | Query-bootstrap 95% CI | Source-group 95% CI |\n"
        report += "|---|---|---:|---|---|\n"
        for name, comparison in comparisons.items():
            for metric, values in comparison["metrics"].items():
                report += (
                    f"| `{name}` | `{metric}` | {values['mean_difference']:.6g} | "
                    f"{values['paired_query_bootstrap_ci95']} | "
                    f"{values['paired_source_group_hierarchical_ci95']} |\n"
                )
        report_path.write_text(report + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    result = analyze(args.run_dir)
    print(json.dumps({
        "run_id": result["run_id"],
        "comparisons": list(result["comparisons"]),
    }, indent=2))


if __name__ == "__main__":
    main()
