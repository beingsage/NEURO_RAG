#!/usr/bin/env python3
"""Compare shared-cell-count and Jaccard episode scoring on frozen CA3 cues."""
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

from tools.run_recurrence_identity_study import (
    _make_rows,
    _new_memory,
    _oracle_retrieval,
    _scale_recurrent_synapses,
    _window_spikes,
)
from spiking_multimodal_memory import MultiModalMemory


def _write_json(path: Path, value: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_jsonl(path: Path, rows: Iterable[Mapping[str, object]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")


def _ca3_synapse_hash(memory: MultiModalMemory) -> str:
    synapses = [
        (str(synapse.pre), int(synapse.post), float(synapse.w), float(synapse.delay), float(synapse.gain))
        for synapse in memory.ca3.synapses
    ]
    return hashlib.sha256(
        json.dumps(synapses, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()


def _candidate_scores(active: set[int], assemblies: Sequence[set[int]]) -> dict[str, list[dict[str, object]]]:
    scores = []
    for candidate_index, assembly in enumerate(assemblies):
        shared = len(active & assembly)
        union = len(active | assembly)
        scores.append({
            "candidate_index": candidate_index,
            "candidate_id": f"e{candidate_index:03d}",
            "assembly_size": len(assembly),
            "shared_cell_count": shared,
            "jaccard": float(shared / union) if union else 1.0,
        })
    return {"candidates": scores}


def _rank_status(
    candidate_scores: Sequence[Mapping[str, object]],
    target_index: int,
    metric: str,
) -> dict[str, object]:
    values = np.asarray([float(row[metric]) for row in candidate_scores], dtype=np.float64)
    target_score = float(values[target_index])
    equal = np.isclose(values, target_score, rtol=0.0, atol=1e-10)
    greater = values > target_score + 1e-10
    ties_at_top = np.flatnonzero(np.isclose(values, np.max(values), rtol=0.0, atol=1e-10))
    if greater.any():
        status = "loss"
    elif int(equal.sum()) == 1:
        status = "unique_win"
    else:
        status = "tie_for_first"
    wrong = np.delete(values, target_index)
    return {
        "status": status,
        "target_score": target_score,
        "best_distractor_score": float(np.max(wrong)) if wrong.size else 0.0,
        "target_margin": target_score - (float(np.max(wrong)) if wrong.size else 0.0),
        "top_candidate_ids": [
            str(candidate_scores[int(index)]["candidate_id"])
            for index in ties_at_top
        ],
        "target_rank": int(np.count_nonzero(greater) + 1),
    }


def _score_cue(
    active: set[int],
    assemblies: Sequence[set[int]],
    target_index: int,
) -> dict[str, object]:
    candidates = _candidate_scores(active, assemblies)["candidates"]
    return {
        "active_cells": sorted(active),
        "active_cell_count": len(active),
        "shared_cell_count": _rank_status(candidates, target_index, "shared_cell_count"),
        "jaccard": _rank_status(candidates, target_index, "jaccard"),
        "candidate_scores": candidates,
    }


def _strongest_distractor_index(
    candidate_scores: Sequence[Mapping[str, object]],
    target_index: int,
    metric: str,
) -> int:
    distractors = [
        (float(row[metric]), int(row["candidate_index"]))
        for row in candidate_scores
        if int(row["candidate_index"]) != target_index
    ]
    return max(distractors, key=lambda item: (item[0], -item[1]))[1]


def _distinguishing_cells(
    active: set[int],
    target: set[int],
    competitor: set[int],
) -> dict[str, object]:
    target_specific = target - competitor
    competitor_specific = competitor - target
    return {
        "competitor_assembly_size": len(competitor),
        "target_assembly_size": len(target),
        "active_cell_overlap_count": len(active & competitor),
        "target_specific_cell_count": len(target_specific),
        "target_specific_active_count": len(active & target_specific),
        "target_specific_missing_count": len(target_specific - active),
        "target_specific_active_cells": sorted(active & target_specific),
        "target_specific_missing_cells": sorted(target_specific - active),
        "competitor_specific_cell_count": len(competitor_specific),
        "competitor_specific_active_count": len(active & competitor_specific),
        "competitor_specific_active_cells": sorted(active & competitor_specific),
    }


def run_seed(seed: int, episode_count: int = 8) -> dict[str, object]:
    memory = _new_memory(seed, 1.0)
    rows = _make_rows(seed, episode_count)
    assemblies: list[set[int]] = []
    for index, row in enumerate(rows):
        encoded = memory.encode_episode(
            dict(row["sql_row"]),
            tuple(row["graph_edge"]),
            episode_time=float(index),
            consolidate=False,
            train_ca1=True,
        )
        assemblies.append(set(int(cell) for cell in encoded["ca3_active"]))

    _scale_recurrent_synapses(memory, 0.0)
    frozen_synapse_hash = _ca3_synapse_hash(memory)
    assembly_hash = hashlib.sha256(
        json.dumps([sorted(assembly) for assembly in assemblies]).encode("utf-8")
    ).hexdigest()
    per_query = []
    for target_index, row in enumerate(rows):
        target = assemblies[target_index]
        ordinary_result = memory.retrieve(
            graph_cue=tuple(row["graph_edge"]),
            duration=30.0,
            use_dg=False,
        )
        ordinary_active = _window_spikes(
            ordinary_result, "ca3_cue_spikes", memory.ca3.n_e
        )
        coverage = float(len(ordinary_active & target) / max(1, len(target)))

        oracle_memory = copy.deepcopy(memory)
        oracle = _oracle_retrieval(
            oracle_memory,
            target,
            coverage,
            seed * 100000 + target_index,
        )
        oracle_active = set(oracle["stages"]["cue"])
        ordinary_scores = _score_cue(ordinary_active, assemblies, target_index)
        oracle_scores = _score_cue(oracle_active, assemblies, target_index)

        competitor_index = _strongest_distractor_index(
            ordinary_scores["candidate_scores"],
            target_index,
            "jaccard",
        )
        competitor = assemblies[competitor_index]
        per_query.append({
            "seed": seed,
            "stored_assembly_sha256": assembly_hash,
            "frozen_ca3_synapse_sha256": frozen_synapse_hash,
            "episode_id": str(row["episode_id"]),
            "target_index": target_index,
            "oracle_coverage_matched_to_ordinary_target_recall": coverage,
            "target_assembly_size": len(target),
            "ordinary": ordinary_scores,
            "oracle": oracle_scores,
            "ordinary_vs_top_jaccard_distractor_distinguishing_cells": {
                "competitor_index": competitor_index,
                "competitor_id": f"e{competitor_index:03d}",
                "ordinary": _distinguishing_cells(ordinary_active, target, competitor),
                "oracle": _distinguishing_cells(oracle_active, target, competitor),
            },
        })
    final_synapse_hash = _ca3_synapse_hash(memory)
    if final_synapse_hash != frozen_synapse_hash:
        raise RuntimeError("CA3 synaptic state changed during the frozen scoring audit")
    return {
        "seed": seed,
        "episode_count": episode_count,
        "stored_assembly_sha256": assembly_hash,
        "frozen_ca3_synapse_sha256": frozen_synapse_hash,
        "per_query": per_query,
    }


def _summarize(seed_results: Sequence[Mapping[str, object]]) -> dict[str, object]:
    rows = [row for result in seed_results for row in result["per_query"]]
    outcome_counts: dict[str, dict[str, dict[str, int]]] = {}
    for source in ("ordinary", "oracle"):
        outcome_counts[source] = {}
        for metric in ("shared_cell_count", "jaccard"):
            outcome_counts[source][metric] = {
                status: sum(
                    row[source][metric]["status"] == status
                    for row in rows
                )
                for status in ("unique_win", "tie_for_first", "loss")
            }

    scorer_rescues = sum(
        row["ordinary"]["shared_cell_count"]["status"] == "unique_win"
        and row["ordinary"]["jaccard"]["status"] == "loss"
        for row in rows
    )
    ordinary_tie_or_loss_oracle_unique = [
        row for row in rows
        if row["ordinary"]["jaccard"]["status"] != "unique_win"
        and row["oracle"]["jaccard"]["status"] == "unique_win"
    ]
    ordinary_count_tie_oracle_count_unique = [
        row for row in rows
        if row["ordinary"]["shared_cell_count"]["status"] == "tie_for_first"
        and row["oracle"]["shared_cell_count"]["status"] == "unique_win"
    ]
    perfect_precision_jaccard_losses = []
    for row in rows:
        if row["ordinary"]["jaccard"]["status"] != "loss":
            continue
        candidates = row["ordinary"]["candidate_scores"]
        target_index = int(row["target_index"])
        target_count = int(candidates[target_index]["shared_cell_count"])
        if target_count != int(row["ordinary"]["active_cell_count"]):
            continue
        best_distractor_count = max(
            int(candidate["shared_cell_count"])
            for candidate in candidates
            if int(candidate["candidate_index"]) != target_index
        )
        perfect_precision_jaccard_losses.append({
            "episode_id": str(row["episode_id"]),
            "active_cell_count": int(row["ordinary"]["active_cell_count"]),
            "target_assembly_size": int(candidates[target_index]["assembly_size"]),
            "target_shared_cell_count": target_count,
            "best_distractor_shared_cell_count": best_distractor_count,
            "shared_count_status": row["ordinary"]["shared_cell_count"]["status"],
            "jaccard_target_rank": int(row["ordinary"]["jaccard"]["target_rank"]),
            "jaccard_top_distractor_ids": [
                candidate_id
                for candidate_id in row["ordinary"]["jaccard"]["top_candidate_ids"]
                if candidate_id != f"e{target_index:03d}"
            ],
        })
    return {
        "query_count": len(rows),
        "outcome_counts": outcome_counts,
        "shared_count_unique_win_jaccard_loss": int(scorer_rescues),
        "ordinary_jaccard_not_unique_oracle_jaccard_unique_count": len(
            ordinary_tie_or_loss_oracle_unique
        ),
        "ordinary_jaccard_not_unique_oracle_jaccard_unique": [
            f"{row['episode_id']}" for row in ordinary_tie_or_loss_oracle_unique
        ],
        "ordinary_count_tie_oracle_count_unique_count": len(
            ordinary_count_tie_oracle_count_unique
        ),
        "ordinary_count_tie_oracle_count_unique": [
            f"{row['episode_id']}" for row in ordinary_count_tie_oracle_count_unique
        ],
        "perfect_precision_jaccard_loss_count": len(perfect_precision_jaccard_losses),
        "perfect_precision_jaccard_losses": perfect_precision_jaccard_losses,
    }


def _summary_markdown(
    groups: Mapping[str, Mapping[str, object]],
    seed_results: Mapping[str, Sequence[Mapping[str, object]]],
) -> str:
    lines = [
        "# Frozen CA3 cue scoring audit",
        "",
        "All eight stored excitatory assemblies are scored against each cue's cue-window active cells. Shared-cell count and Jaccard are applied to the identical frozen active sets; the oracle is stimulation matched to the ordinary cue's target recall. `unique_win`, `tie_for_first`, and `loss` are mutually exclusive target outcomes.",
        "",
        "| Seed group | Cue source | Scorer | Unique target wins | Ties for first | Losses |",
        "|---|---|---|---:|---:|---:|",
    ]
    for group_name, summary in groups.items():
        group_seeds = seed_results[group_name]
        for source in ("ordinary", "oracle"):
            for metric, label in (
                ("shared_cell_count", "shared-cell count"),
                ("jaccard", "Jaccard"),
            ):
                counts = summary["outcome_counts"][source][metric]
                lines.append(
                    f"| {group_name} ({', '.join(str(item['seed']) for item in group_seeds)}) | "
                    f"{source} | {label} | {counts['unique_win']} | "
                    f"{counts['tie_for_first']} | {counts['loss']} |"
                )
        lines.extend([""])
        lines.append(
            f"- {group_name}: {summary['shared_count_unique_win_jaccard_loss']} ordinary queries "
            "are uniquely recovered by count but lost by Jaccard."
        )
        if summary["ordinary_jaccard_not_unique_oracle_jaccard_unique"]:
            lines.append(
                "- Ordinary Jaccard not-unique / oracle Jaccard unique episodes: "
                + ", ".join(summary["ordinary_jaccard_not_unique_oracle_jaccard_unique"])
                + "."
            )
        if summary["ordinary_count_tie_oracle_count_unique"]:
            lines.append(
                "- Ordinary count ties / oracle count unique wins: "
                + ", ".join(summary["ordinary_count_tie_oracle_count_unique"])
                + "."
            )
        perfect_precision_losses = summary["perfect_precision_jaccard_losses"]
        if perfect_precision_losses:
            lines.extend([
                "",
                f"### {group_name}: perfect-precision ordinary cues that lose under Jaccard",
                "",
                "| Episode | Active / target size | Target / best distractor shared count | Count outcome | Jaccard rank | Top Jaccard distractor(s) |",
                "|---|---:|---:|---|---:|---|",
            ])
            for item in perfect_precision_losses:
                lines.append(
                    f"| {item['episode_id']} | {item['active_cell_count']}/{item['target_assembly_size']} | "
                    f"{item['target_shared_cell_count']}/{item['best_distractor_shared_cell_count']} | "
                    f"{item['shared_count_status']} | {item['jaccard_target_rank']} | "
                    f"{', '.join(item['jaccard_top_distractor_ids'])} |"
                )
    lines.extend([
        "",
        "## Distinguishing-cell audit",
        "",
        "For queries where the ordinary cue is not a unique Jaccard win but the matched oracle is, the detailed rows compare ordinary and oracle recruitment of cells present in the target assembly but absent from the ordinary cue's strongest Jaccard distractor. See `per_query.jsonl` for complete candidate scores and cell IDs.",
    ])
    for group_name, summary in groups.items():
        if not summary["ordinary_jaccard_not_unique_oracle_jaccard_unique"]:
            continue
        relevant = set(summary["ordinary_jaccard_not_unique_oracle_jaccard_unique"])
        for result in seed_results[group_name]:
            for row in result["per_query"]:
                if row["episode_id"] not in relevant:
                    continue
                diag = row["ordinary_vs_top_jaccard_distractor_distinguishing_cells"]
                ordinary = diag["ordinary"]
                oracle = diag["oracle"]
                lines.append(
                    f"- {row['episode_id']} vs {diag['competitor_id']} "
                    f"(assemblies {ordinary['target_assembly_size']}/{ordinary['competitor_assembly_size']}): "
                    f"ordinary cue overlaps target/distractor "
                    f"{row['ordinary']['candidate_scores'][row['target_index']]['shared_cell_count']}/"
                    f"{ordinary['active_cell_overlap_count']}; oracle "
                    f"{row['oracle']['candidate_scores'][row['target_index']]['shared_cell_count']}/"
                    f"{oracle['active_cell_overlap_count']}; "
                    f"target-specific active cells ordinary {ordinary['target_specific_active_count']}/"
                    f"{ordinary['target_specific_cell_count']}, oracle "
                    f"{oracle['target_specific_active_count']}/{oracle['target_specific_cell_count']}."
                )
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--fresh-seeds", nargs="+", type=int, default=[3, 4, 5])
    parser.add_argument("--episodes", type=int, default=8)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=ROOT / "outputs" / "scoring_audit",
    )
    args = parser.parse_args(argv)
    if set(args.seeds) & set(args.fresh_seeds):
        parser.error("--seeds and --fresh-seeds must be disjoint")

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    run_dir = args.output_root / run_id
    run_dir.mkdir(parents=True, exist_ok=False)

    base_results = [run_seed(seed, args.episodes) for seed in args.seeds]
    base_summary = _summarize(base_results)
    seed_groups: dict[str, list[dict[str, object]]] = {"original": base_results}
    summaries: dict[str, dict[str, object]] = {"original": base_summary}
    if base_summary["shared_count_unique_win_jaccard_loss"] > 0 and args.fresh_seeds:
        fresh_results = [
            run_seed(seed, args.episodes) for seed in args.fresh_seeds
        ]
        seed_groups["fresh"] = fresh_results
        summaries["fresh"] = _summarize(fresh_results)

    all_rows = [
        row
        for group_results in seed_groups.values()
        for seed_result in group_results
        for row in seed_result["per_query"]
    ]
    _write_jsonl(run_dir / "per_query.jsonl", all_rows)
    _write_json(run_dir / "summary.json", {
        "run_id": run_id,
        "status": "FROZEN_CUE_SCORING_AUDIT",
        "platform": platform.platform(),
        "python": sys.version,
        "model_frozen": True,
        "episodes_per_seed": args.episodes,
        "seed_groups": {
            group: {
                "seeds": [result["seed"] for result in results],
                "summary": summaries[group],
            }
            for group, results in seed_groups.items()
        },
        "fresh_seed_rule": (
            "Fresh seeds run only when shared-cell count uniquely wins queries "
            "that Jaccard loses in the original group."
        ),
    })
    (run_dir / "summary.md").write_text(
        _summary_markdown(summaries, seed_groups),
        encoding="utf-8",
    )
    print(json.dumps({"run_dir": str(run_dir.resolve()), "status": "FROZEN_CUE_SCORING_AUDIT"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
