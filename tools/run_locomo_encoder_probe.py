#!/usr/bin/env python3
"""Compare the spiking text encoder's exact output with text-only cosine retrieval."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmark import _metrics_for_ranking
from spiking_multimodal_memory import TextEncoder
from tools.public_dataset_runners import LoCoMoDataset


def _encoded_counts(encoder: TextEncoder, text: str) -> np.ndarray:
    encoded = encoder.encode(text, update_state=False)
    vector = np.zeros(encoder.TOTAL, dtype=np.float64)
    for neuron, spike_times in encoded.items():
        vector[int(neuron)] = float(len(spike_times))
    return vector


def _bootstrap_ci_by_source(
    rows: Sequence[Mapping[str, Any]],
    metric: str,
    seed: int,
    samples: int = 5000,
) -> list[float] | None:
    grouped: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        if row["answerable"]:
            grouped[str(row["source_id"])].append(float(row[metric]))
    if len(grouped) < 2:
        return None
    sources = sorted(grouped)
    rng = np.random.RandomState(seed)
    draws = np.empty(samples, dtype=np.float64)
    for index in range(samples):
        selected = rng.choice(sources, size=len(sources), replace=True)
        values = [value for source in selected for value in grouped[str(source)]]
        draws[index] = float(np.mean(values)) if values else 0.0
    return [float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))]


def run_probe(
    *,
    seeds: Sequence[int] = (0,),
    eval_limit: int = 0,
    reference_run: Path | None = None,
    output_root: Path = ROOT / "outputs" / "public_benchmarks",
) -> dict[str, Any]:
    dataset = LoCoMoDataset()
    samples, dataset_hash = dataset.load()
    groups = dataset.retrieval_groups(samples, granularity="session", include_image_captions=True)
    all_query_count = sum(len(group["queries"]) for group in groups)
    if eval_limit < 0:
        raise ValueError("eval_limit must be non-negative")
    if eval_limit and eval_limit < all_query_count:
        flat = [
            (group_index, query_index)
            for group_index, group in enumerate(groups)
            for query_index in range(len(group["queries"]))
        ]
        selected = set(np.linspace(0, len(flat) - 1, num=eval_limit, dtype=int).tolist())
        query_selection: dict[int, set[int]] = defaultdict(set)
        for flat_index in selected:
            group_index, query_index = flat[flat_index]
            query_selection[group_index].add(query_index)
        groups = [
            {**group, "queries": [
                query for index, query in enumerate(group["queries"])
                if index in query_selection[group_index]
            ]}
            for group_index, group in enumerate(groups)
            if query_selection.get(group_index)
        ]

    all_rows: list[dict[str, Any]] = []
    fit_seconds = 0.0
    query_seconds = 0.0
    encoder_description = (
        "TextEncoder(seed=seed+17,use_pretrained=False), exact normalized spike-count "
        "vectors from the same deterministic pooled-character-ngram/token-phase encoder "
        "used by SpikingMultimodalMemoryBaseline; cosine ranking omits CA3/CA1 dynamics."
    )
    for seed in seeds:
        encoder = TextEncoder(seed=int(seed) + 17, use_pretrained=False)
        for group in groups:
            fit_started = time.perf_counter()
            candidate_vectors = np.vstack([
                _encoded_counts(encoder, str(episode.get("text", "")))
                for episode in group["episodes"]
            ])
            fit_seconds += time.perf_counter() - fit_started
            candidate_norms = np.linalg.norm(candidate_vectors, axis=1)
            normalized_candidates = candidate_vectors / np.maximum(candidate_norms[:, None], 1e-12)
            candidate_indices = {
                str(episode["episode_id"]): index
                for index, episode in enumerate(group["episodes"])
            }
            for query in group["queries"]:
                query_started = time.perf_counter()
                query_vector = _encoded_counts(encoder, str(query.get("query_text", "")))
                query_norm = float(np.linalg.norm(query_vector))
                scores = (
                    normalized_candidates @ (query_vector / query_norm)
                    if query_norm > 1e-12
                    else np.zeros(len(group["episodes"]), dtype=np.float64)
                )
                ranking = np.argsort(-scores, kind="stable").tolist()
                target_indices = [
                    candidate_indices[episode_id]
                    for episode_id in query["relevant_episode_ids"]
                    if episode_id in candidate_indices
                ]
                metrics = _metrics_for_ranking(ranking, target_indices)
                query_latency_ms = (time.perf_counter() - query_started) * 1000.0
                query_seconds += query_latency_ms / 1000.0
                all_rows.append({
                    "method": "spiking_text_encoder_cosine",
                    "seed": int(seed),
                    "query_id": str(query["query_id"]),
                    "source_id": str(group["sample_id"]),
                    "answerable": bool(query["answerable"]),
                    "candidate_count": len(group["episodes"]),
                    "target_rank": metrics["rank"],
                    "recall_at_1": metrics["recall_at_1"],
                    "recall_at_5": metrics["recall_at_5"],
                    "recall_at_10": metrics["recall_at_10"],
                    "mrr": metrics["mrr"],
                    "top1_episode_id": str(group["episodes"][ranking[0]]["episode_id"]),
                    "top1_relevant": bool(
                        ranking and ranking[0] in set(target_indices)
                    ),
                    "query_encoder_norm": query_norm,
                    "query_latency_ms": query_latency_ms,
                })

    answerable_rows = [row for row in all_rows if row["answerable"]]
    metrics = {}
    for metric in ("recall_at_1", "recall_at_5", "recall_at_10", "mrr"):
        values = [float(row[metric]) for row in answerable_rows]
        metrics[metric] = {
            "mean": float(np.mean(values)) if values else None,
            "conversation_cluster_ci95": _bootstrap_ci_by_source(
                answerable_rows, metric, seed=29 + len(metric)
            ),
        }

    comparisons: dict[str, Any] = {}
    reference_summary = None
    if reference_run is not None:
        reference_summary = json.loads((reference_run / "summary.json").read_text(encoding="utf-8"))
        probe_by_query = {row["query_id"]: row for row in all_rows}
        for method, runs in reference_summary.get("results", {}).items():
            deltas = []
            for run in runs:
                for row in run.get("query_results", []):
                    query_id = str(row.get("query_id", ""))
                    probe_row = probe_by_query.get(query_id)
                    if probe_row and probe_row["answerable"]:
                        deltas.append({
                            "source_id": probe_row["source_id"],
                            "mrr_delta": float(probe_row["mrr"]) - float(row["mrr"]),
                            "recall_at_1_delta": float(probe_row["recall_at_1"]) - float(row["recall_at_1"]),
                        })
            comparisons[method] = {
                "paired_query_count": len(deltas),
                "paired_source_count": len({row["source_id"] for row in deltas}),
                "delta_probe_minus_reference": {
                    metric: {
                        "mean": float(np.mean([row[metric] for row in deltas])) if deltas else None,
                        "conversation_cluster_ci95": _bootstrap_ci_by_source(
                            [
                                {
                                    "source_id": row["source_id"],
                                    "answerable": True,
                                    metric: row[metric],
                                }
                                for row in deltas
                            ],
                            metric,
                            seed=71 + len(method) + len(metric),
                        ),
                    }
                    for metric in ("mrr_delta", "recall_at_1_delta")
                },
            }

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    output_dir = output_root / "locomo_encoder_probe" / run_id
    output_dir.mkdir(parents=True, exist_ok=False)
    source_files = (
        ROOT / "spiking_multimodal_memory.py",
        ROOT / "tools/public_dataset_runners.py",
        Path(__file__).resolve(),
    )
    source_hashes = {
        str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in source_files
    }
    summary = {
        "run_id": run_id,
        "metadata": {
            "dataset": "LoCoMo-10",
            "task": "text-only retrieval using the spiking model's exact text-encoder spike-count representation",
            "dataset_sha256": dataset_hash,
            "query_count": len(all_rows),
            "answerable_query_count": len(answerable_rows),
            "available_query_count": int(all_query_count),
            "conversation_count": len({row["source_id"] for row in all_rows}),
            "seeds": [int(seed) for seed in seeds],
            "candidate_unit": "same-session candidates from one conversation, same evidence-session IDs",
            "encoder": encoder_description,
            "full_split_evaluated": len(all_rows) == all_query_count * len(seeds),
            "fit_seconds": fit_seconds,
            "query_latency_ms_mean": float(np.mean([
                row["query_latency_ms"] for row in all_rows
            ])) if all_rows else None,
            "query_seconds_total": query_seconds,
            "reference_run": str(reference_run.resolve()) if reference_run else None,
            "claim_limit": "An encoder-only cosine control isolates text representation from spiking memory dynamics; it is not a full memory-system comparison.",
        },
        "metrics": metrics,
        "comparisons": comparisons,
        "per_query": all_rows,
        "source_hashes": source_hashes,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (output_dir / "per_query.jsonl").write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in all_rows),
        encoding="utf-8",
    )
    lines = [
        "# LoCoMo Spiking Text-Encoder Cosine Probe",
        "",
        f"- Queries: {len(all_rows)} ({len(answerable_rows)} answerable); seeds: {list(seeds)}",
        f"- Data SHA-256: `{dataset_hash}`",
        f"- Encoder: {encoder_description}",
        "",
        "| Metric | Mean | 95% conversation-cluster interval |",
        "|---|---:|---:|",
    ]
    for metric, values in metrics.items():
        interval = values["conversation_cluster_ci95"]
        interval_text = f"[{interval[0]:.4f}, {interval[1]:.4f}]" if interval else "n/a"
        mean = values["mean"]
        mean_text = f"{mean:.4f}" if mean is not None else "n/a"
        lines.append(f"| {metric} | {mean_text} | {interval_text} |")
    if comparisons:
        lines.extend(["", "## Paired comparisons to reference run", ""])
        for method, values in comparisons.items():
            lines.append(f"- `{method}`: {values['paired_query_count']} paired queries.")
            for metric, delta in values["delta_probe_minus_reference"].items():
                interval = delta["conversation_cluster_ci95"]
                interval_text = f"[{interval[0]:.4f}, {interval[1]:.4f}]" if interval else "n/a"
                lines.append(
                    f"  - {metric}: mean {delta['mean']:.4f}; 95% group interval {interval_text}"
                )
    lines.extend(["", "The encoder-only control retains the model's deterministic text spike-count representation but removes CA3/CA1 retrieval and learning."])
    (output_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (output_dir / "manifest.json").write_text(json.dumps({
        "run_id": run_id,
        "metadata": summary["metadata"],
        "source_sha256": source_hashes,
        "outputs": ["summary.json", "summary.md", "per_query.jsonl"],
    }, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    summary["run_dir"] = str(output_dir.resolve())
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--eval-limit", type=int, default=0)
    parser.add_argument("--reference-run", type=Path)
    parser.add_argument("--output-root", type=Path, default=ROOT / "outputs" / "public_benchmarks")
    args = parser.parse_args()
    started = time.perf_counter()
    summary = run_probe(
        seeds=args.seeds,
        eval_limit=args.eval_limit,
        reference_run=args.reference_run,
        output_root=args.output_root,
    )
    print(json.dumps({
        "run_dir": summary["run_dir"],
        "query_count": summary["metadata"]["query_count"],
        "elapsed_seconds": time.perf_counter() - started,
    }, indent=2))


if __name__ == "__main__":
    main()
