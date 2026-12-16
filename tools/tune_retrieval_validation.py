#!/usr/bin/env python3
"""Tune retrieval adapters on source-disjoint validation groups.

Inputs are the versioned episodes.jsonl and queries.jsonl files written by the
public benchmark runners. Each source_id is an independent candidate corpus
(one LoCoMo conversation or one LongMemEval question). The tool deterministically
holds out source groups for validation, selects configurations there, then
evaluates the frozen selections on the remaining groups.

Search-space JSON format::

    {"bm25": [{}], "dense_vector_rag": [{}], "semantic_vector_rag": [{}]}

Each method must receive the same number of configurations for a matched tuning
budget. This is retrieval-adapter tuning; it does not tune the FB15k-237 KGE
training pipeline.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple, Type

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmark import BASELINES, BaselineAdapter, evaluate_baseline
from tools.retrieval_schema import read_jsonl, validate_records


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _source_id(row: Mapping[str, Any]) -> str:
    value = str(row.get("source_id") or row.get("query_id") or "").strip()
    if not value:
        raise ValueError("Every query must have a source_id or query_id")
    return value


def _make_source_split(source_ids: Sequence[str], validation_fraction: float) -> Dict[str, str]:
    unique = sorted(set(source_ids))
    if len(unique) < 2:
        raise ValueError("Source-disjoint tuning requires at least two independent source groups")
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be strictly between 0 and 1")
    count = min(len(unique) - 1, max(1, int(round(len(unique) * validation_fraction))))
    ranked = sorted(unique, key=lambda value: hashlib.sha256(value.encode("utf-8")).hexdigest())
    validation = set(ranked[:count])
    return {source: ("validation" if source in validation else "test") for source in unique}


def _evaluate_grouped(adapter_class: Type[BaselineAdapter], episodes: Sequence[Mapping[str, Any]],
                      queries: Sequence[Mapping[str, Any]], *, seed: int,
                      adapter_kwargs: Mapping[str, Any]) -> Dict[str, Any]:
    episodes_by_source: Dict[str, List[Mapping[str, Any]]] = defaultdict(list)
    queries_by_source: Dict[str, List[Mapping[str, Any]]] = defaultdict(list)
    for episode in episodes:
        source = str(episode.get("source_id") or "").strip()
        if not source:
            raise ValueError(f"Episode {episode.get('episode_id')} has no source_id")
        episodes_by_source[source].append(episode)
    for query in queries:
        queries_by_source[_source_id(query)].append(query)

    per_query: List[Dict[str, Any]] = []
    fit_seconds = query_preparation_seconds = 0.0
    wall_started = time.perf_counter()
    for source in sorted(queries_by_source):
        candidates = episodes_by_source.get(source, [])
        if not candidates:
            raise ValueError(f"No candidate episodes share source_id={source!r}")
        result = evaluate_baseline(
            adapter_class,
            candidates,
            queries_by_source[source],
            seed=seed,
            adapter_kwargs=adapter_kwargs,
        )
        fit_seconds += float(result["aggregate"].get("fit_seconds", 0.0))
        query_preparation_seconds += float(result["aggregate"].get("query_preparation_seconds", 0.0))
        per_query.extend(result["query_results"])

    metric_names = (
        "mrr", "recall_at_1", "recall_at_5", "recall_at_10",
        "precision_at_1", "precision_at_5", "precision_at_10",
        "retrieval_accuracy", "top1_accuracy", "latency_ms",
    )
    aggregate: Dict[str, Any] = {}
    for metric in metric_names:
        values = [float(row[metric]) for row in per_query
                  if row.get(metric) is not None and math.isfinite(float(row[metric]))]
        aggregate[metric] = sum(values) / len(values) if values else None
    aggregate.update({
        "query_count": len(per_query),
        "answerable_query_count": sum(bool(row.get("answerable")) for row in per_query),
        "unanswerable_query_count": sum(not bool(row.get("answerable")) for row in per_query),
        "source_group_count": len(queries_by_source),
        "fit_seconds": fit_seconds,
        "query_preparation_seconds": query_preparation_seconds,
        "wall_seconds": time.perf_counter() - wall_started,
    })
    return {"aggregate": aggregate, "query_results": per_query}


def tune_public_retrievers(episodes: Sequence[Mapping[str, Any]],
                           queries: Sequence[Mapping[str, Any]],
                           search_spaces: Mapping[str, Sequence[Mapping[str, Any]]], *,
                           seed: int = 0, validation_fraction: float = 0.2,
                           selection_metric: str = "mrr") -> Dict[str, Any]:
    if not episodes or not queries:
        raise ValueError("Episodes and queries must both be nonempty")
    source_split = _make_source_split([_source_id(query) for query in queries], validation_fraction)
    validation_queries = [query for query in queries if source_split[_source_id(query)] == "validation"]
    test_queries = [query for query in queries if source_split[_source_id(query)] == "test"]
    if not validation_queries or not test_queries:
        raise ValueError("The source-disjoint split must contain both validation and test queries")

    adapters = {adapter.name: adapter for adapter in BASELINES}
    unknown = sorted(set(search_spaces) - set(adapters))
    if unknown:
        raise ValueError(f"Unknown method names in search space: {unknown}")
    if not search_spaces:
        raise ValueError("Search-space JSON must declare at least one retrieval method")
    trial_counts = {name: len(configs) for name, configs in search_spaces.items()}
    if any(count <= 0 for count in trial_counts.values()):
        raise ValueError("Every search space must contain at least one configuration")

    selected: Dict[str, Any] = {}
    trial_rows: Dict[str, List[Dict[str, Any]]] = {}
    test_results: Dict[str, Any] = {}
    for method, configs in search_spaces.items():
        adapter_class = adapters[method]
        method_trials = []
        for trial, raw_config in enumerate(configs):
            config = dict(raw_config)
            result = _evaluate_grouped(
                adapter_class, episodes, validation_queries,
                seed=seed, adapter_kwargs=config,
            )
            score = result["aggregate"].get(selection_metric)
            if score is None:
                raise ValueError(f"Selection metric {selection_metric!r} is unavailable for {method}")
            method_trials.append({
                "trial": trial,
                "config": config,
                "validation_metric": float(score),
                "validation_query_count": result["aggregate"]["query_count"],
                "validation_source_group_count": result["aggregate"]["source_group_count"],
                "fit_seconds": result["aggregate"]["fit_seconds"],
                "query_preparation_seconds": result["aggregate"]["query_preparation_seconds"],
                "wall_seconds": result["aggregate"]["wall_seconds"],
            })
        best = max(method_trials, key=lambda row: (row["validation_metric"], -row["trial"]))
        selected[method] = {
            "adapter": adapter_class.__name__,
            "baseline_metadata": dict(adapter_class.baseline_metadata),
            "config": best["config"],
            "selected_trial": best["trial"],
            "selection_metric": selection_metric,
            "validation_score": best["validation_metric"],
            "selected_on": "source-disjoint validation groups",
        }
        trial_rows[method] = method_trials
        test_results[method] = _evaluate_grouped(
            adapter_class, episodes, test_queries,
            seed=seed, adapter_kwargs=best["config"],
        )

    equal_trial_count = len(set(trial_counts.values())) == 1
    budget = {
        method: {
            "trial_count": len(rows),
            "wall_seconds": sum(row["wall_seconds"] for row in rows),
            "fit_seconds": sum(row["fit_seconds"] for row in rows),
            "query_preparation_seconds": sum(row["query_preparation_seconds"] for row in rows),
        }
        for method, rows in trial_rows.items()
    }
    return {
        "protocol": "source-disjoint validation selection; grouped candidate corpora; frozen configuration evaluated on held-out source groups",
        "seed": int(seed),
        "selection_metric": selection_metric,
        "validation_fraction": float(validation_fraction),
        "source_split": source_split,
        "query_counts": {"validation": len(validation_queries), "test": len(test_queries)},
        "trial_counts": trial_counts,
        "equal_trial_count_across_methods": equal_trial_count,
        "tuning_budget_parity": "equal_trial_count" if equal_trial_count else "unequal_trial_count_reported",
        "measured_tuning_budget_by_method": budget,
        "selected": selected,
        "trials": trial_rows,
        "test_results": test_results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=Path, required=True, help="Public benchmark episodes.jsonl")
    parser.add_argument("--queries", type=Path, required=True, help="Public benchmark queries.jsonl")
    parser.add_argument("--search-space", type=Path, required=True,
                        help="JSON object mapping baseline names to lists of constructor kwargs")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--selection-metric", choices=("mrr", "recall_at_1", "recall_at_5", "precision_at_1"), default="mrr")
    args = parser.parse_args()

    episodes = read_jsonl(args.episodes)
    queries = read_jsonl(args.queries)
    validate_records(episodes, queries)
    search_spaces = json.loads(args.search_space.read_text(encoding="utf-8"))
    if not isinstance(search_spaces, dict):
        raise ValueError("Search-space JSON must be an object mapping method names to config lists")
    report = tune_public_retrievers(
        episodes, queries, search_spaces,
        seed=args.seed,
        validation_fraction=args.validation_fraction,
        selection_metric=args.selection_metric,
    )
    report["input_hashes"] = {
        "episodes_sha256": _sha256(args.episodes),
        "queries_sha256": _sha256(args.queries),
        "search_space_sha256": _sha256(args.search_space),
    }
    report["source_hashes"] = {
        "benchmark.py": _sha256(ROOT / "benchmark.py"),
        "tune_retrieval_validation.py": _sha256(Path(__file__).resolve()),
    }
    report["generated_at_utc"] = datetime.now(timezone.utc).isoformat()
    report["output_protocol"] = "test metrics are computed after selection and are not used to choose configurations"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output.resolve()), "methods": sorted(report["selected"]),
                      "validation_queries": report["query_counts"]["validation"],
                      "test_queries": report["query_counts"]["test"]}))


if __name__ == "__main__":
    main()
