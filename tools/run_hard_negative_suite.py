#!/usr/bin/env python3
"""Generate and evaluate a schema-backed synthetic hard-negative retrieval suite.

The suite adds counterfactual entity, relation, edge-direction, and SQL-field
neighbors to one shared candidate set. It is an engineering diagnostic, not a
public-benchmark result or a substitute for an external baseline reproduction.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Sequence, Type

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmark import BASELINES, _git_sha, _paired_query_comparisons, assess_evidence_status, evaluate_baseline
from run_experiments import _iter_capacity_corpus
from tools.retrieval_schema import episode_record, query_record, write_dataset_jsonl


def _cluster_bootstrap_ci(runs: Sequence[Dict[str, Any]], metric: str, seed: int) -> List[float] | None:
    by_cluster: Dict[str, List[float]] = {}
    for run in runs:
        for row in run.get("query_results", []):
            value = row.get(metric)
            if value is None:
                continue
            cluster = str(row.get("cluster_id", row.get("source_id", row.get("query_id", ""))))
            by_cluster.setdefault(cluster, []).append(float(value))
    if not by_cluster:
        return None
    cluster_values = np.asarray([np.mean(values) for values in by_cluster.values()], dtype=float)
    rng = np.random.RandomState(seed)
    draws = rng.choice(cluster_values, size=(5000, len(cluster_values)), replace=True).mean(axis=1)
    return [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]


def _perturbed_field(value: Any, index: int) -> Any:
    if isinstance(value, bool):
        return not value
    if isinstance(value, int):
        return value + 100_000 + index
    if isinstance(value, float):
        return value + 100_000.0 + index
    return f"{value}_counterfactual_{index}"


def build_hard_negative_suite(
    episode_count: int,
    *,
    seed: int = 0,
    use_text: bool = True,
) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Return common candidates and queries with stable IDs and explicit golds."""
    positives: List[Dict[str, Any]] = []
    for index, episode in enumerate(_iter_capacity_corpus(episode_count, seed=seed, use_text=use_text)):
        positives.append({
            "episode_id": f"positive:{index:06d}",
            "source_id": f"source:{index:06d}",
            "index": index,
            "sql": {**dict(episode.sql_row), "event_time": 2_000_000_000 + index * 3600},
            "edge": tuple(episode.graph_edge),
            "text": episode.text or "",
        })

    candidates: List[Dict[str, Any]] = list(positives)
    field_names = sorted({key for item in positives for key in item["sql"]})
    for item in positives:
        src, relation, dst = item["edge"]
        index = int(item["index"])
        original_text = item["text"]
        # A separate candidate for each counterfactual dimension keeps the
        # source record auditable and the changes local to one attribute.
        graph_variants = (
            ("direction", (dst, relation, src)),
            ("relation", (src, f"NEG_{relation}", dst)),
            ("entity", (src + 1_000_000 + index, relation, dst)),
        )
        for variant, edge in graph_variants:
            v_src, v_relation, v_dst = edge
            candidates.append({
                **item,
                "episode_id": f"hard:{variant}:{index:06d}",
                "edge": edge,
                "text": (
                    f"entity_{int(v_src):04d} has {str(v_relation).lower()} with "
                    f"entity_{int(v_dst):04d} counterfactual source {index}"
                    if original_text else ""
                ),
                "variant": variant,
            })

        field = field_names[index % len(field_names)]
        changed_sql = dict(item["sql"])
        changed_sql[field] = _perturbed_field(changed_sql[field], index)
        candidates.append({
            **item,
            "episode_id": f"hard:field:{field}:{index:06d}",
            "sql": changed_sql,
            "variant": "field",
            "perturbed_field": field,
        })
        shifted_time = dict(item["sql"])
        shifted_time["event_time"] += 86_400 * 30
        candidates.append({
            **item,
            "episode_id": f"hard:time:{index:06d}",
            "sql": shifted_time,
            "variant": "time",
            "perturbed_field": "event_time",
        })

    candidate_records = [episode_record(
        episode_id=str(item["episode_id"]),
        dataset="synthetic-hard-negatives",
        split="synthetic_eval",
        source_id=str(item["source_id"]),
        text=str(item["text"]),
        modalities=("text", "structured", "graph"),
        structured={**item["sql"], "source_entity": item["edge"][0], "relation": item["edge"][1], "target_entity": item["edge"][2]},
        graph_triples=[item["edge"]],
        metadata={
            "candidate_kind": "gold_episode" if "variant" not in item else "counterfactual_hard_negative",
            "variant": item.get("variant", "gold"),
            "perturbed_field": item.get("perturbed_field"),
            "parent_episode_id": f"positive:{int(item['index']):06d}",
        },
    ) for item in candidates]

    query_specs: List[Dict[str, Any]] = []

    def add_query(
        query_id: str,
        source_id: str,
        query_type: str,
        text: str,
        relevant_ids: Sequence[str],
        *,
        structured: Dict[str, Any] | None = None,
        graph: Sequence[Any] | None = None,
    ) -> None:
        query_specs.append(query_record(
            query_id=query_id,
            dataset="synthetic-hard-negatives",
            split="synthetic_eval",
            source_id=source_id,
            query_type=query_type,
            text=text,
            relevant_episode_ids=relevant_ids,
            answerable=bool(relevant_ids),
            modalities=tuple(
                modality for modality, present in (
                    ("text", bool(text)),
                    ("structured", bool(structured)),
                    ("graph", graph is not None),
                ) if present
            ),
            structured_cue=structured,
            graph_cue=graph,
            relevant_graph_triples=[graph] if graph is not None else (),
            metadata={"hard_negative_suite": True},
        ))

    # Exact graph cues target the true edge and directly challenge reversed
    # direction, changed relation, and changed-entity neighbors.
    for item in positives:
        src, relation, dst = item["edge"]
        add_query(
            f"direction:{item['index']:06d}", item["source_id"], "edge_direction",
            "", [str(item["episode_id"])], graph=(src, relation, dst),
        )

    # Field-only queries use all genuine records sharing that observed value as
    # relevant. Mutated field candidates remain explicit negatives.
    for field in field_names:
        values = sorted({json.dumps(item["sql"][field], sort_keys=True, default=str) for item in positives})
        for value_json in values:
            value = json.loads(value_json)
            relevant = [str(item["episode_id"]) for item in positives if item["sql"][field] == value]
            if not relevant:
                continue
            is_time = field == "event_time"
            add_query(
                f"{'time' if is_time else 'field'}:{field}:{len(query_specs):06d}",
                f"{'time' if is_time else 'field'}:{field}:{value_json}",
                "event_time" if is_time else "sql_field_value", "", relevant, structured={field: value},
            )

    # Relation and entity queries test lexical/graph attribute retrieval against
    # the locally modified triples. The gold set contains original records only.
    relations = sorted({str(item["edge"][1]) for item in positives})
    for relation in relations:
        relevant = [str(item["episode_id"]) for item in positives if str(item["edge"][1]) == relation]
        add_query(
            f"relation:{relation}", f"relation:{relation}", "relation", f"relation {relation}", relevant,
        )
    entities = sorted({int(value) for item in positives for value in (item["edge"][0], item["edge"][2])})
    for entity in entities:
        relevant = [
            str(item["episode_id"])
            for item in positives if entity in (int(item["edge"][0]), int(item["edge"][2]))
        ]
        add_query(
            f"entity:{entity}", f"entity:{entity}", "entity", f"entity_{entity:04d}", relevant,
        )

    return candidate_records, query_specs


def run_suite(
    *,
    episode_count: int,
    seeds: Sequence[int],
    methods: Sequence[str],
    output_root: Path,
    use_text: bool = True,
    corpus_seed: int = 42,
    ca3_neuron_backend: str = "python",
) -> Dict[str, Any]:
    if ca3_neuron_backend not in {"python", "numpy"}:
        raise ValueError("ca3_neuron_backend must be 'python' or 'numpy'")
    methods = tuple(methods)
    neural_methods = {
        "spiking_multimodal_memory",
        "hybrid_bm25_spiking_rerank",
        "hybrid_semantic_spiking_rerank",
    }
    if ca3_neuron_backend == "numpy" and not (set(methods) & neural_methods):
        methods = (*methods, "spiking_multimodal_memory")
    baseline_by_name: Dict[str, Type[Any]] = {baseline().name: baseline for baseline in BASELINES}
    unknown = sorted(set(methods) - set(baseline_by_name))
    if unknown:
        raise ValueError(f"Unknown methods {unknown}; available: {sorted(baseline_by_name)}")
    records, queries = build_hard_negative_suite(episode_count, seed=int(corpus_seed), use_text=use_text)

    results: Dict[str, List[Dict[str, Any]]] = {}
    for method in methods:
        runs = []
        for seed in seeds:
            adapter_kwargs = (
                {"ca3_neuron_backend": ca3_neuron_backend}
                if method in {
                    "spiking_multimodal_memory",
                    "hybrid_bm25_spiking_rerank",
                    "hybrid_semantic_spiking_rerank",
                } else None
            )
            evaluated = evaluate_baseline(
                baseline_by_name[method], records, queries, seed=int(seed),
                adapter_kwargs=adapter_kwargs,
            )
            runs.append(evaluated)
        results[method] = runs
    stats = _paired_query_comparisons(
        results,
        reference_method="bm25" if "bm25" in results else str(methods[0]),
        seed=37,
        bootstrap_samples=3000,
        permutation_samples=10000,
    )
    metadata = {
        "dataset": "synthetic-hard-negatives",
        "task": "synthetic hard-negative retrieval diagnostic",
        "episode_count": int(episode_count),
        "corpus_seed": int(corpus_seed),
        "candidate_count": len(records),
        "query_count": len(queries),
        "independent_cluster_count": len({str(query["source_id"]) for query in queries}),
        "full_split_evaluated": True,
        "seeds": [int(seed) for seed in seeds],
        "methods": list(methods),
        "ca3_neuron_backend": ca3_neuron_backend,
        "candidate_protocol": "shared original episodes plus counterfactual edge reversal, relation, entity, event-time, and SQL field candidates",
        "relevance_protocol": "stable-ID gold labels; field/relation/entity queries may have multiple relevant original records",
        "method_reproductions": {
            method: dict(baseline_by_name[method]().baseline_metadata) for method in methods
        },
        "uncertainty_protocol": "95% query-source-cluster bootstrap; paired comparisons average matched seeds within source clusters",
        "code_revision": _git_sha(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "source_sha256": {
            relative: hashlib.sha256((ROOT / relative).read_bytes()).hexdigest()
            for relative in (
                "benchmark.py",
                "spiking_multimodal_memory.py",
                "tools/run_hard_negative_suite.py",
                "tools/retrieval_schema.py",
            )
        },
        "evidence_scope": "synthetic engineering diagnostic only",
    }
    summary: Dict[str, Any] = {
        "metadata": metadata,
        "results": results,
        "statistical_comparisons": stats,
        "seed_level_summary": {
            method: {
                metric: {
                    "per_seed": [float(run["aggregate"][metric]) for run in runs],
                    "mean": float(np.mean([run["aggregate"][metric] for run in runs])),
                    "std": float(np.std([run["aggregate"][metric] for run in runs], ddof=1)) if len(runs) > 1 else 0.0,
                }
                for metric in ("mrr", "recall_at_1", "recall_at_5", "precision_at_5")
            }
            for method, runs in results.items()
        },
        "evidence_status": assess_evidence_status(
            {"metadata": metadata, "results": results},
            minimum_seed_count=3,
            minimum_candidate_count=1000,
        ),
    }
    summary["absolute_confidence_intervals"] = {
        method: {
            metric: _cluster_bootstrap_ci(runs, metric, seed=71 + index)
            for index, metric in enumerate(("recall_at_1", "recall_at_5", "precision_at_5", "mrr", "retrieval_accuracy"))
        }
        for method, runs in results.items()
    }
    run_dir = output_root / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    run_dir.mkdir(parents=True, exist_ok=False)
    episode_path, query_path = write_dataset_jsonl(run_dir, records, queries)
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    lines = [
        "# Synthetic Hard-Negative Retrieval Diagnostic", "",
        f"- Candidates: `{len(records)}` from `{episode_count}` source episodes; queries: `{len(queries)}`; seeds: `{list(seeds)}`",
        "- Counterfactuals: reversed edges, changed relations, changed entities, event-time shifts, and changed SQL fields.",
        "- This is a synthetic diagnostic, not evidence of public-benchmark performance or a published-method reproduction.",
        "", "Values show means and 95% query-source-cluster bootstrap intervals.",
        "", "| Method | R@1 | R@5 | P@5 | MRR | Retrieval accuracy |", "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for method, runs in results.items():
        aggregate = {
            metric: float(np.mean([run["aggregate"][metric] for run in runs]))
            for metric in ("recall_at_1", "recall_at_5", "precision_at_5", "mrr", "retrieval_accuracy")
        }
        def display(metric: str) -> str:
            ci = summary["absolute_confidence_intervals"][method].get(metric)
            return f"{aggregate[metric]:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]" if ci else f"{aggregate[metric]:.3f}"
        lines.append(
            f"| `{method}` | {display('recall_at_1')} | {display('recall_at_5')} | "
            f"{display('precision_at_5')} | {display('mrr')} | {display('retrieval_accuracy')} |"
        )
    lines.extend([
        "", f"Reference: `{stats.get('reference_method')}`; paired cluster test: {stats.get('test')}; p-values use {stats.get('multiple_testing_correction')}.",
        "", "| Method | Metric | Delta | 95% paired CI | p | BH-adjusted p | Clusters |", "| --- | --- | ---: | --- | ---: | ---: | ---: |",
    ])
    for method, metric_results in stats.get("comparisons", {}).items():
        for metric, result in metric_results.items():
            ci = result.get("ci95")
            ci_text = f"[{ci[0]:.3f}, {ci[1]:.3f}]" if ci else "n/a"
            lines.append(
                f"| `{method}` | `{metric}` | {result['mean_delta']:.3f} | {ci_text} | "
                f"{result.get('p_value')} | {result.get('p_value_bh')} | {result.get('n_paired_clusters', 0)} |"
            )
    lines.append("")
    (run_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    (run_dir / "manifest.json").write_text(json.dumps({
        "run_dir": str(run_dir.resolve()),
        "metadata": metadata,
        "files": [episode_path.name, query_path.name, "summary.json", "summary.md"],
    }, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    summary["run_dir"] = str(run_dir.resolve())
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=192, help="Number of original synthetic source episodes (>=167 yields at least 1,000 shared candidates).")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--methods", nargs="+", default=["bm25", "dense_vector_rag"])
    parser.add_argument("--ca3-neuron-backend", choices=("python", "numpy"), default="python",
                        help="LIF membrane backend for spiking and hybrid retrieval methods.")
    parser.add_argument("--no-text", action="store_true")
    parser.add_argument("--corpus-seed", type=int, default=42, help="Fixed synthetic corpus seed shared across retriever seeds.")
    parser.add_argument("--output-root", type=Path, default=ROOT / "outputs" / "hard_negative_runs")
    args = parser.parse_args()
    if args.episodes < 1 or not args.seeds or not args.methods:
        parser.error("episodes, seeds, and methods must be non-empty positive inputs")
    summary = run_suite(
        episode_count=args.episodes,
        seeds=args.seeds,
        methods=args.methods,
        output_root=args.output_root,
        use_text=not args.no_text,
        corpus_seed=args.corpus_seed,
        ca3_neuron_backend=args.ca3_neuron_backend,
    )
    print(json.dumps({"status": "ok", "run_dir": summary["run_dir"], "evidence_status": summary["evidence_status"]}, indent=2))


if __name__ == "__main__":
    main()
