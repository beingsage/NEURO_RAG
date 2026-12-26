#!/usr/bin/env python3
"""Evaluate text-only retrieval over source-disjoint Wikidata5M linked records."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
import urllib.parse
import urllib.request
import zlib
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmark import BM25Baseline, SemanticVectorBaseline, SpikingMultimodalMemoryBaseline

DATASET_SOURCES = {
    "dataset_paper": "https://arxiv.org/abs/1911.06136",
    "dataset_project": "https://deepgraphlearning.github.io/project/wikidata5m",
    "wikidata_terms": "https://www.wikidata.org/wiki/Wikidata:Copyright",
    "wikipedia_terms": "https://en.wikipedia.org/wiki/Wikipedia:Copyrights",
    "preprocessing_reference": "https://github.com/thunlp/KEPLER",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_entity_text(path: Path, wanted: set[str]) -> Dict[str, str]:
    descriptions: Dict[str, str] = {}
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 2 or not fields[0].strip():
                raise ValueError(f"Malformed entity text at {path}:{line_number}")
            entity_id = fields[0].strip()
            if entity_id not in wanted:
                continue
            text = " ".join(field.strip() for field in fields[1:] if field.strip())[:1000]
            if entity_id in descriptions and descriptions[entity_id] != text:
                raise ValueError(f"Conflicting descriptions for {entity_id} at {path}:{line_number}")
            descriptions[entity_id] = text
    return descriptions


def _selected_entity_text(path: Path, wanted: set[str]) -> Dict[str, str]:
    descriptions = _read_entity_text(path, wanted)
    missing = wanted - descriptions.keys()
    if missing:
        raise ValueError(
            f"Missing text for {len(missing)} selected entities; examples: {sorted(missing)[:5]}"
        )
    return descriptions


def _read_relation_labels(path: Path) -> Dict[str, str]:
    labels: Dict[str, str] = {}
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            fields = line.rstrip("\n").split("\t", 1)
            if len(fields) != 2 or not fields[0].strip() or not fields[1].strip():
                raise ValueError(f"Malformed relation label at {path}:{line_number}")
            relation_id, label = fields[0].strip(), fields[1].strip()
            if relation_id in labels and labels[relation_id] != label:
                raise ValueError(f"Conflicting labels for {relation_id} at {path}:{line_number}")
            labels[relation_id] = label
    return labels


def _fetch_relation_labels(relation_ids: Sequence[str]) -> Dict[str, str]:
    labels: Dict[str, str] = {}
    unique_ids = sorted(set(relation_ids))
    for offset in range(0, len(unique_ids), 50):
        batch = unique_ids[offset:offset + 50]
        query = urllib.parse.urlencode({
            "action": "wbgetentities",
            "ids": "|".join(batch),
            "props": "labels",
            "languages": "en",
            "format": "json",
        })
        request = urllib.request.Request(
            f"https://www.wikidata.org/w/api.php?{query}",
            headers={"User-Agent": "NEURO_RAG-research-evaluation/1.0"},
        )
        with urllib.request.urlopen(request, timeout=30) as response:
            payload = json.loads(response.read().decode("utf-8"))
        for relation_id in batch:
            label = (
                payload.get("entities", {})
                .get(relation_id, {})
                .get("labels", {})
                .get("en", {})
                .get("value")
            )
            if not isinstance(label, str) or not label.strip():
                raise ValueError(f"Wikidata has no English property label for {relation_id}")
            labels[relation_id] = label.strip()
        if offset + 50 < len(unique_ids):
            time.sleep(0.1)
    return labels


def _read_triples(path: Path) -> Iterable[tuple[str, str, str]]:
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            fields = line.rstrip("\n").split("\t")
            if len(fields) != 3 or any(not field.strip() for field in fields):
                raise ValueError(f"Malformed triple at {path}:{line_number}")
            yield tuple(field.strip() for field in fields)


def _entity_partition(entity_id: str, seed: int) -> str:
    bucket = zlib.crc32(entity_id.encode("utf-8"), int(seed) % (2**32)) % 100
    return "train" if bucket < 70 else "development" if bucket < 85 else "test"


def _is_sampled_source_group(
    entity_id: str,
    seed: int,
    sample_modulus: int = 8192,
) -> bool:
    if sample_modulus <= 0:
        raise ValueError("sample_modulus must be positive")
    return zlib.crc32(entity_id.encode("utf-8"), int(seed) % (2**32)) % sample_modulus == 0


def _build_source_disjoint_splits(
    triples: Sequence[tuple[str, str, str]],
    descriptions: Mapping[str, str],
    relation_labels: Mapping[str, str],
    *,
    seed: int,
    min_candidates: int = 2,
    candidate_limit: int = 64,
) -> Dict[str, list[Dict[str, Any]]]:
    if min_candidates < 2 or candidate_limit < min_candidates:
        raise ValueError("candidate_limit must be at least min_candidates >= 2")
    partitions: Dict[str, Dict[str, list[Dict[str, Any]]]] = {
        name: defaultdict(list) for name in ("train", "development", "test")
    }
    for head, relation, tail in triples:
        split = _entity_partition(head, seed)
        if _entity_partition(tail, seed) != split:
            continue
        if head not in descriptions or tail not in descriptions or relation not in relation_labels:
            continue
        record = {
            "episode_id": f"{head}|{relation}|{tail}",
            "source_group": head,
            "head_id": head,
            "relation_id": relation,
            "tail_id": tail,
            "head_text": descriptions[head],
            "relation_text": relation_labels[relation],
            "tail_text": descriptions[tail],
            "text": (
                f"Subject: {descriptions[head]}. "
                f"Relation: {relation_labels[relation]}. "
                f"Object: {descriptions[tail]}."
            ),
        }
        partitions[split][head].append(record)

    splits: Dict[str, list[Dict[str, Any]]] = {}
    for split, groups in partitions.items():
        rows = []
        for head in sorted(groups):
            records = sorted(groups[head], key=lambda row: row["episode_id"])
            relations = {row["relation_id"] for row in records}
            if len(records) < min_candidates or len(relations) < 2:
                continue
            retained = records[:candidate_limit]
            if len({row["relation_id"] for row in retained}) >= 2:
                rows.extend(retained)
        splits[split] = rows
    source_groups = {
        split: {row["source_group"] for row in rows}
        for split, rows in splits.items()
    }
    entity_groups = {
        split: {
            entity_id
            for row in rows
            for entity_id in (row["head_id"], row["tail_id"])
        }
        for split, rows in splits.items()
    }
    names = list(splits)
    for index, left in enumerate(names):
        for right in names[index + 1:]:
            if source_groups[left] & source_groups[right] or entity_groups[left] & entity_groups[right]:
                raise RuntimeError(f"Entity/source overlap between {left} and {right} splits")
    return splits


def _queries_for_group(records: Sequence[Mapping[str, Any]]) -> list[Dict[str, Any]]:
    by_relation: Dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in records:
        by_relation[str(row["relation_id"])].append(row)
    queries = []
    for relation_id, positives in sorted(by_relation.items()):
        example = positives[0]
        queries.append({
            "source_group": str(example["source_group"]),
            "relation_id": relation_id,
            "relevant_episode_ids": sorted(str(row["episode_id"]) for row in positives),
            "text_cue": f"Subject: {example['head_text']}. Relation: {example['relation_text']}.",
        })
    return queries


def _expected_metrics(
    scores: Sequence[float],
    relevant_indices: set[int],
) -> Dict[str, float]:
    if not relevant_indices:
        raise ValueError("A query must have at least one relevant candidate")
    values = np.asarray(scores, dtype=float)
    best_relevant = max(float(values[index]) for index in relevant_indices)
    tied = np.flatnonzero(values == best_relevant)
    better_count = int(np.count_nonzero(values > best_relevant))
    relevant_ties = sum(index in relevant_indices for index in tied)
    tie_count = len(tied)
    recall_at_1 = relevant_ties / tie_count
    denominator = math.comb(tie_count, relevant_ties)
    reciprocal_rank = sum(
        math.comb(tie_count - position, relevant_ties - 1) / denominator
        / (better_count + position)
        for position in range(1, tie_count - relevant_ties + 2)
    )
    expected_rank = better_count + (tie_count + 1) / (relevant_ties + 1)
    return {
        "recall_at_1": float(recall_at_1),
        "reciprocal_rank": float(reciprocal_rank),
        "expected_rank": float(expected_rank),
    }


def _cluster_interval(
    rows: Sequence[Mapping[str, Any]],
    metric: str,
    seed: int,
    samples: int = 4000,
) -> list[float] | None:
    grouped: Dict[tuple[int, str], list[float]] = defaultdict(list)
    for row in rows:
        grouped[(int(row["seed"]), str(row["source_group"]))].append(float(row[metric]))
    by_seed: Dict[int, Dict[str, list[float]]] = defaultdict(dict)
    for (run_seed, group), values in grouped.items():
        by_seed[run_seed][group] = values
    if not by_seed:
        return None
    rng = np.random.RandomState(seed)
    seeds = sorted(by_seed)
    estimates = np.empty(samples)
    for sample in range(samples):
        sampled_seeds = rng.choice(seeds, size=len(seeds), replace=True)
        values = []
        for run_seed in sampled_seeds:
            groups = sorted(by_seed[int(run_seed)])
            for group in rng.choice(groups, size=len(groups), replace=True):
                values.extend(by_seed[int(run_seed)][str(group)])
        estimates[sample] = float(np.mean(values))
    return [float(np.quantile(estimates, 0.025)), float(np.quantile(estimates, 0.975))]


def _query_interval(
    rows: Sequence[Mapping[str, Any]],
    metric: str,
    seed: int,
    samples: int = 4000,
) -> list[float] | None:
    values = np.asarray([float(row[metric]) for row in rows], dtype=float)
    if not values.size:
        return None
    rng = np.random.RandomState(seed)
    indices = rng.randint(0, values.size, size=(samples, values.size))
    estimates = values[indices].mean(axis=1)
    return [float(np.quantile(estimates, 0.025)), float(np.quantile(estimates, 0.975))]


def _paired_comparisons(
    rows: Sequence[Mapping[str, Any]],
    methods: Sequence[str],
) -> Dict[str, Any]:
    comparisons: Dict[str, Any] = {}
    baseline = "bm25"
    if baseline not in methods:
        return comparisons
    for method_index, method in enumerate(method for method in methods if method != baseline):
        baseline_rows = {
            (int(row["seed"]), str(row["source_group"]), str(row["relation_id"])): row
            for row in rows if row["method"] == baseline
        }
        method_rows = {
            (int(row["seed"]), str(row["source_group"]), str(row["relation_id"])): row
            for row in rows if row["method"] == method
        }
        if not baseline_rows or set(baseline_rows) != set(method_rows):
            raise ValueError(f"{method} and BM25 do not have identical query groups")
        paired = []
        for key in sorted(baseline_rows):
            current, control = method_rows[key], baseline_rows[key]
            row = {
                "seed": key[0],
                "source_group": key[1],
            }
            for metric in ("recall_at_1", "reciprocal_rank", "expected_rank", "rank_latency_ms"):
                row[metric] = float(current[metric]) - float(control[metric])
            paired.append(row)
        metrics = {}
        for metric_index, metric in enumerate(
            ("recall_at_1", "reciprocal_rank", "expected_rank", "rank_latency_ms")
        ):
            metrics[metric] = {
                "mean_difference": float(np.mean([row[metric] for row in paired])),
                "paired_query_bootstrap_ci95": _query_interval(
                    paired, metric, 53001 + method_index * 10 + metric_index
                ),
                "paired_source_group_hierarchical_ci95": _cluster_interval(
                    paired, metric, 54001 + method_index * 10 + metric_index
                ),
                "paired_query_count": len(paired),
                "paired_source_group_count": len({
                    (row["seed"], row["source_group"]) for row in paired
                }),
            }
        comparisons[f"{method}_minus_bm25"] = {
            "difference_direction": f"{method} minus bm25",
            "metrics": metrics,
        }
    return comparisons


def _make_method(name: str, seed: int):
    if name == "bm25":
        return BM25Baseline(seed=seed)
    if name == "semantic_vector_rag":
        return SemanticVectorBaseline(seed=seed)
    if name == "spiking_multimodal_memory":
        return SpikingMultimodalMemoryBaseline(seed=seed, ca3_neuron_backend="numpy")
    raise ValueError(f"Unknown method: {name}")


def _evaluate_split(
    records: Sequence[Mapping[str, Any]],
    *,
    split: str,
    seed: int,
    methods: Sequence[str],
) -> tuple[list[Dict[str, Any]], Dict[str, Any]]:
    by_group: Dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in records:
        by_group[str(row["source_group"])].append(row)
    result_rows = []
    costs = {method: {"fit_seconds": [], "rank_latency_ms": []} for method in methods}
    for group_id, candidates in sorted(by_group.items()):
        candidate_episodes = [
            {"episode_id": row["episode_id"], "sql_row": {}, "graph_edge": None, "text": row["text"]}
            for row in candidates
        ]
        candidate_index = {
            str(row["episode_id"]): index for index, row in enumerate(candidates)
        }
        group_queries = _queries_for_group(candidates)
        for method_name in methods:
            method = _make_method(method_name, seed)
            started = time.perf_counter()
            method.fit(candidate_episodes)
            costs[method_name]["fit_seconds"].append(time.perf_counter() - started)
            for query in group_queries:
                relevant = {
                    candidate_index[episode_id]
                    for episode_id in query["relevant_episode_ids"]
                }
                method_query = {
                    "text_cue": query["text_cue"],
                    "sql_cue": None,
                    "graph_cue": None,
                }
                started = time.perf_counter()
                ranked = method.rank_with_scores(method_query, candidate_episodes)
                latency_ms = (time.perf_counter() - started) * 1000.0
                score_vector = np.zeros(len(candidate_episodes), dtype=float)
                for candidate_index_value, score in ranked:
                    score_vector[int(candidate_index_value)] = float(score)
                metrics = _expected_metrics(score_vector, relevant)
                costs[method_name]["rank_latency_ms"].append(latency_ms)
                result_rows.append({
                    "seed": int(seed),
                    "split": split,
                    "method": method_name,
                    "source_group": group_id,
                    "relation_id": query["relation_id"],
                    "candidate_count": len(candidate_episodes),
                    "relevant_candidate_count": len(relevant),
                    "fit_seconds": float(costs[method_name]["fit_seconds"][-1]),
                    "rank_latency_ms": float(latency_ms),
                    **metrics,
                })
    return result_rows, costs


def run(
    *,
    triples_path: Path,
    entity_text_path: Path,
    relation_labels_path: Path | None = None,
    seeds: Sequence[int] = (13, 29, 47),
    methods: Sequence[str] = ("bm25", "semantic_vector_rag", "spiking_multimodal_memory"),
    candidate_limit: int = 64,
    source_sample_modulus: int = 8192,
    output_root: Path = ROOT / "outputs" / "public_benchmarks" / "wikidata5m_linked",
) -> Dict[str, Any]:
    if len(seeds) < 2 or len(set(seeds)) != len(seeds):
        raise ValueError("Provide at least two unique seeds")
    if candidate_limit < 2:
        raise ValueError("candidate_limit must be at least 2")
    if source_sample_modulus <= 0:
        raise ValueError("source_sample_modulus must be positive")
    paths = [triples_path, entity_text_path]
    if relation_labels_path is not None:
        paths.append(relation_labels_path)
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
    seed_values = list(map(int, seeds))
    triples_by_seed: Dict[int, list[tuple[str, str, str]]] = {
        seed: [] for seed in seed_values
    }
    seen_by_seed_head: Dict[int, Dict[str, set[tuple[str, str, str]]]] = {
        seed: defaultdict(set) for seed in seed_values
    }
    counts_by_seed_head: Dict[int, Dict[str, int]] = {
        seed: defaultdict(int) for seed in seed_values
    }
    wanted_entities: set[str] = set()
    relation_ids: set[str] = set()
    raw_triple_count = 0
    for head, relation, tail in _read_triples(triples_path):
        raw_triple_count += 1
        triple = (head, relation, tail)
        for seed in seed_values:
            if not _is_sampled_source_group(head, seed, source_sample_modulus):
                continue
            if counts_by_seed_head[seed][head] >= candidate_limit:
                continue
            if _entity_partition(head, seed) != _entity_partition(tail, seed):
                continue
            if triple in seen_by_seed_head[seed][head]:
                continue
            seen_by_seed_head[seed][head].add(triple)
            counts_by_seed_head[seed][head] += 1
            triples_by_seed[seed].append(triple)
            wanted_entities.update((head, tail))
            relation_ids.add(relation)
    if raw_triple_count == 0:
        raise ValueError(f"No triples found in {triples_path}")
    descriptions = _selected_entity_text(entity_text_path, wanted_entities)
    relation_labels = (
        _read_relation_labels(relation_labels_path)
        if relation_labels_path is not None
        else _fetch_relation_labels(sorted(relation_ids))
    )
    missing_relation_labels = sorted({
        relation for rows in triples_by_seed.values()
        for _head, relation, _tail in rows
        if relation not in relation_labels
    })
    if missing_relation_labels:
        raise ValueError(
            f"Missing English labels for {len(missing_relation_labels)} relations; "
            f"examples: {missing_relation_labels[:5]}"
        )
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    run_dir = output_root / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    relation_label_payload = json.dumps(
        relation_labels, indent=2, sort_keys=True, ensure_ascii=False
    ) + "\n"
    (run_dir / "relation_labels.json").write_text(
        relation_label_payload, encoding="utf-8"
    )
    all_results = []
    split_manifest = []
    for seed in seed_values:
        splits = _build_source_disjoint_splits(
            triples_by_seed[seed],
            descriptions,
            relation_labels,
            seed=int(seed),
            candidate_limit=candidate_limit,
        )
        if not splits["development"] or not splits["test"]:
            raise ValueError(
                f"Seed {seed} yielded no eligible development/test records; "
                "use more data or adjust source split/candidate limits."
            )
        for split_name, rows in splits.items():
            split_manifest.append({
                "seed": int(seed),
                "split": split_name,
                "record_count": len(rows),
                "source_group_count": len({row["source_group"] for row in rows}),
                "source_entity_count": len({
                    entity for row in rows for entity in (row["head_id"], row["tail_id"])
                }),
                "split_sha256": hashlib.sha256(
                    ("\n".join(json.dumps(row, sort_keys=True) for row in rows) + "\n").encode()
                ).hexdigest(),
            })
        results, _costs = _evaluate_split(
            splits["test"], split="test", seed=int(seed), methods=methods
        )
        all_results.extend(results)

    summary: Dict[str, Any] = {
        "run_id": run_id,
        "dataset": "Wikidata5M linked entity descriptions and knowledge graph triples",
        "task": "text-only episode retrieval; relation-cued retrieval among outgoing triples for a held-out subject",
        "claim_scope": "retrieval only; no answer generation or RAG claim",
        "seeds": list(map(int, seeds)),
        "methods": list(methods),
        "candidate_limit": int(candidate_limit),
        "raw_triple_count_scanned": raw_triple_count,
        "sampled_source_group_rule": (
            f"seeded CRC32(entity_id) mod {source_sample_modulus} == 0; "
            "candidate rows capped per subject"
        ),
        "query_count": len(all_results) and len({(row["seed"], row["source_group"], row["relation_id"]) for row in all_results}) or 0,
        "split_manifest": split_manifest,
        "source_disjoint": True,
        "source_provenance": DATASET_SOURCES,
        "dataset_license_status": (
            "The Wikidata5M project describes its corpus as Wikipedia pages but does not "
            "state a dataset-package license. Wikidata structured data is CC0; Wikipedia "
            "text is generally CC BY-SA 4.0. The exact bundled snapshot/attribution terms "
            "must be verified before redistribution or publication."
        ),
        "metrics": {},
        "paired_comparisons": _paired_comparisons(all_results, methods),
        "uncertainty": "hierarchical bootstrap resamples seeds, then source-entity groups within each sampled seed",
        "source_sha256": {
            relative: _sha256(ROOT / relative)
            for relative in (
                "benchmark.py",
                "spiking_multimodal_memory.py",
                "tools/wikidata5m_linked_retrieval.py",
            )
        },
        "method_metadata": {
            "bm25": dict(BM25Baseline.baseline_metadata),
            "semantic_vector_rag": {
                **dict(SemanticVectorBaseline.baseline_metadata),
                "model_id": SemanticVectorBaseline.model_id,
                "model_revision": SemanticVectorBaseline.model_revision,
            },
            "spiking_multimodal_memory": dict(
                SpikingMultimodalMemoryBaseline.baseline_metadata
            ),
        },
    }
    for method_index, method in enumerate(methods):
        rows = [row for row in all_results if row["method"] == method]
        summary["metrics"][method] = {}
        for metric_index, metric in enumerate((
            "recall_at_1", "reciprocal_rank", "expected_rank",
            "fit_seconds", "rank_latency_ms",
        )):
            metric_rows = rows
            if metric == "fit_seconds":
                unique_groups = {}
                for row in rows:
                    unique_groups.setdefault(
                        (int(row["seed"]), str(row["source_group"])), row
                    )
                metric_rows = list(unique_groups.values())
            values = [float(row[metric]) for row in metric_rows]
            summary["metrics"][method][metric] = {
                "mean": float(np.mean(values)) if values else None,
                "query_bootstrap_ci95": _query_interval(
                    rows, metric, 50001 + method_index * 10 + metric_index
                ) if metric != "fit_seconds" else None,
                "source_group_hierarchical_ci95": _cluster_interval(
                    metric_rows, metric, 51001 + method_index * 10 + metric_index
                ) if metric_rows else None,
            }
    manifest = {
        "run_id": run_id,
        "command": {
            "triples": str(triples_path.resolve()),
            "entity_text": str(entity_text_path.resolve()),
            "relation_labels": (
                str(relation_labels_path.resolve())
                if relation_labels_path is not None else "fetched from Wikidata API"
            ),
            "seeds": seed_values,
            "methods": list(methods),
            "candidate_limit": int(candidate_limit),
            "source_sample_modulus": int(source_sample_modulus),
        },
        "input_sha256": {str(path): _sha256(path) for path in paths},
        "source_sha256": summary["source_sha256"],
        "resolved_relation_labels_sha256": hashlib.sha256(
            json.dumps(relation_labels, sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest(),
        "relation_label_source": (
            str(relation_labels_path) if relation_labels_path is not None
            else "Wikidata API English property labels"
        ),
        "split_policy": (
            "deterministic seeded CRC32 entity partition (70/15/15); retain sampled "
            f"subject IDs (seeded CRC32 mod {source_sample_modulus} == 0) and triples whose head and tail share a partition; "
            "cap candidate rows per subject and exclude under-sized groups"
        ),
        "candidate_protocol": (
            "all retained outgoing triples for one held-out subject, capped at candidate_limit; "
            "one query per subject/relation; all matching relation triples are relevant"
        ),
        "text_generation_dependency": {
            "candidate_text": "templated from each triple's first 1000 source-text characters, English relation label, and first 1000 target-text characters",
            "query_text": "templated from the source entity's first 1000 text characters and English relation label; target entity text is excluded",
            "task_type": "retrieval from linked structured facts, not naturally authored QA",
        },
        "shared_input_protocol": (
            "all methods receive the same candidate text and text-only query cue; the "
            "structured triple is used for grouping/labels but not supplied as a graph cue"
        ),
        "source_provenance": DATASET_SOURCES,
        "dataset_license_status": summary["dataset_license_status"],
        "python": sys.version,
        "outputs": [
            "summary.json", "summary.md", "per_query.jsonl",
            "relation_labels.json", "manifest.json",
        ],
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    with (run_dir / "per_query.jsonl").open("w", encoding="utf-8") as handle:
        for row in all_results:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    lines = [
        "# Wikidata5M linked-text retrieval",
        "",
        f"- Run: `{run_id}`",
        f"- Task: {summary['task']}",
        f"- Seeds: `{list(seeds)}`; candidate limit: `{candidate_limit}`",
        "- Source-disjoint partitions are made by entity hash; triples crossing partitions are discarded.",
        "- Query text and candidate text are shared across methods; structured triples only define groups and labels.",
        "- Query text is templated from the source description and relation label; candidate text includes the linked target description. This is structured-data-derived retrieval, not naturally authored QA.",
        "- Scores are retrieval metrics, not answer-generation quality.",
        f"- Dataset terms: {summary['dataset_license_status']}",
        "",
        "| Method | Recall@1 | MRR | Mean rank | Fit seconds/source-group | Rank latency (ms) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for method in methods:
        data = summary["metrics"][method]
        lines.append(
            f"| `{method}` | {data['recall_at_1']['mean']} | "
            f"{data['reciprocal_rank']['mean']} | {data['expected_rank']['mean']} | "
            f"{data['fit_seconds']['mean']} | {data['rank_latency_ms']['mean']} |"
        )
    lines.extend(["", "Source-group hierarchical 95% intervals and checksums are recorded in `summary.json` and `manifest.json`."])
    if summary["paired_comparisons"]:
        lines.extend([
            "",
            "## Paired comparisons against BM25",
            "",
            "| Comparison | Metric | Mean paired difference | Query-bootstrap 95% CI | Source-group 95% CI |",
            "|---|---|---:|---|---|",
        ])
        for comparison, data in summary["paired_comparisons"].items():
            for metric, values in data["metrics"].items():
                lines.append(
                    f"| `{comparison}` | `{metric}` | {values['mean_difference']:.6g} | "
                    f"{values['paired_query_bootstrap_ci95']} | "
                    f"{values['paired_source_group_hierarchical_ci95']} |"
                )
    (run_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"run_dir": str(run_dir.resolve()), "summary": summary}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--triples", type=Path, required=True, help="Wikidata5M triple TSV")
    parser.add_argument("--entity-text", type=Path, required=True, help="entity ID and text TSV")
    parser.add_argument("--relation-labels", type=Path, help="optional predicate ID and English label TSV; otherwise labels are fetched from Wikidata")
    parser.add_argument("--seeds", nargs="+", type=int, default=[13, 29, 47])
    parser.add_argument("--methods", nargs="+", choices=[
        "bm25", "semantic_vector_rag", "spiking_multimodal_memory",
    ], default=["bm25", "semantic_vector_rag", "spiking_multimodal_memory"])
    parser.add_argument("--candidate-limit", type=int, default=64)
    parser.add_argument("--source-sample-modulus", type=int, default=8192)
    parser.add_argument(
        "--output-root", type=Path,
        default=ROOT / "outputs" / "public_benchmarks" / "wikidata5m_linked",
    )
    args = parser.parse_args()
    result = run(
        triples_path=args.triples,
        entity_text_path=args.entity_text,
        relation_labels_path=args.relation_labels,
        seeds=args.seeds,
        methods=args.methods,
        candidate_limit=args.candidate_limit,
        source_sample_modulus=args.source_sample_modulus,
        output_root=args.output_root,
    )
    print(json.dumps({"run_dir": result["run_dir"], "query_count": result["summary"]["query_count"]}, indent=2))


if __name__ == "__main__":
    main()
