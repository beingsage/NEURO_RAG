#!/usr/bin/env python3
"""Run the 16 x 64 alias-masked Wikidata linked-entity retrieval study.

Pass an official, immutable Wikidata5M inductive test triple file and local
entity text, entity alias, and relation label TSVs. Every selected query is
paired with the same 64-candidate pool for BM25, frozen MiniLM, the existing
spiking retriever, and the sparse targeted-rewiring model used in Stages 1/2.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
import sys
import time
import zlib
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmark import BM25Baseline, SemanticVectorBaseline, SpikingMultimodalMemoryBaseline
from tools.run_sequential_associative_study import (
    FEATURE_DIM,
    OUTPUT_DIM,
    SparseAssociativeStore,
    _try_targeted_swap,
)
from tools.wikidata5m_linked_retrieval import _expected_metrics, _read_triples

METHODS = ("bm25", "semantic_vector_rag", "spiking_multimodal_memory", "sparse_targeted")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_selected_tsv(path: Path, wanted: set[str], *, aliases: bool = False) -> dict[str, list[str]]:
    values: dict[str, list[str]] = defaultdict(list)
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            fields = line.rstrip("\n").split("\t", 1)
            if len(fields) != 2 or not fields[0].strip():
                raise ValueError(f"Malformed TSV at {path}:{line_number}")
            key = fields[0].strip()
            if key not in wanted:
                continue
            pieces = fields[1].split("|") if aliases else [fields[1]]
            for piece in pieces:
                value = " ".join(piece.split())[:1000]
                if value and not aliases and values[key] and value not in values[key]:
                    raise ValueError(f"Conflicting text/label for {key} at {path}:{line_number}")
                if value and value not in values[key]:
                    values[key].append(value)
    return dict(values)


def _mask_aliases(text: str, aliases: Sequence[str]) -> tuple[str, list[str]]:
    masked = text
    used = []
    ordered = sorted({alias.strip() for alias in aliases if len(alias.strip()) >= 2}, key=lambda value: (-len(value), value.lower()))
    for alias in ordered:
        pattern = re.compile(r"(?<!\w)" + re.escape(alias) + r"(?!\w)", re.IGNORECASE)
        masked, count = pattern.subn(" [ENTITY] ", masked)
        if count:
            used.append(alias)
    return " ".join(masked.split()), used


def _select_pool_rows(
    triples_path: Path,
    *,
    seed: int,
    source_sample_modulus: int,
    pool_count: int,
    pool_size: int,
) -> list[tuple[str, str, str]]:
    if source_sample_modulus < 1:
        raise ValueError("source_sample_modulus must be positive")
    by_head: dict[str, tuple[str, str, str]] = {}
    for head, relation, tail in _read_triples(triples_path):
        if zlib.crc32(f"{seed}:{head}".encode("utf-8")) % source_sample_modulus:
            continue
        if head == tail:
            continue
        by_head.setdefault(head, (head, relation, tail))
    needed = pool_count * pool_size
    ordered = sorted(
        by_head.values(),
        key=lambda row: hashlib.sha256(f"{seed}:{row[0]}".encode("utf-8")).digest(),
    )
    if len(ordered) < needed:
        raise ValueError(
            f"Only {len(ordered)} sampled source entities are available; {needed} required. "
            "Use a lower --source-sample-modulus or a larger inductive split."
        )
    return ordered[:needed * 4]


def _text_features(text: str, *, feature_dim: int = FEATURE_DIM, limit: int = 16) -> tuple[int, ...]:
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    selected = []
    seen = set()
    for token in tokens:
        feature = int.from_bytes(hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest(), "big") % feature_dim
        if feature not in seen:
            seen.add(feature)
            selected.append(feature)
        if len(selected) == limit:
            break
    if len(selected) < limit:
        compact = "".join(tokens)
        for index in range(max(0, len(compact) - 2)):
            trigram = compact[index:index + 3]
            feature = int.from_bytes(hashlib.blake2b(trigram.encode("utf-8"), digest_size=8).digest(), "big") % feature_dim
            if feature not in seen:
                seen.add(feature)
                selected.append(feature)
            if len(selected) == limit:
                break
    return tuple(selected)


def _state_bytes(value: Any, depth: int = 2, seen: set[int] | None = None) -> int:
    if seen is None:
        seen = set()
    identity = id(value)
    if identity in seen:
        return 0
    seen.add(identity)
    if isinstance(value, np.ndarray):
        return int(value.nbytes)
    if isinstance(value, (list, tuple)):
        return sum(_state_bytes(item, depth - 1, seen) for item in value) if depth > 0 else 0
    if depth > 0 and hasattr(value, "__dict__"):
        return sum(_state_bytes(item, depth - 1, seen) for item in vars(value).values())
    return 0


def _pool_ci(values: Sequence[float], seed: int, samples: int = 10_000) -> list[float] | None:
    array = np.asarray(values, dtype=np.float64)
    if not array.size:
        return None
    rng = np.random.RandomState(seed)
    indices = rng.randint(0, array.size, size=(samples, array.size))
    means = array[indices].mean(axis=1)
    return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]


def _make_baseline(method: str, seed: int):
    if method == "bm25":
        return BM25Baseline(seed=seed)
    if method == "semantic_vector_rag":
        return SemanticVectorBaseline(seed=seed)
    if method == "spiking_multimodal_memory":
        return SpikingMultimodalMemoryBaseline(seed=seed, ca3_neuron_backend="numpy")
    raise ValueError(method)


def _rank_scores(ranked: Sequence[tuple[int, float]], candidate_count: int) -> np.ndarray:
    scores = np.zeros(candidate_count, dtype=np.float64)
    for candidate_index, score in ranked:
        scores[int(candidate_index)] = float(score)
    return scores


def _run_sparse_pool(
    candidates: Sequence[Mapping[str, Any]],
    *,
    seed: int,
    fanout: int,
    buffer_size: int,
    candidate_budget: int,
) -> tuple[list[dict[str, float]], dict[str, Any]]:
    writes_started = time.perf_counter()
    memory = SparseAssociativeStore(FEATURE_DIM, OUTPUT_DIM, fanout, seed)
    feature_rows = [_text_features(str(row["masked_subject_text"])) for row in candidates]
    buffer: list[tuple[tuple[int, ...], int]] = []
    rng = np.random.RandomState(seed + 91_773)
    repair_seconds = 0.0
    for payload, features in enumerate(feature_rows):
        memory.write(features, payload)
        candidate_payloads = list(range(payload + 1))
        margin_scores = memory.score(features)
        target_score = float(margin_scores[payload])
        wrong = max((float(margin_scores[index]) for index in candidate_payloads if index != payload), default=-1.0)
        if target_score <= wrong:
            repair_started = time.perf_counter()
            _try_targeted_swap(memory, features, payload, candidate_payloads, buffer[-buffer_size:] if buffer_size else [], rng, candidate_budget)
            repair_seconds += time.perf_counter() - repair_started
        buffer.append((features, payload))
    write_seconds = time.perf_counter() - writes_started
    rows = []
    for payload, features in enumerate(feature_rows):
        started = time.perf_counter()
        scores = memory.score(features)[:len(candidates)]
        metrics = _expected_metrics(scores, {payload})
        rows.append({**metrics, "query_latency_ms": (time.perf_counter() - started) * 1000.0})
    return rows, {
        "logical_index_bytes": memory.logical_storage_bytes(),
        "fixed_connection_count": memory.connection_count(),
        "write_operations": memory.write_operations,
        "weight_updates": memory.weight_updates,
        "connection_swaps": memory.connection_swaps,
        "candidate_probes": memory.candidate_probes,
        "buffer_query_scores": memory.buffer_query_scores,
        "write_seconds_including_repairs": write_seconds,
        "repair_seconds": repair_seconds,
    }


def run(
    *,
    triples_path: Path,
    entity_text_path: Path,
    entity_aliases_path: Path,
    relation_labels_path: Path,
    seed: int = 81,
    pool_count: int = 16,
    pool_size: int = 64,
    source_sample_modulus: int = 1,
    fanout: int = 8,
    buffer_size: int = 16,
    candidate_budget: int = 8,
    dataset_release: str = "user-supplied Wikidata5M inductive test split",
    output_root: Path = ROOT / "outputs" / "public_benchmarks" / "wikidata5m_alias_masked",
) -> Path:
    if pool_count < 1 or pool_size < 2:
        raise ValueError("pool_count must be positive and pool_size at least two")
    if source_sample_modulus < 1 or not 1 <= fanout <= OUTPUT_DIM or buffer_size < 0 or candidate_budget < 1:
        raise ValueError("source modulus and candidate budget must be positive; fanout must fit output size and buffer size cannot be negative")
    paths = [triples_path, entity_text_path, entity_aliases_path, relation_labels_path]
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
    triples = _select_pool_rows(
        triples_path, seed=seed, source_sample_modulus=source_sample_modulus,
        pool_count=pool_count, pool_size=pool_size,
    )
    wanted_entities = {entity for head, _relation, tail in triples for entity in (head, tail)}
    wanted_relations = {relation for _head, relation, _tail in triples}
    descriptions = _read_selected_tsv(entity_text_path, wanted_entities)
    source_entities = {head for head, _relation, _tail in triples}
    aliases = _read_selected_tsv(entity_aliases_path, source_entities, aliases=True)
    relation_labels = _read_selected_tsv(relation_labels_path, wanted_relations)
    records = []
    for head, relation, tail in triples:
        if head not in descriptions or tail not in descriptions or head not in aliases or relation not in relation_labels:
            continue
        query_description, used = _mask_aliases(descriptions[head][0], aliases[head])
        if not used or len(re.findall(r"[A-Za-z0-9]+", query_description)) < 3:
            continue
        records.append({
            "head_id": head,
            "relation_id": relation,
            "tail_id": tail,
            "episode_id": f"{head}|{relation}|{tail}",
            "raw_subject_text": descriptions[head][0],
            "raw_object_text": descriptions[tail][0],
            "subject_aliases": aliases[head],
            "object_aliases": aliases.get(tail, []),
            "relation_text": relation_labels[relation][0],
        })
    if len(records) < pool_count * pool_size:
        raise ValueError(
            f"Only {len(records)} selected source entities have a maskable alias; "
            f"{pool_count * pool_size} are required. Supply aliases matching the local descriptions or lower the sample modulus."
        )
    records = records[:pool_count * pool_size]
    candidate_text_by_pool: list[list[dict[str, Any]]] = []
    for pool_index in range(pool_count):
        pool = records[pool_index * pool_size:(pool_index + 1) * pool_size]
        pool_aliases = [alias for row in pool for alias in (*row["subject_aliases"], *row["object_aliases"])]
        candidates = []
        for row in pool:
            masked_subject, _ = _mask_aliases(row["raw_subject_text"], pool_aliases)
            masked_object, _ = _mask_aliases(row["raw_object_text"], pool_aliases)
            query_text, _ = _mask_aliases(row["raw_subject_text"], pool_aliases)
            candidate_text = (
                f"Subject: {masked_subject}. Relation: {row['relation_text']}. "
                f"Object: {masked_object}."
            )
            candidates.append({
                "episode_id": row["episode_id"],
                "text": candidate_text,
                "masked_subject_text": query_text,
                "subject_id": row["head_id"],
                "relation_id": row["relation_id"],
                "tail_id": row["tail_id"],
            })
        candidate_text_by_pool.append(candidates)

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    run_dir = output_root / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    config = {
        "stage": "stage3_wikidata5m_alias_masked_linked_retrieval",
        "seed": int(seed), "pool_count": int(pool_count), "pool_size": int(pool_size),
        "query_count": int(pool_count * pool_size), "source_sample_modulus": int(source_sample_modulus),
        "dataset_release": str(dataset_release),
        "fanout": int(fanout), "buffer_size": int(buffer_size), "candidate_budget": int(candidate_budget),
        "methods": list(METHODS), "entity_alias_mask": "replace case-insensitive whole-phrase aliases with [ENTITY] in subject/object descriptions",
        "query_protocol": "one alias-masked subject description per distinct head entity; rank its linked triple in the shared 64-triple pool",
        "data_split": "caller supplies an official inductive test triple file; its checksum pins this split",
    }
    (run_dir / "config.json").write_text(json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    per_query = []
    pool_summaries = []
    per_query_path = run_dir / "per_query.jsonl"
    per_query_path.write_text("", encoding="utf-8")
    for pool_index, candidates in enumerate(candidate_text_by_pool):
        pool_query_start = len(per_query)
        candidate_episodes = [{"episode_id": row["episode_id"], "sql_row": {}, "graph_edge": None, "text": row["text"]} for row in candidates]
        queries = [{"text_cue": row["masked_subject_text"], "sql_cue": None, "graph_cue": None} for row in candidates]
        methods_summary: dict[str, Any] = {}
        for method_name in METHODS:
            if method_name == "sparse_targeted":
                sparse_rows, costs = _run_sparse_pool(
                    candidates, seed=seed + pool_index, fanout=fanout,
                    buffer_size=buffer_size, candidate_budget=candidate_budget,
                )
                result_rows = sparse_rows
                fit_seconds = float(costs["write_seconds_including_repairs"])
                index_bytes = int(costs["logical_index_bytes"])
            else:
                baseline = _make_baseline(method_name, seed + pool_index)
                fit_started = time.perf_counter()
                baseline.fit(candidate_episodes)
                if method_name == "semantic_vector_rag":
                    baseline.prepare_queries(queries)
                fit_seconds = time.perf_counter() - fit_started
                result_rows = []
                query_latencies = []
                for query_index, query in enumerate(queries):
                    started = time.perf_counter()
                    ranked = baseline.rank_with_scores(query, candidate_episodes)
                    latency_ms = (time.perf_counter() - started) * 1000.0
                    query_latencies.append(latency_ms)
                    metrics = _expected_metrics(_rank_scores(ranked, len(candidates)), {query_index})
                    result_rows.append({**metrics, "query_latency_ms": latency_ms})
                if method_name == "bm25":
                    index_bytes = sum(
                        len(term.encode("utf-8")) + 8
                        for document in baseline.doc_terms for term in document
                    ) + sum(len(term.encode("utf-8")) + 8 for term in baseline.idf)
                elif method_name == "semantic_vector_rag":
                    index_bytes = int(getattr(baseline, "vectors", np.zeros((0,))).nbytes)
                else:
                    index_bytes = _state_bytes(getattr(baseline, "memory", None))
                costs = {
                    "write_seconds_including_repairs": float(fit_seconds),
                    "repair_seconds": 0.0,
                    "logical_index_bytes": int(index_bytes),
                }
            method_values = {
                "recall_at_1": [float(row["recall_at_1"]) for row in result_rows],
                "reciprocal_rank": [float(row["reciprocal_rank"]) for row in result_rows],
                "expected_rank": [float(row["expected_rank"]) for row in result_rows],
                "query_latency_ms": [float(row["query_latency_ms"]) for row in result_rows],
            }
            methods_summary[method_name] = {
                "fit_or_write_seconds": float(fit_seconds),
                "logical_index_bytes": int(index_bytes),
                "mean_recall_at_1": float(np.mean(method_values["recall_at_1"])),
                "mean_reciprocal_rank": float(np.mean(method_values["reciprocal_rank"])),
                "mean_expected_rank": float(np.mean(method_values["expected_rank"])),
                "p95_query_latency_ms": float(np.percentile(method_values["query_latency_ms"], 95)),
                "write_and_repair": costs,
            }
            for query_index, result in enumerate(result_rows):
                per_query.append({
                    "pool_id": pool_index,
                    "method": method_name,
                    "query_id": candidates[query_index]["episode_id"],
                    "target_episode_id": candidates[query_index]["episode_id"],
                    "candidate_count": len(candidates),
                    **result,
                })
        pool_summaries.append({"pool_id": pool_index, "candidate_count": len(candidates), "methods": methods_summary})
        with per_query_path.open("a", encoding="utf-8") as handle:
            for row in per_query[pool_query_start:]:
                handle.write(json.dumps(row, sort_keys=True) + "\n")
        (run_dir / "progress.json").write_text(json.dumps({
            "completed_pools": pool_index + 1,
            "requested_pools": pool_count,
            "completed_query_rows": len(per_query),
        }, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"Wikidata pool {pool_index + 1}/{pool_count} scored ({len(candidates)} queries per method)", flush=True)

    overall = {}
    for method_name in METHODS:
        method_pools = [pool["methods"][method_name] for pool in pool_summaries]
        overall[method_name] = {
            "recall_at_1": {
                "mean": float(np.mean([pool["mean_recall_at_1"] for pool in method_pools])),
                "pool_cluster_bootstrap_ci95": _pool_ci([pool["mean_recall_at_1"] for pool in method_pools], 61_001 + METHODS.index(method_name)),
            },
            "reciprocal_rank": {
                "mean": float(np.mean([pool["mean_reciprocal_rank"] for pool in method_pools])),
                "pool_cluster_bootstrap_ci95": _pool_ci([pool["mean_reciprocal_rank"] for pool in method_pools], 61_101 + METHODS.index(method_name)),
            },
            "expected_rank": float(np.mean([pool["mean_expected_rank"] for pool in method_pools])),
            "logical_index_bytes_mean": float(np.mean([pool["logical_index_bytes"] for pool in method_pools])),
            "fit_or_write_seconds_mean": float(np.mean([pool["fit_or_write_seconds"] for pool in method_pools])),
            "p95_query_latency_ms_mean": float(np.mean([pool["p95_query_latency_ms"] for pool in method_pools])),
        }
    paired_vs_bm25 = {}
    bm25_pools = {int(pool["pool_id"]): pool["methods"]["bm25"] for pool in pool_summaries}
    for method_name in METHODS:
        if method_name == "bm25":
            continue
        method_pools = {int(pool["pool_id"]): pool["methods"][method_name] for pool in pool_summaries}
        recall_differences = [
            method_pools[pool_id]["mean_recall_at_1"] - bm25_pools[pool_id]["mean_recall_at_1"]
            for pool_id in sorted(bm25_pools)
        ]
        mrr_differences = [
            method_pools[pool_id]["mean_reciprocal_rank"] - bm25_pools[pool_id]["mean_reciprocal_rank"]
            for pool_id in sorted(bm25_pools)
        ]
        paired_vs_bm25[method_name] = {
            "recall_at_1_difference_mean": float(np.mean(recall_differences)),
            "recall_at_1_pool_cluster_bootstrap_ci95": _pool_ci(recall_differences, 62_001 + METHODS.index(method_name)),
            "reciprocal_rank_difference_mean": float(np.mean(mrr_differences)),
            "reciprocal_rank_pool_cluster_bootstrap_ci95": _pool_ci(mrr_differences, 62_101 + METHODS.index(method_name)),
            "paired_pool_count": len(recall_differences),
        }
    summary = {
        "run_id": run_id,
        "dataset": "Wikidata5M inductive test triples with local entity text/aliases/relation labels",
        "query_count": len(candidate_text_by_pool) * pool_size,
        "candidate_pools": len(candidate_text_by_pool),
        "pool_size": pool_size,
        "unique_source_entity_count": len({row["head_id"] for row in records[:pool_count * pool_size]}),
        "source_entity_pools_disjoint": True,
        "dataset_release": str(dataset_release),
        "methods": list(METHODS),
        "method_metadata": {
            "bm25": dict(BM25Baseline.baseline_metadata),
            "semantic_vector_rag": {
                **dict(SemanticVectorBaseline.baseline_metadata),
                "model_id": SemanticVectorBaseline.model_id,
                "model_revision": SemanticVectorBaseline.model_revision,
            },
            "spiking_multimodal_memory": dict(SpikingMultimodalMemoryBaseline.baseline_metadata),
            "sparse_targeted": {
                "protocol": "fixed-fanout hashed text features; one buffer-protected targeted swap after failed sequential storage",
                "feature_dimension": FEATURE_DIM,
                "output_dimension": OUTPUT_DIM,
                "fanout": int(fanout),
            },
        },
        "metrics": overall,
        "paired_vs_bm25": paired_vs_bm25,
        "pool_summaries": pool_summaries,
        "independent_unit": f"disjoint source-entity pool; bootstrap resamples {pool_count} pools",
        "license_note": "Record corpus release and source-file checksums. Verify bundled Wikipedia text and alias redistribution terms before publication; Wikidata structured data is CC0.",
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    manifest = {
        "run_id": run_id,
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset_release": str(dataset_release),
        "config_sha256": _sha256(run_dir / "config.json"),
        "input_sha256": {str(path.resolve()): _sha256(path) for path in paths},
        "source_sha256": {
            "benchmark.py": _sha256(ROOT / "benchmark.py"),
            "spiking_multimodal_memory.py": _sha256(ROOT / "spiking_multimodal_memory.py"),
            "tools/run_sequential_associative_study.py": _sha256(ROOT / "tools/run_sequential_associative_study.py"),
            "tools/wikidata5m_linked_retrieval.py": _sha256(ROOT / "tools/wikidata5m_linked_retrieval.py"),
            "tools/run_wikidata5m_alias_masked_study.py": _sha256(Path(__file__).resolve()),
        },
        "environment": {"python": platform.python_version(), "numpy": np.__version__},
        "semantic_encoder": {"model_id": SemanticVectorBaseline.model_id, "revision": SemanticVectorBaseline.model_revision},
        "outputs": ["config.json", "summary.json", "summary.md", "per_query.jsonl", "progress.json", "manifest.json"],
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    lines = [
        "# Wikidata5M alias-masked linked retrieval", "",
        f"Run `{run_id}`: {summary['candidate_pools']} disjoint 64-source-entity pools and {summary['query_count']} queries.",
        "Every query masks a supplied entity alias and retrieves the linked triple in its same candidate pool.",
        "",
        "| Method | Recall@1 | Pool 95% CI | MRR | Index bytes | Fit/write seconds | p95 query ms |",
        "|---|---:|---|---:|---:|---:|---:|",
    ]
    for method in METHODS:
        values = overall[method]
        lines.append(
            f"| `{method}` | {values['recall_at_1']['mean']:.4f} | {values['recall_at_1']['pool_cluster_bootstrap_ci95']} | "
            f"{values['reciprocal_rank']['mean']:.4f} | {values['logical_index_bytes_mean']:.0f} | "
            f"{values['fit_or_write_seconds_mean']:.4f} | {values['p95_query_latency_ms_mean']:.3f} |"
        )
    lines.extend(["", "## Paired differences from BM25", "", "| Method | Recall@1 difference | Pool 95% CI | MRR difference | Pool 95% CI |", "|---|---:|---|---:|---|"])
    for method, values in paired_vs_bm25.items():
        lines.append(
            f"| `{method}` | {values['recall_at_1_difference_mean']:.4f} | "
            f"{values['recall_at_1_pool_cluster_bootstrap_ci95']} | "
            f"{values['reciprocal_rank_difference_mean']:.4f} | "
            f"{values['reciprocal_rank_pool_cluster_bootstrap_ci95']} |"
        )
    lines.extend(["", "The source files are identified by SHA-256 in `manifest.json`. Index bytes are method-specific logical estimates: BM25 term counts and IDF values, frozen candidate embeddings, neural state arrays, or sparse edge records. They exclude Python object overhead and the shared frozen encoder model."])
    (run_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return run_dir


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--triples", type=Path, required=True, help="official Wikidata5M inductive test triple TSV")
    parser.add_argument("--entity-text", type=Path, required=True, help="entity ID and description TSV")
    parser.add_argument("--entity-aliases", type=Path, required=True, help="entity ID and | separated aliases TSV")
    parser.add_argument("--relation-labels", type=Path, required=True, help="predicate ID and English relation label TSV")
    parser.add_argument("--seed", type=int, default=81)
    parser.add_argument("--pool-count", type=int, default=16)
    parser.add_argument("--pool-size", type=int, default=64)
    parser.add_argument(
        "--source-sample-modulus", type=int, default=1,
        help="keep one in N source heads; use 1 for the 1,024-query protocol on the official test split",
    )
    parser.add_argument("--fanout", type=int, default=8)
    parser.add_argument("--buffer-size", type=int, default=16)
    parser.add_argument("--candidate-budget", type=int, default=8)
    parser.add_argument("--dataset-release", default="user-supplied Wikidata5M inductive test split")
    parser.add_argument("--output-root", type=Path, default=ROOT / "outputs" / "public_benchmarks" / "wikidata5m_alias_masked")
    args = parser.parse_args(argv)
    run_dir = run(
        triples_path=args.triples, entity_text_path=args.entity_text,
        entity_aliases_path=args.entity_aliases, relation_labels_path=args.relation_labels,
        seed=args.seed, pool_count=args.pool_count, pool_size=args.pool_size,
        source_sample_modulus=args.source_sample_modulus, fanout=args.fanout,
        buffer_size=args.buffer_size, candidate_budget=args.candidate_budget,
        dataset_release=args.dataset_release,
        output_root=args.output_root,
    )
    print(f"saved {run_dir}", flush=True)
    print((run_dir / "summary.md").read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
