import json
from pathlib import Path

import pytest

from tools.wikidata5m_linked_retrieval import (
    _build_source_disjoint_splits,
    _entity_partition,
    _is_sampled_source_group,
    _expected_metrics,
    _paired_comparisons,
    run,
)


def _toy_corpus(seed=17, seeds=None, sample_modulus=128):
    seed_values = list(seeds or [seed])
    triples = []
    descriptions = {}
    for seed_value in seed_values:
        entities = {split: [] for split in ("train", "development", "test")}
        candidate = 0
        while any(
            len(values) < 3 or not any(
                _is_sampled_source_group(value, seed_value, sample_modulus) for value in values
            )
            for values in entities.values()
        ):
            entity_id = f"Q{seed_value}-{candidate}"
            entities[_entity_partition(entity_id, seed_value)].append(entity_id)
            candidate += 1
        for split, ids in entities.items():
            head = next(
                value for value in ids
                if _is_sampled_source_group(value, seed_value, sample_modulus)
            )
            tails = [value for value in ids if value != head]
            tail_a, tail_b = tails[:2]
            descriptions.update({
                head: f"{split} subject description",
                tail_a: f"{split} object alpha description",
                tail_b: f"{split} object beta description",
            })
            triples.extend([
                (head, "P1", tail_a),
                (head, "P2", tail_b),
            ])
    return triples, descriptions, {"P1": "employer", "P2": "located in"}, seed


def test_source_disjoint_split_keeps_linked_records_and_relations_disjoint():
    triples, descriptions, relation_labels, seed = _toy_corpus()

    splits = _build_source_disjoint_splits(
        triples, descriptions, relation_labels, seed=seed, candidate_limit=4
    )

    assert all(len(splits[name]) == 2 for name in ("train", "development", "test"))
    assert all(len({row["relation_id"] for row in rows}) == 2 for rows in splits.values())
    entity_sets = {
        name: {entity for row in rows for entity in (row["head_id"], row["tail_id"])}
        for name, rows in splits.items()
    }
    assert not (entity_sets["train"] & entity_sets["development"])
    assert not (entity_sets["train"] & entity_sets["test"])
    assert not (entity_sets["development"] & entity_sets["test"])


def test_multi_positive_tie_metrics_are_expected_not_index_ordered():
    metrics = _expected_metrics([0.8, 0.8, 0.2], {1})

    assert metrics["recall_at_1"] == 0.5
    assert metrics["reciprocal_rank"] == 0.75
    assert metrics["expected_rank"] == 1.5


def test_external_method_comparisons_are_paired_on_query_and_source_group():
    rows = []
    for seed, group, relation in ((3, "g0", "P1"), (3, "g0", "P2"), (8, "g1", "P1")):
        for method, recall in (("bm25", 0.4), ("spiking_multimodal_memory", 0.2)):
            rows.append({
                "seed": seed,
                "source_group": group,
                "relation_id": relation,
                "method": method,
                "recall_at_1": recall,
                "reciprocal_rank": recall + 0.2,
                "expected_rank": 5 - recall,
                "rank_latency_ms": 10 + recall,
            })

    comparison = _paired_comparisons(
        rows, ["bm25", "spiking_multimodal_memory"]
    )["spiking_multimodal_memory_minus_bm25"]["metrics"]

    assert comparison["recall_at_1"]["mean_difference"] == pytest.approx(-0.2)
    assert comparison["recall_at_1"]["paired_query_count"] == 3
    assert comparison["recall_at_1"]["paired_source_group_count"] == 2


def test_runner_writes_hashed_external_benchmark_artifacts(tmp_path):
    seed = 17
    seeds = [seed, seed + 1]
    triples, descriptions, relation_labels, _seed = _toy_corpus(seeds=seeds)
    triples_path = tmp_path / "triples.tsv"
    text_path = tmp_path / "entity-text.tsv"
    labels_path = tmp_path / "relation-labels.tsv"
    triples_path.write_text(
        "".join("\t".join(triple) + "\n" for triple in triples), encoding="utf-8"
    )
    text_path.write_text(
        "".join(f"{entity_id}\t{text}\n" for entity_id, text in descriptions.items()),
        encoding="utf-8",
    )
    labels_path.write_text(
        "".join(f"{relation_id}\t{label}\n" for relation_id, label in relation_labels.items()),
        encoding="utf-8",
    )

    result = run(
        triples_path=triples_path,
        entity_text_path=text_path,
        relation_labels_path=labels_path,
        seeds=seeds,
        methods=["bm25"],
        candidate_limit=4,
        source_sample_modulus=128,
        output_root=tmp_path / "results",
    )
    run_dir = result["run_dir"]
    summary = json.loads((Path(run_dir) / "summary.json").read_text())
    manifest = json.loads((Path(run_dir) / "manifest.json").read_text())

    assert summary["source_disjoint"] is True
    assert summary["query_count"] == 4
    assert summary["metrics"]["bm25"]["recall_at_1"]["mean"] is not None
    assert len(manifest["input_sha256"]) == 3
    assert (Path(run_dir) / "per_query.jsonl").is_file()
