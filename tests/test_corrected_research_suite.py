import json

import numpy as np
import pytest

from spiking_multimodal_memory import DelayedSynapse
from benchmark import spec_evaluator_registry
from tools.generate_evals_report import _benchmark_metrics, latest_runs, render_report
from tools.run_corrected_research_suite import (
    GraphNearestNeighborControl,
    HebbianAssociativeControl,
    _full_features,
    _graph_query_features,
    _new_memory,
    _aggregate,
    _assemblies,
    _score_query,
    _generate_split,
    _run_seed,
)


def test_synthetic_splits_use_disjoint_sources_and_test_groups_make_hard_negatives():
    train = _generate_split(split="train", seed=3, group_count=2, group_size=4)
    development = _generate_split(split="development", seed=3, group_count=2, group_size=4)
    test = _generate_split(split="test", seed=3, group_count=3, group_size=4)

    source_groups = [
        {record["source_group"] for record in rows}
        for rows in (train, development, test)
    ]
    assert not (source_groups[0] & source_groups[1])
    assert not (source_groups[0] & source_groups[2])
    assert not (source_groups[1] & source_groups[2])
    assert len({record["episode_id"] for record in train + development + test}) == 28

    first_group = [record for record in test if record["source_group"] == test[0]["source_group"]]
    assert len(first_group) == 4
    assert len({record["graph_edge"][0] for record in first_group}) == 1
    assert len({record["graph_edge"][1] for record in first_group}) == 1
    assert len({record["graph_edge"][2] for record in first_group}) == 4


def test_hebbian_associator_counts_training_writes_and_orders_candidates():
    baseline = HebbianAssociativeControl(input_dim=4, output_dim=5)
    cue = np.array([1.0, 0.0, 1.0, 0.0])
    target_a = np.array([1.0, 0.0, 0.0, 0.0, 0.0])
    target_b = np.array([0.0, 1.0, 0.0, 0.0, 0.0])

    baseline.learn(cue, target_a)
    baseline.learn(cue, target_b)
    scores = baseline.scores(cue, [{0}, {1}])

    assert baseline.presentations == 2
    assert baseline.weight_updates == 4
    assert scores[0] > 0
    assert scores[0] == scores[1]


def test_new_memory_exposes_masked_replay_learning_rate():
    memory = _new_memory(seed=8, replay=True, recurrent_scale=1.0, replay_lr=0.037)
    assert memory.masked_cue_replay_lr == pytest.approx(0.037)


def test_graph_nearest_neighbor_control_distinguishes_unique_cues():
    control = GraphNearestNeighborControl()
    control.fit([
        np.array([1.0, 0.0, 0.0]),
        np.array([0.0, 1.0, 0.0]),
        np.array([0.0, 0.0, 1.0]),
    ])

    scores = control.scores(np.array([0.0, 1.0, 0.0]))

    assert scores.shape == (3,)
    assert int(np.argmax(scores)) == 1
    assert np.isfinite(scores).all()


def test_associative_inputs_share_full_encoder_space_and_graph_mask():
    memory = _new_memory(seed=8, replay=False, recurrent_scale=1.0)
    record = _generate_split(
        split="test", seed=8, group_count=1, group_size=1
    )[0]
    full = _full_features(memory, record)
    graph_only = _graph_query_features(memory, record)

    expected_dim = (
        memory.sql_enc.TOTAL + memory.graph_enc.TOTAL + memory.text_enc.TOTAL
    )
    assert full.shape == graph_only.shape == (expected_dim,)
    graph_start = memory.sql_enc.TOTAL
    graph_end = graph_start + memory.graph_enc.TOTAL
    assert np.any(full[:graph_start])
    assert np.any(full[graph_start:graph_end])
    assert np.any(full[graph_end:])
    assert not np.any(graph_only[:graph_start])
    assert np.any(graph_only[graph_start:graph_end])
    assert not np.any(graph_only[graph_end:])


def test_aggregation_reports_query_group_and_seed_uncertainty():
    rows = []
    for seed, base in ((0, 0.2), (1, 0.4), (2, 0.6)):
        for group in range(3):
            for query in range(2):
                rows.append({
                    "seed": seed,
                    "source_group": f"s{seed}-g{group}",
                    **{metric: base + group * 0.01 + query * 0.001 for metric in (
                        "expected_recall_at_1",
                        "expected_reciprocal_rank",
                        "expected_rank",
                        "target_margin",
                        "query_latency_ms",
                    )},
                })

    summary = _aggregate(rows, seed=77)
    recall = summary["expected_recall_at_1"]
    assert recall["query_bootstrap_ci95"] is not None
    assert recall["source_group_hierarchical_ci95"] is not None
    assert recall["seed_bootstrap_ci95"] is not None
    assert len(recall["seed_means"]) == 3


def test_candidate_scoring_exposes_ca3_and_ca1_stage_metrics():
    memory = _new_memory(seed=18, replay=False, recurrent_scale=1.0)
    candidates = _generate_split(split="test", seed=18, group_count=2, group_size=2)
    for index, record in enumerate(candidates):
        memory.encode_episode(
            dict(record["sql_row"]), tuple(record["graph_edge"]),
            text=record["text"], episode_time=float(index),
            consolidate=False, train_ca1=True,
        )

    assemblies = _assemblies(memory)
    ca3 = _score_query(
        memory, candidates[0], candidates, assemblies,
        use_dg=False, score_mode="ca3_jaccard",
    )
    ca1 = _score_query(
        memory, candidates[0], candidates, assemblies,
        use_dg=False, score_mode="ca1_readout_cosine",
    )

    assert ca3["selected_scoring_mode"] == "ca3_jaccard"
    assert ca1["selected_scoring_mode"] == "ca1_readout_cosine"
    for row in (ca3, ca1):
        assert 0.0 <= row["ca3_expected_recall_at_1"] <= 1.0
        assert 0.0 <= row["ca3_cue_expected_recall_at_1"] <= 1.0
        assert 0.0 <= row["ca3_early_expected_recall_at_1"] <= 1.0
        assert 0.0 <= row["ca3_late_expected_recall_at_1"] <= 1.0
        if "dg_expected_recall_at_1" in row:
            assert 0.0 <= row["dg_expected_recall_at_1"] <= 1.0
        assert 0.0 <= row["ca1_expected_reciprocal_rank"] <= 1.0
        assert np.isfinite(row["ca3_target_margin"])
        assert np.isfinite(row["ca1_target_margin"])


def test_scorer_selection_uses_development_only_and_is_frozen_for_test():
    results, _interference, metadata, _by_condition = _run_seed(
        23,
        train_groups=1,
        development_groups=1,
        test_groups=2,
        group_size=2,
    )

    selection = metadata["development_selection"]
    assert set(selection["candidate_scoring_modes"]) == {
        "ca3_jaccard", "ca1_readout_cosine",
    }
    assert selection["test_used_for_selection"] is False
    test_rows = [
        row for row in results
        if row["condition"] == "graph_only_ec"
    ]
    nearest_neighbor_rows = [
        row for row in results
        if row["condition"] == "graph_cue_nearest_neighbor"
    ]
    assert nearest_neighbor_rows
    assert all(row["candidate_count"] == 4 for row in nearest_neighbor_rows)
    assert test_rows
    assert all(
        row["selected_scoring_mode"] == selection["selected_mode"]
        for row in test_rows
    )


def test_full_benchmark_registry_includes_corrected_diagnostics():
    registry = spec_evaluator_registry()
    assert "cera_multiseed" in registry
    assert "end_to_end_sql_reconstruction" in registry
    assert "read_only_dg_control" in registry


def test_synapse_weight_update_counter_records_changed_values_only():
    synapse = DelayedSynapse(pre="input", post=0, weight=1.0, delay=1.0)

    synapse.w = 1.0
    synapse.w = 1.5
    synapse.w = 2.0

    assert synapse.weight_update_count == 2


def test_evals_report_discovers_latest_run_per_output_family(tmp_path):
    family = tmp_path / "public_benchmarks" / "locomo"
    older = family / "20260101T000000Z"
    latest = family / "20260201T000000Z"
    older.mkdir(parents=True)
    latest.mkdir(parents=True)
    (older / "summary.json").write_text(json.dumps({"run_id": "older"}), encoding="utf-8")
    (latest / "summary.json").write_text(json.dumps({"run_id": "latest"}), encoding="utf-8")

    runs = latest_runs(tmp_path)

    assert len(runs) == 1
    assert runs[0][0] == "public_benchmarks/locomo"
    assert runs[0][2]["run_id"] == "latest"


def test_evals_report_extracts_latest_synthetic_benchmark_metrics():
    rows = _benchmark_metrics({
        "condition_summary": {
            "ec_only": {
                "expected_recall_at_1": {"mean": 0.25},
                "expected_reciprocal_rank": {"mean": 0.5},
                "query_latency_ms": {"mean": 12.0},
            },
        },
    })

    assert rows == [("ec_only", "0.25", "0.5", "12")]


def test_evals_report_extracts_linked_text_retrieval_metrics():
    rows = _benchmark_metrics({
        "metrics": {
            "bm25": {
                "recall_at_1": {"mean": 0.75},
                "reciprocal_rank": {"mean": 0.83},
                "rank_latency_ms": {"mean": 1.25},
            },
        },
    })

    assert rows == [("bm25", "0.75", "0.83", "1.25")]


def test_evals_report_includes_paired_source_group_differences(tmp_path):
    report = render_report([
        ("synthetic", tmp_path / "summary.json", {
            "run_id": "paired-run",
            "paired_comparisons": {
                "comparisons": {
                    "ec_minus_associative": {
                        "metrics": {
                            "expected_recall_at_1": {
                                "mean_difference": 0.02,
                                "paired_source_group_hierarchical_ci95": [0.01, 0.03],
                            },
                        },
                    },
                },
            },
        }),
    ], generated_at="2026-01-01T00:00:00Z")

    assert "ec_minus_associative" in report
    assert "[0.01, 0.03]" in report
