import json

import pytest

from tools.analyze_paired_synthetic_run import analyze


def test_paired_analysis_matches_queries_and_reports_group_uncertainty(tmp_path):
    conditions = {
        "graph_only_ec": 0.40,
        "graph_cue_nearest_neighbor": 0.50,
        "hebbian_associative_baseline": 0.30,
        "graph_only_read_only_dg": 0.35,
        "no_ca3_recurrence": 0.45,
        "count_preserving_timing_shuffle": 0.40,
        "masked_graph_replay": 0.25,
    }
    query_rows = []
    for seed in (2, 5):
        for group in ("g0", "g1"):
            for episode in ("e0", "e1"):
                for condition, value in conditions.items():
                    query_rows.append({
                        "seed": seed,
                        "source_group": f"{seed}-{group}",
                        "episode_id": episode,
                        "condition": condition,
                        "expected_recall_at_1": value,
                        "expected_reciprocal_rank": value + 0.1,
                        "expected_rank": 5.0 - value,
                        "target_margin": value - 0.2,
                        "query_latency_ms": 10.0 + value,
                    })
    (tmp_path / "summary.json").write_text(
        json.dumps({"run_id": "test-run"}), encoding="utf-8"
    )
    (tmp_path / "manifest.json").write_text(
        json.dumps({"source_sha256": {"runner.py": "abc"}, "outputs": []}),
        encoding="utf-8",
    )
    (tmp_path / "per_query.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in query_rows), encoding="utf-8"
    )
    (tmp_path / "summary.md").write_text("# Test run\n", encoding="utf-8")

    result = analyze(tmp_path)

    primary = result["comparisons"]["ec_only_minus_associative"]["metrics"]
    assert primary["expected_recall_at_1"]["mean_difference"] == pytest.approx(0.1)
    assert primary["expected_recall_at_1"]["paired_query_count"] == 8
    assert primary["expected_recall_at_1"]["paired_source_group_count"] == 4
    assert primary["expected_recall_at_1"]["paired_source_group_hierarchical_ci95"] == pytest.approx(
        [0.1, 0.1]
    )
    assert (tmp_path / "paired_comparisons.json").is_file()
    updated_summary = json.loads((tmp_path / "summary.json").read_text())
    assert "paired_comparisons" in updated_summary
    assert "## Paired comparisons" in (tmp_path / "summary.md").read_text()
