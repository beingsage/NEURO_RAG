import numpy as np

from tools.run_recurrence_identity_study import _jaccard, _margin, _make_rows, run_seed, aggregate


def test_jaccard_is_symmetric():
    assert _jaccard({1, 2, 3}, {2, 3, 4}) == 2.0 / 4.0


def test_target_margin_uses_strongest_distractor():
    result = _margin({1, 2, 3}, {1, 2}, [{1, 2, 4}, {1, 3}])

    assert result["target_score"] == 2.0 / 3.0
    assert result["distractor_score"] == 2.0 / 3.0
    assert result["target_margin"] == 0.0


def test_make_rows_have_distinct_graph_edges():
    rows = _make_rows(seed=3, count=8)

    assert len(rows) == 8
    assert len({row["graph_edge"] for row in rows}) == 8


def test_one_seed_recurrent_identity_study_runs():
    result = run_seed(seed=4, episode_count=4, recurrent_scales=(0.0, 0.5, 1.0))
    summary = aggregate([result])

    assert set(summary) == {"0.0", "0.5", "1.0"}
    assert {"cue", "early", "late", "final_window", "ever"}.issubset(summary["1.0"])
    assert {"oracle_cue", "oracle_early", "oracle_late", "oracle_final_window", "oracle_ever"}.issubset(summary["1.0"])
    assert {"ca1_readout", "oracle_ca1_readout"}.issubset(summary["1.0"])
    assert "inhibitory_active_count" in summary["1.0"]["ever"]
    assert "inhibitory_active_count" in summary["1.0"]["oracle_ever"]
    assert np.isclose(
        summary["1.0"]["oracle_late"]["inhibitory_active_count"],
        summary["1.0"]["oracle_final_window"]["inhibitory_active_count"],
    )
    hashes = {row["stored_assembly_sha256"] for row in result["per_query"]}
    assert len(hashes) == 1
    assert all(0.0 <= row["oracle_coverage_matched_to_cue_window"] <= 1.0 for row in result["per_query"])
