import numpy as np

from tools.run_ca3_attractor_study import _jaccard, make_rows, new_memory, run_seed


def test_jaccard_identity_and_disjoint():
    assert _jaccard({1, 2}, {1, 2}) == 1.0
    assert _jaccard({1, 2}, {3, 4}) == 0.0


def test_make_rows_are_distinct_and_source_bounded():
    rows = make_rows(seed=3, count=16)

    assert len(rows) == 16
    assert len({row["episode_id"] for row in rows}) == 16
    assert len({row["graph_edge"] for row in rows}) == 16


def test_one_seed_attractor_probe_runs():
    result = run_seed(seed=5, episode_count=8, coverages=(0.25, 0.50, 1.00))

    assert result["episode_count"] == 8
    for coverage in ("0.25", "0.5", "1.0"):
        values = result["coverages"][coverage]
        assert 0.0 <= values["target_overlap_mean"] <= 1.0
        assert 0.0 <= values["target_jaccard_mean"] <= 1.0
        assert np.isfinite(values["active_count_mean"])
