import numpy as np

from tools.run_stage_recruitment_study import (
    _jaccard,
    _rank_metrics,
    _stage_active_target_fraction,
    aggregate,
    _make_rows,
    run_seed,
)


def test_stage_target_fraction_is_exactly_scoped():
    target = {1, 2, 3, 4}

    assert _stage_active_target_fraction({1, 2, 99}, target) == 0.5
    assert _stage_active_target_fraction(set(), target) == 0.0


def test_rank_metrics_are_tie_aware():
    tied = _rank_metrics(np.asarray([1.0, 1.0, 0.0]), target=0)

    assert tied["recall_at_1"] == 0.5
    assert tied["reciprocal_rank"] == 1.0 / 1.5


def test_make_rows_are_distinct():
    rows = _make_rows(seed=4, count=8)

    assert len(rows) == 8
    assert len({row["episode_id"] for row in rows}) == 8


def test_one_seed_stage_study_has_ordinary_and_oracle_rows():
    result = run_seed(seed=5, episode_count=4, coverages=(0.25, 0.50, 1.00))
    rows = result["rows"]

    ordinary = [row for row in rows if row["condition"] == "ordinary_graph_cue"]
    oracle = [row for row in rows if row["condition"] == "oracle_stimulation"]
    summary = aggregate([result])

    assert len(ordinary) == 4
    assert len(oracle) == 12
    assert set(summary["ordinary"])
    assert set(summary["oracle_by_coverage"]) == {"0.25", "0.5", "1.0"}
    for rows_for_condition in (ordinary, oracle):
        assert all("ca3_cue_inhibitory_active_count" in row for row in rows_for_condition)
        assert all("ca3_ever_inhibitory_active_count" in row for row in rows_for_condition)
    assert "ca3_ever_inhibitory_active_count" in summary["ordinary"]
    assert "ca3_ever_inhibitory_active_count" in summary["oracle_by_coverage"]["0.25"]
