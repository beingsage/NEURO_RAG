import numpy as np

from tools.run_static_identity_study import _rank, _margin, aggregate


def test_static_rank_is_tie_aware_and_silent_safe():
    assert _rank(np.asarray([2.0, 2.0, 0.0]), 0) == {"recall_at_1": 0.5, "mrr": 2.0 / 3.0}
    assert _rank(np.zeros(3), 0) == {"recall_at_1": 0.0, "mrr": 0.0}


def test_static_margin_is_target_minus_best_distractor():
    result = _margin(np.asarray([1.0, 0.6, 0.2]), 0)
    assert np.isclose(result["target_margin"], 0.4)


def test_static_and_recurrent_aggregate_share_identity_score_schema():
    rows = [{
        "nearest_neighbor": {
            "target_score": 1.0, "distractor_score": 0.5,
            "target_margin": 0.5, "recall_at_1": 1.0, "mrr": 1.0,
        },
        "static_linear_kernel": {
            "target_score": 2.0, "distractor_score": 1.0,
            "target_margin": 1.0, "recall_at_1": 1.0, "mrr": 1.0,
        },
        "recurrent": {
            "target_recall": 0.5, "target_score": 0.5,
            "distractor_score": 0.25, "target_margin": 0.25,
            "active_count": 2.0, "recall_at_1": 1.0, "mrr": 1.0,
        },
    }]
    result = aggregate([{"per_query": rows}])

    assert all(
        {"target_score", "distractor_score", "target_margin", "recall_at_1", "mrr"}
        <= set(metrics)
        for metrics in result.values()
    )
