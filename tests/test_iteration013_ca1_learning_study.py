from types import SimpleNamespace

import numpy as np

from tools.run_iteration013_ca1_learning_study import (
    _RLS,
    _add_fixed_cohort_metrics,
    _design_diagnostics,
    _feature_vector,
    _prediction_metrics,
    _ridge_fit,
)


def test_design_diagnostics_report_effective_rank_and_pairwise_correlations():
    vectors = np.array([
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [1.0, 1.0, 0.0],
    ])

    metrics = _design_diagnostics(vectors)

    assert metrics["effective_rank"] > 1.0
    assert len(metrics["singular_values"]) == 3
    assert np.asarray(metrics["pairwise_cosine_matrix"]).shape == (3, 3)
    assert np.asarray(metrics["pairwise_pearson_correlation_matrix"]).shape == (3, 3)


def test_ridge_and_rls_recover_a_small_linear_mapping():
    inputs = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [-1.0, 1.0]])
    true_weights = np.array([[2.0, -1.0], [0.5, 3.0]])
    true_bias = np.array([0.25, -0.5])
    targets = inputs @ true_weights + true_bias

    ridge = _ridge_fit(inputs, targets, ridge_lambda=1e-8)
    predictions = np.column_stack([inputs, np.ones(len(inputs))]) @ ridge
    rls = _RLS(input_dim=2, output_dim=2, initial_ridge=1e-6)
    for x, y in zip(inputs, targets):
        rls.update(x, y)

    assert np.allclose(predictions, targets, atol=1e-5)
    assert np.allclose(np.asarray([rls.predict(x) for x in inputs]), targets, atol=1e-5)


def test_prediction_metrics_report_modality_errors_and_candidate_rank():
    target = np.array([1.0, 0.0, 1.0, 0.0])
    prediction = np.array([0.9, 0.1, 0.8, 0.2])
    metrics = _prediction_metrics(
        prediction,
        target,
        target_index=0,
        targets=[target, np.array([0.0, 1.0, 0.0, 1.0])],
        feature_dim=4,
        sql_dim=2,
        graph_dim=2,
    )

    assert metrics["target_unique_win"]
    assert metrics["sql"]["f1"] == 1.0
    assert metrics["graph"]["f1"] == 1.0
    assert metrics["target_margin"] > 0.0


def test_fixed_cohort_rank_ignores_new_candidates_added_after_episode_write():
    target = np.array([1.0, 0.0, 0.0])
    prediction = np.array([1.0, 0.0, 0.0])
    later_rival = np.array([1.0, 0.0, 0.0])
    metrics = {}

    _add_fixed_cohort_metrics(
        metrics,
        prediction,
        [target, later_rival],
        target_index=0,
        feature_dim=3,
        sql_dim=2,
        graph_dim=1,
    )

    assert metrics["same_cohort_target_rank"] == 1
    assert metrics["same_cohort_unique_win"]


def test_active_only_temporal_representation_does_not_encode_silent_cells_as_onsets():
    ca1 = SimpleNamespace(
        n_ca3=3,
        _rate_vector=lambda spikes, duration: np.array([1.0, 0.0, 2.0]),
        _temporal_features=lambda spikes, duration: np.array([
            1.0, 0.0, 2.0,
            0.1, 1.0, 0.3,
            1.0, 0.0, 0.0,
        ]),
    )
    memory = SimpleNamespace(ca1=ca1)
    spikes = {0: [1.0], 2: [2.0]}

    active_only = _feature_vector(memory, spikes, 10.0, "temporal_active_only")
    legacy = _feature_vector(memory, spikes, 10.0, "temporal_features")

    assert active_only[4] == 0.0
    assert legacy[4] > 0.0
    assert np.isclose(np.linalg.norm(active_only), 1.0)
