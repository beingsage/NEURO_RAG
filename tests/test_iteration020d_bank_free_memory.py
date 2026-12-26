import tempfile
from pathlib import Path

import numpy as np

from tools.run_iteration020d_bank_free_memory import (
    BANK_DECODERS,
    WEIGHT_ONLY_DECODERS,
    _aggregate,
    _candidate_audit,
    _cohorts,
    _calibrate_bank_free_threshold,
    _decomposition,
    _nre,
    _rff_expansion,
    _risk_metrics,
    _serialize_weight_only_model,
)


def test_error_decomposition_vectors_obey_numerical_identity():
    z_prediction = np.asarray([5.0, 7.0])
    q_prediction = np.asarray([3.0, 10.0])
    target = np.asarray([4.0, 8.0])
    result = _decomposition(z_prediction, q_prediction, target)
    storage = q_prediction - q_prediction
    storage = z_prediction - target
    mismatch = q_prediction - z_prediction
    total = q_prediction - target
    assert np.array_equal(result["storage_error_vector"] + result["cue_mismatch_error_vector"], result["total_error_vector"])
    assert np.isclose(result["identity_residual_norm"], 0.0, atol=1e-12)
    assert np.array_equal(result["storage_error_vector"], storage)
    assert np.array_equal(result["cue_mismatch_error_vector"], mismatch)
    assert np.array_equal(result["total_error_vector"], total)


def test_normalized_and_unnormalized_nre_are_consistent():
    z_prediction = np.asarray([3.0, 4.0])
    q_prediction = np.asarray([3.0, 4.0])
    target = np.asarray([3.0, 4.0])
    result = _decomposition(z_prediction, q_prediction, target)
    assert result["storage_norm"] == 0.0
    assert result["cue_mismatch_norm"] == 0.0
    assert result["total_norm"] == 0.0
    assert result["total_nre"] == 0.0
    assert _nre(q_prediction, target) == 0.0


def test_accepted_correct_is_not_acceptance_by_itself():
    rows = [
        {"target": 0, "accepted": True, "correct": True},
        {"target": 0, "accepted": True, "correct": False},
        {"target": None, "accepted": True, "correct": False},
        {"target": 0, "accepted": False, "correct": False},
    ]
    metrics = _risk_metrics(rows)
    assert np.isclose(metrics["accepted_correct_rate"], 1.0 / 3.0)
    assert metrics["false_acceptance_rate"] == 1.0
    assert np.isclose(metrics["false_rejection_rate"], 1.0 / 3.0)
    assert np.isclose(metrics["identifying_coverage"], 2.0 / 3.0)


def test_rff_expansion_is_fixed_dimension_and_finite():
    codes = np.asarray([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    features = _rff_expansion(codes, seed=20, feature_dimension=128)
    assert features.shape == (3, 128)
    assert np.all(np.isfinite(features))


def test_weight_only_serialization_excludes_episode_bank_fields():
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "model.pkl"
        result = _serialize_weight_only_model(path, {
            "weights": np.eye(4),
            "episode_payload_bank": np.ones((3, 4)),
            "kernel_support": np.ones((3, 4)),
        })
        assert result["bytes"] > 0
        assert "episode_payload_bank" not in result["keys"]
        assert "kernel_support" not in result["keys"]


def test_valid_unstored_cohort_has_zero_exact_candidates():
    from tools.run_iteration019_capacity_binding import _make_rows
    rows = _make_rows(seed=7, load=32)
    cohorts = _cohorts(rows, seed=8, intensity=0.15)
    audit = _candidate_audit(rows, cohorts["valid_unstored"])
    assert audit["zero_candidate_rate"] == 1.0


def test_bank_free_threshold_is_calibrated_from_development_rows():
    from tools.run_iteration019_capacity_binding import _make_rows, _fit_development
    dev_rows = _make_rows(seed=0, load=32)
    learned = _fit_development(seed=0)
    threshold = _calibrate_bank_free_threshold(dev_rows, "random_fourier", 128, learned, 0)
    assert 0.0 <= threshold <= 1.0


def test_weight_only_and_bank_decoder_sets_are_disjoint():
    assert set(WEIGHT_ONLY_DECODERS).isdisjoint(set(BANK_DECODERS))
    assert "exact_kernel_ridge" in BANK_DECODERS
