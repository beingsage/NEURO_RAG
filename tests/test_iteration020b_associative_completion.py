import numpy as np

from tools.run_iteration019_capacity_binding import _make_rows, _observation
from tools.run_iteration020_associative_completion import _target_invariant_decision
from tools.run_iteration020b_associative_completion import (
    COHORTS,
    REPRESENTATIONS,
    _candidate_audit,
    _cohort_observations,
    _nested_write_views,
    _normalized_lms,
    _rls,
)


def test_nested_write_views_are_prefixes():
    rows = _make_rows(seed=3, load=8)
    views16 = _nested_write_views(rows, seed=3, max_count=16, intensity=0.15)
    views8 = views16[:, :8]
    views4 = views16[:, :4]
    for episode in range(len(rows)):
        assert all(views4[episode, view] is views16[episode, view] for view in range(4))
        assert all(views8[episode, view] is views16[episode, view] for view in range(8))


def test_normalized_lms_matches_one_shot_orthogonal_targets():
    cues = np.eye(8)
    targets = np.random.RandomState(20).normal(size=(8, 4))
    weights = _normalized_lms(cues, targets, eta=1.0, exposures=1)
    assert np.allclose(cues @ weights, targets)


def test_rls_learns_orthogonal_targets():
    cues = np.eye(8)
    targets = np.random.RandomState(21).normal(size=(8, 4))
    weights = _rls(cues, targets)
    assert np.allclose(cues @ weights, targets, atol=1e-10)


def test_exact_cohort_audit_has_unique_partial_and_zero_candidates():
    rows = _make_rows(seed=7, load=32)
    cohorts = _cohort_observations(rows, seed=8, corruption_intensity=0.15)
    identifying = _candidate_audit(rows, cohorts["identifying_partial_clean"], 0.15)
    unstored = _candidate_audit(rows, cohorts["valid_unstored"], 0.15)
    conflicting = _candidate_audit(rows, cohorts["conflicting"], 0.15)
    assert identifying["unique_candidate_rate"] == 1.0
    assert unstored["zero_candidate_rate"] == 1.0
    assert conflicting["zero_candidate_rate"] == 1.0


def test_confidence_uses_actual_score_margin_not_target_identity():
    scores = np.asarray([0.91, 0.83, 0.12, 0.08])
    result = _target_invariant_decision(scores, 0.05, (None, 0, 1, 999))
    assert result["target_variants_identical"]
    assert np.isclose(result["margin"], 0.08)


def test_observation_ladder_and_representation_controls_are_declared():
    assert set(COHORTS) == {
        "complete_clean", "complete_corrupted", "identifying_partial_clean",
        "identifying_partial_corrupted", "context_resolvable", "fundamentally_ambiguous",
        "valid_unstored", "conflicting",
    }
    assert set(REPRESENTATIONS) == {"maskaware_raw", "random_fourier", "learned_sparse_competitive", "tensor_binding"}
