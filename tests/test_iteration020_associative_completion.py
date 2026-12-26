import numpy as np

from tools.run_iteration019_capacity_binding import _make_rows, _observation, _pack_observation, _rank
from tools.run_iteration020_associative_completion import (
    _hard_queries,
    _identifiability_audit,
    _nre,
    _target_invariant_decision,
    _tensor_binding_variants,
)


def test_target_labels_do_not_change_confidence_or_decision():
    scores = np.asarray([0.91, 0.83, 0.12, 0.08])
    result = _target_invariant_decision(scores, 0.05, (None, 0, 1, 2, 999))
    assert result["target_variants_identical"]
    assert np.isclose(result["margin"], 0.08)
    assert result["decision"]


def test_missing_and_observed_zero_are_distinct_tensor_inputs():
    row = _make_rows(seed=5, load=8)[0]
    missing = _observation(row, ())
    zero = {"values": {"age": np.zeros(32), "role": None, "graph": None}, "context": None}
    assert not np.array_equal(_pack_observation(missing), _pack_observation(zero))

    variants_missing = _tensor_binding_variants(missing, 128, 5)
    variants_zero = _tensor_binding_variants(zero, 128, 5)
    for name in variants_missing:
        assert not np.array_equal(variants_missing[name], variants_zero[name])
    assert np.linalg.norm(variants_missing["neutral_element"]) > 0.0


def test_tensor_binding_neutral_mask_and_additive_controls_are_distinct():
    row = _make_rows(seed=9, load=8)[0]
    observation = _observation(row, ("age", "graph"))
    variants = _tensor_binding_variants(observation, 128, 9)
    assert set(variants) == {"neutral_element", "mask_conditioned", "additive_plus_multiplicative"}
    assert not np.array_equal(variants["neutral_element"], variants["mask_conditioned"])
    assert not np.array_equal(variants["neutral_element"], variants["additive_plus_multiplicative"])


def test_realistic_negative_queries_are_not_repeated_zero_vectors():
    rows = _make_rows(seed=11, load=32)
    queries = _hard_queries(rows, 11)
    negatives = queries["unstored"]
    vectors = [tuple(np.concatenate([q["observation"]["values"][m] for m in ("age", "role", "graph")])) for q in negatives]
    assert len(set(vectors)) == len(vectors)


def test_identifiability_audit_marks_unstored_and_conflicting_queries_no_unique_match():
    rows = _make_rows(seed=13, load=32)
    audit = _identifiability_audit(rows, _hard_queries(rows, 13))
    assert audit["unstored"]["unique_candidate_rate"] == 0.0
    assert audit["conflicting"]["unique_candidate_rate"] == 0.0


def test_nre_uses_prediction_minus_target_norm():
    prediction = np.asarray([3.0, 4.0])
    target = np.asarray([3.0, 4.0])
    assert _nre(prediction, target) == 0.0
    assert np.isclose(_nre(prediction, np.asarray([1.0, 2.0])), np.sqrt(8.0) / np.sqrt(5.0))


def test_rank_margin_is_available_without_target():
    scores = np.asarray([0.9, 0.8, 0.1])
    recall, mrr, margin = _rank(scores, None)
    assert recall == 0.0
    assert mrr == 0.0
    assert np.isclose(margin, 0.1)
