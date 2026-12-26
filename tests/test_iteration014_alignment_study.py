import numpy as np

from tools.run_iteration014_alignment_study import (
    _choose_rejection_threshold,
    _corrupt_public_key,
    _direct_key_prediction,
    _feature_dropout,
    _identity_scores,
    _make_model_snapshots,
    _payload_metrics,
    _payload_targets,
    _project_to_common_budget,
)


def _rows():
    return [
        {
            "sql_row": {
                "salary": 100_000,
                "city": "Pune",
                "dept": "d0",
            }
        },
        {
            "sql_row": {
                "salary": 150_000,
                "city": "Delhi",
                "dept": "d1",
            }
        },
    ]


def test_payload_targets_distinguish_hidden_categories_and_preserve_numeric_target():
    targets, metadata = _payload_targets(_rows())

    assert targets.shape == (2, 8)
    assert not np.array_equal(targets[0], targets[1])
    assert targets[0, metadata["salary_output_index"]] != targets[1, metadata["salary_output_index"]]
    metrics = _payload_metrics(targets[0], targets[0], metadata, _rows()[0]["sql_row"])
    assert metrics["city_exact"]
    assert metrics["department_exact"]
    assert metrics["salary_absolute_error"] == 0.0
    assert metrics["salary_within_5000"]


def test_common_budget_projection_is_deterministic_and_normalized():
    values = np.arange(24, dtype=np.float64).reshape(3, 8)

    projected = _project_to_common_budget(values, seed=7, output_dim=4)

    assert projected.shape == (3, 4)
    assert np.allclose(np.linalg.norm(projected, axis=1), 1.0)
    assert np.array_equal(projected, _project_to_common_budget(values, seed=7, output_dim=4))


def test_feature_corruption_only_removes_active_values_and_is_seeded():
    values = np.ones(10, dtype=np.float64)

    corrupted = _feature_dropout(values, 0.3, seed=13)

    assert np.count_nonzero(corrupted) == 7
    assert np.array_equal(corrupted, _feature_dropout(values, 0.3, seed=13))
    assert np.isclose(np.linalg.norm(corrupted), 1.0)


def test_cue_candidate_identity_uses_input_similarity_and_reports_ties():
    candidates = np.asarray([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])

    tied = _identity_scores(np.asarray([1.0, 0.0]), candidates, target_index=0)

    assert tied["target_tied_first"]
    assert not tied["target_unique_win"]
    assert tied["target_rank"] == 1


def test_direct_payload_lookup_requires_one_public_cue_key_match():
    targets, _ = _payload_targets(_rows())
    dataset = {"masked_exact_keys": [("age", 1, "WORKS_AT"), ("age", 2, "MANAGES")]}

    prediction, found = _direct_key_prediction(
        dataset, ("age", 2, "MANAGES"), candidate_count=2, targets=targets
    )
    ambiguous, ambiguous_found = _direct_key_prediction(
        {"masked_exact_keys": [("same",), ("same",)]},
        ("same",),
        candidate_count=2,
        targets=targets,
    )

    assert found
    assert np.array_equal(prediction, targets[1])
    assert not ambiguous_found
    assert not np.any(ambiguous)


def test_direct_payload_lookup_treats_masked_cue_atoms_as_unknown():
    targets, _ = _payload_targets(_rows())
    dataset = {"masked_exact_keys": [("age1", "role1"), ("age1", "role2")]}

    prediction, found = _direct_key_prediction(
        dataset, ("age1", None), candidate_count=2, targets=targets
    )

    assert not found
    assert not np.any(prediction)


def test_static_association_never_uses_hidden_full_write_features_as_candidate_keys():
    dataset = {
        "full_vectors": {"ec": np.asarray([[1.0, 0.0], [0.0, 1.0]])},
        "masked_vectors": {"ec": np.asarray([[0.5, 0.5], [0.25, 0.75]])},
        "targets": np.asarray([[1.0], [0.0]]),
    }
    tuning = {"ec/full_write": {"selected": {"learning_rate": 0.01, "update_budget": 1}}}

    snapshot = _make_model_snapshots(
        dataset, "ec", "full_write", "static_association", tuning
    )[-1]

    assert np.array_equal(snapshot["inputs"], dataset["masked_vectors"]["ec"])


def test_public_key_corruption_is_deterministic_and_masks_one_atom():
    key = ("age", "role", "subject", "relation", "object")

    corrupted = _corrupt_public_key(key, seed=5)

    assert sum(value is None for value in corrupted) == 1
    assert corrupted == _corrupt_public_key(key, seed=5)


def test_rejection_threshold_is_selected_from_identity_decisions_only():
    rows = [
        {"top_margin": 0.9, "top_tie": False, "condition": "clean", "target_unique_win": True},
        {"top_margin": 0.8, "top_tie": False, "condition": "corruption_20pct", "target_unique_win": True},
        {"top_margin": 0.1, "top_tie": False, "condition": "hard_negative", "target_unique_win": False},
    ]

    threshold = _choose_rejection_threshold(rows)

    assert 0.1 < threshold <= 0.8
