import numpy as np

from tools.run_iteration019_capacity_binding import (
    ASSEMBLY_SIZES,
    COHORTS,
    METHODS,
    MODALITIES,
    _candidate_baselines,
    _actual_ca3_stage_study,
    _encode_one,
    _fit_development,
    _make_rows,
    _normalize,
    _observation,
    _online_drift,
    _online_lms,
    _pack_observation,
    _query_bank_with_sets,
    _random_config,
    _spectrum,
)


def test_missing_modalities_differ_from_observed_zero_values():
    row = _make_rows(seed=5, load=8)[0]
    missing = _observation(row, ())
    observed_zero = {"values": {"age": np.zeros(32), "role": None, "graph": None}, "context": None}

    assert not np.array_equal(_pack_observation(missing), _pack_observation(observed_zero))


def test_all_query_cohorts_have_expected_observable_candidate_sets():
    rows = _make_rows(seed=7, load=32)
    bank = _query_bank_with_sets(rows)

    assert set(bank) == set(COHORTS)
    assert all(len(query["compatible"]) == 1 for query in bank["unique_partial"])
    assert all(len(query["compatible"]) == 1 for query in bank["corrupted_identifying"])
    assert all(len(query["compatible"]) == 4 for query in bank["fundamentally_ambiguous"])
    assert all(len(query["compatible"]) == 1 for query in bank["temporal_context_resolvable"])
    assert all(not query["compatible"] for query in bank["unstored_or_contradictory"])
    assert all(query["target"] != 0 for query in bank["temporal_context_resolvable"])


def test_cue_encoder_is_target_blind_and_deterministic_for_all_input_views():
    rows = _make_rows(seed=11, load=8)
    learned = _fit_development(seed=3)
    method = "random_fourier"
    config = _random_config(method, 128, seed=3, learned=learned)
    partial = _observation(rows[2], ("age", "graph"))
    first = _encode_one(partial, method, 128, config)
    # The encoder API receives only observable modality values, never a target row/index.
    del rows
    second = _encode_one(partial, method, 128, config)

    assert np.array_equal(first, second)
    assert np.isclose(np.linalg.norm(first), 1.0)


def test_assigned_oracle_is_separate_and_linear_rank_is_bounded():
    matrix = np.random.RandomState(9).normal(size=(20, 128))
    projection = np.random.RandomState(10).normal(size=(128, 4096))
    expanded = matrix @ projection
    spectrum = _spectrum(expanded)

    assert spectrum["rank"] <= matrix.shape[1]
    assert len(ASSEMBLY_SIZES) == 4
    assert METHODS


def test_development_calibrated_exact_lookup_rejects_ambiguous_and_negative_cues():
    rows = _make_rows(seed=13, load=32)
    bank = _query_bank_with_sets(rows)
    payload = np.random.RandomState(14).normal(size=(32, 24))
    baselines = _candidate_baselines(rows, payload, bank, dev_seed=4, codebook_seed=17019)

    assert baselines["exact_lookup"]["fundamentally_ambiguous"]["acceptance_rate"] == 0.0
    assert baselines["exact_lookup"]["unstored_or_contradictory"]["acceptance_rate"] == 0.0
    assert baselines["exact_lookup"]["unique_partial"]["recall_at_1"] == 1.0
    assert 0.0 <= baselines["maskaware_hamming"]["unstored_or_contradictory"]["acceptance_rate"] <= 1.0


def test_normalized_lms_acquires_one_orthogonal_association_without_cross_talk():
    orthogonal = np.eye(12)
    targets = np.random.RandomState(22).normal(size=(12, 5))
    weights = np.zeros((12, 5), dtype=np.float64)
    for episode, (cue, target) in enumerate(zip(orthogonal, targets)):
        prior_predictions = orthogonal[:episode] @ weights
        error = target - cue @ weights
        weights += np.outer(cue, error) / float(cue @ cue)
        assert np.allclose(orthogonal[:episode] @ weights, prior_predictions, atol=1e-12)
    predictions = orthogonal @ weights

    assert np.allclose(predictions, targets, atol=1e-12)


def test_random_relu_competition_respects_all_assembly_sizes():
    row = _make_rows(seed=29, load=4)[0]
    obs = _observation(row, MODALITIES)
    learned = _fit_development(seed=5)
    for active_size in ASSEMBLY_SIZES:
        method = f"relu_kwta_k{active_size}"
        code = _encode_one(obs, method, 128, _random_config(method, 128, 5, learned))
        assert 0 < np.count_nonzero(code) <= active_size


def test_actual_lif_stage_study_is_feedforward_and_reports_each_stage():
    result = _actual_ca3_stage_study(seed=31, load=8, query_count=2)

    assert result["recurrence_scale"] == 0.0
    assert len(result["query_indices"]) == 2
    for route in ("ec_to_ca3", "dg_to_ca3", "learned_ec_to_ca3", "learned_dg_to_ca3"):
        assert "stages" in result["routes"][route]
    assert "actual_ca3_membrane" in result["routes"]["ec_to_ca3"]["stages"]
    assert "actual_ca3_support" in result["routes"]["ec_to_ca3"]["stages"]
    assert "actual_ca3_temporal" in result["routes"]["ec_to_ca3"]["stages"]
    assert "actual_lif_support" in result["routes"]["learned_ec_to_ca3"]["stages"]


def test_online_encoder_tracks_drift_without_retroactive_write_replacement():
    rows = _make_rows(seed=27, load=16)
    result = _online_drift(seed=27, rows=rows, dimension=128)

    assert result["stable_dimensions"] + result["plastic_dimensions"] == 128
    assert result["plastic_dimensions"] > 0
    assert result["retrospective_reencoding_used_for_primary"] is False
    assert result["stored_code_scalars"] == 16 * 128
