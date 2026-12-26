import json
from pathlib import Path

import numpy as np

from tools.run_iteration020c_decoder_geometry import (
    COHORTS,
    DECODERS,
    EXPOSURES,
    REPRESENTATIONS,
    _aggregate,
    _candidate_audit,
    _cohort_observations,
    _nested_views,
    _nre,
    _run_condition,
)
from tools.run_iteration019_capacity_binding import _make_rows


def test_all_decoders_and_exposures_are_independently_aggregated():
    record = _run_condition(seed=20, dev_seed=0, load=32, dimension=128, corruption_intensity=0.15)
    aggregate = _aggregate([record])
    for representation in REPRESENTATIONS:
        for exposure in EXPOSURES:
            assert set(aggregate[representation][str(exposure)]) == set(DECODERS)
            for decoder in DECODERS:
                assert set(aggregate[representation][str(exposure)][decoder]) == set(COHORTS)


def test_clean_identifying_and_unstored_audits_are_disjoint():
    rows = _make_rows(seed=7, load=32)
    cohorts = _cohort_observations(rows, seed=8, intensity=0.15)
    clean = _candidate_audit(rows, cohorts["identifying_partial_clean"])
    unstored = _candidate_audit(rows, cohorts["valid_unstored"])
    conflicting = _candidate_audit(rows, cohorts["conflicting"])
    assert clean["unique_candidate_rate"] == 1.0
    assert unstored["zero_candidate_rate"] == 1.0
    assert conflicting["zero_candidate_rate"] == 1.0


def test_exposure_prefixes_are_nested():
    rows = _make_rows(seed=9, load=8)
    views16 = _nested_views(rows, seed=9, max_exposure=16, intensity=0.15)
    for episode in range(len(rows)):
        for exposure in (1, 2, 4, 8, 16):
            prefix = views16[episode, :exposure]
            assert len(prefix) == exposure
            assert all(prefix[index] is views16[episode, index] for index in range(exposure))


def test_target_invariant_acceptance_uses_model_margin():
    record = _run_condition(seed=20, dev_seed=0, load=32, dimension=128, corruption_intensity=0.15)
    representation = record["representations"]["learned_sparse_competitive"]
    threshold = representation["spectrum"]["development_confidence_threshold"]
    exposure = representation["exposure_results"]["1"]["complete_view_ridge"]
    assert threshold == threshold
    assert 0.0 <= exposure["fundamentally_ambiguous"]["accepted_rate"] <= 1.0
    assert 0.0 <= exposure["valid_unstored"]["accepted_rate"] <= 1.0


def test_nre_definition_is_consistent():
    prediction = np.asarray([3.0, 4.0])
    target = np.asarray([3.0, 4.0])
    assert _nre(prediction, target) == 0.0
    assert np.isclose(_nre(prediction, np.asarray([1.0, 2.0])), np.sqrt(8.0) / np.sqrt(5.0))


def test_smoke_config_and_exposure_sensitivity_are_explicit():
    root = Path(__file__).resolve().parents[1]
    config = json.loads((root / "configs/iteration020c_decoder_geometry.example.json").read_text(encoding="utf-8"))
    smoke = config["profiles"]["smoke"]
    assert smoke["loads"] == [32]
    assert smoke["dimensions"] == [128]

    record = _run_condition(seed=20, dev_seed=0, load=32, dimension=128, corruption_intensity=0.15)
    exposure = record["representations"]["learned_sparse_competitive"]["exposure_results"]
    nre_1 = exposure["1"]["multiview_ridge"]["identifying_partial_clean"]["mean_nre"]
    nre_16 = exposure["16"]["multiview_ridge"]["identifying_partial_clean"]["mean_nre"]
    assert nre_1 != nre_16


def test_complete_and_partial_error_decomposition_fields_exist():
    record = _run_condition(seed=20, dev_seed=0, load=32, dimension=128, corruption_intensity=0.15)
    result = record["representations"]["learned_sparse_competitive"]["exposure_results"]["1"]["complete_view_ridge"]["identifying_partial_clean"]
    assert "mean_complete_code_error" in result
    assert "mean_cue_mismatch_error" in result
    assert "mean_cue_distance" in result
    assert "mean_cue_cosine" in result
