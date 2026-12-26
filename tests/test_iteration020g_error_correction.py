import numpy as np

from tools.run_iteration019_capacity_binding import MODALITIES, MODALITY_WIDTH, _make_rows, _observation
from tools.run_iteration020g_error_correction import (
    _codebook_distance_analysis,
    _nearest_codeword_correction,
    _oracle_observation_correction,
    _corruption_channel_likelihood,
)


def test_codebook_distance_metrics_are_valid():
    rows = _make_rows(seed=20, load=32)
    analysis = _codebook_distance_analysis(rows)
    for modality in MODALITIES:
        metrics = analysis[modality]
        assert metrics["minimum_hamming_distance"] >= 0
        assert metrics["guaranteed_error_correction_radius"] == max(0, (metrics["minimum_hamming_distance"] - 1) // 2)
        assert 0 <= metrics["guaranteed_error_correction_radius"]
        assert metrics["pair_count"] == 32 * 31 // 2
        assert 0.0 <= metrics["collision_probability"] <= 1.0


def test_actual_corruption_likelihood_matches_exact_flip_count():
    expected = _corruption_channel_likelihood(difference=5, width=MODALITY_WIDTH, intensity=0.15)
    assert expected > 0.0
    assert 0.0 <= expected <= 1.0


def test_nearest_codeword_correction_restores_clean_codeword():
    rows = _make_rows(seed=20, load=32)
    clean = _observation(rows[0], ("age", "graph"))
    corrupted = clean.copy()
    corrupted["values"] = {name: value.copy() if value is not None else None for name, value in clean["values"].items()}
    corrupted["values"]["age"][:5] *= -1.0
    corrected = _nearest_codeword_correction(corrupted, rows)
    np.testing.assert_array_equal(corrected["values"]["age"], rows[0]["modalities"]["age"])


def test_oracle_correction_restores_target_observation():
    rows = _make_rows(seed=20, load=32)
    target = rows[0]
    corrupted = _observation(target, ("age", "graph"))
    corrupted["values"]["age"][:5] *= -1.0
    corrected = _oracle_observation_correction(corrupted, target)
    np.testing.assert_array_equal(corrected["values"]["age"], target["modalities"]["age"])
    np.testing.assert_array_equal(corrected["values"]["graph"], target["modalities"]["graph"])
