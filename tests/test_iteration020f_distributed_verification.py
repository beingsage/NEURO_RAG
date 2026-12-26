import tempfile
from pathlib import Path

import numpy as np

from tools.run_iteration019_capacity_binding import MODALITIES, _make_rows, _observation
from tools.run_iteration020f_distributed_verification import (
    _corruption_compatible_oracle,
    _filename,
    _training_query_overlap,
    _multiple_perturbation_confidence,
)


def test_training_query_overlap_is_exact_for_identifying_cues():
    rows = _make_rows(seed=20, load=32)
    training = [_observation(row, ("age", "graph")) for row in rows]
    overlap = _training_query_overlap(training, [_observation(row, ("age", "graph")) for row in rows])
    assert overlap["exact_overlap_count"] == 32
    assert overlap["exact_overlap_fraction"] == 1.0


def test_corruption_oracle_counts_supported_and_ambiguous_queries():
    rows = _make_rows(seed=20, load=32)
    clean = _observation(rows[0], ("age", "graph"))
    result = _corruption_compatible_oracle(clean, rows, intensity=0.05)
    assert result["supported"] is True
    assert result["candidate_count"] >= 1
    assert 0.0 <= result["unsupported_probability"] <= 1.0
    assert 0.0 <= result["maximum_identity_accuracy"] <= 1.0


def test_multiple_perturbations_are_averaged_identically():
    def predict(features):
        return np.asarray(features).sum(axis=-1) if np.asarray(features).ndim > 1 else np.asarray([np.asarray(features).sum()])

    cue = np.asarray([1.0, -1.0, 1.0])
    scores = _multiple_perturbation_confidence(cue, predict, perturbations=5, seed=31)
    assert 0.0 <= scores["confidence"] <= 1.0
    assert scores["perturbation_count"] == 5


def test_filename_contains_feature_and_corruption_metadata():
    name = _filename("run", "random_fourier", "rff_ridge", 20, 32, 128, 512, 0.15, 16)
    assert "feat512" in name
    assert "corr0.15" in name
    assert "exp16" in name
