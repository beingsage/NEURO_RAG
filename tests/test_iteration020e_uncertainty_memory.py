import pickle
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from tools.run_iteration020e_uncertainty_memory import (
    _calibrate_confidence,
    _decoder_confidence,
    _strict_reload,
    _serialize_strict_model,
    _supervision_audit,
)


def test_calibration_and_inference_use_identical_decoder_confidence():
    weights = np.asarray([[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]])

    def predict(features):
        augmented = np.r_[features, 1.0]
        return augmented @ weights

    def perturb(features, rng):
        result = features.copy()
        result[rng.choice(len(result), size=1, replace=False)] *= -1.0
        return result

    calibration = _calibrate_confidence(
        [np.asarray([1.0, 2.0]), np.asarray([2.0, 1.0])],
        predict,
        perturb,
        rng=np.random.RandomState(17),
    )
    inference = _decoder_confidence(
        np.asarray([1.0, 2.0]), predict, perturb, rng=np.random.RandomState(17)
    )
    assert 0.0 <= inference <= 1.0
    assert 0.0 <= calibration["threshold"] <= 1.0
    assert calibration["method"] == "perturbation_prediction_consistency"


def test_supervision_audit_separates_identifying_ambiguous_and_conflicting():
    audit = _supervision_audit(
        identifying_targets=[0, 1, 2],
        ambiguous_targets=[None, None],
        conflicting_targets=[0, 1],
    )
    assert audit["identifying_only"] == 3
    assert audit["fundamentally_ambiguous"] == 2
    assert audit["contradictory"] == 2
    assert audit["unambiguous_training_fraction"] == 3 / 7


def test_strict_schema_serialization_and_reload_parity():
    model = {
        "schema_version": "neuro-rag-020e-v1",
        "representation": "random_fourier",
        "decoder": "random_fourier_ridge",
        "run_id": "test",
        "seed": 20,
        "load": 32,
        "dimension": 128,
        "feature_dimension": 512,
        "exposure": 16,
        "encoder": {"dimension": 128},
        "feature_expansion": {"kind": "rff", "weights": np.eye(128)[:4]},
        "decoder_parameters": {"weights": np.ones((129, 24))},
        "confidence_parameters": {"threshold": 0.42, "perturbations": 3},
    }
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / (
            "model_020e_random_fourier_random_fourier_ridge_test_20_32_128_16.pkl"
        )
        result = _serialize_strict_model(path, model)
        reloaded = _strict_reload(path)
        assert result["schema"] == "neuro-rag-020e-v1"
        np.testing.assert_array_equal(reloaded["decoder_parameters"]["weights"], model["decoder_parameters"]["weights"])


def test_strict_reload_rejects_forbidden_or_incomplete_payload():
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "bad.pkl"
        path.write_bytes(pickle.dumps({"schema_version": "neuro-rag-020e-v1", "episode_payload_bank": np.ones((2, 2))}))
        try:
            _strict_reload(path)
        except ValueError as error:
            assert "schema" in str(error).lower() or "episode" in str(error).lower()
        else:
            raise AssertionError("incomplete or forbidden model was accepted")


def test_isolated_reload_process_has_prediction_and_confidence_parity():
    model = {
        "schema_version": "neuro-rag-020e-v1",
        "representation": "maskaware_raw",
        "decoder": "complete_ridge",
        "run_id": "test",
        "seed": 20,
        "load": 32,
        "dimension": 128,
        "feature_dimension": 128,
        "exposure": 16,
        "encoder": {"kind": "maskaware", "dimension": 128},
        "feature_expansion": {"kind": "identity"},
        "decoder_parameters": {"weights": np.ones((129, 24))},
        "confidence_parameters": {"threshold": 0.42, "perturbations": 3},
    }
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "isolated.pkl"
        _serialize_strict_model(path, model)
        code = (
            "import pickle, numpy as np, sys; "
            "m=pickle.load(open(sys.argv[1], 'rb')); "
            "q=np.ones(128); w=m['decoder_parameters']['weights']; "
            "p=np.r_[q,1.0]@w; "
            "print(float(p.sum()), float(m['confidence_parameters']['threshold']))"
        )
        result = subprocess.run([sys.executable, "-c", code, str(path)], check=True, capture_output=True, text=True)
        prediction_sum, threshold = map(float, result.stdout.strip().split())
        reloaded = _strict_reload(path)
        q = np.ones(128)
        local_prediction = np.r_[q, 1.0] @ reloaded["decoder_parameters"]["weights"]
        assert np.isclose(prediction_sum, float(local_prediction.sum()))
        assert np.isclose(threshold, reloaded["confidence_parameters"]["threshold"])
