import numpy as np

from tools.run_iteration018_associative_study import (
    READOUTS,
    _actual_sim_features,
    _continual,
    _dev_encoders,
    _evaluate_capacity,
    _fit_decoder,
    _make_representations,
    _make_stream,
    _payload_metrics,
    _query_representation,
    _spectrum,
    _theoretical_residual,
)


def test_representation_inference_is_invariant_to_missing_or_shuffled_targets():
    stream = _make_stream(seed=12, load=16)
    encoders = _dev_encoders(seed=3)
    actual = np.random.RandomState(4).normal(size=(16, 256))
    without_targets = {key: value for key, value in stream.items() if key not in {"payload", "category"}}
    shuffled_targets = dict(stream)
    shuffled_targets["payload"] = stream["payload"][::-1].copy()
    shuffled_targets["category"] = stream["category"][::-1].copy()

    first = _make_representations(without_targets, actual, actual, encoders, 32, seed=12)
    second = _make_representations(shuffled_targets, actual, actual, encoders, 32, seed=12)

    assert first.keys() == second.keys()
    assert all(np.array_equal(first[name], second[name]) for name in first)


def test_capacity_oracle_and_spectral_metrics_are_well_defined():
    stream = _make_stream(seed=9, load=16)
    orthogonal = np.eye(16)
    spectrum = _spectrum(orthogonal)
    theory = _theoretical_residual(orthogonal, stream["payload"])

    assert spectrum["rank"] == 15
    assert spectrum["effective_rank"] > 1.0
    assert theory["minimum_linear_residual_fraction"] < 1e-10
    assert theory["exact_linear_fit_possible"]


def test_all_readouts_return_direct_predictions_and_resource_counts():
    stream = _make_stream(seed=19, load=16)
    encoders = _dev_encoders(seed=2)
    actual = np.random.RandomState(7).normal(size=(16, 256))
    result = _evaluate_capacity(19, 16, (32,), actual, actual, encoders)
    methods = result["32"]["random_dense"]["readouts"]

    assert set(methods) == set(READOUTS)
    assert all("direct_payload_cosine" in methods[method] for method in READOUTS)
    assert all(methods[method]["parameter_scalars"] > 0 for method in READOUTS)
    assert methods["mirp"]["parameter_scalars"] > methods["normalized_lms"]["parameter_scalars"]
    assert _payload_metrics(stream["payload"][0], stream["payload"][0])["exact_categorical_recovery"] == 1.0


def test_capacity_rls_solution_matches_unit_forgetting_ridge_solution():
    rng = np.random.RandomState(14)
    features = rng.normal(size=(24, 32))
    targets = rng.normal(size=(24, 7))
    ridge, ridge_cost = _fit_decoder(features, targets, "batch_ridge", 14)
    rls, rls_cost = _fit_decoder(features, targets, "rls", 14)

    assert np.allclose(ridge.predict(features), rls.predict(features), atol=1e-8)
    assert rls_cost["fit_execution_mode"] == "closed_form_unit_forgetting_rls_equivalent"
    assert ridge_cost["fit_execution_mode"] == "batch"


def test_online_continual_retention_records_repeats_conflicts_and_modality_masks():
    stream = _make_stream(seed=23, load=12)
    z = np.random.RandomState(8).normal(size=(12, 32))
    result = _continual(23, 12, z, stream["payload"])

    assert len(result["events"]) > 12
    assert any(event["repeat"] for event in result["events"])
    assert any(event["conflict"] for event in result["events"])
    assert all("masked_feature_block" in event for event in result["events"])
    assert all(len(result["retention_matrix"][method]) == len(result["events"]) for method in result["retention_matrix"])
    assert all(len(row["episode_errors"]) == 12 for row in result["retention_matrix"]["rls"])


def test_actual_simulator_query_encoder_state_is_read_only_and_recurrence_disabled():
    representations, memory, queries, audit = _actual_sim_features(seed=31, load=8)

    assert memory.ca3.recurrent_scale == 0.0
    assert audit["stats"]["recurrence_enabled"] is False
    assert audit["stats"]["categorical_graph_state_unchanged_on_queries"]
    assert len(queries) == 8
    assert set(representations) >= {"actual_ec", "actual_dg_write_time", "actual_dg_retrospective", "actual_ca3"}
    assert np.count_nonzero(representations["actual_ca3"]) > 0
    assert audit["spikes"]
    cue_only = {"sql": dict(queries[3]["cue"]["sql"]), "edge": queries[3]["cue"]["edge"]}
    scoring_labels = np.arange(8)
    first = _query_representation(memory, cue_only, "dg_ca3", recurrence=0.0)["ca3_native"]
    scoring_labels = scoring_labels[::-1].copy()
    assert scoring_labels[3] != 3
    second = _query_representation(memory, cue_only, "dg_ca3", recurrence=0.0)["ca3_native"]
    assert np.array_equal(first, second)
