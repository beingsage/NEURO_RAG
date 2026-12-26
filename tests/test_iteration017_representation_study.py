import numpy as np

from tools.run_iteration017_representation_study import (
    FIELDS,
    MODALITY_WIDTH,
    PACKED_DIM,
    WRITE_VIEWS,
    OnlineHomeostasis,
    _actual_memory,
    _actual_observation,
    _compatible_candidates,
    _evaluate,
    _fit_synthetic_encoders,
    _make_rows,
    _pack_masked,
    _query_bank,
    _synthetic_embed,
    _write_views,
)


def test_observed_zero_is_distinct_from_missing():
    observed_zero = _pack_masked(np.array([0.0, 3.0]), np.array([True, True]))
    missing_zero = _pack_masked(np.array([0.0, 3.0]), np.array([False, True]))

    assert observed_zero[0] == missing_zero[0] == 0.0
    assert observed_zero[2] == 1.0
    assert missing_zero[2] == 0.0
    assert not np.array_equal(observed_zero, missing_zero)


def test_query_cohorts_have_observable_candidate_sets_and_causal_context():
    rows = _make_rows(seed=7, load=16)
    for index, row in enumerate(rows):
        row["index"] = index
        row["previous_public"] = None if index == 0 else (
            rows[index - 1]["sql_row"]["age"],
            rows[index - 1]["sql_row"]["role"],
            rows[index - 1]["graph_edge"],
        )
    bank = _query_bank(rows)

    assert all(len(_compatible_candidates(query, rows)) == 1 for query in bank["unique_partial"])
    assert all(len(_compatible_candidates(query, rows)) == 1 for query in bank["corrupted_identifying"])
    assert all(len(_compatible_candidates(query, rows)) == 4 for query in bank["fundamentally_ambiguous"])
    assert all(len(_compatible_candidates(query, rows)) == 1 for query in bank["temporal_context_resolvable"])
    assert all(not _compatible_candidates(query, rows) for query in bank["unstored_or_contradictory"])
    assert not any(query["target"] == 0 for query in bank["temporal_context_resolvable"])
    assert len(bank["temporal_context_resolvable"]) == len(rows) - 1


def test_multiview_writes_are_reproducible_and_homeostasis_is_write_only():
    rows = _make_rows(seed=11, load=8)
    first = _write_views(rows, seed=11)
    again = _write_views(rows, seed=11)
    assert first.shape == (8, WRITE_VIEWS, PACKED_DIM)
    assert np.array_equal(first, again)
    assert any(not np.array_equal(first[0, 0], first[0, 1]) for _ in [0])

    models = _fit_synthetic_encoders(first, rows, seed=11)
    homeostasis = models["homeostasis"]
    threshold = homeostasis.threshold.copy()
    update_count = homeostasis.update_count
    embeds = _synthetic_embed(first[0, 0], models)
    assert set(embeds) == {
        "corrected_random_projection",
        "corrected_competitive_sparse_projection",
        "dense_multiview_encoder",
        "sparse_multiview_encoder",
    }
    assert homeostasis.update_count == update_count
    assert np.array_equal(homeostasis.threshold, threshold)
    assert update_count == len(rows) * WRITE_VIEWS


def test_actual_ec_query_transform_is_read_only_and_mask_sensitive():
    memory = _actual_memory(seed=13)
    row = _make_rows(seed=13, load=4)[0]
    base_query = {"visible": {"age": 0, "role": None, "graph": None}}
    missing_query = {"visible": {"age": None, "role": None, "graph": None}}
    before_weights = memory.dg.W.copy()
    before_usage = memory.dg.unit_usage.copy()
    observed_zero, _ = _actual_observation(memory, row, base_query, update_dg=False)
    missing, _ = _actual_observation(memory, row, missing_query, update_dg=False)

    assert not np.array_equal(observed_zero, missing)
    assert np.array_equal(memory.dg.W, before_weights)
    assert np.array_equal(memory.dg.unit_usage, before_usage)


def test_actual_ec_dg_transforms_and_direct_payload_metrics_are_recorded():
    result = _evaluate(seed=17, load=16)
    metrics = result["cohorts"]["unique_partial"]["method_metrics"]

    assert metrics["actual_ec"]["query_latency_seconds"] > 0.0
    assert metrics["actual_dg"]["query_latency_seconds"] > 0.0
    assert "direct_payload_cosine" in metrics["actual_ec"]
    assert "candidate_payload_cosine" in metrics["actual_ec"]
    assert result["resources"]["per_method"]["actual_dg"]["persistent_view_bytes"] > 0
    assert result["resources"]["actual_pathway_state"]["dg_update_operations_estimate"] > 0


def test_homeostasis_updates_online_and_inference_does_not_mutate_state():
    state = OnlineHomeostasis(width=3, target_activity=0.25, learning_rate=0.1)
    first = state.write_update(np.array([1.0, 0.0, 0.0]))
    threshold = state.threshold.copy()
    state.infer(np.array([0.0, 1.0, 1.0]))

    assert state.update_count == 1
    assert np.any(first >= 0.0)
    assert np.array_equal(state.threshold, threshold)
