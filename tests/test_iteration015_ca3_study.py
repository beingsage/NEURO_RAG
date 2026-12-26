import numpy as np

from tools.run_iteration015_ca3_study import (
    _excitatory_support,
    _graph_codebook_scalar_count,
    _jaccard,
    _make_ambiguous_rows,
    _query_key,
    _sample_query_indices,
    _raw_corrupt,
    _rank,
    _readout_resource_costs,
    _run_ca3,
    _signed_hash,
    _sparse_random_projection,
    _topk,
    _train_sparse_plasticity,
    _unique_key_match,
)


def test_native_projection_controls_are_seeded_and_dimensioned():
    values = np.arange(60, dtype=np.float64).reshape(3, 20)

    hashed = _signed_hash(values, 7, seed=4)
    sparse, parameter_count = _sparse_random_projection(values, 9, seed=4, fan_in=3)

    assert hashed.shape == (3, 7)
    assert sparse.shape == (3, 9)
    assert parameter_count == 27
    assert np.array_equal(hashed, _signed_hash(values, 7, seed=4))
    assert np.array_equal(
        sparse, _sparse_random_projection(values, 9, seed=4, fan_in=3)[0]
    )


def test_competitive_code_has_fixed_activity_and_similarity_is_defined():
    vector = np.arange(1, 21, dtype=np.float64)
    code = _topk(vector, 5)

    assert np.count_nonzero(code) == 5
    assert np.isclose(np.linalg.norm(code), 1.0)
    assert _jaccard(code, code) == 1.0
    assert _jaccard(np.zeros(4), np.zeros(4)) == 1.0


def test_identity_ranking_reports_ties_without_claiming_unique_recovery():
    result = _rank([0.8, 0.8, 0.1], target_index=0)

    assert result["target_rank"] == 1
    assert result["tied_first"]
    assert not result["unique_win"]


def test_identity_support_excludes_interneurons():
    support = _excitatory_support({1: [1.0], 4: [2.0], 8: [1.5]}, excitatory_count=5)

    assert np.flatnonzero(support).tolist() == [1, 4]
    assert np.isclose(np.linalg.norm(support), 1.0)


def test_ca3_interventions_reset_selected_feedforward_synapse_state():
    class Synapse:
        pre = "ec:0"
        post = 0
        w = 0.5

        def __init__(self):
            self.reset_count = 0

        def reset(self):
            self.reset_count += 1

    class CA3:
        n_e = 2
        synapses = []

        def __init__(self, synapse):
            self.input_synapses = {"ec:0": [synapse]}
            self.reset_count = 0

        def reset(self):
            self.reset_count += 1

        def run(self, duration, inputs, M, apply_homeostasis):
            return {0: [1.0]}

        def get_active_neurons(self, threshold):
            return {0}

    class Memory:
        def __init__(self, ca3):
            self.ca3 = ca3

        def _cue_window_ms(self, inputs):
            return 5.0

    synapse = Synapse()
    ca3 = CA3(synapse)
    original_input_synapses = ca3.input_synapses

    _run_ca3(Memory(ca3), {"ec:0": [1.0]}, recurrence_scale=0.0, active_synapse_budget=1)

    assert synapse.reset_count == 1
    assert ca3.reset_count == 1
    assert ca3.input_synapses is original_input_synapses


def test_graph_codebook_resource_count_includes_sparse_code_members():
    class GraphEncoder:
        node_codes = {1: {2, 4, 6}, 2: {1, 3}}
        relation_codes = {"R": {0, 5}}

    assert _graph_codebook_scalar_count(GraphEncoder()) == 7


def test_ambiguous_public_keys_repeat_but_hidden_payloads_remain_episode_specific():
    rows = _make_ambiguous_rows(seed=12, count=8)
    keys = [_query_key(row["sql_row"], row["graph_edge"]) for row in rows]

    assert keys[0] == keys[1] == keys[2] == keys[3]
    assert keys[4] == keys[5] == keys[6] == keys[7]
    assert rows[0]["sql_row"]["dept"] != rows[1]["sql_row"]["dept"]
    assert _unique_key_match(keys[0], keys) == ("ambiguous", None)
    assert _unique_key_match(("not", "stored"), keys) == ("missing", None)


def test_raw_corruption_removes_one_visible_atom_before_encoding():
    sql = {"age": 31, "role": "analyst"}
    edge = (1, "WORKS_AT", 101)

    corrupted, corrupted_edge, label = _raw_corrupt(sql, edge, seed=3)

    assert len(sql.keys() - corrupted.keys()) + int(corrupted_edge is None) == 1
    assert label in {"missing_age", "missing_role", "missing_graph"}
    again = _raw_corrupt(sql, edge, seed=3)
    assert corrupted == again[0]
    assert corrupted_edge == again[1]


def test_query_sampling_is_seeded_without_repeated_endpoint_bias():
    indices = _sample_query_indices(seed=20, load=128, count=8)

    assert indices == _sample_query_indices(seed=20, load=128, count=8)
    assert len(indices) == len(set(indices)) == 8
    assert len({index // 4 for index in indices}) == 8
    assert indices != list(np.linspace(0, 127, num=8, dtype=int))


def test_masked_write_hebbian_branch_has_bounded_sparse_support():
    inputs = np.asarray([[1, 0, 1, 0], [1, 1, 0, 0]], dtype=np.float64)
    targets = np.asarray([[1, 0, 1], [0, 1, 0]], dtype=np.float64)

    weights = _train_sparse_plasticity(inputs, targets, learning_rate=0.1, fanout=1)

    assert weights.shape == (4, 3)
    assert np.count_nonzero(weights) <= 4
    assert np.all(weights >= 0.0)
    assert np.all(weights <= 1.0)


def test_saturating_hebbian_branch_is_bounded_and_learning_rate_is_identifiable():
    inputs = np.asarray([[1, 0, 1, 0]] * 12, dtype=np.float64)
    targets = np.asarray([[1, 1, 1]] * 12, dtype=np.float64)

    slow = _train_sparse_plasticity(inputs, targets, learning_rate=0.02, fanout=1)
    fast = _train_sparse_plasticity(inputs, targets, learning_rate=0.4, fanout=1)

    assert np.all((slow >= 0.0) & (slow <= 1.0))
    assert np.all((fast >= 0.0) & (fast <= 1.0))
    assert not np.array_equal(slow, fast)


def test_resource_accounting_includes_readout_training_and_covariance_state():
    costs = _readout_resource_costs(
        {"tiny": np.zeros((4, 3), dtype=np.float64)},
        load=4,
        output_dim=2,
        excitatory_count=5,
    )
    readout = costs["readouts_and_projection_codebooks"]["tiny"]

    assert readout["batch_ridge"]["persistent_coefficients"] == 8
    assert readout["batch_ridge"]["retained_training_input_target_scalars"] == 20
    assert readout["rls"]["persistent_covariance_scalars"] == 16
    assert readout["nearest_neighbor"]["persistent_candidate_feature_and_payload_scalars"] == 20
    assert costs["hopfield_style"]["transient_hebbian_weight_matrix_scalars"] == 25
