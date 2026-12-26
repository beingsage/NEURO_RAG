import numpy as np

from spiking_multimodal_memory import MultiModalMemory, SQLEncoder
from tools.feature_metrics import aligned_cosine_similarity, expected_target_ranking


def test_text_similarity_uses_global_readout_indices_and_handles_degenerate_inputs():
    target = np.array([1.0, 0.0, 1.0])
    assert np.isclose(
        aligned_cosine_similarity({180: 1.0, 181: 0.0, 182: 1.0}, target, offset=180),
        1.0,
    )
    assert aligned_cosine_similarity({181: 1.0}, target, offset=180) == 0.0
    assert aligned_cosine_similarity({}, target, offset=180) == 0.0


def test_expected_top_rank_is_candidate_order_invariant_and_silent_is_not_a_hit():
    first = expected_target_ranking(np.array([0.8, 0.8, 0.2]), 0)
    permuted = expected_target_ranking(np.array([0.2, 0.8, 0.8]), 2)
    silent = expected_target_ranking(np.zeros(3), 0, silent=True)

    assert first["expected_recall_at_1"] == 0.5
    assert permuted["expected_recall_at_1"] == first["expected_recall_at_1"]
    assert first["top_tie"]
    assert silent["expected_recall_at_1"] == 0.0
    assert silent["expected_reciprocal_rank"] == 0.0
    assert silent["silent"]


def test_sql_masking_deletes_only_unobserved_fields_and_preserves_retained_spikes():
    encoder = SQLEncoder(seed=17)
    row = {
        "age": 30,
        "salary": 85000,
        "city": "NYC",
        "role": "Engineer",
        "dept": "AI",
    }
    observed = ("age", "city")
    full = encoder.encode(row, trial_seed=8)
    masked = encoder.encode_masked(row, observed, trial_seed=8)
    reencoded_partial = encoder.encode(
        {field: row[field] for field in observed}, trial_seed=8
    )

    assert masked == reencoded_partial
    assert all(neuron // encoder.N_PER_FIELD in (0, 2) for neuron in masked)
    assert any(neuron < encoder.N_PER_FIELD for neuron in masked)
    assert any(2 * encoder.N_PER_FIELD <= neuron < 3 * encoder.N_PER_FIELD for neuron in masked)
    assert all(neuron in full and full[neuron] == masked[neuron] for neuron in masked)
    assert encoder.encode({"salary": 0})  # An observed zero is not a missing field.
    assert not encoder.encode({})


def test_high_salary_values_have_distinct_codes_and_declared_approximate_round_trip():
    encoder = SQLEncoder(seed=17)
    values = (100001.0, 150000.0, 200000.0, 1e9, 1e10)
    spikes = [encoder.encode({"salary": value}, trial_seed=4) for value in values]
    supports = [
        {neuron for neuron, times in encoded.items() if times}
        for encoded in spikes
    ]

    assert supports[1] != supports[2]
    for value, encoded, support in zip(values, spikes, supports):
        decoded = encoder.decode_numeric(encoded, "salary")
        assert abs(decoded - value) / value <= encoder.SALARY_RELATIVE_ERROR_TOLERANCE
        assert any(30 <= neuron < 40 for neuron in support)


def test_feature_rate_sql_decoder_handles_ca1_output_without_fake_spike_counts():
    encoder = SQLEncoder(seed=3)
    row = {
        "age": 34,
        "salary": 180000,
        "city": "Seattle",
        "role": "CTO",
        "dept": "Cloud",
    }
    spike_features = encoder.encode(row)
    rates = {neuron: float(len(times)) for neuron, times in spike_features.items()}

    decoded = encoder.decode_row_from_features(rates)
    decoded_from_spikes = encoder.decode_row(spike_features)

    assert decoded["city"] == row["city"]
    assert decoded["role"] == row["role"]
    assert decoded["dept"] == row["dept"]
    assert abs(decoded["age"] - row["age"]) < 10
    assert np.isclose(decoded["salary"], decoded_from_spikes["salary"], rtol=1e-10)


def test_graph_evaluator_gives_blank_output_no_credit_and_reports_node_ties():
    memory = MultiModalMemory(
        use_text=False,
        ca3_exc=8,
        ca3_inh=2,
        dg_output_dim=20,
        dg_target_sparsity=0.2,
        ca1_n=220,
        ca1_train_epochs=1,
        ca3_recurrent_scale=0.0,
    )
    edge = ("target", "WORKS_AT", "destination")
    target_source = memory.graph_enc._node_code(edge[0])
    rival_source = memory.graph_enc._node_code("rival")
    tied_reconstruction = {
        memory.ca1.graph_offset + memory.graph_enc.SOURCE_OFFSET + neuron: 1.0
        for neuron in target_source | rival_source
    }

    blank = memory.compute_graph_retrieval_accuracy(
        {"graph_reconstruction": {}, "ca3_active": set(), "ca3_spikes": {}, "duration": 10.0},
        edge,
    )
    tied = memory.compute_graph_retrieval_accuracy(
        {
            "graph_reconstruction": tied_reconstruction,
            "ca3_active": set(),
            "ca3_spikes": {},
            "duration": 10.0,
        },
        edge,
    )

    assert blank["source_node_classification"] == 0.0
    assert blank["target_node_classification"] == 0.0
    assert blank["source_node_silent"]
    assert blank["target_node_silent"]
    assert blank["graph_recon_top_overlap"] == 0.0
    assert blank["ca3_population_activity_pct"] == 0.0
    assert blank["ca3_target_assembly_recall"] is None
    assert tied["source_node_top_tie_count"] == 2
    assert tied["source_node_classification"] == 0.5


def test_pathway_profile_and_current_integral_are_opt_in_and_explicit():
    memory = MultiModalMemory(
        use_text=False,
        ca3_exc=8,
        ca3_inh=2,
        dg_output_dim=20,
        dg_target_sparsity=0.2,
        ca1_n=220,
        ca1_train_epochs=1,
        ca3_recurrent_scale=0.0,
    )
    source = "ec_graph:instrumentation_probe"
    memory.ca3.add_input_synapse(source, 0, weight=0.5, delay=0.5, gain=2.0)
    input_spikes = {source: [0.5]}
    profile = memory.input_pathway_profile(input_spikes)[source]

    assert profile["realized_edge_count"] == 1
    assert profile["source_spike_events"] == 1
    assert profile["effective_weight_sum"] == 1.0

    memory.ca3.reset()
    memory.ca3.run(3.0, input_spikes)
    assert memory.ca3.last_run_stats["input_pathway_current_time_integral"] == {}

    memory.ca3.reset()
    memory.ca3.run(3.0, input_spikes, record_pathway_currents=True)

    assert "ec_graph" in memory.ca3.last_run_stats["input_pathway_current_time_integral"]
    assert memory.ca3.last_run_stats["input_pathway_current_time_integral"]["ec_graph"]["absolute"] > 0.0


def test_read_only_dg_cue_uses_current_activity_without_mutating_dictionary_state():
    memory = MultiModalMemory(
        use_text=False,
        text_use_pretrained=False,
        ca3_exc=8,
        ca3_inh=2,
        dg_output_dim=20,
        dg_target_sparsity=0.2,
        ca1_n=220,
        ca1_train_epochs=1,
        ca3_recurrent_scale=0.0,
    )
    dg = memory.dg
    before = {
        "weights": dg.W.copy(),
        "last_activity": dg.last_activity.copy(),
        "usage": dg.unit_usage.copy(),
        "adaptation": dg.winner_adaptation.copy(),
        "allocated": dg.allocated_units.copy(),
        "recruited": dg.recruited_units.copy(),
    }

    prepared = memory._prepare_cues(
        sql_cue={"age": 30},
        include_dg=True,
    )

    assert prepared["dg_spikes"]
    expected_order = sorted(
        prepared["dg_active"],
        key=lambda neuron: (-float(prepared["dg_activity"][neuron]), neuron),
    )
    observed_order = sorted(
        prepared["dg_spikes"],
        key=lambda neuron: prepared["dg_spikes"][neuron][0],
    )
    assert observed_order == expected_order
    retrieved = memory.retrieve(sql_cue={"age": 30}, duration=10.0, use_dg=True)
    assert "dg" in retrieved["ca3_input_sources"]
    assert np.array_equal(dg.W, before["weights"])
    assert np.array_equal(dg.last_activity, before["last_activity"])
    assert np.array_equal(dg.unit_usage, before["usage"])
    assert np.array_equal(dg.winner_adaptation, before["adaptation"])
    assert np.array_equal(dg.allocated_units, before["allocated"])
    assert np.array_equal(dg.recruited_units, before["recruited"])


def test_retrieval_returns_separate_cue_and_post_cue_spike_windows():
    memory = MultiModalMemory(
        use_text=False,
        text_use_pretrained=False,
        ca3_exc=8,
        ca3_inh=2,
        dg_output_dim=20,
        dg_target_sparsity=0.2,
        ca1_n=220,
        ca1_train_epochs=1,
        ca3_recurrent_scale=0.0,
    )
    result = memory.retrieve(sql_cue={"age": 30}, duration=20.0)

    assert result["retrieval_stage_windows_ms"]["cue"][1] > 0.0
    assert "ca3_cue_spikes" in result
    assert "ca3_early_post_cue_spikes" in result
    assert "ca3_late_post_cue_spikes" in result


def test_separation_reports_cue_and_post_cue_identity_metrics():
    memory = MultiModalMemory(
        use_text=False,
        text_use_pretrained=False,
        ca3_exc=8,
        ca3_inh=2,
        dg_output_dim=20,
        dg_target_sparsity=0.2,
        ca1_n=220,
        ca1_train_epochs=1,
        ca3_recurrent_scale=0.0,
    )
    for index, row in enumerate((
        {"age": 30, "salary": 85000, "city": "NYC", "role": "Engineer", "dept": "AI"},
        {"age": 42, "salary": 115000, "city": "Austin", "role": "Analyst", "dept": "Ops"},
    )):
        memory.encode_episode(
            row,
            (index, "WORKS_AT", index + 1),
            consolidate=False,
            train_ca1=False,
        )

    metrics = memory.evaluate_separation(duration=10.0)

    assert metrics["retrieval_stage_metrics"]["cue"]["query_count"] == 2
    assert metrics["retrieval_stage_metrics"]["early_post_cue"]["query_count"] == 2
    assert metrics["retrieval_stage_metrics"]["late_post_cue"]["query_count"] == 2
    assert metrics["silent_query_count"] >= 0
    assert metrics["top_tie_count"] >= 0


def test_masked_cue_replay_is_opt_in_and_records_its_training_budget():
    memory = MultiModalMemory(
        use_text=False,
        text_use_pretrained=False,
        ca3_exc=8,
        ca3_inh=2,
        dg_output_dim=20,
        dg_target_sparsity=0.2,
        ca1_n=220,
        ca1_train_epochs=1,
        ca3_recurrent_scale=0.0,
        masked_cue_replay_modality="graph",
        masked_cue_replay_lr=0.02,
    )
    result = memory.encode_episode(
        {"age": 30, "salary": 85000, "city": "NYC", "role": "Engineer", "dept": "AI"},
        (0, "WORKS_AT", 1),
        consolidate=False,
        train_ca1=False,
    )

    assert result["masked_cue_replay"]["presentations"] == 1
    assert memory.masked_cue_replay_history[0]["episode_id"] == 0
    assert memory.encoder_manifest()["masked_cue_replay"]["internal_presentations"] == 1
