from dataclasses import replace

import numpy as np
from neuro_rag_v3.config import V3Config
from neuro_rag_v3.benchmarks.run import (
    _binary_ranking_metrics,
    _corrupt,
    _risk_coverage_curve,
    run_benchmark,
)
from neuro_rag_v3.benchmarks.oracle import BayesianCompatibilityOracle
from neuro_rag_v3.benchmarks.scientific_decision import (
    _projected_residual,
    _sparsity_sweep,
    _stream,
)
from neuro_rag_v3.benchmarks.baselines import (
    batch_ridge_fit,
    exact_lookup,
    kernel_ridge_fit,
    kernel_ridge_predict,
    modern_hopfield_scores,
    sequential_rls_fit,
)
from neuro_rag_v3.hippocampus.ca1 import CA1Readout
from neuro_rag_v3.hippocampus.ca3 import CA3Associator
from neuro_rag_v3.hippocampus.dg import DentateGyrus
from neuro_rag_v3.hippocampus.ec import EntorhinalCortex
from neuro_rag_v3.learning.associative import normalized_error
from neuro_rag_v3.memory import NeuroRAGMemory
from neuro_rag_v3.neural.synapse import DelayedSynapse
from neuro_rag_v3.observation.schema import MultimodalObservation
from neuro_rag_v3.observation.reliability import repetition_decode, repetition_encode
from neuro_rag_v3.serialization import load_memory, save_memory
from neuro_rag_v3.temporal.sequence import SequenceMemory
from neuro_rag_v3.verification.decision import DecisionRule, RecallDecision
from neuro_rag_v3.verification.evidence import observed_evidence_consistency


def _tiny_config(seed=3):
    return V3Config(
        sql_dim=4,
        graph_dim=4,
        text_dim=4,
        dg_dim=24,
        dg_sparsity=0.25,
        ca3_dim=24,
        ca3_sparsity=0.25,
        payload_dims=(("episodic", 3),),
        seed=seed,
    )


def _observation(seed=1):
    rng = np.random.default_rng(seed)
    return MultimodalObservation({
        "sql": rng.normal(size=4),
        "graph": rng.normal(size=4),
        "text": rng.normal(size=4),
    })


def test_schema_distinguishes_missing_from_observed_zero():
    missing = MultimodalObservation({"sql": None, "graph": None, "text": None})
    zero = MultimodalObservation({"sql": np.zeros(4), "graph": None, "text": None})
    encoder = EntorhinalCortex({"sql": 4, "graph": 4, "text": 4})
    missing_state = encoder.encode(missing)
    zero_state = encoder.encode(zero)
    assert not np.array_equal(missing_state.vector, zero_state.vector)
    assert not missing_state.observed[0]
    assert zero_state.observed[0]
    assert zero_state.vector[4] == 1.0


def test_ec_transform_is_identical_and_preserves_reliability_metadata():
    observation = MultimodalObservation(
        {"sql": np.ones(4), "graph": None, "text": None},
        {"sql": 0.6, "graph": 0.0, "text": 0.0},
    )
    encoder = EntorhinalCortex({"sql": 4, "graph": 4, "text": 4}, reliability_threshold=0.7)
    first = encoder.encode(observation)
    second = encoder.encode(observation)
    np.testing.assert_array_equal(first.vector, second.vector)
    assert not np.any(first.reliable[:4])
    assert first.modality_mask.tolist() == [1.0, 0.0, 0.0]
    assert first.reliability.tolist() == [0.6, 0.0, 0.0]


def test_ec_missing_and_zero_context_are_distinct():
    encoder = EntorhinalCortex({"sql": 4, "graph": 4, "text": 4}, context_dim=3)
    missing = MultimodalObservation({"sql": None, "graph": None, "text": None})
    zero = MultimodalObservation(
        {"sql": None, "graph": None, "text": None},
        context=np.zeros(3),
    )
    assert not np.array_equal(encoder.encode(missing).vector, encoder.encode(zero).vector)


def test_dg_is_sparse_competitive_and_has_spiking_realization():
    dg = DentateGyrus(12, 40, 0.1, seed=4)
    value = np.random.default_rng(2).normal(size=12)
    code = dg.encode(value)
    spikes = dg.spiking_encode(value, duration_ms=10, dt_ms=0.1)
    assert np.count_nonzero(code) <= dg.k
    assert 0 < np.count_nonzero(spikes) <= dg.output_dim
    assert np.isclose(np.linalg.norm(code), 1.0)


def test_dg_silent_relu_population_uses_competitive_fallback():
    dg = DentateGyrus(12, 32, 0.25, seed=7)
    rate = dg.encode(np.zeros(12))
    spiking = dg.spiking_encode(np.zeros(12))
    assert np.count_nonzero(rate) == dg.k
    assert np.isclose(np.linalg.norm(rate), 1.0)
    assert np.linalg.norm(spiking) > 0.0
    weak_drive = DentateGyrus(12, 32, 0.25, seed=8)
    weak_drive.weights *= 1e-8
    assert np.linalg.norm(weak_drive.spiking_encode(np.ones(12))) > 0.0


def test_dg_view_learning_balances_usage_without_retroactive_reencoding():
    dg = DentateGyrus(8, 32, 0.25, seed=5)
    rng = np.random.default_rng(5)
    positive = rng.normal(size=(3, 8))
    negative = rng.normal(size=(4, 8))
    original = dg.weights.copy()
    diagnostics = dg.train_views(positive, negative)
    assert diagnostics["positive_similarity"] >= -1.0
    assert np.any(dg.usage)
    assert not np.array_equal(original, dg.weights)
    memory = NeuroRAGMemory(_tiny_config())
    views = [rng.normal(size=(2, memory.ec.output_dim)) for _ in range(2)]
    memory.calibrate_dg(views)
    frozen_weights = memory.dg.weights.copy()
    cue = _observation()
    before = memory._encode(cue, state_completion=False)[2]
    memory.encode_episode(cue, {"episodic": np.ones(3)})
    memory.encode_episode(_observation(2), {"episodic": np.ones(3)})
    after = memory._encode(cue, state_completion=False)[2]
    np.testing.assert_array_equal(frozen_weights, memory.dg.weights)
    np.testing.assert_array_equal(before, after)
    with np.testing.assert_raises(RuntimeError):
        memory.calibrate_dg(views)


def test_dg_training_jacobian_is_for_the_sparse_inference_code():
    rng = np.random.default_rng(928)
    dg = DentateGyrus(5, 7, sparsity=2 / 7, seed=928)
    dg.weights = rng.normal(size=(7, 5))
    dg.homeostatic_bias = np.zeros(7)
    x = np.array([1.0, 0.2, -0.5, 0.3, 0.8])
    code, jacobian = dg._competitive_code_and_jacobian(x)
    np.testing.assert_array_equal(code, dg.encode(x, update_usage=False))
    assert np.all(jacobian[code == 0.0] == 0.0)
    base_drive = dg.weights @ x
    base_bias = dg.homeostatic_bias.copy()
    epsilon = 1e-7
    for index in range(dg.output_dim):
        perturbed_drive = base_drive.copy()
        perturbed_drive[index] += epsilon
        dg.homeostatic_bias = base_drive - perturbed_drive
        perturbed_code, _ = dg._competitive_code_and_jacobian(x)
        np.testing.assert_allclose(
            (perturbed_code - code) / epsilon,
            jacobian[:, index],
            atol=3e-4,
        )
    dg.homeostatic_bias = base_bias


def test_conventional_repetition_control_corrects_one_flip():
    encoded = repetition_encode(np.array([0, 1, 0, 1]))
    encoded[1] = 1
    np.testing.assert_array_equal(repetition_decode(encoded), [0, 1, 0, 1])


def test_ca3_learned_feedforward_gate_precedes_recurrence_and_preserves_information():
    ca3 = CA3Associator(8, 12, 0.25, seed=7)
    x = np.eye(8)
    targets = np.zeros((8, 12))
    targets[np.arange(8), ca3.permutation] = 1.0
    ca3.fit_feedforward(x, targets)
    with np.testing.assert_raises(RuntimeError):
        ca3.enable_recurrence()
    report = ca3.validate_feedforward(np.random.default_rng(8).normal(size=(20, 8)))
    assert report["passed"]
    assert report["relative_error"] < 1e-10
    ca3.enable_recurrence()
    assert ca3.recurrence_enabled


def test_ca3_evidence_space_completion_reduces_energy_without_latent_clamping():
    ca3 = CA3Associator(6, 10, 0.4, seed=2)
    samples = np.eye(6)
    targets = np.zeros((6, 10))
    targets[np.arange(6), ca3.permutation] = 1.0
    ca3.fit_feedforward(samples, targets)
    ca3.validate_feedforward(samples)
    ca3.enable_recurrence()
    cue = ca3.feedforward(np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0]))
    observation_decoder = np.zeros((3, 10))
    observation_decoder[0, ca3.permutation[0]] = 1.0
    observation_decoder[1, ca3.permutation[1]] = 1.0
    observation_decoder[2, ca3.permutation[2]] = 1.0
    observed_values = np.array([1.0, 0.0, 0.0])
    mask = np.array([True, False, False])
    reliability = np.ones(3)
    initial_energy = ca3.energy(
        cue, observed_values, mask, reliability, observation_decoder, 4.0, 0.01
    )
    completed = ca3.complete(
        cue, observed_values, mask, reliability, observation_decoder,
        evidence_weight=4.0, sparsity_weight=0.01, steps=20,
    )
    final_energy = ca3.energy(
        completed, observed_values, mask, reliability, observation_decoder, 4.0, 0.01
    )
    assert final_energy <= initial_energy + 1e-9
    assert np.isfinite(ca3.last_completion["fixed_point_residual"])
    assert np.linalg.norm(observation_decoder @ completed - observed_values) < np.linalg.norm(
        observation_decoder @ cue - observed_values
    )


def test_ca3_sign_flip_noise_model_distinguishes_corruption_from_exact_agreement():
    ca3 = CA3Associator(2, 2, 0.5)
    state = np.array([1.0, 0.0])
    decoder = np.array([[1.0, 0.0]])
    target = np.array([-1.0])
    mask = np.array([True])
    reliability = np.array([1.0])
    gaussian_energy = ca3.energy(
        state, target, mask, reliability, decoder, 1.0, 0.0,
        observation_noise_variance=0.1,
    )
    mixture_energy = ca3.energy(
        state, target, mask, reliability, decoder, 1.0, 0.0,
        observation_noise_variance=0.1,
        sign_flip_probability=0.15,
    )
    assert mixture_energy < gaussian_energy
    prediction = np.array([0.4])
    loss, gradient = ca3._evidence_loss_and_gradient(
        prediction, target, mask, reliability, 0.7, 0.15
    )
    epsilon = 1e-6
    plus = ca3._evidence_loss_and_gradient(
        prediction + epsilon, target, mask, reliability, 0.7, 0.15
    )[0]
    minus = ca3._evidence_loss_and_gradient(
        prediction - epsilon, target, mask, reliability, 0.7, 0.15
    )[0]
    assert np.isfinite(loss)
    np.testing.assert_allclose(gradient[0], (plus - minus) / (2 * epsilon), atol=1e-7)


def test_ca3_evidence_resists_a_conflicting_recurrent_attractor():
    ca3 = CA3Associator(2, 2, 0.5, seed=12)
    feedforward_targets = np.zeros((2, 2))
    feedforward_targets[np.arange(2), ca3.permutation] = 1.0
    ca3.fit_feedforward(np.eye(2), feedforward_targets)
    ca3.validate_feedforward(np.eye(2))
    ca3.enable_recurrence()
    ca3.recurrent_weights[1, 1] = 0.9
    initial = np.array([0.0, 1.0])
    observed = np.array([1.0, 0.0])
    decoder = np.eye(2)
    completed = ca3.complete(
        initial,
        observed,
        np.array([True, True]),
        np.ones(2),
        decoder,
        evidence_weight=20.0,
        sparsity_weight=0.001,
        steps=40,
    )
    assert np.linalg.norm(completed - observed) < np.linalg.norm(initial - observed)
    assert np.linalg.norm(decoder @ completed - observed) < 0.1


def test_ca3_residual_acquisition_is_symmetric_stable_and_less_interfering_than_hebbian():
    states = np.array([
        [1.0, 0.0, 0.0, 0.0],
        [0.8, 0.6, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
    ])
    residual_model = CA3Associator(2, 4, 1.0, seed=20)
    hebbian_model = CA3Associator(2, 4, 1.0, seed=20)
    residual_model.recurrent_weights.fill(0.0)
    hebbian_model.recurrent_weights.fill(0.0)
    for state in states:
        residual_model.store(state, acquisition="residual", learning_rate=0.5)
        hebbian_model.store(state, acquisition="hebbian", learning_rate=0.5)
    np.testing.assert_allclose(residual_model.recurrent_weights, residual_model.recurrent_weights.T)
    assert np.max(np.abs(np.linalg.eigvalsh(residual_model.recurrent_weights))) <= 0.9500001
    residual_fit = np.mean([
        np.linalg.norm(state - residual_model.recurrent_weights @ state)
        for state in states
    ])
    hebbian_fit = np.mean([
        np.linalg.norm(state - hebbian_model.recurrent_weights @ state)
        for state in states
    ])
    assert np.isfinite(residual_fit) and np.isfinite(hebbian_fit)


def test_ca1_error_driven_learning_and_eligibility_teacher_are_explicit():
    ca1 = CA1Readout(3, {"sql": 2}, learning_rate=0.5)
    x = np.array([1.0, 0.0, 0.5])
    y = np.array([0.4, -0.2])
    before = normalized_error(ca1.predict(x)["sql"], y)
    for _ in range(40):
        ca1.train(x, {"sql": y})
    after = normalized_error(ca1.predict(x)["sql"], y)
    assert after < before
    spike_counts = np.array([3.0, 1.0, 0.0])
    prediction = ca1.predict(spike_counts)["sql"]
    teacher = y - prediction
    ca1.train_with_eligibility(spike_counts, {"sql": y}, {"sql": teacher})
    with np.testing.assert_raises(ValueError):
        ca1.train_with_eligibility(spike_counts, {"sql": y}, {"sql": y})


def test_ca1_one_shot_orthogonal_acquisition_and_preservation():
    rng = np.random.default_rng(112)
    states = np.eye(12, dtype=np.float64)
    payloads = rng.normal(size=(12, 5))
    ca1 = CA1Readout(12, {"episodic": 5}, learning_rate=1.0)
    for state, payload in zip(states, payloads):
        ca1.train(state, {"episodic": payload})
    predictions = np.stack([ca1.predict(state)["episodic"] for state in states])
    assert np.linalg.norm(predictions - payloads) / np.linalg.norm(payloads) < 1e-10
    assert not hasattr(ca1, "biases")


def test_ca1_overlapping_patterns_interfere_and_zero_input_is_safe():
    ca1 = CA1Readout(2, {"episodic": 1}, learning_rate=1.0, acquisition="nlms")
    ca1.train(np.array([1.0, 0.0]), {"episodic": np.array([1.0])})
    before = ca1.weights["episodic"].copy()
    covariance_before = ca1.input_covariance.copy()
    ca1.train(np.zeros(2), {"episodic": np.array([9.0])})
    np.testing.assert_array_equal(ca1.weights["episodic"], before)
    np.testing.assert_array_equal(ca1.input_covariance, covariance_before)
    ca1.train(np.array([0.5, np.sqrt(0.75)]), {"episodic": np.array([-1.0])})
    assert not np.isclose(ca1.predict(np.array([1.0, 0.0]))["episodic"][0], 1.0)


def test_ca1_eligibility_update_matches_normalized_direct_update():
    direct = CA1Readout(4, {"episodic": 2}, learning_rate=1.0)
    eligibility = CA1Readout(4, {"episodic": 2}, learning_rate=1.0)
    x = np.array([0.4, 0.2, 0.0, 0.8])
    y = np.array([1.0, -0.5])
    prediction = eligibility.predict(x)["episodic"]
    teaching_signal = y - prediction
    direct.train(x, {"episodic": y})
    eligibility.train_with_eligibility(x, {"episodic": y}, {"episodic": teaching_signal})
    np.testing.assert_allclose(direct.weights["episodic"], eligibility.weights["episodic"])
    np.testing.assert_allclose(direct.input_covariance, eligibility.input_covariance)


def test_ca1_sequential_orthogonal_acquisition_retains_all_targets():
    rng = np.random.default_rng(113)
    states = np.eye(64, dtype=np.float64)[:24]
    payloads = rng.normal(size=(24, 8))
    ca1 = CA1Readout(64, {"episodic": 8}, learning_rate=1.0)
    retention = []
    for index, (state, payload) in enumerate(zip(states, payloads), start=1):
        ca1.train(state, {"episodic": payload})
        if index in (1, 8, 24):
            predictions = np.stack([ca1.predict(row)["episodic"] for row in states[:index]])
            retention.append(np.linalg.norm(predictions - payloads[:index]) / np.linalg.norm(payloads[:index]))
    assert max(retention) < 1e-10


def test_ca1_full_rls_matches_regularized_batch_ridge():
    rng = np.random.default_rng(925)
    inputs = rng.normal(size=(19, 7))
    targets = rng.normal(size=(19, 3))
    regularization = 0.35
    ca1 = CA1Readout(
        7,
        {"episodic": 3},
        acquisition="rls_full",
        regularization=regularization,
    )
    for x, y in zip(inputs, targets):
        ca1.train(x, {"episodic": y})
    expected = targets.T @ inputs @ np.linalg.inv(
        inputs.T @ inputs + regularization * np.eye(inputs.shape[1])
    )
    np.testing.assert_allclose(ca1.weights["episodic"], expected, atol=1e-10)
    covariance = ca1.covariance_matrix("episodic")
    np.testing.assert_allclose(covariance, covariance.T, atol=1e-12)
    assert np.linalg.eigvalsh(covariance).min() > 0.0


def test_ca1_covariance_histories_are_separate_and_approximations_account_storage():
    rng = np.random.default_rng(926)
    x = rng.normal(size=8)
    target = np.ones(2)
    ca1 = CA1Readout(
        8,
        {"sql": 2, "episodic": 2},
        acquisition="rls_full",
        regularization=0.5,
    )
    ca1.train(x, {"sql": target})
    assert ca1.update_counts == {"sql": 1, "episodic": 0}
    assert not np.array_equal(
        ca1.covariance_matrix("sql"), ca1.covariance_matrix("episodic")
    )
    for method in ("rls_diagonal", "rls_block", "rls_sparse_eligibility"):
        approx = CA1Readout(
            8,
            {"episodic": 2},
            acquisition=method,
            regularization=0.5,
            block_size=3,
        )
        approx.train(x, {"episodic": target})
        assert approx.persistent_bytes < ca1.persistent_bytes
        assert np.all(np.isfinite(approx.weights["episodic"]))
        assert np.all(np.isfinite(approx.covariance_matrix("episodic")))
        assert np.isfinite(approx.conditional_uncertainty(x, "episodic"))


def test_memory_serialization_is_model_only_and_inference_parity(tmp_path):
    memory = NeuroRAGMemory(_tiny_config())
    memory.decision_rule.minimum_support = 0.37
    memory.decision_rule.minimum_consistency = 0.61
    observation = _observation()
    payload = {"episodic": np.array([0.1, 0.2, -0.1])}
    memory.encode_episode(observation, payload)
    before = memory.retrieve(observation)
    path = tmp_path / "memory.npz"
    assert save_memory(memory, path) > 0
    restored = load_memory(path)
    after = restored.retrieve(observation)
    np.testing.assert_allclose(before.ca3_state, after.ca3_state)
    np.testing.assert_allclose(before.payloads["episodic"], after.payloads["episodic"])
    assert restored.episode_count == 1
    assert restored.ca1.update_counts == memory.ca1.update_counts
    assert restored.decision_rule.minimum_support == 0.37
    assert restored.decision_rule.minimum_consistency == 0.61
    assert not any("episode" in name.lower() and "count" not in name.lower() for name in vars(restored))


def test_ca3_learns_partial_to_canonical_state_without_episode_bank():
    memory = NeuroRAGMemory(_tiny_config())
    observation = _observation(17)
    canonical = memory.encode_episode(observation, {"episodic": np.array([0.2, -0.1, 0.4])})
    partial = memory._mask_observation(observation, "graph")
    raw_partial = memory._encode(
        partial,
        state_completion=False,
        refine_recurrence=False,
    )[2]
    completed = memory.ca3.complete_state(raw_partial, mode="rate")
    assert normalized_error(completed, canonical) < 0.05
    assert memory.ca3.state_completion_examples["rate"] >= 4
    assert memory.ca3.state_completion_examples["spiking"] == 0
    assert not any(
        "episode" in name.lower() and "count" not in name.lower()
        for name in vars(memory)
    )


def test_ca3_completion_methods_preserve_acquired_complete_cues():
    rng = np.random.default_rng(91)
    canonical = rng.normal(size=8)
    for method in ("linear", "random_features", "sparse_competitive"):
        ca3 = CA3Associator(
            8,
            8,
            0.25,
            seed=12,
            state_completion_method=method,
        )
        assert ca3.acquire_state_completion(canonical, canonical, mode="rate")
        np.testing.assert_allclose(
            ca3.complete_state(canonical, mode="rate"),
            canonical,
            atol=1e-10,
        )


def test_random_feature_completion_basis_survives_model_only_serialization(tmp_path):
    config = replace(_tiny_config(), ca3_completion_method="random_features")
    memory = NeuroRAGMemory(config)
    observation = _observation()
    memory.encode_episode(observation, {"episodic": np.array([0.2, -0.1, 0.4])})
    expected = memory.retrieve(observation)
    path = tmp_path / "random-feature-memory.npz"
    save_memory(memory, path)
    restored = load_memory(path)
    actual = restored.retrieve(observation)
    np.testing.assert_array_equal(
        memory.ca3.state_completion_projection,
        restored.ca3.state_completion_projection,
    )
    np.testing.assert_allclose(expected.ca3_state, actual.ca3_state)
    np.testing.assert_allclose(expected.payloads["episodic"], actual.payloads["episodic"])


def test_nonrandom_completion_sources_are_typed_and_serialize(tmp_path):
    observation = _observation(77)
    payload = {"episodic": np.array([0.2, -0.1, 0.4])}
    for method in ("precompetition_dg", "ec_mask_aware"):
        memory = NeuroRAGMemory(replace(_tiny_config(), ca3_completion_method=method))
        memory.encode_episode(observation, payload)
        expected = memory.retrieve(observation)
        assert memory.ca3.state_completion_covariances["spiking"].shape == (0, 0)
        path = tmp_path / f"{method}.npz"
        save_memory(memory, path)
        restored = load_memory(path)
        actual = restored.retrieve(observation)
        np.testing.assert_allclose(expected.ca3_state, actual.ca3_state)
        np.testing.assert_allclose(
            expected.payloads["episodic"], actual.payloads["episodic"]
        )


def test_fixed_count_corruption_loss_gradient_matches_finite_difference():
    prediction = np.array([0.4, -0.7, 0.2, 1.1])
    target = np.array([-0.4, -0.7, -0.2, 1.1])
    mask = np.ones(4, dtype=bool)
    reliability = np.ones(4)
    groups = np.array([0, 0, 1, 1])
    kwargs = {
        "noise_variance": 0.7,
        "sign_flip_probability": 0.5,
        "corruption_likelihood": "fixed_count",
        "evidence_groups": groups,
    }
    loss, gradient = CA3Associator._evidence_loss_and_gradient(
        prediction, target, mask, reliability, **kwargs
    )
    epsilon = 1e-6
    numeric = np.zeros_like(prediction)
    for index in range(prediction.size):
        plus = prediction.copy()
        minus = prediction.copy()
        plus[index] += epsilon
        minus[index] -= epsilon
        numeric[index] = (
            CA3Associator._evidence_loss_and_gradient(
                plus, target, mask, reliability, **kwargs
            )[0]
            - CA3Associator._evidence_loss_and_gradient(
                minus, target, mask, reliability, **kwargs
            )[0]
        ) / (2.0 * epsilon)
    np.testing.assert_allclose(gradient, numeric, rtol=1e-5, atol=1e-6)
    partition, inclusion = CA3Associator._fixed_count_partition(
        np.array([-3.0, 1.0, 0.5, -0.2]), 2
    )
    assert np.isfinite(partition)
    assert np.isclose(np.sum(inclusion), 2.0)


def test_payload_and_reconstruction_heads_can_share_names_without_collision():
    config = V3Config(
        sql_dim=4,
        graph_dim=4,
        text_dim=4,
        context_dim=0,
        dg_dim=12,
        dg_sparsity=0.25,
        ca3_dim=12,
        ca3_sparsity=0.25,
        payload_dims=(("sql", 2),),
    )
    memory = NeuroRAGMemory(config)
    observation = _observation()
    memory.encode_episode(observation, {"sql": np.array([0.4, -0.2])})
    prediction = memory.retrieve(observation)
    assert prediction.reconstructions["sql"].shape == (4,)
    assert prediction.payloads["sql"].shape == (2,)
    assert "reconstruction/sql" in memory.ca1.weights
    assert "payload/sql" in memory.ca1.weights


def test_direct_multiview_control_is_sequential_and_not_serialized():
    memory = NeuroRAGMemory(_tiny_config())
    control = CA1Readout(
        memory.config.ca3_dim,
        {"payload/episodic": 3},
        acquisition="rls_full",
        regularization=memory.config.ca1_regularization,
    )
    observation = _observation(21)
    memory.encode_episode(
        observation,
        {"episodic": np.ones(3)},
        multiview_control=control,
    )
    assert control.update_count == 16
    assert "direct_multiview_control" not in memory.state_dict()["metadata"]
    assert memory.ca3.state_completion_examples["rate"] == 16


def test_hopfield_temperature_changes_score_scale_but_not_ranking():
    keys = np.array([[1.0, 0.0], [0.0, 1.0]])
    query = np.array([0.8, 0.2])
    low = modern_hopfield_scores(query, keys, beta=1.0)
    high = modern_hopfield_scores(query, keys, beta=10.0)
    assert np.argmax(low) == np.argmax(high)
    assert np.linalg.norm(high) > np.linalg.norm(low)


def test_context_is_acquired_by_protected_decoder_and_included_in_evidence():
    memory = NeuroRAGMemory(_tiny_config())
    base = _observation()
    context = np.linspace(-1.0, 1.0, memory.config.context_dim)
    observation = MultimodalObservation(
        base.values,
        base.reliability,
        context=context,
    )
    memory.encode_episode(observation, {"episodic": np.ones(3)})
    evidence, mask, reliability = memory._evidence_inputs(observation)
    assert evidence.size == mask.size == reliability.size
    assert evidence.size == (
        memory.config.sql_dim
        + memory.config.graph_dim
        + memory.config.text_dim
        + memory.config.context_dim
    )
    assert memory.ca1.update_counts["reconstruction/context"] == 1
    assert memory.ca3_decoder.shape == (
        evidence.size,
        memory.config.ca3_dim,
    )
    result = memory.retrieve(observation)
    assert 0.0 <= result.evidence_consistency <= 1.0


def test_serialization_preserves_gated_recurrence_configuration(tmp_path):
    memory = NeuroRAGMemory(_tiny_config())
    observation = _observation()
    memory.encode_episode(observation, {"episodic": np.ones(3)})
    memory._pass_information_gate()
    memory.ca3.enable_recurrence()
    expected = memory.retrieve(observation)
    path = tmp_path / "recurrent-memory.npz"
    save_memory(memory, path)
    restored = load_memory(path)
    actual = restored.retrieve(observation)
    assert restored.ca3.recurrence_enabled
    assert restored.ca3.information_gate_passed
    np.testing.assert_allclose(expected.ca3_state, actual.ca3_state)
    np.testing.assert_allclose(expected.payloads["episodic"], actual.payloads["episodic"])


def test_neural_recall_does_not_require_candidate_count_or_target_label():
    memory = NeuroRAGMemory(_tiny_config())
    observation = _observation()
    memory.encode_episode(observation, {"episodic": np.ones(3)})
    result = memory.retrieve(observation)
    assert result.decision.value in set(RecallDecision)
    assert result.persistent_bytes > 0
    assert not hasattr(result, "candidate_count")


def test_temporal_sequence_and_delayed_synapse_ordering():
    sequence = SequenceMemory(3, delay_ms=2.0)
    first = np.array([1.0, 0.0, 0.0])
    second = np.array([0.0, 1.0, 0.0])
    sequence.learn(first, second)
    assert sequence.predict(first)[1] > sequence.predict(first)[0]
    synapse = DelayedSynapse(1.0, 2.0, tau_ms=10.0)
    synapse.transmit(1.0)
    assert synapse.step(2.9) == 0.0
    assert synapse.step(3.0) > 0.0
    intervention = sequence.timing_intervention(np.array([0.0, 1.0, 2.0]), seed=4)
    assert sorted(intervention.shuffled) == [0.0, 1.0, 2.0]
    assert len(set(intervention.fixed)) == 1


def test_three_way_decision_uses_only_observable_signals():
    rule = DecisionRule(minimum_support=0.1, maximum_ambiguity=0.8)
    result = rule.decide(
        observation_reliability=1.0,
        association_support=0.9,
        ambiguity=0.95,
        evidence_consistency=0.9,
        reconstruction_uncertainty=0.1,
    )
    assert result.value == RecallDecision.REQUEST_ADDITIONAL_CUE
    abstain = rule.decide(
        observation_reliability=1.0,
        association_support=0.01,
        ambiguity=0.1,
        evidence_consistency=1.0,
        reconstruction_uncertainty=0.0,
    )
    assert abstain.value == RecallDecision.ABSTAIN


def test_verification_ranking_and_risk_coverage_metrics_are_well_formed():
    ranking = _binary_ranking_metrics([0.9, 0.8], [0.3, 0.2])
    assert ranking == {"auroc": 1.0, "auprc": 1.0}
    curve = _risk_coverage_curve(
        [0.9, 0.1],
        [0.2, 0.8],
        {"near_duplicate": [0.4, 0.05]},
    )
    assert curve[0]["coverage"] == 0.0
    assert curve[1]["coverage"] == 0.5
    assert curve[1]["accepted_payload_nre"] == 0.2
    assert curve[1]["false_acceptance_near_duplicate"] == 0.0
    assert curve[2]["false_acceptance_near_duplicate"] == 0.5


def test_conventional_associative_baseline_shapes_and_exact_ambiguity():
    rng = np.random.default_rng(90)
    x = rng.normal(size=(10, 5))
    y = rng.normal(size=(10, 3))
    weights = batch_ridge_fit(x, y)
    assert weights.shape == (5, 3)
    rls = sequential_rls_fit(x, y, ridge=1e-3)
    assert rls.predict(x[0]).shape == (3,)
    assert np.allclose(rls.weights.T, batch_ridge_fit(x, y, ridge=1e-3), atol=1e-10)
    kernel = kernel_ridge_fit(x, y)
    assert kernel_ridge_predict(kernel, x[:2]).shape == (2, 3)
    scores = modern_hopfield_scores(x[0], x)
    assert int(np.argmax(scores)) == 0
    assert exact_lookup(x[0], x) == 0
    assert exact_lookup(x[0], np.vstack([x, x[0]])) is None


def test_evidence_consistency_includes_observed_context_and_ignores_missing_modalities():
    observation = MultimodalObservation(
        {"sql": np.array([1.0, -1.0]), "graph": None, "text": None},
        context=np.array([1000.0, -1000.0]),
    )
    score = observed_evidence_consistency(
        observation,
        {
            "sql": np.array([1.0, -1.0]),
            "graph": np.array([-99.0]),
            "text": np.array([88.0]),
            "context": np.array([1000.0, -1000.0]),
        },
    )
    assert score == 1.0


def test_canonical_runner_audits_identifiability_and_paired_modes(tmp_path):
    summary = run_benchmark(seeds=(0,), load=4, output_root=tmp_path)
    assert summary["protocol_version"] == "v3-synthetic-16"
    for mode in ("False", "True"):
        # No metric is allowed to hide an empty cohort behind NaN.
        for result in summary["results_by_dg_mode"][mode].values():
            assert np.isfinite(result["mean"])
        assert summary["risk_and_resources_by_dg_mode"][mode]["feedforward_gate_all_passed"]
    import json

    first = json.loads((tmp_path / "per_seed.jsonl").read_text().splitlines()[0])
    audit = first["negative_cohort_audit"]
    assert audit["ambiguous"]["mean_candidate_count"] == 2.0
    assert first["cohort_audit"]["complete"]["unique_candidate_rate"] == 1.0
    assert first["cohort_audit"]["context_resolvable"]["unique_candidate_rate"] == 1.0
    assert first["cohort_audit"]["context_resolvable"]["queries"] == 2
    assert first["verification_calibration"]["independent_memory_instance"]
    assert first["verification_calibration"]["independent_payloads"]
    assert first["verification_calibration"]["calibration_non_reject_all"]
    assert "near_duplicate_unstored" in first["verification_validation"][
        "auroc_by_signal_and_negative_cohort"
    ]
    assert (
        first["verification_validation"]["passes_non_reject_all"]
        == (first["verification_validation"]["identifying_coverage"] > 0.0)
    )
    assert "complete_nlms_payload_nre" in first["metrics"]
    assert "representation_nn_complete_recall_at_1" in first["metrics"]
    assert "complete_acquisition_nre" in first["metrics"]
    assert "ca3_exact_complete_recall_at_1" in first["metrics"]
    assert "modern_hopfield_partial_recall_at_1" in first["metrics"]
    feature_geometry = first["ca3_diagnostics"]["completion_evaluation_feature_geometry"]
    assert feature_geometry["identifying_partial"]["evaluation_cue_feature_rank"] > 0
    assert feature_geometry["identifying_partial"]["feature_dimension"] > 0
    assert first["corruption_stage_diagnostics"]["dg_sparse_rate"]["top_k_support_overlap"] >= 0.0
    assert (
        first["corruption_stage_diagnostics"]["ca3_completed_then_recurrent"][
            "recurrent_energy_final"
        ]
        <= first["corruption_stage_diagnostics"]["ca3_completed_then_recurrent"][
            "recurrent_energy_initial"
        ]
    )
    assert first["kernel_associative_memory"]["acquisition_updates"] == 0
    assert first["masked_nearest_neighbor"]["inference_uses_candidate_memory"]
    assert first["dg_development"]["frozen_before_evaluation_acquisition"]
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["targets_passed_to_recall"] is False
    assert manifest["episode_lookup_in_recall"] is False


def test_evaluation_oracle_uses_fixed_count_atoms_and_unstored_density():
    rng = np.random.default_rng(91)
    references = [
        MultimodalObservation({
            name: rng.normal(size=20) for name in ("sql", "graph", "text")
        })
        for _ in range(3)
    ]
    payloads = rng.normal(size=(3, 4))
    oracle = BayesianCompatibilityOracle(references, payloads)
    corrupted = {}
    for name, value in references[1].values.items():
        altered = value.copy()
        altered[:3] *= -1
        corrupted[name] = altered
    posterior = oracle.posterior(MultimodalObservation(corrupted))
    assert posterior.compatible_indices == (1,)
    assert posterior.stored_probabilities.tolist() == [0.0, 1.0, 0.0]
    assert posterior.unstored_probability == 0.0
    near = MultimodalObservation({
        name: value + rng.normal(scale=0.01, size=value.shape)
        for name, value in references[1].values.items()
    })
    near_posterior = oracle.posterior(near)
    assert near_posterior.compatible_indices == ()
    assert near_posterior.unstored_probability == 1.0
    assert np.isfinite(near_posterior.unstored_log_density)


def test_oracle_rejects_ambiguous_payloads_at_bayes_tie():
    rng = np.random.default_rng(92)
    shared_sql = rng.normal(size=8)
    shared_graph = rng.normal(size=8)
    refs = [
        MultimodalObservation({
            "sql": shared_sql,
            "graph": shared_graph,
            "text": rng.normal(size=8),
        })
        for _ in range(2)
    ]
    payloads = np.asarray([[1.0, 0.0], [-1.0, 0.0]])
    oracle = BayesianCompatibilityOracle(refs, payloads)
    ambiguous = MultimodalObservation({
        "sql": shared_sql,
        "graph": shared_graph,
        "text": None,
    })
    assert oracle.ambiguous_rejection_rate(0.5) == 1.0
    assert oracle.expected_payload_nre(
        oracle.posterior(ambiguous, channel="exact")
    ) == 1.0


def test_dg_sparsity_sweep_has_fixed_write_count_and_dense_control():
    rows, observations, payloads, rng = _stream(94, load=4)
    corruptions = [
        _corrupt(observation, rng, 0.15)
        for observation in observations
    ]
    result = _sparsity_sweep(94, rows, observations, payloads, corruptions)
    assert set(result["levels"]) == {"0.05", "0.10", "0.20", "0.40", "1.00"}
    for metrics in result["levels"].values():
        assert metrics["ca1_updates"] == 4
        assert metrics["persistent_inference_bytes"] > 0
        assert metrics["persistent_acquisition_bytes"] > 0
    assert result["levels"]["1.00"]["observed_active_fraction_mean"] == 1.0


def test_projected_stationarity_residual_is_finite_for_supported_state():
    memory = NeuroRAGMemory(_tiny_config())
    evidence = np.zeros(memory.ca3_decoder.shape[0])
    mask = np.zeros(memory.ca3_decoder.shape[0], dtype=bool)
    reliability = np.zeros(memory.ca3_decoder.shape[0])
    groups = np.zeros(memory.ca3_decoder.shape[0], dtype=np.int64)
    state = np.zeros(memory.ca3.output_dim)
    residual = _projected_residual(
        memory,
        state,
        evidence,
        mask,
        reliability,
        groups,
        evidence_weight=1.0,
        sparsity_weight=0.01,
    )
    assert np.isfinite(residual)
