from __future__ import annotations

import numpy as np
import pytest

from neuro_rag_v3.observation.schema import MultimodalObservation

from neuro_rag_v4 import DualPathMemory, V4Config
from neuro_rag_v4.memory import RecallDecision
from neuro_rag_v4.neural.adaptive_dg import AdaptiveDentateGyrus


def _config(**kwargs: object) -> V4Config:
    values: dict[str, object] = {
        "sql_dim": 4,
        "graph_dim": 4,
        "text_dim": 4,
        "context_dim": 2,
        "dg_dim": 12,
        "ca3_dim": 12,
        "k_min": 2,
        "k_max": 6,
        "payload_dims": (("episodic", 3),),
        "seed": 19,
        "completion_steps": 2,
    }
    values.update(kwargs)
    return V4Config(**values)


def _observation(seed: int, *, omit: str | None = None) -> MultimodalObservation:
    rng = np.random.default_rng(seed)
    values = {
        name: (None if name == omit else rng.normal(size=4))
        for name in ("sql", "graph", "text")
    }
    return MultimodalObservation(
        values,
        context=rng.normal(size=2),
    )


def test_adaptive_dg_recruitment_increases_with_uncertainty() -> None:
    dg = AdaptiveDentateGyrus(9, 16, 2, 10, seed=3)
    evidence = np.ones(9)
    clean, clean_k = dg.encode(evidence, 0.0, spiking=False)
    uncertain, uncertain_k = dg.encode(evidence, 1.0, spiking=False)
    assert clean_k == 2
    assert uncertain_k == 10
    assert np.count_nonzero(clean) == clean_k
    assert np.count_nonzero(uncertain) == uncertain_k


def test_online_store_retrieves_payload_without_episode_bank() -> None:
    memory = DualPathMemory(_config())
    observation = _observation(4)
    payload = np.array([0.2, -0.5, 1.0])
    memory.store(observation, {"episodic": payload})
    result = memory.retrieve(observation)
    assert result.payloads["episodic"].shape == payload.shape
    assert np.all(np.isfinite(result.payloads["episodic"]))
    assert result.active_neurons >= memory.config.k_min
    assert result.active_neurons <= memory.config.k_max
    assert not hasattr(memory, "episodes")
    assert memory.episode_count == 1
    assert memory.ca3.update_count >= 2
    assert memory.ca1["episodic"].update_count == 1


def test_partial_unreliable_query_requests_more_evidence_when_needed() -> None:
    config = _config(minimum_observed_fraction=0.99)
    memory = DualPathMemory(config)
    observation = _observation(9, omit="text")
    memory.store(_observation(4), {"episodic": np.ones(3)})
    result = memory.retrieve(observation)
    assert result.decision is RecallDecision.REQUEST_ADDITIONAL_CUE


def test_state_roundtrip_preserves_predictions_and_fixed_storage() -> None:
    memory = DualPathMemory(_config())
    observation = _observation(6)
    memory.store(observation, {"episodic": np.array([1.0, 0.0, -1.0])})
    expected = memory.retrieve(observation)
    restored = DualPathMemory.from_state_dict(memory.state_dict())
    actual = restored.retrieve(observation)
    np.testing.assert_allclose(
        actual.payloads["episodic"],
        expected.payloads["episodic"],
    )
    assert restored.episode_count == memory.episode_count
    assert restored.persistent_bytes == memory.persistent_bytes


def test_invalid_payload_and_adaptive_uncertainty_are_rejected() -> None:
    memory = DualPathMemory(_config())
    with pytest.raises(ValueError, match="payload"):
        memory.store(_observation(1), {"episodic": np.ones(2)})
    with pytest.raises(ValueError, match="uncertainty"):
        memory.dg.encode(np.ones(memory.ec.output_dim), 1.1)


def test_spiking_dg_uses_lif_counts_for_sparse_address() -> None:
    dg = AdaptiveDentateGyrus(9, 16, 2, 10, seed=3, duration_ms=10.0)
    code, active = dg.encode(np.ones(9), 0.4, spiking=True)
    assert active == 5
    assert np.count_nonzero(code) == active
    assert np.all(np.isfinite(code))


def test_association_disagreement_recruits_more_units_for_corrupted_cues() -> None:
    rng = np.random.default_rng(220)
    config = _config(
        sql_dim=16,
        graph_dim=16,
        text_dim=16,
        context_dim=8,
        dg_dim=128,
        ca3_dim=128,
        k_min=8,
        k_max=48,
        completion_steps=1,
    )
    memory = DualPathMemory(config)
    observations = []
    for _ in range(24):
        observation = MultimodalObservation(
            {name: rng.normal(size=16) for name in ("sql", "graph", "text")},
            context=rng.normal(size=8),
        )
        observations.append(observation)
        memory.store(observation, {"episodic": rng.normal(size=3)})
    clean = observations[0]
    corrupted_values = {
        name: value.copy()
        for name, value in clean.values.items()
        if value is not None
    }
    for value in corrupted_values.values():
        indices = rng.choice(value.size, size=2, replace=False)
        value[indices] *= -1.0
    corrupted = MultimodalObservation(
        {name: corrupted_values[name] for name in ("sql", "graph", "text")},
        context=clean.context,
    )
    clean_result = memory.retrieve(clean)
    corrupted_result = memory.retrieve(corrupted)
    assert corrupted_result.active_neurons > clean_result.active_neurons


def test_load24_clean_payload_reconstruction_has_bounded_error() -> None:
    rng = np.random.default_rng(220)
    memory = DualPathMemory(_config(
        sql_dim=16,
        graph_dim=16,
        text_dim=16,
        context_dim=8,
        dg_dim=128,
        ca3_dim=128,
        k_min=8,
        k_max=48,
        completion_steps=4,
    ))
    observations = []
    payloads = []
    initial_bytes = memory.persistent_bytes
    for _ in range(24):
        observation = MultimodalObservation(
            {name: rng.normal(size=16) for name in ("sql", "graph", "text")},
            context=rng.normal(size=8),
        )
        payload = rng.normal(size=3)
        observations.append(observation)
        payloads.append(payload)
        memory.store(observation, {"episodic": payload})
    errors = []
    for observation, payload in zip(observations, payloads):
        prediction = memory.retrieve(observation).payloads["episodic"]
        errors.append(
            np.linalg.norm(prediction - payload)
            / max(np.linalg.norm(payload), 1e-12)
        )
    assert float(np.mean(errors)) < 0.10
    assert memory.persistent_bytes == initial_bytes
    assert memory.episode_count == 24
