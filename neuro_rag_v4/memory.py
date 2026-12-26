from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Mapping

import numpy as np

from neuro_rag_v3.hippocampus.ec import EntorhinalCortex
from neuro_rag_v3.observation.schema import MODALITIES, MultimodalObservation

from .config import V4Config
from .learning.rls import SequentialRLS
from .neural.adaptive_dg import AdaptiveDentateGyrus
from .verification.membership import OnlineMembershipVerifier


class RecallDecision(str, Enum):
    RECALL = "RECALL"
    REQUEST_ADDITIONAL_CUE = "REQUEST_ADDITIONAL_CUE"
    ABSTAIN = "ABSTAIN"


@dataclass(frozen=True)
class RecallResult:
    decision: RecallDecision
    payloads: Mapping[str, np.ndarray]
    membership_support: float
    evidence_error: float
    uncertainty: float
    active_neurons: int
    ca3_state: np.ndarray


class DualPathMemory:
    """Online, fixed-state dual-path associative memory.

    Dense EC vectors are retained as evidence. DG supplies an adaptive sparse
    address, while the CA3 decoder and recurrent weights support completion.
    No per-episode candidate bank is stored or consulted during recall.
    """

    def __init__(self, config: V4Config | None = None) -> None:
        self.config = config or V4Config()
        dimensions = {
            "sql": self.config.sql_dim,
            "graph": self.config.graph_dim,
            "text": self.config.text_dim,
        }
        self.ec = EntorhinalCortex(
            dimensions,
            reliability_threshold=0.5,
            context_dim=self.config.context_dim,
        )
        layout = self.ec.encode(MultimodalObservation({}))
        self.value_slices = layout.modality_slices
        self.presence_indices = {
            name: value_slice.stop for name, value_slice in self.value_slices.items()
        }
        self.reliability_indices = {
            name: value_slice.stop + 1 for name, value_slice in self.value_slices.items()
        }
        self.context_slice = layout.context_slice
        self.context_presence_index = (
            None if self.context_slice is None else self.context_slice.stop
        )
        self.context_reliability_index = (
            None if self.context_slice is None else self.context_slice.stop + 1
        )
        self.dg = AdaptiveDentateGyrus(
            self.ec.output_dim,
            self.config.dg_dim,
            self.config.k_min,
            self.config.k_max,
            self.config.seed,
            duration_ms=self.config.dg_duration_ms,
            dt_ms=self.config.dg_dt_ms,
        )
        self.ca3 = SequentialRLS(
            self.ec.output_dim,
            self.config.ca3_dim,
            self.config.rls_regularization,
        )
        self.ca3_to_evidence = SequentialRLS(
            self.config.ca3_dim,
            self.ec.output_dim,
            self.config.rls_regularization,
        )
        self.ca1 = {
            name: SequentialRLS(
                self.config.ca3_dim,
                width,
                self.config.rls_regularization,
            )
            for name, width in self.config.payload_dims
        }
        self.verifier = OnlineMembershipVerifier(
            self.ec.output_dim,
            self.config.verifier_learning_rate,
            self.config.seed + 17,
        )
        self.recurrent_weights = np.zeros(
            (self.config.ca3_dim, self.config.ca3_dim),
            dtype=np.float64,
        )
        self.episode_count = 0
        self.acquisition_updates = 0
        self.rng = np.random.default_rng(self.config.seed + 29)

    def _observed_fraction(self, observation: MultimodalObservation) -> float:
        reliability_sum = 0.0
        dimensions = 0
        for name in MODALITIES:
            width = self.ec.dimensions[name]
            dimensions += width
            value = observation.values[name]
            if value is not None:
                reliability_sum += width * observation.reliability[name]
        if self.config.context_dim:
            dimensions += self.config.context_dim
            if observation.context is not None:
                reliability_sum += (
                    self.config.context_dim * observation.context_reliability
                )
        return reliability_sum / max(dimensions, 1)

    def _uncertainty(self, observation: MultimodalObservation) -> float:
        return float(np.clip(1.0 - self._observed_fraction(observation), 0.0, 1.0))

    def _retrieval_uncertainty(
        self,
        observation: MultimodalObservation,
        evidence: np.ndarray,
    ) -> float:
        uncertainty = self._uncertainty(observation)
        if self.episode_count == 0:
            return uncertainty
        direct_address, _ = self.dg.encode(evidence, uncertainty, spiking=False)
        associative_prediction = self.ca3.predict(evidence)
        mismatch = float(
            np.linalg.norm(associative_prediction - direct_address)
            / max(np.linalg.norm(direct_address), 1e-12)
        )
        association_uncertainty = mismatch / (1.0 + mismatch)
        return float(np.clip(max(uncertainty, association_uncertainty), 0.0, 1.0))

    def _payloads(self, mapping: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        expected = dict(self.config.payload_dims)
        if set(mapping) != set(expected):
            raise ValueError("payload names must exactly match configured payload heads")
        result = {}
        for name, width in expected.items():
            value = np.asarray(mapping[name], dtype=np.float64).reshape(-1)
            if value.size != width or not np.all(np.isfinite(value)):
                raise ValueError(f"payload {name!r} must be a finite vector of width {width}")
            result[name] = value
        return result

    def _random_negative(self, evidence: np.ndarray) -> np.ndarray:
        negative = self.rng.normal(size=evidence.size)
        # Retain the explicit mask and reliability channels of the EC schema.
        for name in MODALITIES:
            value_slice = self.value_slices[name]
            presence_index = self.presence_indices[name]
            reliability_index = self.reliability_indices[name]
            negative[presence_index] = evidence[presence_index]
            negative[reliability_index] = evidence[reliability_index]
            if evidence[presence_index] == 0.0:
                negative[value_slice] = 0.0
        if self.config.context_dim:
            context_slice = self.context_slice
            presence_index = self.context_presence_index
            reliability_index = self.context_reliability_index
            assert context_slice is not None
            assert presence_index is not None
            assert reliability_index is not None
            negative[presence_index] = evidence[presence_index]
            negative[reliability_index] = evidence[reliability_index]
            if evidence[presence_index] == 0.0:
                negative[context_slice] = 0.0
        return negative

    def _augmented_observations(
        self,
        observation: MultimodalObservation,
    ) -> list[MultimodalObservation]:
        observed = [name for name in MODALITIES if observation.values[name] is not None]
        if len(observed) < 2:
            return []
        omit = observed[int(self.rng.integers(len(observed)))]
        partial_values = dict(observation.values)
        partial_values[omit] = None
        partial_reliability = dict(observation.reliability)
        partial_reliability[omit] = 0.0
        partial = MultimodalObservation(
            partial_values,
            reliability=partial_reliability,
            context=observation.context,
            context_reliability=observation.context_reliability,
        )
        result = [partial]
        if self.config.augmentation_noise > 0.0:
            noisy_values = {
                name: (
                    None
                    if value is None
                    else value + self.rng.normal(
                        scale=self.config.augmentation_noise,
                        size=value.shape,
                    )
                )
                for name, value in observation.values.items()
            }
            noisy_context = (
                None
                if observation.context is None
                else observation.context + self.rng.normal(
                    scale=self.config.augmentation_noise,
                    size=observation.context.shape,
                )
            )
            result.append(MultimodalObservation(
                noisy_values,
                reliability=observation.reliability,
                context=noisy_context,
                context_reliability=observation.context_reliability,
            ))
        return result

    def store(
        self,
        observation: MultimodalObservation,
        payloads: Mapping[str, np.ndarray],
    ) -> None:
        targets = self._payloads(payloads)
        evidence = self.ec.encode(observation).vector
        uncertainty = self._uncertainty(observation)
        address, _ = self.dg.encode(
            evidence,
            uncertainty,
            spiking=self.config.spiking_dg,
            update_usage=True,
        )

        self.ca3.update(evidence, address)
        self.ca3_to_evidence.update(address, evidence)
        self.recurrent_weights += np.outer(address, address)
        self.recurrent_weights /= max(float(np.linalg.norm(self.recurrent_weights, ord=2)), 1.0)
        for name, readout in self.ca1.items():
            readout.update(address, targets[name])

        self.verifier.learn(evidence, self._random_negative(evidence))
        augmented_views = self._augmented_observations(observation)
        for view in augmented_views:
            view_evidence = self.ec.encode(view).vector
            self.ca3.update(view_evidence, address)
            self.ca3_to_evidence.update(address, view_evidence)
        self.episode_count += 1
        self.acquisition_updates += 1 + len(augmented_views)

    def _evidence_mask_and_weight(
        self,
        observation: MultimodalObservation,
    ) -> tuple[np.ndarray, np.ndarray]:
        mask = np.zeros(self.ec.output_dim, dtype=np.float64)
        weight = np.zeros(self.ec.output_dim, dtype=np.float64)
        for name in MODALITIES:
            value_slice = self.value_slices[name]
            value = observation.values[name]
            if value is not None:
                mask[value_slice] = 1.0
                weight[value_slice] = observation.reliability[name]
        if self.config.context_dim and observation.context is not None:
            assert self.context_slice is not None
            mask[self.context_slice] = 1.0
            weight[self.context_slice] = observation.context_reliability
        return mask, weight

    def _project_sparse(self, state: np.ndarray, k: int) -> np.ndarray:
        positive = np.maximum(state, 0.0)
        keep = np.argpartition(positive, -k)[-k:]
        projected = np.zeros_like(positive)
        projected[keep] = positive[keep]
        norm = float(np.linalg.norm(projected))
        if norm <= 1e-12:
            projected[keep] = 1.0 / np.sqrt(k)
        else:
            projected /= norm
        return projected

    def _complete(
        self,
        initial: np.ndarray,
        evidence: np.ndarray,
        mask: np.ndarray,
        weight: np.ndarray,
        k: int,
    ) -> np.ndarray:
        state = self._project_sparse(initial, k)
        decoder = self.ca3_to_evidence.weights
        recurrent = 0.5 * (self.recurrent_weights + self.recurrent_weights.T)
        observed_weight = mask * weight
        curvature = decoder.T @ (observed_weight[:, None] * decoder)
        lipschitz = (
            1.0
            + float(np.linalg.norm(recurrent, ord=2))
            + self.config.ca3_evidence_weight * float(np.linalg.norm(curvature, ord=2))
        )
        step = min(0.2, 1.0 / lipschitz)
        for _ in range(self.config.completion_steps):
            prediction_error = observed_weight * (decoder @ state - evidence)
            gradient = (
                -recurrent @ state
                + self.config.ca3_evidence_weight * decoder.T @ prediction_error
                + self.config.ca3_sparsity_weight
            )
            proposal = state - step * gradient
            state = self._project_sparse(proposal, k)
        return state

    def retrieve(self, observation: MultimodalObservation) -> RecallResult:
        evidence = self.ec.encode(observation).vector
        uncertainty = self._retrieval_uncertainty(observation, evidence)
        initial, k = self.dg.encode(
            evidence,
            uncertainty,
            spiking=self.config.spiking_dg,
        )
        predicted = self.ca3.predict(evidence)
        # The learned dense-to-sparse association is the first estimate;
        # DG's current code is blended in as an independent address cue.
        initial = self._project_sparse(0.75 * predicted + 0.25 * initial, k)
        mask, weight = self._evidence_mask_and_weight(observation)
        state = self._complete(initial, evidence, mask, weight, k)
        reconstructed = self.ca3_to_evidence.predict(state)
        denom = max(float(np.linalg.norm(mask * evidence)), 1e-12)
        evidence_error = float(np.linalg.norm(mask * (reconstructed - evidence)) / denom)
        membership = self.verifier.score(evidence)
        uncertainty = float(np.clip(
            uncertainty + 0.1 * np.sqrt(self.ca3.prediction_variance(evidence)),
            0.0,
            1.0,
        ))
        payloads = {
            name: readout.predict(state)
            for name, readout in self.ca1.items()
        }
        if (
            membership >= self.config.recall_support_threshold
            and evidence_error <= self.config.maximum_evidence_error
            and uncertainty < 1.0
        ):
            decision = RecallDecision.RECALL
        elif self._observed_fraction(observation) < self.config.minimum_observed_fraction:
            decision = RecallDecision.REQUEST_ADDITIONAL_CUE
        else:
            decision = RecallDecision.ABSTAIN
        return RecallResult(
            decision,
            payloads,
            membership,
            evidence_error,
            uncertainty,
            int(np.count_nonzero(state)),
            state,
        )

    @property
    def persistent_bytes(self) -> int:
        return int(
            self.dg.weights.nbytes
            + self.dg.bias.nbytes
            + self.dg.usage.nbytes
            + self.ca3.persistent_bytes
            + self.ca3_to_evidence.persistent_bytes
            + sum(readout.persistent_bytes for readout in self.ca1.values())
            + self.recurrent_weights.nbytes
            + self.verifier.weights.nbytes
            + 16
        )

    def state_dict(self) -> dict[str, object]:
        return {
            "config": self.config.to_dict(),
            "dg_weights": self.dg.weights.copy(),
            "dg_bias": self.dg.bias.copy(),
            "dg_usage": self.dg.usage.copy(),
            "ca3_weights": self.ca3.weights.copy(),
            "ca3_covariance": self.ca3.covariance.copy(),
            "ca3_to_evidence_weights": self.ca3_to_evidence.weights.copy(),
            "ca3_to_evidence_covariance": self.ca3_to_evidence.covariance.copy(),
            "ca1": {
                name: {
                    "weights": readout.weights.copy(),
                    "covariance": readout.covariance.copy(),
                    "update_count": readout.update_count,
                }
                for name, readout in self.ca1.items()
            },
            "recurrent_weights": self.recurrent_weights.copy(),
            "verifier_weights": self.verifier.weights.copy(),
            "verifier_bias": self.verifier.bias,
            "verifier_update_count": self.verifier.update_count,
            "episode_count": self.episode_count,
            "acquisition_updates": self.acquisition_updates,
            "rng_state": self.rng.bit_generator.state,
        }

    @classmethod
    def from_state_dict(cls, state: Mapping[str, object]) -> "DualPathMemory":
        config = V4Config.from_dict(state["config"])
        memory = cls(config)
        arrays = (
            ("dg_weights", memory.dg.weights),
            ("dg_bias", memory.dg.bias),
            ("dg_usage", memory.dg.usage),
            ("ca3_weights", memory.ca3.weights),
            ("ca3_covariance", memory.ca3.covariance),
            ("ca3_to_evidence_weights", memory.ca3_to_evidence.weights),
            ("ca3_to_evidence_covariance", memory.ca3_to_evidence.covariance),
            ("recurrent_weights", memory.recurrent_weights),
            ("verifier_weights", memory.verifier.weights),
        )
        for key, target in arrays:
            value = np.asarray(state[key], dtype=np.float64)
            if value.shape != target.shape or not np.all(np.isfinite(value)):
                raise ValueError(f"serialized {key} has invalid shape or values")
            target[...] = value
        ca1_state = state["ca1"]
        if set(ca1_state) != set(memory.ca1):
            raise ValueError("serialized CA1 heads do not match configuration")
        for name, readout in memory.ca1.items():
            head = ca1_state[name]
            for key, target in (
                ("weights", readout.weights),
                ("covariance", readout.covariance),
            ):
                value = np.asarray(head[key], dtype=np.float64)
                if value.shape != target.shape or not np.all(np.isfinite(value)):
                    raise ValueError(f"serialized CA1 {name} {key} is invalid")
                target[...] = value
            readout.update_count = int(head["update_count"])
        memory.verifier.bias = float(state["verifier_bias"])
        memory.verifier.update_count = int(state["verifier_update_count"])
        memory.episode_count = int(state["episode_count"])
        memory.acquisition_updates = int(state["acquisition_updates"])
        memory.rng.bit_generator.state = state["rng_state"]
        return memory
