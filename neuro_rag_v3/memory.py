from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Mapping

import numpy as np

from .config import V3Config
from .hippocampus.ca1 import CA1Readout
from .hippocampus.ca3 import CA3Associator
from .hippocampus.dg import DentateGyrus
from .hippocampus.ec import ECState, EntorhinalCortex
from .learning.homeostasis import HomeostaticUsage
from .neural.lif import LIFNeuron
from .observation.schema import MODALITIES, MultimodalObservation
from .verification.decision import Decision, DecisionRule
from .verification.evidence import observed_evidence_consistency
from .verification.familiarity import association_support


@dataclass(frozen=True)
class RecallResult:
    decision: Decision
    reconstructions: Mapping[str, np.ndarray]
    payloads: Mapping[str, np.ndarray]
    evidence_consistency: float
    association_support: float
    ambiguity: float
    reconstruction_uncertainty: float
    persistent_bytes: int
    ca3_state: np.ndarray


class NeuroRAGMemory:
    """Strict sequential synaptic acquisition with model-only neural recall."""

    def __init__(self, config: V3Config | None = None) -> None:
        self.config = config or V3Config()
        self.ec = EntorhinalCortex(
            {"sql": self.config.sql_dim, "graph": self.config.graph_dim, "text": self.config.text_dim},
            self.config.reliability_threshold,
            self.config.context_dim,
        )
        self.dg = DentateGyrus(
            self.ec.output_dim, self.config.dg_dim, self.config.dg_sparsity, self.config.seed
        )
        self.ca3 = CA3Associator(
            self.config.dg_dim,
            self.config.ca3_dim,
            self.config.ca3_sparsity,
            self.config.seed + 1,
            state_completion_regularization=self.config.ca3_completion_regularization,
            state_completion_method=self.config.ca3_completion_method,
            state_completion_feature_scale=self.config.ca3_completion_feature_scale,
            evidence_dim=self.ec.output_dim,
        )
        basis = np.eye(self.config.dg_dim, dtype=np.float64)
        targets = np.zeros((self.config.dg_dim, self.config.ca3_dim), dtype=np.float64)
        targets[np.arange(self.config.dg_dim), self.ca3.permutation] = 1.0
        self.ca3.fit_feedforward(basis, targets)
        self.ca1 = CA1Readout(
            self.config.ca3_dim,
            {
                **{f"reconstruction/{name}": self.ec.dimensions[name] for name in MODALITIES},
                **{f"payload/{name}": size for name, size in self.config.payload_dims},
                **(
                    {"reconstruction/context": self.config.context_dim}
                    if self.config.context_dim
                    else {}
                ),
            },
            self.config.learning_rate,
            acquisition=self.config.ca1_acquisition,
            regularization=self.config.ca1_regularization,
            block_size=self.config.ca1_block_size,
        )
        self.ca3_decoder = np.zeros(
            (
                self.config.sql_dim
                + self.config.graph_dim
                + self.config.text_dim
                + self.config.context_dim,
                self.config.ca3_dim,
            ),
            dtype=np.float64,
        )
        self.homeostasis = HomeostaticUsage(self.config.dg_dim)
        self.decision_rule = DecisionRule(
            minimum_reliability=self.config.reliability_threshold,
            minimum_support=self.config.recall_threshold,
            maximum_ambiguity=self.config.ambiguity_threshold,
        )
        self.episode_count = 0
        self.acquisition_updates = 0
        self.last_acquisition_temporary_view_bytes = 0
        self.dg_frozen = False
        self.recurrence_enabled = False
        if self.config.enable_recurrence:
            self._pass_information_gate()
            self.ca3.enable_recurrence()
            self.recurrence_enabled = True

    def _pass_information_gate(self) -> None:
        rng = np.random.default_rng(self.config.seed + 991)
        samples = rng.normal(size=(32, self.config.dg_dim))
        gate = self.ca3.validate_feedforward(samples)
        if not gate["passed"]:
            raise RuntimeError(f"CA3 feedforward information gate failed: {gate['relative_error']}")

    def _encode(
        self,
        observation: MultimodalObservation,
        *,
        spiking: bool = False,
        update_usage: bool = False,
        state_completion: bool = True,
        refine_recurrence: bool | None = None,
    ) -> tuple[ECState, np.ndarray, np.ndarray]:
        ec_state = self.ec.encode(observation)
        dg_code = (
            self.dg.spiking_encode(ec_state.vector, update_usage=update_usage)
            if spiking
            else self.dg.encode(ec_state.vector, update_usage=update_usage)
        )
        ca3_cue = self.ca3.feedforward(dg_code)
        completion_cue = (
            self.ca3.feedforward(self.dg.precompetition(ec_state.vector))
            if self.config.ca3_completion_method == "precompetition_dg"
            else ca3_cue
        )
        values = np.concatenate([
            np.zeros(self.ec.dimensions[name]) if observation.values[name] is None else observation.values[name]
            for name in MODALITIES
        ] + [
            np.zeros(self.config.context_dim)
            if observation.context is None
            else observation.context
        ])
        observed = np.concatenate([
            np.full(self.ec.dimensions[name], observation.values[name] is not None, dtype=bool)
            for name in MODALITIES
        ] + [
            np.full(self.config.context_dim, observation.context is not None, dtype=bool)
        ])
        reliability = np.concatenate([
            np.full(
                self.ec.dimensions[name],
                observation.reliability[name] if observation.values[name] is not None else 0.0,
                dtype=np.float64,
            )
            for name in MODALITIES
        ] + [
            np.full(
                self.config.context_dim,
                observation.context_reliability if observation.context is not None else 0.0,
                dtype=np.float64,
            )
        ])
        ca3_state = (
            self.ca3.complete_state(
                completion_cue,
                mode="spiking" if spiking else "rate",
                evidence=ec_state.vector,
            )
            if state_completion
            and self.ca3.state_completion_examples["spiking" if spiking else "rate"] > 0
            else ca3_cue
        )
        completed = self.ca3.complete(
            ca3_state,
            values,
            observed,
            reliability,
            self.ca3_decoder,
            evidence_weight=self.config.evidence_weight,
            observation_noise_variance=self.config.observation_noise_variance,
            sign_flip_probability=self.config.observation_sign_flip_probability,
            corruption_likelihood=self.config.ca3_corruption_likelihood,
            evidence_groups=self._evidence_group_ids(observation),
            sparsity_weight=0.01,
            steps=self.config.recurrent_steps,
            enabled=refine_recurrence,
        )
        return ec_state, dg_code, completed

    def _evidence_group_ids(self, observation: MultimodalObservation) -> np.ndarray:
        groups = []
        group_id = 0
        for name in MODALITIES:
            groups.append(np.full(self.ec.dimensions[name], group_id, dtype=np.int64))
            group_id += 1
        if self.config.context_dim:
            groups.append(np.full(self.config.context_dim, group_id, dtype=np.int64))
        return np.concatenate(groups)

    @staticmethod
    def _mask_observation(
        observation: MultimodalObservation,
        omitted: str,
    ) -> MultimodalObservation:
        values = dict(observation.values)
        reliability = dict(observation.reliability)
        values[omitted] = None
        reliability[omitted] = 0.0
        return MultimodalObservation(
            values,
            reliability,
            context=observation.context,
            context_reliability=observation.context_reliability,
        )

    @staticmethod
    def _corrupt_observation(
        observation: MultimodalObservation,
        rng: np.random.Generator,
        probability: float,
    ) -> MultimodalObservation:
        def corrupt(value: np.ndarray | None) -> np.ndarray | None:
            if value is None:
                return None
            result = value.copy()
            count = int(round(probability * result.size))
            if count:
                result[rng.choice(result.size, size=count, replace=False)] *= -1.0
            return result

        return MultimodalObservation(
            {name: corrupt(value) for name, value in observation.values.items()},
            observation.reliability,
            context=corrupt(observation.context),
            context_reliability=observation.context_reliability,
        )

    def _evidence_inputs(
        self,
        observation: MultimodalObservation,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        values = np.concatenate([
            np.zeros(self.ec.dimensions[name])
            if observation.values[name] is None
            else observation.values[name]
            for name in MODALITIES
        ] + [
            np.zeros(self.config.context_dim)
            if observation.context is None
            else observation.context
        ])
        mask = np.concatenate([
            np.full(self.ec.dimensions[name], observation.values[name] is not None, dtype=bool)
            for name in MODALITIES
        ] + [
            np.full(self.config.context_dim, observation.context is not None, dtype=bool)
        ])
        reliability = np.concatenate([
            np.full(
                self.ec.dimensions[name],
                observation.reliability[name] if observation.values[name] is not None else 0.0,
                dtype=np.float64,
            )
            for name in MODALITIES
        ] + [
            np.full(
                self.config.context_dim,
                observation.context_reliability if observation.context is not None else 0.0,
                dtype=np.float64,
            )
        ])
        return values, mask, reliability

    def encode_episode(
        self,
        observation: MultimodalObservation,
        payloads: Mapping[str, np.ndarray],
        *,
        spiking: bool = False,
        multiview_control: CA1Readout | None = None,
    ) -> np.ndarray:
        """Acquire one observation and its independently supplied payload once."""
        expected_heads = set(dict(self.config.payload_dims))
        if set(payloads) != expected_heads:
            raise ValueError(f"payloads must contain exactly {sorted(expected_heads)}")
        if multiview_control is not None and set(multiview_control.output_dims) != {
            f"payload/{name}" for name, _dimension in self.config.payload_dims
        }:
            raise ValueError("multiview control must expose exactly the namespaced payload heads")
        targets: dict[str, np.ndarray] = {}
        payload_targets: dict[str, np.ndarray] = {}
        for modality in MODALITIES:
            value = observation.values[modality]
            if value is not None:
                targets[modality] = value
        if observation.context is not None and self.config.context_dim:
            if observation.context.size != self.config.context_dim:
                raise ValueError("context dimension does not match configured context width")
            targets["context"] = observation.context
        for name, dimension in self.config.payload_dims:
            vector = np.asarray(payloads[name], dtype=np.float64).reshape(-1)
            if vector.size != dimension or not np.all(np.isfinite(vector)):
                raise ValueError(f"{name} payload must be a finite vector of length {dimension}")
            payload_targets[name] = vector
        ec_state, dg_code, state = self._encode(
            observation,
            spiking=spiking,
            update_usage=True,
            state_completion=False,
            refine_recurrence=False,
        )
        mode = "spiking" if spiking else "rate"
        self.ca3.acquire_state_completion(
            state,
            state,
            mode=mode,
            evidence=ec_state.vector,
        )
        rng = np.random.default_rng(
            self.config.seed + 1_000_003 * self.episode_count + (1 if spiking else 0)
        )
        views: list[MultimodalObservation] = []
        partial_views = [
            self._mask_observation(observation, omitted)
            for omitted in MODALITIES
        ]
        partial_views = [
            view for view in partial_views
            if any(value is not None for value in view.values.values())
        ]
        for partial in partial_views:
            views.append(partial)
            views.extend(
                self._corrupt_observation(
                    partial, rng, self.config.observation_sign_flip_probability
                )
                for _ in range(2)
            )
        views.extend(
            self._corrupt_observation(
                observation, rng, self.config.observation_sign_flip_probability
            )
            for _ in range(6)
        )
        temporary_view_states: list[np.ndarray] = []
        for view in views:
            view_ec, _view_dg, view_state = self._encode(
                view,
                spiking=spiking,
                state_completion=False,
                refine_recurrence=False,
            )
            temporary_view_states.append(view_state.copy())
            completion_cue = (
                self.ca3.feedforward(self.dg.precompetition(view_ec.vector))
                if self.config.ca3_completion_method == "precompetition_dg"
                else view_state
            )
            self.ca3.acquire_state_completion(
                completion_cue,
                state,
                mode=mode,
                evidence=view_ec.vector,
            )
        self.last_acquisition_temporary_view_bytes = int(
            sum(
                value.nbytes
                for view in views
                for value in (*view.values.values(), view.context)
                if value is not None
            )
            + sum(value.nbytes for value in temporary_view_states)
        )
        self.ca3.store(state, acquisition="residual")
        ca1_targets = {
            **{f"reconstruction/{name}": targets[name] for name in MODALITIES if name in targets},
            **{
                f"payload/{name}": payload_targets[name]
                for name, _dimension in self.config.payload_dims
            },
        }
        if "context" in targets:
            ca1_targets["reconstruction/context"] = targets["context"]
        self.ca1.train(state, ca1_targets)
        self.ca3_decoder = np.concatenate(
            [
                self.ca1.weights[f"reconstruction/{name}"]
                for name in (*MODALITIES, "context")
                if f"reconstruction/{name}" in self.ca1.weights
            ],
            axis=0,
        )
        self.homeostasis.update(np.asarray(dg_code > 0.0))
        if multiview_control is not None:
            for view_state in [state, *temporary_view_states]:
                multiview_control.train(
                    view_state,
                    {
                        f"payload/{name}": payload_targets[name]
                        for name, _dimension in self.config.payload_dims
                    },
                )
        self.episode_count += 1
        self.acquisition_updates += 1
        return state.copy()

    def calibrate_dg(self, view_groups: list[np.ndarray], *, learning_rate: float = 0.01) -> None:
        """Pre-acquisition DG view training; forbidden after the first write."""
        if self.episode_count:
            raise RuntimeError("DG calibration is forbidden after continual acquisition begins")
        if self.dg_frozen:
            raise RuntimeError("DG encoder is already frozen")
        if len(view_groups) < 2:
            raise ValueError("at least two episode view groups are required")
        for index, group in enumerate(view_groups):
            positive = np.asarray(group, dtype=np.float64)
            negatives = np.concatenate(
                [np.asarray(other, dtype=np.float64) for j, other in enumerate(view_groups) if j != index],
                axis=0,
            )
            self.dg.train_views(positive, negatives, learning_rate=learning_rate)
        self.dg_frozen = True

    def _reconstruct_ec(self, state: ECState, modality_outputs: Mapping[str, np.ndarray]) -> np.ndarray:
        reconstructed = np.zeros_like(state.vector)
        for modality in MODALITIES:
            feature_slice = state.modality_slices[modality]
            reconstructed[feature_slice] = modality_outputs[modality]
            reconstructed[feature_slice.stop:feature_slice.stop + 2] = state.vector[
                feature_slice.stop:feature_slice.stop + 2
            ]
        if state.context_slice is not None:
            context_slice = state.context_slice
            if "context" not in modality_outputs:
                raise ValueError("context decoder output is required for reconstruction")
            reconstructed[context_slice] = modality_outputs["context"]
            reconstructed[context_slice.stop:context_slice.stop + 2] = state.vector[
                context_slice.stop:context_slice.stop + 2
            ]
        return reconstructed

    def retrieve(
        self,
        observation: MultimodalObservation,
        *,
        spiking: bool = False,
        completion: bool = True,
        recurrence: bool | None = None,
    ) -> RecallResult:
        ec_state, _dg_code, ca3_state = self._encode(
            observation,
            spiking=spiking,
            state_completion=completion,
            refine_recurrence=recurrence,
        )
        outputs = self.ca1.predict(ca3_state)
        modality_outputs = {
            name: outputs[f"reconstruction/{name}"] for name in MODALITIES
        }
        consistency = observed_evidence_consistency(
            observation,
            {
                **modality_outputs,
                **(
                    {"context": outputs["reconstruction/context"]}
                    if observation.context is not None
                    and "reconstruction/context" in outputs
                    else {}
                ),
            },
        )
        raw_cue = self.ca3.feedforward(_dg_code)
        completion_cue = (
            self.ca3.feedforward(self.dg.precompetition(ec_state.vector))
            if self.config.ca3_completion_method == "precompetition_dg"
            else raw_cue
        )
        support = association_support(ca3_state, self.ca3.recurrent_weights)
        completion_leverage = self.ca3.state_completion_uncertainty(
            completion_cue,
            mode="spiking" if spiking else "rate",
            evidence=ec_state.vector,
        )
        values, mask, reliability_weights = self._evidence_inputs(observation)
        attractor_consistency = self.ca3.competing_attractor_consistency(
            ca3_state,
            values,
            mask,
            reliability_weights,
            self.ca3_decoder,
            repeats=4,
            observation_noise_variance=self.config.observation_noise_variance,
            sign_flip_probability=self.config.observation_sign_flip_probability,
            corruption_likelihood=self.config.ca3_corruption_likelihood,
            evidence_groups=self._evidence_group_ids(observation),
        )
        attractor_ambiguity = 1.0 - attractor_consistency
        conditional_ambiguity = completion_leverage / (1.0 + completion_leverage)
        ambiguity = max(attractor_ambiguity, conditional_ambiguity)
        observed_reliabilities = [
            observation.reliability[name]
            for name in MODALITIES
            if observation.values[name] is not None
        ]
        if observation.context is not None:
            observed_reliabilities.append(float(observation.context_reliability))
        reliability = float(np.mean(observed_reliabilities)) if observed_reliabilities else 0.0
        uncertainty = self.ca1.conditional_uncertainty(
            ca3_state,
            key=f"payload/{next(iter(dict(self.config.payload_dims)))}",
        )
        uncertainty += conditional_ambiguity
        decision = self.decision_rule.decide(
            observation_reliability=reliability,
            association_support=support,
            ambiguity=ambiguity,
            evidence_consistency=consistency,
            reconstruction_uncertainty=uncertainty,
        )
        payloads = {
            name: outputs[f"payload/{name}"].copy()
            for name, _ in self.config.payload_dims
        }
        return RecallResult(
            decision=decision,
            reconstructions={name: value.copy() for name, value in modality_outputs.items()},
            payloads=payloads,
            evidence_consistency=consistency,
            association_support=support,
            ambiguity=ambiguity,
            reconstruction_uncertainty=uncertainty,
            persistent_bytes=self.persistent_bytes,
            ca3_state=ca3_state.copy(),
        )

    @property
    def persistent_bytes(self) -> int:
        state = self.state_dict()
        arrays = state["arrays"]
        metadata_bytes = len(json.dumps(state["metadata"], sort_keys=True).encode("utf-8"))
        names_bytes = sum(len(name.encode("utf-8")) for name in arrays)
        return int(sum(array.nbytes for array in arrays.values()) + metadata_bytes + names_bytes)

    def state_dict(self) -> dict[str, object]:
        arrays: dict[str, np.ndarray] = {
            "dg_weights": self.dg.weights.copy(),
            "dg_usage": self.dg.usage.copy(),
            "dg_homeostatic_bias": self.dg.homeostatic_bias.copy(),
            "ca3_feedforward": self.ca3.feedforward_weights.copy(),
            "ca3_decoder": self.ca3.decoder_weights.copy(),
            "ca3_recurrent": self.ca3.recurrent_weights.copy(),
            "ca3_observation_decoder": self.ca3_decoder.copy(),
            "ca3_permutation": self.ca3.permutation.copy(),
            "ca3_state_completion_projection": self.ca3.state_completion_projection.copy(),
            "ca3_state_completion_bias": self.ca3.state_completion_bias.copy(),
            "ca3_state_completion_rate_weights": self.ca3.state_completion_weights["rate"].copy(),
            "ca3_state_completion_rate_covariance": self.ca3.state_completion_covariances["rate"].copy(),
            "ca3_state_completion_spiking_weights": self.ca3.state_completion_weights["spiking"].copy(),
            "ca3_state_completion_spiking_covariance": self.ca3.state_completion_covariances["spiking"].copy(),
            "homeostasis_counts": self.homeostasis.counts.copy(),
        }
        for name, value in self.ca1.weights.items():
            arrays[f"ca1_weight_{name}"] = value.copy()
            arrays[f"ca1_inverse_covariance_{name}"] = (
                self.ca1.inverse_covariances[name].copy()
            )
        metadata = {
            "config": self.config.to_dict(),
            "episode_count": self.episode_count,
            "acquisition_updates": self.acquisition_updates,
            "ca1_update_count": self.ca1.update_count,
            "ca1_head_update_counts": self.ca1.update_counts.copy(),
            "ca3_recurrence_enabled": self.ca3.recurrence_enabled,
            "ca3_state_completion_updates": self.ca3.state_completion_updates.copy(),
            "ca3_state_completion_examples": self.ca3.state_completion_examples.copy(),
            "ca3_state_completion_residuals": self.ca3.state_completion_residuals.copy(),
            "ca3_state_completion_rejections": self.ca3.state_completion_rejections.copy(),
            "ca3_information_gate_passed": self.ca3.information_gate_passed,
            "decision_rule": {
                "minimum_reliability": self.decision_rule.minimum_reliability,
                "minimum_support": self.decision_rule.minimum_support,
                "minimum_consistency": self.decision_rule.minimum_consistency,
                "maximum_ambiguity": self.decision_rule.maximum_ambiguity,
                "maximum_uncertainty": self.decision_rule.maximum_uncertainty,
            },
        }
        return {"metadata": metadata, "arrays": arrays}

    def load_state_dict(self, state: Mapping[str, object]) -> None:
        metadata = state["metadata"]
        arrays = state["arrays"]
        if metadata["config"] != self.config.to_dict():
            raise ValueError("serialized configuration does not match the model configuration")
        self.dg.weights[...] = arrays["dg_weights"]
        self.dg.usage[...] = arrays["dg_usage"]
        self.dg.homeostatic_bias[...] = arrays["dg_homeostatic_bias"]
        self.ca3.feedforward_weights[...] = arrays["ca3_feedforward"]
        self.ca3.decoder_weights[...] = arrays["ca3_decoder"]
        self.ca3.recurrent_weights[...] = arrays["ca3_recurrent"]
        self.ca3_decoder[...] = arrays["ca3_observation_decoder"]
        self.ca3.permutation = np.asarray(arrays["ca3_permutation"], dtype=np.int64).copy()
        self.ca3.state_completion_projection[...] = arrays[
            "ca3_state_completion_projection"
        ]
        self.ca3.state_completion_bias[...] = arrays["ca3_state_completion_bias"]
        for mode in ("rate", "spiking"):
            weights = np.asarray(
                arrays[f"ca3_state_completion_{mode}_weights"],
                dtype=np.float64,
            )
            covariance = np.asarray(
                arrays[f"ca3_state_completion_{mode}_covariance"],
                dtype=np.float64,
            )
            expected_features = self.ca3.state_completion_input_dim
            if weights.shape not in {
                (self.ca3.output_dim, 0),
                (self.ca3.output_dim, expected_features),
            }:
                raise ValueError(f"serialized {mode} completion weights have incompatible shape")
            if covariance.shape not in {
                (0, 0),
                (expected_features, expected_features),
            }:
                raise ValueError(f"serialized {mode} completion covariance has incompatible shape")
            if (weights.shape[1] == 0) != (covariance.size == 0):
                raise ValueError(f"serialized {mode} completion state is incomplete")
            self.ca3.state_completion_weights[mode] = weights.copy()
            self.ca3.state_completion_covariances[mode] = covariance.copy()
        for key in ("rate", "spiking"):
            self.ca3.state_completion_updates[key] = int(
                metadata.get("ca3_state_completion_updates", {}).get(key, 0)
            )
            self.ca3.state_completion_examples[key] = int(
                metadata.get("ca3_state_completion_examples", {}).get(key, 0)
            )
            self.ca3.state_completion_residuals[key] = float(
                metadata.get("ca3_state_completion_residuals", {}).get(key, 0.0)
            )
            self.ca3.state_completion_rejections[key] = int(
                metadata.get("ca3_state_completion_rejections", {}).get(key, 0)
            )
        self.homeostasis.counts[...] = arrays["homeostasis_counts"]
        for name in self.ca1.weights:
            self.ca1.weights[name][...] = arrays[f"ca1_weight_{name}"]
            self.ca1.inverse_covariances[name][...] = arrays[
                f"ca1_inverse_covariance_{name}"
            ]
            self.ca1.update_counts[name] = int(
                metadata.get("ca1_head_update_counts", {}).get(name, 0)
            )
        self.episode_count = int(metadata["episode_count"])
        self.acquisition_updates = int(metadata["acquisition_updates"])
        self.ca1.update_count = int(metadata["ca1_update_count"])
        self.ca3.information_gate_passed = bool(metadata["ca3_information_gate_passed"])
        self.ca3.recurrence_enabled = bool(metadata["ca3_recurrence_enabled"])
        decision_thresholds = metadata.get("decision_rule", {})
        if not isinstance(decision_thresholds, Mapping):
            raise ValueError("serialized decision thresholds must be a mapping")
        threshold_bounds = {
            "minimum_reliability": (0.0, 1.0),
            "minimum_support": (0.0, 1.0),
            "minimum_consistency": (0.0, 1.0),
            "maximum_ambiguity": (0.0, 1.0),
            "maximum_uncertainty": (0.0, float("inf")),
        }
        for name, value in decision_thresholds.items():
            if name not in {
                "minimum_reliability",
                "minimum_support",
                "minimum_consistency",
                "maximum_ambiguity",
                "maximum_uncertainty",
            }:
                raise ValueError(f"unknown serialized decision threshold: {name}")
            threshold = float(value)
            lower, upper = threshold_bounds[name]
            if not np.isfinite(threshold) or not lower <= threshold <= upper:
                raise ValueError(f"serialized decision threshold {name} is out of range")
            setattr(self.decision_rule, name, threshold)
        if self.ca3.recurrence_enabled and not self.ca3.information_gate_passed:
            raise ValueError("serialized CA3 recurrence state has not passed its feedforward gate")
