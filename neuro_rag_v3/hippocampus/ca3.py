from __future__ import annotations

import numpy as np
import math

from neuro_rag_v3.neural.inhibition import k_winners


class CA3Associator:
    """Feedforward reference plus residual-acquired, evidence-space completion."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        sparsity: float,
        seed: int = 0,
        recurrent_spectral_limit: float = 0.95,
        state_completion_regularization: float = 1e-3,
        state_completion_method: str = "linear",
        state_completion_feature_scale: float = 2.0,
        evidence_dim: int = 0,
    ) -> None:
        if output_dim < input_dim:
            raise ValueError("CA3 output_dim must be >= input_dim for an information-preserving map")
        if state_completion_regularization <= 0.0:
            raise ValueError("state completion regularization must be positive")
        if state_completion_feature_scale <= 0.0:
            raise ValueError("state completion feature scale must be positive")
        if state_completion_method not in {
            "linear",
            "random_features",
            "sparse_competitive",
            "precompetition_dg",
            "ec_mask_aware",
        }:
            raise ValueError("unsupported CA3 state completion method")
        if evidence_dim < 1 and state_completion_method == "ec_mask_aware":
            raise ValueError("EC-mask-aware completion requires a positive evidence_dim")
        rng = np.random.default_rng(seed)
        # A learned permutation is a sparse 1-to-1 synaptic projection: exactly
        # invertible before competitive recurrent dynamics.
        self.permutation = rng.permutation(output_dim)[:input_dim]
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.k = max(1, int(round(output_dim * sparsity)))
        self.state_completion_method = state_completion_method
        self.state_completion_feature_scale = float(state_completion_feature_scale)
        rng_features = np.random.default_rng(seed + 7919)
        self.state_completion_hidden_dim = 4 * output_dim
        if state_completion_method in {"linear", "precompetition_dg", "ec_mask_aware"}:
            self.state_completion_projection = np.empty((0, output_dim), dtype=np.float64)
            self.state_completion_bias = np.empty(0, dtype=np.float64)
        else:
            self.state_completion_projection = rng_features.normal(
                scale=self.state_completion_feature_scale,
                size=(self.state_completion_hidden_dim, output_dim),
            )
            self.state_completion_bias = rng_features.uniform(
                -np.pi,
                np.pi,
                size=self.state_completion_hidden_dim,
            )
        completion_input_dim = {
            "linear": output_dim,
            "random_features": output_dim + 2 * self.state_completion_hidden_dim,
            "sparse_competitive": output_dim + self.state_completion_hidden_dim,
            "precompetition_dg": output_dim,
            "ec_mask_aware": evidence_dim,
        }[state_completion_method]
        self.state_completion_input_dim = completion_input_dim
        self.feedforward_weights = np.zeros((output_dim, input_dim), dtype=np.float64)
        self.decoder_weights = np.zeros((input_dim, output_dim), dtype=np.float64)
        self.recurrent_weights = np.zeros((output_dim, output_dim), dtype=np.float64)
        self.state_completion_weights = {
            "rate": np.empty((output_dim, 0), dtype=np.float64),
            "spiking": np.empty((output_dim, 0), dtype=np.float64),
        }
        self.state_completion_covariances = {
            "rate": np.empty((0, 0), dtype=np.float64),
            "spiking": np.empty((0, 0), dtype=np.float64),
        }
        self.state_completion_regularization = float(state_completion_regularization)
        self.state_completion_updates = {"rate": 0, "spiking": 0}
        self.state_completion_examples = {"rate": 0, "spiking": 0}
        self.state_completion_residuals = {"rate": 0.0, "spiking": 0.0}
        self.state_completion_rejections = {"rate": 0, "spiking": 0}
        self.recurrence_enabled = False
        self.information_gate_passed = False
        self.sparsity = float(sparsity)
        self.recurrent_spectral_limit = float(recurrent_spectral_limit)
        self.recurrent_update_count = 0
        self.last_completion = {
            "initial_energy": 0.0,
            "final_energy": 0.0,
            "iterations": 0,
            "fixed_point_residual": 0.0,
        }

    def fit_feedforward(self, inputs: np.ndarray, targets: np.ndarray) -> None:
        """Learn a least-squares feedforward map and inverse from calibration views."""
        x = np.asarray(inputs, dtype=np.float64)
        y = np.asarray(targets, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != self.input_dim or y.shape != (len(x), self.output_dim):
            raise ValueError("feedforward calibration arrays have incompatible shapes")
        if len(x) < self.input_dim or np.linalg.matrix_rank(x) < self.input_dim:
            raise ValueError("feedforward calibration must span every DG input dimension")
        self.feedforward_weights[...] = np.linalg.lstsq(x, y, rcond=None)[0].T
        self.decoder_weights[...] = np.linalg.lstsq(y, x, rcond=None)[0].T

    def feedforward(self, dg_code: np.ndarray) -> np.ndarray:
        x = np.asarray(dg_code, dtype=np.float64).reshape(-1)
        if x.size != self.input_dim:
            raise ValueError("DG code dimension mismatch")
        return self.feedforward_weights @ x

    def acquire_state_completion(
        self,
        cue: np.ndarray,
        canonical: np.ndarray,
        *,
        mode: str,
        evidence: np.ndarray | None = None,
    ) -> bool:
        """Learn a sequential RLS residual from each cue to its canonical state."""
        if mode not in self.state_completion_weights:
            raise ValueError("mode must be rate or spiking")
        x = np.asarray(cue, dtype=np.float64).reshape(-1)
        y = np.asarray(canonical, dtype=np.float64).reshape(-1)
        if (
            x.size != self.output_dim
            or y.size != self.output_dim
            or not np.all(np.isfinite(x))
            or not np.all(np.isfinite(y))
        ):
            raise ValueError("completion cue and canonical state must be finite CA3 vectors")
        residual_target = y - x
        self._ensure_state_completion_mode(mode)
        x = self._state_completion_features(x, evidence=evidence)
        p = self.state_completion_covariances[mode]
        w = self.state_completion_weights[mode]
        projected = p @ x
        denominator = 1.0 + float(x @ projected)
        prediction_residual = residual_target - w @ x
        relative_residual = float(
            np.linalg.norm(prediction_residual)
            / max(np.linalg.norm(residual_target), 1.0)
        )
        if (
            self.state_completion_examples[mode] > 0
            and denominator - 1.0 < 0.01
            and relative_residual > 0.25
        ):
            self.state_completion_rejections[mode] += 1
            return False
        gain = projected / denominator
        w += np.outer(prediction_residual, gain)
        p -= np.outer(gain, projected)
        p[:] = 0.5 * (p + p.T)
        self.state_completion_updates[mode] += 1
        self.state_completion_examples[mode] += 1
        self.state_completion_residuals[mode] += float(
            prediction_residual @ prediction_residual
        )
        return True

    def complete_state(
        self,
        cue: np.ndarray,
        *,
        mode: str = "rate",
        evidence: np.ndarray | None = None,
    ) -> np.ndarray:
        """Map a partial/corrupted cue into the learned CA3 state space."""
        if mode not in self.state_completion_weights:
            raise ValueError("mode must be rate or spiking")
        x = np.asarray(cue, dtype=np.float64).reshape(-1)
        if x.size != self.output_dim or not np.all(np.isfinite(x)):
            raise ValueError("CA3 completion cue must be a finite state-sized vector")
        if not self.state_completion_examples[mode]:
            return x.copy()
        return x + self.state_completion_weights[mode] @ self._state_completion_features(
            x, evidence=evidence
        )

    def state_completion_uncertainty(
        self,
        cue: np.ndarray,
        *,
        mode: str = "rate",
        evidence: np.ndarray | None = None,
    ) -> float:
        if mode not in self.state_completion_covariances:
            raise ValueError("mode must be rate or spiking")
        x = np.asarray(cue, dtype=np.float64).reshape(-1)
        if x.size != self.output_dim or not np.all(np.isfinite(x)):
            raise ValueError("CA3 completion cue must be a finite state-sized vector")
        p = self.state_completion_covariances[mode]
        if p.size == 0:
            return 0.0
        x = self._state_completion_features(x, evidence=evidence)
        return max(0.0, float(x @ p @ x))

    def _ensure_state_completion_mode(self, mode: str) -> None:
        if self.state_completion_covariances[mode].size == 0:
            self.state_completion_weights[mode] = np.zeros(
                (self.output_dim, self.state_completion_input_dim),
                dtype=np.float64,
            )
            self.state_completion_covariances[mode] = (
                np.eye(self.state_completion_input_dim, dtype=np.float64)
                / self.state_completion_regularization
            )

    def _state_completion_features(
        self,
        cue: np.ndarray,
        *,
        evidence: np.ndarray | None = None,
    ) -> np.ndarray:
        x = np.asarray(cue, dtype=np.float64).reshape(-1)
        if x.size != self.output_dim or not np.all(np.isfinite(x)):
            raise ValueError("CA3 completion cue must be a finite state-sized vector")
        if self.state_completion_method == "linear":
            return x
        if self.state_completion_method == "precompetition_dg":
            return x
        if self.state_completion_method == "ec_mask_aware":
            features = np.asarray(evidence, dtype=np.float64).reshape(-1)
            if (
                evidence is None
                or features.size != self.state_completion_input_dim
                or not np.all(np.isfinite(features))
            ):
                raise ValueError("EC-mask-aware completion requires finite typed EC evidence")
            return features
        drive = self.state_completion_projection @ x + self.state_completion_bias
        if self.state_completion_method == "random_features":
            scale = np.sqrt(1.0 / self.state_completion_hidden_dim)
            return np.concatenate((x, scale * np.cos(drive), scale * np.sin(drive)))
        sparse = np.maximum(drive, 0.0)
        winners = k_winners(sparse, min(self.k, sparse.size))
        sparse[~winners] = 0.0
        norm = float(np.linalg.norm(sparse))
        if norm:
            sparse /= norm
        return np.concatenate((x, sparse))

    @property
    def state_completion_persistent_bytes(self) -> int:
        return int(
            sum(value.nbytes for value in self.state_completion_weights.values())
            + sum(value.nbytes for value in self.state_completion_covariances.values())
            + self.state_completion_projection.nbytes
            + self.state_completion_bias.nbytes
        )

    @property
    def state_completion_inference_bytes(self) -> int:
        return int(
            sum(value.nbytes for value in self.state_completion_weights.values())
            + self.state_completion_projection.nbytes
            + self.state_completion_bias.nbytes
        )

    def decode_feedforward(self, ca3_state: np.ndarray) -> np.ndarray:
        state = np.asarray(ca3_state, dtype=np.float64).reshape(-1)
        if state.size != self.output_dim:
            raise ValueError("CA3 state dimension mismatch")
        return self.decoder_weights @ state

    def validate_feedforward(self, samples: np.ndarray, tolerance: float = 1e-10) -> dict[str, float | bool]:
        matrix = np.asarray(samples, dtype=np.float64)
        if matrix.ndim != 2 or matrix.shape[1] != self.input_dim:
            raise ValueError("samples must have shape [n, input_dim]")
        reconstructed = np.stack([self.decode_feedforward(self.feedforward(row)) for row in matrix])
        error = float(np.linalg.norm(reconstructed - matrix) / max(np.linalg.norm(matrix), 1e-12))
        passed = bool(error <= tolerance)
        self.information_gate_passed = passed
        return {"relative_error": error, "passed": passed}

    def enable_recurrence(self) -> None:
        if not self.information_gate_passed:
            raise RuntimeError("CA3 recurrence is gated until feedforward information preservation passes")
        self.recurrence_enabled = True

    def store(
        self,
        ca3_state: np.ndarray,
        *,
        acquisition: str = "residual",
        learning_rate: float = 1.0,
        epsilon: float = 1e-12,
    ) -> None:
        z = np.asarray(ca3_state, dtype=np.float64).reshape(-1)
        if z.size != self.output_dim or not np.all(np.isfinite(z)):
            raise ValueError("CA3 state dimension mismatch")
        if acquisition not in {"residual", "hebbian"}:
            raise ValueError("acquisition must be residual or hebbian")
        if learning_rate <= 0.0 or epsilon <= 0.0:
            raise ValueError("learning_rate and epsilon must be positive")
        if float(z @ z) <= epsilon:
            return
        if acquisition == "residual":
            residual = z - self.recurrent_weights @ z
            update = np.outer(residual, z) / (epsilon + float(z @ z))
        else:
            update = np.outer(z, z) / (epsilon + float(z @ z))
        self.recurrent_weights += learning_rate * update
        self.recurrent_weights = 0.5 * (
            self.recurrent_weights + self.recurrent_weights.T
        )
        np.fill_diagonal(self.recurrent_weights, 0.0)
        largest = float(np.max(np.abs(np.linalg.eigvalsh(self.recurrent_weights))))
        if largest > self.recurrent_spectral_limit:
            self.recurrent_weights *= self.recurrent_spectral_limit / largest
        self.recurrent_update_count += 1

    def complete(
        self,
        cue: np.ndarray,
        observed_features: np.ndarray,
        observation_mask: np.ndarray,
        reliability: np.ndarray,
        decoder: np.ndarray,
        *,
        evidence_weight: float = 4.0,
        observation_noise_variance: float = 1.0,
        sign_flip_probability: float = 0.0,
        corruption_likelihood: str = "independent",
        evidence_groups: np.ndarray | None = None,
        sparsity_weight: float = 0.01,
        steps: int = 8,
        tolerance: float = 1e-7,
        max_norm: float | None = None,
        enabled: bool | None = None,
    ) -> np.ndarray:
        initial = np.asarray(cue, dtype=np.float64).reshape(-1)
        target = np.asarray(observed_features, dtype=np.float64).reshape(-1)
        mask = np.asarray(observation_mask, dtype=bool).reshape(-1)
        trust = np.asarray(reliability, dtype=np.float64).reshape(-1)
        decoder_matrix = np.asarray(decoder, dtype=np.float64)
        if initial.size != self.output_dim or decoder_matrix.shape != (target.size, self.output_dim):
            raise ValueError("cue or observation decoder has an incompatible shape")
        if mask.size != target.size or trust.size != target.size:
            raise ValueError("observation mask and reliability must match observed features")
        if (
            np.any((trust < 0.0) | (trust > 1.0))
            or not np.all(np.isfinite(target))
            or not np.isfinite(observation_noise_variance)
            or observation_noise_variance <= 0.0
            or not 0.0 <= sign_flip_probability < 0.5
            or corruption_likelihood not in {"independent", "fixed_count"}
        ):
            raise ValueError("invalid reliability or observation-noise model parameter")
        recurrence_active = self.recurrence_enabled if enabled is None else enabled
        if recurrence_active and not self.information_gate_passed:
            raise RuntimeError("CA3 recurrence requires a passed feedforward information gate")
        if not recurrence_active:
            return initial.copy()
        state = initial.copy()
        symmetric_weights = 0.5 * (self.recurrent_weights + self.recurrent_weights.T)
        evidence_weights = mask.astype(np.float64) * trust
        radius = float(max_norm if max_norm is not None else max(np.linalg.norm(initial), 1.0))
        if radius <= 0.0 or steps < 0:
            raise ValueError("max_norm must be positive and steps nonnegative")
        step_size = min(
            0.2,
            1.0
            / (
                1.0
                + float(np.linalg.norm(symmetric_weights, ord=2))
                + evidence_weight
                / observation_noise_variance
                * float(np.linalg.norm(decoder_matrix.T @ (evidence_weights[:, None] * decoder_matrix), ord=2))
            ),
        )
        energy = self.energy(
            state,
            target,
            mask,
            trust,
            decoder_matrix,
            evidence_weight,
            sparsity_weight,
            observation_noise_variance=observation_noise_variance,
            sign_flip_probability=sign_flip_probability,
            corruption_likelihood=corruption_likelihood,
            evidence_groups=evidence_groups,
        )
        initial_energy = energy
        completed_steps = 0
        for _ in range(steps):
            prediction = decoder_matrix @ state
            _evidence_energy, evidence_gradient = self._evidence_loss_and_gradient(
                prediction,
                target,
                mask,
                trust,
                observation_noise_variance,
                sign_flip_probability,
                corruption_likelihood,
                evidence_groups,
            )
            gradient = -symmetric_weights @ state + evidence_weight * (
                decoder_matrix.T @ evidence_gradient
            )
            local_step = step_size
            accepted = False
            for _backtrack in range(16):
                proposal = np.maximum(state - local_step * gradient - local_step * sparsity_weight, 0.0)
                proposal[~k_winners(proposal, min(self.k, proposal.size))] = 0.0
                norm = float(np.linalg.norm(proposal))
                if norm > radius:
                    proposal *= radius / norm
                proposal_energy = self.energy(
                    proposal,
                    target,
                    mask,
                    trust,
                    decoder_matrix,
                    evidence_weight,
                    sparsity_weight,
                    observation_noise_variance=observation_noise_variance,
                    sign_flip_probability=sign_flip_probability,
                    corruption_likelihood=corruption_likelihood,
                    evidence_groups=evidence_groups,
                )
                if proposal_energy <= energy + tolerance:
                    accepted = True
                    break
                local_step *= 0.5
            if not accepted:
                break
            change = float(np.linalg.norm(proposal - state))
            state = proposal
            energy = proposal_energy
            completed_steps += 1
            if change <= tolerance:
                break
        _evidence_energy, evidence_gradient = self._evidence_loss_and_gradient(
            decoder_matrix @ state,
            target,
            mask,
            trust,
            observation_noise_variance,
            sign_flip_probability,
            corruption_likelihood,
            evidence_groups,
        )
        gradient_residual = (
            -symmetric_weights @ state
            + evidence_weight * (decoder_matrix.T @ evidence_gradient)
            + sparsity_weight
        )
        self.last_completion = {
            "initial_energy": float(initial_energy),
            "final_energy": float(energy),
            "iterations": completed_steps,
            "fixed_point_residual": float(np.linalg.norm(gradient_residual)),
        }
        return state

    def energy(
        self,
        state: np.ndarray,
        observed_features: np.ndarray,
        mask: np.ndarray,
        reliability: np.ndarray,
        decoder: np.ndarray,
        evidence_weight: float,
        beta: float,
        *,
        observation_noise_variance: float = 1.0,
        sign_flip_probability: float = 0.0,
        corruption_likelihood: str = "independent",
        evidence_groups: np.ndarray | None = None,
    ) -> float:
        z = np.asarray(state, dtype=np.float64).reshape(-1)
        q = np.asarray(observed_features, dtype=np.float64).reshape(-1)
        observed = np.asarray(mask, dtype=bool).reshape(-1)
        trust = np.asarray(reliability, dtype=np.float64).reshape(-1)
        decoder_matrix = np.asarray(decoder, dtype=np.float64)
        if (
            z.size != self.output_dim
            or decoder_matrix.shape != (q.size, z.size)
            or observed.size != q.size
            or trust.size != q.size
        ):
            raise ValueError("energy inputs have incompatible dimensions")
        memory_energy = -0.5 * float(z @ (0.5 * (self.recurrent_weights + self.recurrent_weights.T)) @ z)
        residual = decoder_matrix @ z - q
        if (
            not np.isfinite(observation_noise_variance)
            or observation_noise_variance <= 0.0
            or not 0.0 <= sign_flip_probability < 0.5
            or corruption_likelihood not in {"independent", "fixed_count"}
        ):
            raise ValueError("invalid observation-noise model parameter")
        evidence_energy, _gradient = self._evidence_loss_and_gradient(
            decoder_matrix @ z,
            q,
            observed,
            trust,
            observation_noise_variance,
            sign_flip_probability,
            corruption_likelihood,
            evidence_groups,
        )
        sparsity_energy = float(np.sum(np.abs(z)))
        return memory_energy + evidence_weight * evidence_energy + beta * sparsity_energy

    @staticmethod
    def _evidence_loss_and_gradient(
        prediction: np.ndarray,
        target: np.ndarray,
        mask: np.ndarray,
        reliability: np.ndarray,
        noise_variance: float,
        sign_flip_probability: float,
        corruption_likelihood: str = "independent",
        evidence_groups: np.ndarray | None = None,
    ) -> tuple[float, np.ndarray]:
        """Gaussian evidence loss for independent or fixed-count sign flips."""
        predicted = np.asarray(prediction, dtype=np.float64)
        observed_values = np.asarray(target, dtype=np.float64)
        mask_values = np.asarray(mask, dtype=bool)
        trust = mask_values.astype(np.float64) * np.asarray(reliability, dtype=np.float64)
        if corruption_likelihood == "fixed_count" and sign_flip_probability > 0.0:
            groups = (
                np.zeros(predicted.size, dtype=np.int64)
                if evidence_groups is None
                else np.asarray(evidence_groups, dtype=np.int64).reshape(-1)
            )
            if groups.size != predicted.size:
                raise ValueError("evidence_groups must match the evidence feature dimension")
            loss = 0.0
            derivative = np.zeros_like(predicted)
            for group in np.unique(groups[mask_values]):
                indices = np.flatnonzero(mask_values & (groups == group))
                if not indices.size:
                    continue
                mu = predicted[indices]
                q = observed_values[indices]
                variance = noise_variance
                clean = -0.5 * (mu - q) ** 2 / variance
                flipped = -0.5 * (mu + q) ** 2 / variance
                log_odds = flipped - clean
                count = int(round(sign_flip_probability * indices.size))
                count = min(count, indices.size)
                log_partition, inclusion = CA3Associator._fixed_count_partition(
                    log_odds, count
                )
                log_choose = (
                    math.lgamma(indices.size + 1)
                    - math.lgamma(count + 1)
                    - math.lgamma(indices.size - count + 1)
                )
                group_loss = -float(np.sum(clean)) - log_partition + log_choose
                loss += float(np.mean(trust[indices]) * group_loss)
                derivative[indices] = (
                    mu - (1.0 - 2.0 * inclusion) * q
                ) / variance
            return loss, trust * derivative
        clean_residual = predicted - observed_values
        clean_log_likelihood = (
            -0.5 * clean_residual**2 / noise_variance
            + np.log1p(-sign_flip_probability)
        )
        if sign_flip_probability == 0.0:
            loss = 0.5 * clean_residual**2 / noise_variance
            derivative = clean_residual / noise_variance
        else:
            flipped_residual = np.asarray(prediction) + np.asarray(target)
            flipped_log_likelihood = (
                -0.5 * flipped_residual**2 / noise_variance
                + np.log(sign_flip_probability)
            )
            total_log_likelihood = np.logaddexp(
                clean_log_likelihood, flipped_log_likelihood
            )
            clean_probability = np.exp(clean_log_likelihood - total_log_likelihood)
            flipped_probability = np.exp(flipped_log_likelihood - total_log_likelihood)
            loss = -total_log_likelihood
            derivative = (
                clean_probability * clean_residual
                + flipped_probability * flipped_residual
            ) / noise_variance
        weighted_gradient = trust * derivative
        return float(np.sum(trust * loss)), weighted_gradient

    @staticmethod
    def _fixed_count_partition(
        log_odds: np.ndarray,
        count: int,
    ) -> tuple[float, np.ndarray]:
        """Log partition and per-feature inclusion probabilities for exactly k flips."""
        values = np.asarray(log_odds, dtype=np.float64).reshape(-1)
        width = values.size
        if count == 0:
            return 0.0, np.zeros(width, dtype=np.float64)
        if count == width:
            return float(np.sum(values)), np.ones(width, dtype=np.float64)
        prefix = np.full((width + 1, count + 1), -np.inf, dtype=np.float64)
        suffix = np.full((width + 1, count + 1), -np.inf, dtype=np.float64)
        prefix[0, 0] = suffix[width, 0] = 0.0
        for index in range(width):
            prefix[index + 1, 0] = 0.0
            suffix[width - index - 1, 0] = 0.0
            for selected in range(1, count + 1):
                prefix[index + 1, selected] = np.logaddexp(
                    prefix[index, selected],
                    values[index] + prefix[index, selected - 1],
                )
                right_index = width - index - 1
                suffix[right_index, selected] = np.logaddexp(
                    suffix[right_index + 1, selected],
                    values[right_index] + suffix[right_index + 1, selected - 1],
                )
        log_partition = float(prefix[width, count])
        inclusion = np.zeros(width, dtype=np.float64)
        for index in range(width):
            terms = [
                prefix[index, left] + suffix[index + 1, count - 1 - left]
                for left in range(count)
                if left <= index and count - 1 - left <= width - index - 1
            ]
            if terms:
                max_term = max(terms)
                log_excluding = max_term + float(
                    np.log(np.sum(np.exp(np.asarray(terms) - max_term)))
                )
                inclusion[index] = np.exp(
                    values[index] + log_excluding - log_partition
                )
        return log_partition, np.clip(inclusion, 0.0, 1.0)

    def competing_attractor_consistency(
        self,
        cue: np.ndarray,
        observed_features: np.ndarray,
        observation_mask: np.ndarray,
        reliability: np.ndarray,
        decoder: np.ndarray,
        *,
        repeats: int = 4,
        observation_noise_variance: float = 1.0,
        sign_flip_probability: float = 0.0,
        corruption_likelihood: str = "independent",
        evidence_groups: np.ndarray | None = None,
    ) -> float:
        initial = np.asarray(cue, dtype=np.float64).reshape(-1)
        if not self.recurrence_enabled or repeats < 2:
            return 1.0
        rng = np.random.default_rng(92513 + self.recurrent_update_count)
        completed = [self.complete(
            initial,
            observed_features,
            observation_mask,
            reliability,
            decoder,
            steps=12,
            observation_noise_variance=observation_noise_variance,
            sign_flip_probability=sign_flip_probability,
            corruption_likelihood=corruption_likelihood,
            evidence_groups=evidence_groups,
        )]
        for _ in range(repeats - 1):
            perturbation = rng.normal(scale=0.05, size=initial.size)
            start = np.maximum(initial + perturbation, 0.0)
            completed.append(self.complete(
                start,
                observed_features,
                observation_mask,
                reliability,
                decoder,
                steps=12,
                observation_noise_variance=observation_noise_variance,
                sign_flip_probability=sign_flip_probability,
                corruption_likelihood=corruption_likelihood,
                evidence_groups=evidence_groups,
            ))
        states = np.stack(completed)
        mean = states.mean(axis=0)
        spread = float(np.mean(np.linalg.norm(states - mean[None, :], axis=1)))
        return float(np.exp(-spread / max(float(np.linalg.norm(mean)), 1e-12)))
