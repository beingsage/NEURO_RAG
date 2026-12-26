from __future__ import annotations

from dataclasses import dataclass
import math
from math import comb

import numpy as np

from neuro_rag_v3.observation.schema import MODALITIES, MultimodalObservation


@dataclass(frozen=True)
class CompatibilityPosterior:
    stored_probabilities: np.ndarray
    unstored_probability: float
    stored_log_mass: float
    unstored_log_density: float
    compatible_indices: tuple[int, ...]


class BayesianCompatibilityOracle:
    """Evaluation-only Bayes oracle for the benchmark's mixed query channel.

    Stored hypotheses are discrete: each observed modality and context has
    exactly round(rate * width) sign flips. Unstored hypotheses are continuous:
    benchmark novel observations are standard normal, while near duplicates
    are Gaussian perturbations of a uniformly selected stored observation.
    The posterior is computed with the mixed dominating measure (counting
    measure on stored corruption atoms plus Lebesgue measure for unstored
    observations); it is not an inference component of NEURO-RAG.
    """

    def __init__(
        self,
        observations: list[MultimodalObservation],
        payloads: np.ndarray,
        *,
        corruption_rate: float = 0.15,
        near_duplicate_sigma: float = 0.01,
        stored_prior: float = 0.5,
        near_duplicate_prior: float = 0.5,
    ) -> None:
        targets = np.asarray(payloads, dtype=np.float64)
        if (
            not observations
            or targets.ndim != 2
            or targets.shape[0] != len(observations)
            or not np.all(np.isfinite(targets))
            or not 0.0 <= corruption_rate < 0.5
            or near_duplicate_sigma <= 0.0
            or not 0.0 < stored_prior < 1.0
            or not 0.0 < near_duplicate_prior < 1.0
        ):
            raise ValueError("invalid observations, payloads, or oracle distribution")
        self.observations = observations
        self.payloads = targets.copy()
        self.corruption_rate = float(corruption_rate)
        self.near_duplicate_sigma = float(near_duplicate_sigma)
        self.stored_prior = float(stored_prior)
        self.near_duplicate_prior = float(near_duplicate_prior)

    def posterior(
        self,
        query: MultimodalObservation,
        *,
        channel: str = "fixed_count",
    ) -> CompatibilityPosterior:
        if channel not in {"fixed_count", "exact"}:
            raise ValueError("channel must be fixed_count or exact")
        compatible = (
            tuple(
                index
                for index, stored in enumerate(self.observations)
                if _fixed_count_compatible(query, stored, self.corruption_rate)
            )
            if channel == "fixed_count"
            else _exact_compatible_indices(query, self.observations)
        )
        count = len(self.observations)
        stored = np.zeros(count, dtype=np.float64)
        flip_log_probability = 0.0
        if channel == "fixed_count":
            for value in (*query.values.values(), query.context):
                if value is None:
                    continue
                flips = int(round(self.corruption_rate * value.size))
                flip_log_probability -= math.log(comb(value.size, flips))
        if compatible:
            stored[list(compatible)] = 1.0 / len(compatible)
            # Under the mixed measure, stored corruption atoms have zero
            # probability under either continuous unstored generator.
            log_mass = (
                math.log(self.stored_prior)
                - math.log(count)
                + flip_log_probability
            )
            return CompatibilityPosterior(
                stored,
                0.0,
                log_mass,
                -math.inf,
                compatible,
            )
        log_density = self._unstored_log_density(query)
        return CompatibilityPosterior(
            stored,
            1.0,
            -math.inf,
            log_density,
            (),
        )

    def _unstored_log_density(self, query: MultimodalObservation) -> float:
        """Density of the benchmark's 50:50 novel/near-duplicate mixture."""
        novel_terms: list[float] = []
        near_terms: list[float] = []
        for stored in self.observations:
            if not _context_compatible_exact(query, stored):
                continue
            novel_terms.append(_standard_normal_log_density(query))
            near_terms.append(
                _gaussian_perturbation_log_density(
                    query,
                    stored,
                    self.near_duplicate_sigma,
                )
            )
        if not novel_terms:
            return -math.inf
        return _logaddexp(
            math.log1p(-self.near_duplicate_prior) + _logmeanexp(novel_terms),
            math.log(self.near_duplicate_prior) + _logmeanexp(near_terms),
        )

    def expected_payload_nre(self, posterior: CompatibilityPosterior) -> float | None:
        """Bayes minimum squared-error payload risk, normalized like benchmark NRE."""
        indices = np.flatnonzero(posterior.stored_probabilities > 0.0)
        if not indices.size:
            return None
        probabilities = posterior.stored_probabilities[indices]
        mean_payload = probabilities @ self.payloads[indices]
        errors = np.sum((self.payloads[indices] - mean_payload) ** 2, axis=1)
        expected_squared_error = float(probabilities @ errors)
        payload_energy = float(
            probabilities @ np.sum(self.payloads[indices] ** 2, axis=1)
        )
        return math.sqrt(expected_squared_error / max(payload_energy, 1e-24))

    def risk_coverage(
        self,
        positive_queries: list[tuple[MultimodalObservation, int]],
        negative_cohorts: dict[str, list[MultimodalObservation]],
    ) -> dict[str, object]:
        """Return the complete posterior-threshold frontier, not a tuned point."""
        positive_posteriors = [self.posterior(query) for query, _ in positive_queries]
        scores = [
            float(np.max(posterior.stored_probabilities, initial=0.0))
            for posterior in positive_posteriors
        ]
        thresholds = sorted({0.0, 1.0, *scores})
        points = []
        for threshold in thresholds:
            accepted = [score >= threshold and score > 0.0 for score in scores]
            selected = [
                (query, index, posterior)
                for (query, index), posterior, keep in zip(
                    positive_queries, positive_posteriors, accepted
                )
                if keep
            ]
            payload_errors = [
                _normalized_error(
                    self.payloads[index],
                    posterior.stored_probabilities @ self.payloads,
                )
                for _query, index, posterior in selected
            ]
            far = {}
            for cohort, queries in negative_cohorts.items():
                far[cohort] = float(np.mean([
                    np.max(self.posterior(query).stored_probabilities, initial=0.0)
                    >= threshold
                    and np.max(self.posterior(query).stored_probabilities, initial=0.0) > 0.0
                    for query in queries
                ])) if queries else 0.0
            points.append({
                "posterior_threshold": threshold,
                "identifying_coverage": (
                    float(np.mean(accepted)) if accepted else 0.0
                ),
                "accepted_payload_nre": (
                    float(np.mean(payload_errors)) if payload_errors else None
                ),
                "false_acceptance_by_cohort": far,
                "accepted_queries": len(selected),
            })
        return {
            "frontier": points,
            "ambiguous_rejection_rate_at_tie_boundary": self.ambiguous_rejection_rate(0.5),
            "stored_hypothesis_prior": self.stored_prior,
            "unstored_hypothesis_prior": 1.0 - self.stored_prior,
            "stored_and_unstored_supports_are_mutually_singular_for_this_generator": True,
            "minimum_expected_payload_nre_positive": (
                float(np.mean([
                    _normalized_error(
                        self.payloads[index],
                        posterior.stored_probabilities @ self.payloads,
                    )
                    for (_query, index), posterior in zip(
                        positive_queries, positive_posteriors
                    )
                ]))
                if positive_queries
                else None
            ),
        }

    def ambiguous_rejection_rate(self, threshold: float) -> float:
        queries = [
            _masked_ambiguous_query(observation)
            for observation in self.observations
        ]
        ambiguous = [
            query for query in queries
            if len(_exact_compatible_indices(query, self.observations)) > 1
        ]
        if not ambiguous:
            return 0.0
        return float(np.mean([
            1.0 / len(_exact_compatible_indices(query, self.observations))
            <= threshold
            for query in ambiguous
        ]))


def _masked_ambiguous_query(
    observation: MultimodalObservation,
) -> MultimodalObservation:
    return MultimodalObservation(
        {"sql": observation.values["sql"], "graph": observation.values["graph"], "text": None},
    )


def _fixed_count_compatible(
    query: MultimodalObservation,
    stored: MultimodalObservation,
    rate: float,
) -> bool:
    for modality in MODALITIES:
        observed = query.values[modality]
        reference = stored.values[modality]
        if observed is None:
            continue
        if reference is None or not _group_compatible(observed, reference, rate):
            return False
    if query.context is not None:
        if stored.context is None or not _group_compatible(
            query.context,
            stored.context,
            rate,
        ):
            return False
    return True


def _group_compatible(observed: np.ndarray, reference: np.ndarray, rate: float) -> bool:
    if observed.shape != reference.shape:
        return False
    flips = int(round(rate * reference.size))
    return bool(
        np.all((observed == reference) | (observed == -reference))
        and np.count_nonzero(observed != reference) == flips
    )


def _context_compatible_exact(
    query: MultimodalObservation,
    reference: MultimodalObservation,
) -> bool:
    if query.context is None:
        return True
    return reference.context is not None and np.array_equal(query.context, reference.context)


def _exact_compatible_indices(
    query: MultimodalObservation,
    references: list[MultimodalObservation],
) -> tuple[int, ...]:
    return tuple(
        index
        for index, reference in enumerate(references)
        if all(
            query.values[modality] is None
            or (
                reference.values[modality] is not None
                and np.array_equal(
                    query.values[modality],
                    reference.values[modality],
                )
            )
            for modality in MODALITIES
        )
        and _context_compatible_exact(query, reference)
    )


def _standard_normal_log_density(query: MultimodalObservation) -> float:
    terms = [
        _normal_log_density(value, 0.0, 1.0)
        for value in (*query.values.values(),)
        if value is not None
    ]
    return float(sum(terms))


def _gaussian_perturbation_log_density(
    query: MultimodalObservation,
    reference: MultimodalObservation,
    sigma: float,
) -> float:
    terms = []
    for modality in MODALITIES:
        observed = query.values[modality]
        source = reference.values[modality]
        if observed is not None:
            if source is None or source.shape != observed.shape:
                return -math.inf
            terms.append(_normal_log_density(observed - source, 0.0, sigma))
    return float(sum(terms))


def _normal_log_density(value: np.ndarray, mean: float, sigma: float) -> float:
    x = np.asarray(value, dtype=np.float64)
    return float(
        -0.5 * x.size * math.log(2.0 * math.pi * sigma * sigma)
        -0.5 * np.sum(((x - mean) / sigma) ** 2)
    )


def _logaddexp(left: float, right: float) -> float:
    maximum = max(left, right)
    if not math.isfinite(maximum):
        return maximum
    return maximum + math.log(math.exp(left - maximum) + math.exp(right - maximum))


def _logmeanexp(values: list[float]) -> float:
    if not values:
        return -math.inf
    maximum = max(values)
    if not math.isfinite(maximum):
        return maximum
    return maximum + math.log(sum(math.exp(value - maximum) for value in values) / len(values))


def _normalized_error(target: np.ndarray, prediction: np.ndarray) -> float:
    denominator = max(float(np.sqrt(np.mean(target * target))), 1e-12)
    return float(np.sqrt(np.mean((prediction - target) ** 2)) / denominator)
