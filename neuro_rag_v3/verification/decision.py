from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Iterable

import numpy as np


class RecallDecision(str, Enum):
    RECALL = "RECALL"
    REQUEST_ADDITIONAL_CUE = "REQUEST_ADDITIONAL_CUE"
    ABSTAIN = "ABSTAIN"


@dataclass(frozen=True)
class Decision:
    value: RecallDecision
    observation_reliability: float
    association_support: float
    ambiguity: float
    evidence_consistency: float
    reconstruction_uncertainty: float


class DecisionRule:
    def __init__(
        self,
        *,
        minimum_reliability: float = 0.5,
        minimum_support: float = 0.15,
        minimum_consistency: float = 0.5,
        maximum_ambiguity: float = 0.8,
        maximum_uncertainty: float = 1.0,
    ) -> None:
        self.minimum_reliability = minimum_reliability
        self.minimum_support = minimum_support
        self.minimum_consistency = minimum_consistency
        self.maximum_ambiguity = maximum_ambiguity
        self.maximum_uncertainty = maximum_uncertainty

    def decide(
        self,
        *,
        observation_reliability: float,
        association_support: float,
        ambiguity: float,
        evidence_consistency: float,
        reconstruction_uncertainty: float,
    ) -> Decision:
        values = (observation_reliability, association_support, ambiguity, evidence_consistency, reconstruction_uncertainty)
        if not all(np.isfinite(value) for value in values):
            raise ValueError("decision signals must be finite")
        if observation_reliability < self.minimum_reliability:
            decision = RecallDecision.ABSTAIN
        elif evidence_consistency < self.minimum_consistency:
            decision = RecallDecision.ABSTAIN
        elif association_support < self.minimum_support:
            decision = RecallDecision.ABSTAIN
        elif reconstruction_uncertainty > self.maximum_uncertainty:
            decision = RecallDecision.ABSTAIN
        elif ambiguity > self.maximum_ambiguity:
            decision = RecallDecision.REQUEST_ADDITIONAL_CUE
        else:
            decision = RecallDecision.RECALL
        return Decision(decision, *values)

    def calibrate(
        self,
        identifying: Iterable[tuple[float, float, float]],
        negatives: Iterable[tuple[float, float, float]],
        *,
        false_acceptance_target: float = 0.05,
        coverage_target: float = 0.90,
    ) -> dict[str, float | bool]:
        """Calibrate support/consistency on independent memory instances."""
        positives = np.asarray(tuple(identifying), dtype=np.float64)
        negative = np.asarray(tuple(negatives), dtype=np.float64)
        if positives.ndim != 2 or positives.shape[1] != 3 or not len(positives):
            raise ValueError("identifying calibration data must be nonempty [n, 3]")
        if negative.ndim != 2 or negative.shape[1] != 3:
            raise ValueError("negative calibration data must have shape [n, 3]")
        threshold = float(np.quantile(negative[:, 0], 1.0 - false_acceptance_target)) if len(negative) else 0.0
        achieved = float(np.mean(positives[:, 0] >= threshold))
        self.minimum_support = threshold
        return {
            "support_threshold": threshold,
            "identifying_coverage": achieved,
            "false_acceptance_target": false_acceptance_target,
            "coverage_target": coverage_target,
            "both_targets_met": bool(achieved >= coverage_target),
        }
