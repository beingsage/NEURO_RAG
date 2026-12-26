from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

import numpy as np

MODALITIES = ("sql", "graph", "text")


@dataclass(frozen=True)
class MultimodalObservation:
    """Typed evidence; ``None`` is missing and an all-zero array is observed data."""

    values: Mapping[str, np.ndarray | None]
    reliability: Mapping[str, float] = field(default_factory=dict)
    context: np.ndarray | None = None
    context_reliability: float | None = None

    def __post_init__(self) -> None:
        unknown = set(self.values) - set(MODALITIES)
        if unknown:
            raise ValueError(f"unsupported modalities: {sorted(unknown)}")
        normalized: dict[str, np.ndarray | None] = {}
        reliabilities: dict[str, float] = {}
        for modality in MODALITIES:
            value = self.values.get(modality)
            if value is None:
                normalized[modality] = None
            else:
                vector = np.asarray(value, dtype=np.float64).reshape(-1).copy()
                if not np.all(np.isfinite(vector)):
                    raise ValueError(f"{modality} contains non-finite values")
                vector.setflags(write=False)
                normalized[modality] = vector
            score = float(self.reliability.get(modality, 1.0 if value is not None else 0.0))
            if not np.isfinite(score) or not 0.0 <= score <= 1.0:
                raise ValueError(f"{modality} reliability must be in [0, 1]")
            if value is None and score != 0.0:
                raise ValueError(f"missing {modality} cannot have positive reliability")
            reliabilities[modality] = score
        object.__setattr__(self, "values", normalized)
        object.__setattr__(self, "reliability", reliabilities)
        context = self.context
        if context is not None:
            context = np.asarray(context, dtype=np.float64).reshape(-1).copy()
            if not np.all(np.isfinite(context)):
                raise ValueError("context contains non-finite values")
            context.setflags(write=False)
        context_reliability = float(
            (1.0 if context is not None else 0.0)
            if self.context_reliability is None
            else self.context_reliability
        )
        if not np.isfinite(context_reliability) or not 0.0 <= context_reliability <= 1.0:
            raise ValueError("context reliability must be in [0, 1]")
        if context is None and context_reliability != 0.0:
            raise ValueError("missing context cannot have positive reliability")
        object.__setattr__(self, "context", context)
        object.__setattr__(self, "context_reliability", context_reliability)

    @property
    def mask(self) -> dict[str, bool]:
        return {name: value is not None for name, value in self.values.items()}

    def with_values(self, values: Mapping[str, np.ndarray | None]) -> "MultimodalObservation":
        return MultimodalObservation(values, self.reliability, self.context, self.context_reliability)
