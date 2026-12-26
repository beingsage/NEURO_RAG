from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from neuro_rag_v3.observation.schema import MODALITIES, MultimodalObservation


@dataclass(frozen=True)
class ECState:
    vector: np.ndarray
    observed: np.ndarray
    reliable: np.ndarray
    modality_slices: dict[str, slice]
    modality_mask: np.ndarray
    reliability: np.ndarray
    context_slice: slice | None


class EntorhinalCortex:
    """Concatenate value, modality-presence, and reliability channels."""

    def __init__(
        self,
        dimensions: dict[str, int],
        reliability_threshold: float = 0.5,
        context_dim: int = 0,
    ) -> None:
        if set(dimensions) != set(MODALITIES) or any(int(v) < 1 for v in dimensions.values()):
            raise ValueError("dimensions must specify a positive size for each modality")
        if context_dim < 0:
            raise ValueError("context_dim cannot be negative")
        self.dimensions = {name: int(dimensions[name]) for name in MODALITIES}
        self.reliability_threshold = float(reliability_threshold)
        self.context_dim = int(context_dim)

    @property
    def value_dim(self) -> int:
        return sum(self.dimensions.values())

    @property
    def output_dim(self) -> int:
        return 2 * len(MODALITIES) + self.value_dim + (self.context_dim + 2 if self.context_dim else 0)

    def encode(self, observation: MultimodalObservation) -> ECState:
        vector_parts: list[np.ndarray] = []
        observed_parts: list[np.ndarray] = []
        reliable_parts: list[np.ndarray] = []
        modality_slices: dict[str, slice] = {}
        masks: list[float] = []
        reliabilities: list[float] = []
        offset = 0
        for name in MODALITIES:
            value = observation.values[name]
            size = self.dimensions[name]
            if value is not None and value.size != size:
                raise ValueError(f"{name} expects {size} features, got {value.size}")
            present = value is not None
            reliability = float(observation.reliability[name])
            block = np.zeros(size, dtype=np.float64) if value is None else value.copy()
            vector_parts.extend((block, np.asarray([float(present), reliability])))
            observed_parts.extend((np.full(size, present, dtype=bool), np.ones(2, dtype=bool)))
            reliable_parts.extend((
                np.full(size, present and reliability >= self.reliability_threshold, dtype=bool),
                np.ones(2, dtype=bool),
            ))
            modality_slices[name] = slice(offset, offset + size)
            offset += size + 2
            masks.append(float(present))
            reliabilities.append(reliability)
        context_slice = None
        if self.context_dim:
            context = observation.context
            if context is not None and context.size != self.context_dim:
                raise ValueError(f"context expects {self.context_dim} features, got {context.size}")
            context_present = context is not None
            context_reliability = observation.context_reliability
            context_slice = slice(offset, offset + self.context_dim)
            vector_parts.extend((
                np.zeros(self.context_dim) if context is None else context.copy(),
                np.asarray([float(context_present), context_reliability]),
            ))
            observed_parts.extend((np.full(self.context_dim, context_present, dtype=bool), np.ones(2, dtype=bool)))
            reliable_parts.extend((
                np.full(
                    self.context_dim,
                    context_present and context_reliability >= self.reliability_threshold,
                    dtype=bool,
                ),
                np.ones(2, dtype=bool),
            ))
        elif observation.context is not None:
            raise ValueError("context was supplied but EC context_dim is zero")
        return ECState(
            vector=np.concatenate(vector_parts),
            observed=np.concatenate(observed_parts),
            reliable=np.concatenate(reliable_parts),
            modality_slices=modality_slices,
            modality_mask=np.asarray(masks, dtype=np.float64),
            reliability=np.asarray(reliabilities, dtype=np.float64),
            context_slice=context_slice,
        )
