from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ConsolidationReport:
    replay_examples: int
    persistent_bytes: int
    compute_updates: int


class Consolidation:
    """Optional explicit replay buffer; replay is never hidden or implicit."""

    def __init__(self, capacity: int = 0) -> None:
        if capacity < 0:
            raise ValueError("capacity cannot be negative")
        self.capacity = int(capacity)
        self._examples: list[tuple[np.ndarray, np.ndarray]] = []

    def add(self, state: np.ndarray, target: np.ndarray) -> None:
        if self.capacity == 0:
            return
        self._examples.append((np.asarray(state, dtype=np.float64).copy(), np.asarray(target, dtype=np.float64).copy()))
        if len(self._examples) > self.capacity:
            self._examples.pop(0)

    def replay(self) -> tuple[tuple[np.ndarray, np.ndarray], ...]:
        return tuple((state.copy(), target.copy()) for state, target in self._examples)

    @property
    def report(self) -> ConsolidationReport:
        size = sum(state.nbytes + target.nbytes for state, target in self._examples)
        return ConsolidationReport(len(self._examples), int(size), len(self._examples))
