from __future__ import annotations

import hashlib

import numpy as np

from .schema import MultimodalObservation


class GraphEncoder:
    """Role-separated signed hashing for (source, relation, target) edges."""

    def __init__(self, dimension: int = 64) -> None:
        if dimension < 3:
            raise ValueError("graph dimension must be at least three")
        self.dimension = int(dimension)

    def transform(self, edge: tuple[object, object, object] | None) -> MultimodalObservation:
        if edge is None:
            return MultimodalObservation({"sql": None, "graph": None, "text": None})
        vector = np.zeros(self.dimension, dtype=np.float64)
        for role, item in zip(("source", "relation", "target"), edge):
            digest = hashlib.sha256(f"{role}:{item!r}".encode("utf-8")).digest()
            bucket = int.from_bytes(digest[:4], "big") % self.dimension
            vector[bucket] += 1.0 if digest[4] & 1 else -1.0
        return MultimodalObservation({"sql": None, "graph": vector, "text": None})
