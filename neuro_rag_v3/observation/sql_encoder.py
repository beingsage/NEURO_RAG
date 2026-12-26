from __future__ import annotations

import hashlib
from typing import Mapping

import numpy as np

from .schema import MultimodalObservation


class SQLEncoder:
    """Fixed schema encoder with deterministic categorical hashing."""

    def __init__(self, fields: tuple[str, ...], dimension: int = 64) -> None:
        if not fields or dimension < 1:
            raise ValueError("fields and positive dimension are required")
        self.fields = tuple(fields)
        self.dimension = int(dimension)

    def transform(self, row: Mapping[str, object]) -> MultimodalObservation:
        vector = np.zeros(self.dimension, dtype=np.float64)
        for index, field in enumerate(self.fields):
            if field not in row:
                continue
            value = row[field]
            try:
                numeric = float(value)
            except (TypeError, ValueError):
                digest = hashlib.sha256(f"{field}:{value!r}".encode("utf-8")).digest()
                bucket = int.from_bytes(digest[:4], "big") % self.dimension
                sign = 1.0 if digest[4] & 1 else -1.0
                vector[bucket] += sign
            else:
                vector[index % self.dimension] += numeric
        present = bool(row)
        return MultimodalObservation({"sql": vector if present else None, "graph": None, "text": None})
