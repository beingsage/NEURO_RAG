from __future__ import annotations

import hashlib
import re

import numpy as np

from .schema import MultimodalObservation


class TextEncoder:
    """Deterministic signed feature hashing; no pretrained inference dependency."""

    def __init__(self, dimension: int = 64) -> None:
        if dimension < 1:
            raise ValueError("dimension must be positive")
        self.dimension = int(dimension)

    def transform(self, text: str | None) -> MultimodalObservation:
        if text is None:
            return MultimodalObservation({"sql": None, "graph": None, "text": None})
        vector = np.zeros(self.dimension, dtype=np.float64)
        tokens = re.findall(r"\w+", text.casefold())
        for token in tokens:
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            bucket = int.from_bytes(digest[:4], "big") % self.dimension
            vector[bucket] += 1.0 if digest[4] & 1 else -1.0
        return MultimodalObservation({"sql": None, "graph": None, "text": vector})
