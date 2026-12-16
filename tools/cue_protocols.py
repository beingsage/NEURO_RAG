"""Shared deterministic cue masking used by model and benchmark runners."""
from __future__ import annotations

import hashlib
import json
from typing import Any, Mapping, Optional, Sequence

import numpy as np


def partial_mapping_cue(
    values: Mapping[Any, Any],
    fraction: float,
    *,
    key_order: Optional[Sequence[Any]] = None,
    rng: Optional[np.random.RandomState] = None,
) -> dict[Any, Any]:
    """Select a uniform subset of available fields with reproducible ordering."""
    if not values:
        return {}
    ordered = list(key_order or ())
    ordered.extend(key for key in sorted(values, key=str) if key not in ordered)
    available = [key for key in ordered if key in values]
    keep_count = max(1, int(round(len(available) * float(np.clip(fraction, 0.0, 1.0)))))
    if keep_count >= len(available):
        return dict(values)
    if rng is None:
        payload = json.dumps(
            [(str(key), repr(values[key])) for key in available],
            ensure_ascii=False,
            separators=(",", ":"),
        )
        stable_seed = int(hashlib.sha256(payload.encode("utf-8")).hexdigest()[:8], 16)
        rng = np.random.RandomState(stable_seed)
    chosen_indices = set(int(index) for index in rng.choice(len(available), size=keep_count, replace=False))
    return {key: values[key] for index, key in enumerate(available) if index in chosen_indices}
