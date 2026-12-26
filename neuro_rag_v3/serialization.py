from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .config import V3Config
from .memory import NeuroRAGMemory


def save_memory(memory: NeuroRAGMemory, path: str | Path) -> int:
    """Save only explicit model parameters; no object pickle or episode bank."""
    destination = Path(path)
    state = memory.state_dict()
    metadata = json.dumps(state["metadata"], sort_keys=True, separators=(",", ":")).encode("utf-8")
    arrays = dict(state["arrays"])
    arrays["metadata_json"] = np.frombuffer(metadata, dtype=np.uint8)
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(destination, **arrays)
    actual_path = destination if destination.suffix == ".npz" else Path(f"{destination}.npz")
    return actual_path.stat().st_size


def load_memory(path: str | Path) -> NeuroRAGMemory:
    source = Path(path)
    if not source.exists() and source.suffix != ".npz":
        source = Path(f"{source}.npz")
    with np.load(source, allow_pickle=False) as archive:
        metadata = json.loads(np.asarray(archive["metadata_json"], dtype=np.uint8).tobytes().decode("utf-8"))
        arrays = {name: np.asarray(archive[name]).copy() for name in archive.files if name != "metadata_json"}
    config = V3Config.from_dict(metadata["config"])
    model = NeuroRAGMemory(config)
    model.load_state_dict({"metadata": metadata, "arrays": arrays})
    return model
