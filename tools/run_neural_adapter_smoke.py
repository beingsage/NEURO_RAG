#!/usr/bin/env python3
"""Exercise the neural public retrieval adapter on one synthetic record.

This is a wiring/runtime smoke check only. A one-candidate rank is trivial and
must not be presented as retrieval-quality evidence.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmark import SpikingMultimodalMemoryBaseline, evaluate_baseline  # noqa: E402


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run_smoke(output_root: Path, *, seed: int = 0, backend: str = "numpy") -> Dict[str, Any]:
    if backend not in {"python", "numpy"}:
        raise ValueError("backend must be 'python' or 'numpy'")
    started = datetime.now(timezone.utc)
    source_sha256 = {
        relative: _sha256(ROOT / relative)
        for relative in (
            "benchmark.py",
            "spiking_multimodal_memory.py",
            "tools/run_neural_adapter_smoke.py",
        )
    }
    episodes = [{
        "episode_id": "smoke-0",
        "source_id": "smoke-source",
        "sql_row": {"age": 34, "city": "Pune", "role": "analyst"},
        "graph_edge": (101, "WORKS_AT", 205),
        "text": "Asha works as an analyst in Pune.",
    }]
    queries = [{
        "query_id": "smoke-q0",
        "query": {
            "sql_cue": {"city": "Pune"},
            "graph_cue": (101, "WORKS_AT", None),
            "text_cue": "Where does Asha work?",
        },
        "relevant_episode_ids": ["smoke-0"],
        "answerable": True,
    }]

    wall_started = time.perf_counter()
    result = evaluate_baseline(
        SpikingMultimodalMemoryBaseline,
        episodes,
        queries,
        seed=int(seed),
        adapter_kwargs={"ca3_neuron_backend": backend},
    )
    wall_seconds = time.perf_counter() - wall_started
    row = result["query_results"][0]
    activity = dict(row.get("retrieval_activity", {}))
    payload = {
        "manifest": {
            "timestamp_utc": started.isoformat(),
            "git_revision": _git_revision(),
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "seed": int(seed),
            "ca3_neuron_backend": backend,
            "candidate_count": len(episodes),
            "query_count": len(queries),
            "evidence_class": "synthetic adapter integration smoke only",
            "claim_boundary": (
                "one-candidate rank is trivial; this checks fit, CA3 retrieval, and adapter wiring, "
                "not retrieval quality or public benchmark performance"
            ),
            "source_sha256": source_sha256,
        },
        "result": {
            "status": "SMOKE_ONLY",
            "fit_seconds": float(result["aggregate"].get("fit_seconds", 0.0)),
            "query_latency_ms": float(row["latency_ms"]),
            "wall_seconds": float(wall_seconds),
            "candidate_source_records_used": activity.get("candidate_source_records_used"),
            "candidate_readout_count": int(row.get("candidate_readout_count", 0)),
            "ca3_spike_events": int(row.get("ca3_spike_events", 0)),
            "synaptic_current_evaluations": int(row.get("synaptic_current_evaluations", 0)),
            "target_rank": int(row["target_ranks"][0]["rank"]) if row.get("target_ranks") else None,
        },
    }
    run_id = started.strftime("%Y%m%dT%H%M%S_%fZ")
    run_dir = output_root / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "manifest.json").write_text(
        json.dumps(payload["manifest"], indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (run_dir / "summary.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return {"run_dir": str(run_dir.resolve()), **payload}


def _git_revision() -> str:
    import subprocess

    result = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    return result.stdout.strip() if result.returncode == 0 else "unknown"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ca3-neuron-backend", choices=("python", "numpy"), default="numpy")
    parser.add_argument("--output-root", type=Path, default=ROOT / "outputs" / "neural_adapter_smoke")
    args = parser.parse_args()
    result = run_smoke(args.output_root, seed=args.seed, backend=args.ca3_neuron_backend)
    print(json.dumps({"run_dir": result["run_dir"], "result": result["result"]}, indent=2))


if __name__ == "__main__":
    main()
