#!/usr/bin/env python3
"""Run and archive the synthetic CERA/binding diagnostic across seeds."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmark import evaluate_cera_multiseed


def _parse_seeds(value: str) -> List[int]:
    try:
        seeds = [int(item.strip()) for item in value.split(",") if item.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("seeds must be comma-separated integers") from exc
    if len(seeds) < 2 or len(set(seeds)) != len(seeds):
        raise argparse.ArgumentTypeError("provide at least two distinct seeds")
    return seeds


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_revision() -> str:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT,
        capture_output=True, text=True, check=False,
    )
    return result.stdout.strip() if result.returncode == 0 else "unknown"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run synthetic cross-modal CERA and binding diagnostics over independent seeds."
    )
    parser.add_argument("--seeds", type=_parse_seeds, default=[42, 43, 44])
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--output-root", type=Path, default=ROOT / "outputs" / "cera_multiseed")
    args = parser.parse_args()
    if args.bootstrap_samples <= 0:
        parser.error("--bootstrap-samples must be positive")

    started = datetime.now(timezone.utc)
    diagnostics = evaluate_cera_multiseed(args.seeds, args.bootstrap_samples)
    run_id = started.strftime("%Y%m%dT%H%M%S%fZ")
    run_dir = args.output_root / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    manifest = {
        "run_id": run_id,
        "timestamp_utc": started.isoformat(),
        "git_revision": _git_revision(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "seeds": list(args.seeds),
        "bootstrap_samples": int(args.bootstrap_samples),
        "synthetic_diagnostic": True,
        "source_hashes": {
            "benchmark.py": _sha256(ROOT / "benchmark.py"),
            "spiking_multimodal_memory.py": _sha256(ROOT / "spiking_multimodal_memory.py"),
            "tools/run_cera_multiseed.py": _sha256(Path(__file__).resolve()),
        },
        "claim_boundary": (
            "synthetic mechanism diagnostic only; not public benchmark evidence or a paper-faithful reproduction"
        ),
    }
    payload = {"manifest": manifest, "diagnostics": diagnostics}
    (run_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (run_dir / "summary.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    lines = [
        "# Synthetic CERA and Binding Multi-seed Diagnostic",
        "",
        f"- Run ID: `{run_id}`",
        f"- Git revision: `{manifest['git_revision']}`",
        f"- Seeds: `{diagnostics['seeds']}`",
        f"- Status: `{diagnostics['status']}`",
        "",
        "Intervals bootstrap independent seed-level means. With few seeds they are unstable and are not query-level intervals.",
        "This remains a synthetic mechanism diagnostic, not public benchmark or literature reproduction evidence.",
        "",
        "| Metric | Mean | Seed-level bootstrap 95% interval | Seeds |",
        "| --- | ---: | ---: | ---: |",
    ]
    for metric, result in diagnostics["metrics"].items():
        low, high = result["bootstrap_ci95"]
        lines.append(
            f"| `{metric}` | {result['mean']:.4f} | [{low:.4f}, {high:.4f}] | {result['n_seeds']} |"
        )
    lines.extend(["", f"Machine-readable per-seed output: `summary.json`", ""])
    (run_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"run_dir": str(run_dir.resolve()), "status": diagnostics["status"]}, indent=2))


if __name__ == "__main__":
    main()
