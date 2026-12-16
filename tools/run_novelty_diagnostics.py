#!/usr/bin/env python3
"""Run selected synthetic novelty diagnostics and archive their evidence labels."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmark import (  # noqa: E402
    _jsonable,
    _summary_rows,
    available_spec_evaluations,
    build_spec_suite,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _git_sha() -> str:
    result = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    return result.stdout.strip() if result.returncode == 0 else "unknown"


def _write_text_atomic(path: Path, content: str) -> None:
    """Replace a checkpoint file atomically so a killed writer keeps the last one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(path.name + ".tmp")
    temporary_path.write_text(content, encoding="utf-8")
    temporary_path.replace(path)


def run_diagnostics(
    selected_evaluations: Sequence[str] | None,
    output_root: Path,
    *,
    resume_run: Path | None = None,
) -> Dict[str, Any]:
    selected = list(selected_evaluations or available_spec_evaluations())
    unknown = sorted(set(selected) - set(available_spec_evaluations()))
    if unknown:
        raise ValueError(f"Unknown spec evaluations: {unknown}")
    if not selected:
        raise ValueError("Select at least one spec evaluation")
    if len(set(selected)) != len(selected):
        raise ValueError("Each spec evaluation may be selected only once")
    # Capture hashes before running any simulator work. This keeps the manifest
    # tied to the source snapshot whose evaluators are loaded for this run.
    source_sha256 = {
        relative: _sha256(ROOT / relative)
        for relative in (
            "benchmark.py",
            "spiking_multimodal_memory.py",
            "tools/run_novelty_diagnostics.py",
        )
    }
    if resume_run is None:
        started = datetime.now(timezone.utc)
        run_id = started.strftime("%Y%m%dT%H%M%S_%fZ")
        run_dir = output_root / run_id
        run_dir.mkdir(parents=True, exist_ok=False)
        manifest = {
            "run_id": run_id,
            "timestamp_utc": started.isoformat(),
            "git_sha": _git_sha(),
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "selected_evaluations": selected,
            "completed_evaluations": [],
            "run_complete": False,
            "diagnostic_only": True,
            "claim_boundary": (
                "synthetic component diagnostics; no public benchmark, paper reproduction, "
                "hardware measurement, or superiority claim is implied"
            ),
            "source_sha256": source_sha256,
        }
        evaluations: Dict[str, Any] = {}
    else:
        run_dir = resume_run.resolve()
        manifest_path = run_dir / "manifest.json"
        summary_path = run_dir / "summary.json"
        if not manifest_path.is_file() or not summary_path.is_file():
            raise ValueError("resume directory must contain manifest.json and summary.json checkpoints")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        saved_summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if manifest.get("run_complete") or saved_summary.get("complete"):
            raise ValueError("diagnostic run is already complete")
        if manifest.get("selected_evaluations") != selected:
            raise ValueError("resume evaluation list must match the checkpoint's selected_evaluations")
        if manifest.get("source_sha256") != source_sha256:
            raise ValueError("source hashes differ from the checkpoint; refusing to mix code revisions")
        evaluations = dict(saved_summary.get("evaluations", {}))
        if set(evaluations) != set(manifest.get("completed_evaluations", [])):
            raise ValueError("checkpoint summary and manifest disagree about completed evaluators")
        if not set(evaluations).issubset(selected):
            raise ValueError("checkpoint contains evaluators outside the selected evaluation list")
        run_id = str(manifest.get("run_id", run_dir.name))

    def write_checkpoint(*, complete: bool) -> Dict[str, Any]:
        manifest["completed_evaluations"] = list(evaluations)
        manifest["run_complete"] = bool(complete)
        summary_rows = _summary_rows(evaluations)
        summary = {
            "manifest": dict(manifest),
            "complete": bool(complete),
            "selected_evaluation_count": len(selected),
            "completed_evaluation_count": len(evaluations),
            "summary_rows": [
                {"evaluation": name, "key_metric": metric, "result": status}
                for name, metric, status in summary_rows
            ],
            "evaluations": evaluations,
        }
        _write_text_atomic(
            run_dir / "manifest.json",
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        )
        _write_text_atomic(
            run_dir / "summary.json",
            json.dumps(_jsonable(summary), indent=2, sort_keys=True) + "\n",
        )
        for name, payload in evaluations.items():
            safe_name = "".join(char if char.isalnum() or char in "-_" else "_" for char in name)
            _write_text_atomic(
                run_dir / f"{safe_name}.json",
                json.dumps(_jsonable(payload), indent=2, sort_keys=True) + "\n",
            )
        lines = [
            "# Novelty Component Diagnostics",
            "",
            f"- Run ID: `{run_id}`",
            f"- Git SHA: `{manifest['git_sha']}`",
            f"- Completed: `{len(evaluations)}/{len(selected)}`",
            f"- Run complete: `{bool(complete)}`",
            f"- Evaluations: `{', '.join(evaluations)}`",
            "- Evidence class: `synthetic diagnostic only`",
            "",
            "| Evaluation | Key metric | Result |",
            "| --- | --- | --- |",
        ]
        for name, metric, status in summary_rows:
            lines.append(f"| `{name}` | {metric} | {status} |")
        lines.extend([
            "",
            "These outputs are mechanism diagnostics. They do not establish public benchmark performance, paper-faithful reproduction, hardware energy, or a research superiority claim.",
            "",
        ])
        _write_text_atomic(run_dir / "summary.md", "\n".join(lines))
        return summary

    # Leave a discoverable run record even if the first evaluator is
    # interrupted before it returns.
    write_checkpoint(complete=False)

    # Keep the shared system-metrics evaluation single-pass when both views are
    # requested, then checkpoint each remaining diagnostic as it completes.
    shared = [name for name in selected if name in {"system_metrics", "architecture_purity"}]
    try:
        pending_shared = [name for name in shared if name not in evaluations]
        if pending_shared:
            evaluations.update(build_spec_suite(pending_shared))
            write_checkpoint(complete=len(evaluations) == len(selected))
            print(f"[diagnostics] completed {', '.join(pending_shared)}", flush=True)
        for name in selected:
            if name in shared or name in evaluations:
                continue
            evaluations.update(build_spec_suite([name]))
            write_checkpoint(complete=len(evaluations) == len(selected))
            print(f"[diagnostics] completed {name}", flush=True)
    except KeyboardInterrupt:
        write_checkpoint(complete=False)
        raise

    summary = write_checkpoint(complete=True)
    return {"run_dir": str(run_dir.resolve()), "summary": summary}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--evaluations",
        nargs="+",
        choices=available_spec_evaluations(),
        help="Named diagnostics to run; omitted means all registered checks.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=ROOT / "outputs" / "novelty_diagnostics",
    )
    parser.add_argument(
        "--resume",
        type=Path,
        help="resume an incomplete checkpoint directory after source-hash validation",
    )
    args = parser.parse_args()
    selected = args.evaluations
    if args.resume is not None and selected is None:
        try:
            saved_manifest = json.loads(
                (args.resume / "manifest.json").read_text(encoding="utf-8")
            )
            selected = saved_manifest["selected_evaluations"]
        except (OSError, json.JSONDecodeError, KeyError, TypeError) as exc:
            parser.error(f"cannot load selected evaluators from resume checkpoint: {exc}")
    result = run_diagnostics(selected, args.output_root, resume_run=args.resume)
    rows = result["summary"]["summary_rows"]
    print(json.dumps({
        "run_dir": result["run_dir"],
        "evaluation_count": len(rows),
        "error_count": sum(row["result"] == "ERROR" for row in rows),
    }, indent=2))
    if any(row["result"] == "ERROR" for row in rows):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
