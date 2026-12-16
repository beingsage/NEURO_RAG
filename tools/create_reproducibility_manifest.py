#!/usr/bin/env python3
"""Snapshot source, environment, and dataset provenance for a research run."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
SOURCE_PATHS = (
    "README.MD",
    "README_END_TO_END_STATUS.md",
    "novelities.md",
    "NOVELTIES_IMPLEMENTATION_STATUS.md",
    "CLAIM_LADDER.md",
    "spiking_multimodal_memory.py",
    "benchmark.py",
    "run_experiments.py",
    "tools/public_dataset_runners.py",
    "tools/fb15k237_link_prediction.py",
    "tools/large_scale_research_runner.py",
    "tools/run_full_capacity_scaling.py",
    "tools/run_hard_negative_suite.py",
    "tools/baseline_retrieval_comparison.py",
    "tools/fixed_reader_qa.py",
    "tools/measure_rapl_energy.py",
    "tools/associative_image_benchmarks.py",
    "tools/run_cera_multiseed.py",
    "tools/run_novelty_diagnostics.py",
    "tools/tune_retrieval_validation.py",
    "configs/fb15k237_kge_validation_grid.json",
    "configs/public_retrieval_tuning.example.json",
    "configs/public_spiking_backend_tuning.example.json",
    "configs/public_theta_oscillator_tuning.example.json",
    "configs/public_reentrant_refinement_tuning.example.json",
    "configs/public_conductance_synapse_tuning.example.json",
    "configs/public_sparse_text_code_tuning.example.json",
    "configs/public_dg_recruitment_tuning.example.json",
    "configs/public_synaptic_scaling_tuning.example.json",
    "configs/public_ec_delay_learning_tuning.example.json",
    "tools/create_reproducibility_manifest.py",
)
DATASET_PATHS = (
    "data/locomo/locomo10.json",
    "data/longmemeval/longmemeval_s_cleaned.json",
    "data/FB15k-237/train.txt",
    "data/FB15k-237/valid.txt",
    "data/FB15k-237/test.txt",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _git_revision() -> str:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT,
        capture_output=True, text=True, check=False,
    )
    return result.stdout.strip() if result.returncode == 0 else "unknown"


def _requirements(path: Path) -> List[str]:
    if not path.exists():
        return []
    return [
        line.strip() for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]


def _installed_versions() -> List[str]:
    rows = []
    for distribution in importlib.metadata.distributions():
        name = distribution.metadata.get("Name")
        version = distribution.version
        if name and version:
            rows.append((name.lower().replace("_", "-"), f"{name}=={version}"))
    return [line for _, line in sorted(set(rows))]


def build_manifest(
    requirements_path: Path,
    dataset_provenance: Mapping[str, Any] | None = None,
    additional_dataset_paths: Sequence[Path] = (),
    require_complete_dataset_provenance: bool = False,
) -> Dict[str, Any]:
    source_hashes = {
        relative: _sha256(ROOT / relative)
        for relative in SOURCE_PATHS if (ROOT / relative).is_file()
    }
    dataset_hashes: Dict[str, Dict[str, Any]] = {}
    artifact_paths = [(relative, ROOT / relative) for relative in DATASET_PATHS]
    for path in additional_dataset_paths:
        resolved = path.expanduser().resolve()
        try:
            artifact_name = resolved.relative_to(ROOT.resolve()).as_posix()
        except ValueError:
            artifact_name = str(resolved)
        artifact_paths.append((artifact_name, resolved))
    provenance_records = dataset_provenance or {}
    incomplete_records = []
    for artifact_name, path in artifact_paths:
        raw_record = provenance_records.get(artifact_name)
        record = dict(raw_record) if isinstance(raw_record, Mapping) else None
        placeholder_values = {"", "unknown", "tbd", "todo", "unspecified", "n/a", "na", "null"}
        missing_fields = [
            key for key in ("source", "revision", "license")
            if record is None or str(record.get(key, "")).strip().casefold() in placeholder_values
        ]
        if path.is_file() and missing_fields:
            incomplete_records.append({"artifact": artifact_name, "missing_fields": missing_fields})
        dataset_hashes[artifact_name] = {
            "present": path.is_file(),
            "sha256": _sha256(path) if path.is_file() else None,
            "provenance": record,
            "provenance_complete": bool(path.is_file() and not missing_fields),
            "missing_provenance_fields": missing_fields if path.is_file() else [],
        }
    if require_complete_dataset_provenance and incomplete_records:
        details = "; ".join(
            f"{row['artifact']}: {', '.join(row['missing_fields'])}"
            for row in incomplete_records
        )
        raise ValueError(f"Dataset provenance is incomplete: {details}")
    versions = _installed_versions()
    present_artifact_count = sum(bool(row["present"]) for row in dataset_hashes.values())
    license_audit_status = (
        "no_dataset_artifacts_present" if present_artifact_count == 0 else
        "complete" if not incomplete_records else
        "incomplete"
    )
    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_revision": _git_revision(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "requirements_file": str(requirements_path.resolve()),
        "declared_requirements": _requirements(requirements_path),
        "installed_environment": versions,
        "source_sha256": source_hashes,
        "dataset_artifacts": dataset_hashes,
        "dataset_provenance_audit": {
            "status": license_audit_status,
            "present_artifact_count": present_artifact_count,
            "incomplete_artifacts": incomplete_records,
            "required_fields": ["source", "revision", "license"],
            "strict_mode": bool(require_complete_dataset_provenance),
        },
        "license_audit_status": license_audit_status,
        "lock_note": "Installed versions are exact for this environment; wheel hashes, OS packages, model weights, and accelerator libraries are not captured.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--requirements", type=Path, default=ROOT / "requirements-benchmarks.txt")
    parser.add_argument("--dataset-provenance", type=Path,
                        help="Optional JSON mapping local paths to source, revision, and license fields")
    parser.add_argument("--dataset-artifact", type=Path, action="append", default=[],
                        help="Additional file artifact to hash, such as a local MNIST/CIFAR NPZ; may be repeated")
    parser.add_argument("--require-complete-dataset-provenance", action="store_true",
                        help="Fail if any present registered dataset lacks source, revision, or license metadata")
    parser.add_argument("--write-environment-lock", action="store_true",
                        help="Write an exact installed-package version snapshot next to the manifest")
    args = parser.parse_args()
    provenance = json.loads(args.dataset_provenance.read_text(encoding="utf-8")) if args.dataset_provenance else None
    manifest = build_manifest(
        args.requirements,
        provenance,
        additional_dataset_paths=args.dataset_artifact,
        require_complete_dataset_provenance=args.require_complete_dataset_provenance,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if args.write_environment_lock:
        lock_path = args.output.with_name("environment.snapshot.lock.txt")
        lock_path.write_text("\n".join(manifest["installed_environment"]) + "\n", encoding="utf-8")
    print(json.dumps({"manifest": str(args.output.resolve()),
                      "present_dataset_artifacts": manifest["dataset_provenance_audit"]["present_artifact_count"],
                      "incomplete_provenance_artifacts": len(manifest["dataset_provenance_audit"]["incomplete_artifacts"]),
                      "source_files_hashed": len(manifest["source_sha256"])}))


if __name__ == "__main__":
    main()
