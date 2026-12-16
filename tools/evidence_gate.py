#!/usr/bin/env python3
"""Guard publication-style claims based on evidence status.

This script inspects a benchmark JSON summary and exits non-zero when the run is
still insufficient for strong claims. It is intentionally conservative and is meant
for review-time gating rather than for general benchmark execution.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main() -> int:
    parser = argparse.ArgumentParser(description="Check whether a benchmark result is strong enough for publication-style claims.")
    parser.add_argument("summary_json", type=Path, help="Path to a summary.json or benchmark result JSON file.")
    parser.add_argument("--minimum-queries", type=int, default=100, help="Minimum evaluated queries for public benchmark claims.")
    parser.add_argument("--minimum-independent-clusters", type=int, default=10, help="Minimum independent conversations, questions, or triples for public claims.")
    parser.add_argument("--write-back", action="store_true", help="Persist the recomputed gate result in summary.json, manifest.json, and summary.md.")
    args = parser.parse_args()

    payload = json.loads(args.summary_json.read_text(encoding="utf-8"))
    metadata = payload.get("metadata") or {}
    from benchmark import assess_evidence_status

    task_name = str(metadata.get("task") or metadata.get("dataset") or "unknown").lower()
    is_public = any(name in task_name for name in ("public", "locomo", "longmemeval", "fb15k"))
    # Recompute instead of trusting an artifact's persisted gate result. Older
    # summaries used permissive rules that did not check split coverage.
    evidence = assess_evidence_status(
        payload,
        minimum_seed_count=3,
        minimum_candidate_count=0 if is_public else 1000,
        require_public_dataset=is_public,
        minimum_query_count=args.minimum_queries if is_public else 0,
        minimum_independent_cluster_count=args.minimum_independent_clusters if is_public else 0,
        require_full_split=is_public,
    )
    if args.write_back:
        payload["evidence_status"] = evidence
        payload.setdefault("metadata", {})["evidence_status"] = evidence
        args.summary_json.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        manifest_path = args.summary_json.parent / "manifest.json"
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["evidence_status"] = evidence
            manifest.setdefault("metadata", {})["evidence_status"] = evidence
            manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        report_path = args.summary_json.parent / "summary.md"
        if report_path.exists():
            report = report_path.read_text(encoding="utf-8")
            heading, separator, remainder = report.partition("\n")
            if remainder.startswith("- Evidence gate:"):
                _, _, remainder = remainder.partition("\n")
            status_line = f"\n- Evidence gate: `{evidence['status']}`; seeds={len(metadata.get('seeds') or [])}, queries={metadata.get('query_count', 'n/a')}, independent clusters={metadata.get('independent_cluster_count', 'n/a')}."
            report = heading + status_line + "\n" + remainder.lstrip("\n")
            report_path.write_text(report, encoding="utf-8")

    warnings = evidence.get("warnings") or []
    status = evidence.get("status")
    if status == "sufficient_for_review_claim":
        print(json.dumps({"status": "ok", "evidence_status": evidence}, indent=2))
        return 0

    if warnings:
        print(json.dumps({"status": "blocked", "evidence_status": evidence, "warnings": warnings}, indent=2))
        return 1

    print(json.dumps({"status": "ok", "evidence_status": evidence, "metadata": metadata}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
