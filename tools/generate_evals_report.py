#!/usr/bin/env python3
"""Generate evals.md from the newest local benchmark artifacts."""
from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"
REPORT = ROOT / "evals.md"


def _read_json(path: Path) -> Dict[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def _family(path: Path, output_root: Path) -> str:
    relative = path.parent.relative_to(output_root)
    parts = relative.parts
    if len(parts) >= 2:
        return "/".join(parts[:-1])
    return parts[0] if parts else "outputs"


def _run_key(path: Path, summary: Mapping[str, Any]) -> tuple[float, str]:
    run_id = str(
        summary.get("run_id")
        or summary.get("metadata", {}).get("run_id")
        or summary.get("manifest", {}).get("run_id")
        or path.parent.name
    )
    return path.stat().st_mtime, run_id


def _format_num(value: Any) -> str:
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, (int, float)) and math.isfinite(float(value)):
        if abs(float(value)) >= 1000:
            return f"{float(value):,.0f}"
        return f"{float(value):.4g}"
    return "n/a"


def _metadata(summary: Mapping[str, Any]) -> Mapping[str, Any]:
    value = summary.get("metadata", {})
    return value if isinstance(value, Mapping) else {}


def _benchmark_metrics(summary: Mapping[str, Any]) -> list[tuple[str, str, str, str]]:
    status = summary.get("status")
    stage_aggregate = summary.get("aggregate")
    if status == "CROSS_MODAL_ALIGNMENT_HIDDEN_PAYLOAD_DIAGNOSTIC" and isinstance(stage_aggregate, Mapping):
        models = stage_aggregate.get("models")
        if isinstance(models, Mapping):
            rows = []
            for model, metrics in models.items():
                if not isinstance(metrics, Mapping):
                    continue
                clean = metrics.get("conditions", {}).get("clean", {})
                if not isinstance(clean, Mapping):
                    continue
                rows.append((
                    str(model),
                    _format_num(clean.get("city_exact", {}).get("mean")),
                    _format_num(clean.get("department_exact", {}).get("mean")),
                    _format_num(clean.get("salary_absolute_error", {}).get("mean")),
                ))
            if rows:
                return rows
    if status == "CA3_CAUSAL_INFORMATION_PRESERVATION_DIAGNOSTIC" and isinstance(stage_aggregate, Mapping):
        identity = stage_aggregate.get("identity")
        if isinstance(identity, Mapping):
            rows = []
            for model, metrics in identity.items():
                if not isinstance(metrics, Mapping) or not str(model).startswith("clean/"):
                    continue
                if "/recurrence_1.0/" not in str(model):
                    continue
                if str(model).endswith("_projections"):
                    for projection, values in metrics.items():
                        if not isinstance(values, Mapping):
                            continue
                        unique = values.get("unique_win_rate", {})
                        rank = values.get("mean_target_rank", {})
                        margin = values.get("mean_target_margin", {})
                        rows.append((
                            f"{model}|{projection}",
                            _format_num(unique.get("mean") if isinstance(unique, Mapping) else unique),
                            _format_num(rank.get("mean") if isinstance(rank, Mapping) else rank),
                            _format_num(margin.get("mean") if isinstance(margin, Mapping) else margin),
                        ))
                    continue
                cosine = metrics.get("cosine")
                if isinstance(cosine, Mapping):
                    rows.append((
                        str(model),
                        _format_num(cosine.get("unique_win_rate", {}).get("mean")),
                        _format_num(cosine.get("mean_target_rank", {}).get("mean")),
                        _format_num(cosine.get("mean_target_margin", {}).get("mean")),
                    ))
            if rows:
                return rows
    if status == "CA1_LEARNING_RETENTION_DIAGNOSTIC" and isinstance(stage_aggregate, Mapping):
        models = stage_aggregate.get("models")
        if isinstance(models, Mapping):
            rows = []
            for model, metrics in models.items():
                if not isinstance(metrics, Mapping):
                    continue
                query_mse = metrics.get("final_independent_query_mse", {})
                target_rank = metrics.get("final_current_pool_target_rank", {})
                rows.append((
                    str(model),
                    _format_num(query_mse.get("mean") if isinstance(query_mse, Mapping) else None),
                    _format_num(target_rank.get("mean") if isinstance(target_rank, Mapping) else None),
                    _format_num(metrics.get("final_current_pool_unique_query_wins_total")),
                ))
            if rows:
                return rows
    if status == "IDENTITY_RECURRENT_DIAGNOSTIC" and isinstance(stage_aggregate, Mapping):
        rows = []
        for scale, stage_values in stage_aggregate.items():
            if not isinstance(stage_values, Mapping):
                continue
            for stage, metrics in stage_values.items():
                if not isinstance(metrics, Mapping):
                    continue
                label = f"scale={scale}|{stage}"
                if stage in {"ca1_readout", "oracle_ca1_readout"}:
                    label = f"scale={scale}|{stage}"
                rows.append((label, _format_num(metrics.get("recall_at_1")),
                             _format_num(metrics.get("mrr")),
                             _format_num(metrics.get("target_margin"))))
        if rows:
            return rows
    if status == "STATIC_IDENTITY_DIAGNOSTIC" and isinstance(stage_aggregate, Mapping):
        rows = []
        for method, metrics in stage_aggregate.items():
            if isinstance(metrics, Mapping):
                rows.append((str(method), _format_num(metrics.get("recall_at_1")),
                             _format_num(metrics.get("mrr")),
                             _format_num(metrics.get("target_margin"))))
        if rows:
            return rows
    if status == "COVERAGE_CONTROLLED_DIAGNOSTIC" and isinstance(stage_aggregate, Mapping):
        ordinary = stage_aggregate.get("ordinary")
        if isinstance(ordinary, Mapping):
            rows = [
                ("ordinary/cue target recall", _format_num(ordinary.get("ca3_cue_target_recall")),
                 "cue precision", _format_num(ordinary.get("ca3_cue_target_precision"))),
                ("ordinary/cue Jaccard", _format_num(ordinary.get("ca3_cue_target_jaccard")),
                 "cue active cells", _format_num(ordinary.get("ca3_cue_active_count"))),
                ("ordinary/late-window target recall", _format_num(ordinary.get("ca3_final_window_target_recall")),
                 "late precision", _format_num(ordinary.get("ca3_final_window_target_precision"))),
                ("ordinary/late-window Jaccard", _format_num(ordinary.get("ca3_final_window_target_jaccard")),
                 "late active cells", _format_num(ordinary.get("ca3_final_window_active_count"))),
                ("ordinary/ever target recall", _format_num(ordinary.get("ca3_ever_target_recall")),
                 "ever precision", _format_num(ordinary.get("ca3_ever_target_precision"))),
                ("ordinary/ever Jaccard", _format_num(ordinary.get("ca3_ever_target_jaccard")),
                 "ever active cells", _format_num(ordinary.get("ca3_ever_active_count"))),
                ("ordinary/CA1 exact Recall@1", _format_num(ordinary.get("ca1_recall_at_1")),
                 "CA1 MRR", _format_num(ordinary.get("ca1_reciprocal_rank"))),
            ]
            oracle = stage_aggregate.get("oracle_by_coverage")
            if isinstance(oracle, Mapping):
                for coverage, metrics in oracle.items():
                    if not isinstance(metrics, Mapping):
                        continue
                    rows.extend([
                        (f"oracle={coverage}/late target recall", _format_num(metrics.get("ca3_final_window_target_recall")),
                         "late precision", _format_num(metrics.get("ca3_final_window_target_precision"))),
                        (f"oracle={coverage}/late Jaccard", _format_num(metrics.get("ca3_final_window_target_jaccard")),
                         "late active cells", _format_num(metrics.get("ca3_final_window_active_count"))),
                        (f"oracle={coverage}/CA1 Recall@1", _format_num(metrics.get("ca1_recall_at_1")),
                         "CA1 MRR", _format_num(metrics.get("ca1_reciprocal_rank"))),
                    ])
            return rows
    if isinstance(stage_aggregate, Mapping):
        ordinary = stage_aggregate.get("ordinary")
        if isinstance(ordinary, Mapping):
            rows = [("ordinary_graph_cue_target_recall",
                     _format_num(ordinary.get("ca3_final_target_recall", ordinary.get("ca3_active_target_fraction"))),
                     _format_num(ordinary.get("ca1_reciprocal_rank")),
                     _format_num(None)),
                    ("ordinary_graph_cue_target_precision",
                     _format_num(ordinary.get("ca3_final_target_precision")),
                     _format_num(None),
                     _format_num(None)),
                    ("ordinary_graph_cue_final_jaccard",
                     _format_num(ordinary.get("ca3_final_target_jaccard")),
                     _format_num(None),
                     _format_num(None)),
                    ("ordinary_graph_cue_ca1_recall_at_1",
                     _format_num(ordinary.get("ca1_recall_at_1")),
                     _format_num(None),
                     _format_num(None))]
            oracle = stage_aggregate.get("oracle_by_coverage")
            if isinstance(oracle, Mapping):
                for coverage, values in oracle.items():
                    if isinstance(values, Mapping):
                        rows.append((f"oracle={coverage}",
                                     _format_num(values.get("ca3_active_target_fraction")),
                                     _format_num(values.get("ca1_reciprocal_rank")),
                                     _format_num(None)))
            if rows:
                return rows
    coverage_summary = summary.get("coverage_summary")
    if isinstance(coverage_summary, Mapping):
        rows = []
        for coverage, metrics in coverage_summary.items():
            if not isinstance(metrics, Mapping):
                continue
            rows.append((
                f"stimulated={coverage}",
                _format_num(metrics.get("target_overlap_mean")),
                _format_num(metrics.get("target_jaccard_mean")),
                _format_num(metrics.get("active_count_mean")),
            ))
        if rows:
            return rows
    stage1 = summary.get("result")
    if isinstance(stage1, Mapping) and isinstance(stage1.get("test_metrics"), Mapping):
        rows = []
        for method, metrics in stage1["test_metrics"].items():
            rows.append((
                str(method),
                _format_num(metrics.get("old_after_all_pool")),
                _format_num(metrics.get("new_after_all_pool")),
                _format_num(None),
            ))
        if rows:
            return rows
    stage2 = summary.get("result")
    if isinstance(stage2, Mapping) and isinstance(stage2.get("conditions"), list):
        rows = []
        for condition in stage2["conditions"]:
            if not isinstance(condition, Mapping):
                continue
            methods = condition.get("methods")
            if not isinstance(methods, Mapping):
                continue
            for method, metrics in methods.items():
                recall = metrics.get("final_old_recall_at_1") if isinstance(metrics, Mapping) else None
                if isinstance(recall, Mapping):
                    recall_value = recall.get("mean")
                else:
                    recall_value = recall
                rows.append((
                    f"{method}|load={condition.get('load')}|fanout={condition.get('fanout')}",
                    _format_num(recall_value),
                    _format_num(None),
                    _format_num(None),
                ))
        if rows:
            return rows
    conditions = summary.get("condition_summary")
    if isinstance(conditions, Mapping):
        rows = []
        for condition, metrics in conditions.items():
            if not isinstance(metrics, Mapping):
                continue
            recall = metrics.get("expected_recall_at_1", {})
            mrr = metrics.get("expected_reciprocal_rank", {})
            latency = metrics.get("query_latency_ms", {})
            rows.append((
                str(condition),
                _format_num(recall.get("mean") if isinstance(recall, Mapping) else None),
                _format_num(mrr.get("mean") if isinstance(mrr, Mapping) else None),
                _format_num(latency.get("mean") if isinstance(latency, Mapping) else None),
            ))
        if rows:
            return rows
    metric_families = summary.get("metrics")
    if isinstance(metric_families, Mapping):
        rows = []
        for method, metrics in metric_families.items():
            if not isinstance(metrics, Mapping):
                continue
            recall = metrics.get("recall_at_1", {})
            mrr = metrics.get("reciprocal_rank", {})
            latency = metrics.get("rank_latency_ms", {})
            rows.append((
                str(method),
                _format_num(recall.get("mean") if isinstance(recall, Mapping) else None),
                _format_num(mrr.get("mean") if isinstance(mrr, Mapping) else None),
                _format_num(latency.get("mean") if isinstance(latency, Mapping) else None),
            ))
        if rows:
            return rows
    results = summary.get("results")
    if not isinstance(results, Mapping):
        return []
    rows: list[tuple[str, str, str, str]] = []
    for method, runs in results.items():
        if not isinstance(runs, list):
            continue
        metric_values: Dict[str, list[float]] = {}
        for run in runs:
            if not isinstance(run, Mapping):
                continue
            aggregate = run.get("aggregate")
            if not isinstance(aggregate, Mapping):
                continue
            for name in ("recall_at_1", "mrr", "precision_at_1", "retrieval_accuracy", "latency_ms", "query_count"):
                value = aggregate.get(name)
                if isinstance(value, (int, float)) and math.isfinite(float(value)):
                    metric_values.setdefault(name, []).append(float(value))
        if metric_values:
            rows.append((
                str(method),
                _format_num(sum(metric_values.get("recall_at_1", [])) / len(metric_values["recall_at_1"]))
                if metric_values.get("recall_at_1") else "n/a",
                _format_num(sum(metric_values.get("mrr", [])) / len(metric_values["mrr"]))
                if metric_values.get("mrr") else "n/a",
                _format_num(sum(metric_values.get("latency_ms", [])) / len(metric_values["latency_ms"]))
                if metric_values.get("latency_ms") else "n/a",
            ))
    return rows


def _summary_highlights(summary: Mapping[str, Any]) -> str:
    metadata = _metadata(summary)
    pieces = []
    for key in (
        "dataset", "task", "seeds", "query_count", "candidate_count",
        "conversation_count", "independent_cluster_count", "methods",
    ):
        value = metadata.get(key, summary.get(key))
        if value is not None:
            pieces.append(f"{key}={value}")
    config = summary.get("config")
    if isinstance(config, Mapping):
        for key in ("stage", "fanout", "candidate_budget", "buffer_size", "loads", "fanouts"):
            value = config.get(key)
            if value is not None:
                pieces.append(f"{key}={value}")
    if summary.get("status"):
        pieces.append(f"status={summary['status']}")
    if summary.get("evidence_status"):
        evidence = summary["evidence_status"]
        if isinstance(evidence, Mapping):
            pieces.append(f"evidence={evidence.get('status', 'n/a')}")
        else:
            pieces.append(f"evidence={evidence}")
    return "; ".join(pieces) or "No standard metadata fields found."


def latest_runs(output_root: Path = OUTPUTS) -> list[tuple[str, Path, Dict[str, Any]]]:
    if not output_root.exists():
        return []
    newest: Dict[str, tuple[Path, Dict[str, Any]]] = {}
    for path in output_root.rglob("summary.json"):
        summary = _read_json(path)
        if summary is None:
            continue
        family = _family(path, output_root)
        current = newest.get(family)
        if current is None or _run_key(path, summary) > _run_key(current[0], current[1]):
            newest[family] = (path, summary)
    return [
        (family, path, summary)
        for family, (path, summary) in sorted(newest.items())
    ]


def render_report(
    runs: Sequence[tuple[str, Path, Mapping[str, Any]]],
    *,
    generated_at: str | None = None,
) -> str:
    stamp = generated_at or datetime.now(timezone.utc).isoformat(timespec="seconds")
    lines = [
        "# Evaluation Runs",
        "",
        f"_Automatically generated from local `outputs/**/summary.json` artifacts at {stamp}._",
        "",
        "Regenerate this index with `python tools/generate_evals_report.py`. It discovers the newest completed run in each output family and includes its benchmark scores and provenance. Active runs without a completed `summary.json` are not shown. To create fresh benchmark results, run the relevant experiment command first; this report does not silently launch compute-heavy evaluations or download datasets.",
        "",
        "## Latest run by experiment family",
        "",
        "| Family | Latest run | Dataset / task | Highlights | Provenance |",
        "|---|---|---|---|---|",
    ]
    for family, path, summary in runs:
        metadata = _metadata(summary)
        run_id = str(
            summary.get("run_id")
            or metadata.get("run_id")
            or summary.get("manifest", {}).get("run_id")
            or path.parent.name
        )
        try:
            relative = path.parent.relative_to(ROOT).as_posix()
            target = f"./{relative}/summary.md"
        except ValueError:
            target = (path.parent / "summary.md").resolve().as_posix()
        link = f"[{run_id}]({target})"
        dataset = str(
            metadata.get("dataset")
            or metadata.get("task")
            or summary.get("corpus")
            or ("synthetic diagnostic" if summary.get("status") == "SYNTHETIC_DIAGNOSTIC" else "n/a")
        )
        manifest_path = path.parent / "manifest.json"
        manifest = _read_json(manifest_path) if manifest_path.exists() else {}
        source_hash = (
            metadata.get("evaluation_source_sha256")
            or summary.get("source_sha256")
            or (manifest or {}).get("source_sha256")
            or (manifest or {}).get("source_hashes")
        )
        if isinstance(source_hash, Mapping):
            provenance = f"{len(source_hash)} source file hashes"
        elif source_hash:
            provenance = f"SHA-256 `{str(source_hash)[:16]}…`"
        else:
            provenance = "no source hash recorded"
        lines.append(
            f"| `{family}` | {link} | {dataset} | {_summary_highlights(summary)} | {provenance} |"
        )

        method_rows = _benchmark_metrics(summary)
        if method_rows:
            if summary.get("status") == "COVERAGE_CONTROLLED_DIAGNOSTIC":
                table_header = ("Measurement", "Value", "Related measure", "Value")
            elif summary.get("status") == "ORACLE_DIAGNOSTIC":
                table_header = ("Oracle condition", "Target overlap", "Target Jaccard", "Active count")
            elif summary.get("status") == "IDENTITY_RECURRENT_DIAGNOSTIC":
                table_header = ("Recurrence scale / stage", "Candidate Recall@1", "MRR", "Target margin")
            elif summary.get("status") == "STATIC_IDENTITY_DIAGNOSTIC":
                table_header = ("Method", "Candidate Recall@1", "MRR", "Target margin")
            elif summary.get("status") == "CA1_LEARNING_RETENTION_DIAGNOSTIC":
                table_header = ("Representation / learner", "Independent-query MSE", "Mean candidate rank", "Unique target wins")
            elif summary.get("status") == "CROSS_MODAL_ALIGNMENT_HIDDEN_PAYLOAD_DIAGNOSTIC":
                table_header = ("Representation / readout", "City exact", "Department exact", "Salary MAE")
            elif summary.get("status") == "CA3_CAUSAL_INFORMATION_PRESERVATION_DIAGNOSTIC":
                table_header = ("CA3 representation / control", "Unique identity", "Mean rank", "Target margin")
            else:
                table_header = ("Method", "Recall@1", "MRR", "Mean query latency (ms)")
            lines.extend([
                "",
                f"### {family}: methods in the latest run",
                "",
                "| " + " | ".join(table_header) + " |",
                "|---|---:|---:|---:|",
            ])
            lines.extend(
                f"| `{method}` | {recall} | {mrr} | {latency} |"
                for method, recall, mrr, latency in method_rows
            )
            lines.append("")

        paired = summary.get("paired_comparisons")
        comparisons = paired.get("comparisons", paired) if isinstance(paired, Mapping) else {}
        if isinstance(comparisons, Mapping) and comparisons:
            paired_lines = []
            for comparison, data in comparisons.items():
                if not isinstance(data, Mapping):
                    continue
                metrics = data.get("metrics", {})
                if not isinstance(metrics, Mapping):
                    continue
                for metric in ("expected_recall_at_1", "recall_at_1", "expected_reciprocal_rank", "reciprocal_rank"):
                    values = metrics.get(metric)
                    if not isinstance(values, Mapping):
                        continue
                    interval = values.get(
                        "paired_source_group_hierarchical_ci95",
                        values.get("source_group_hierarchical_ci95"),
                    )
                    paired_lines.append(
                        f"| `{comparison}` | `{metric}` | "
                        f"{_format_num(values.get('mean_difference'))} | {interval or 'n/a'} |"
                    )
            if paired_lines:
                lines.extend([
                    f"### {family}: paired comparisons",
                    "",
                    "| Comparison | Metric | Mean paired difference | Source-group 95% CI |",
                    "|---|---|---:|---|",
                    *paired_lines,
                    "",
                ])

    if not runs:
        lines.extend(["", "No `summary.json` files were found under `outputs/`."])
    lines.extend([
        "",
        "## External benchmark interpretation",
        "",
        "- LoCoMo-10 is a long-term conversation QA dataset with annotated dialogue evidence IDs. It provides natural text and evidence links, but only ten conversation source clusters and no native SQL/graph-triple track. The upstream repository page did not expose a license file when checked; verify permission and citation requirements before redistribution or publication.",
        "- FB15k-237 provides structured knowledge-graph triples and standard train/validation/test splits. If natural-language text is generated from triples (as in the current runner), this is a generated text view of the same structured fact, not independent text evidence. Report link prediction separately from multimodal binding.",
        "- Wikidata5M combines knowledge-graph triples with a corpus of Wikipedia pages. The added runner creates deterministic entity-disjoint train/development/test partitions and ranks linked records from shared text inputs. Queries are templated from source text and relation labels; candidate text includes the linked object excerpt, so this is not naturally authored QA or answer generation. Wikidata structured data is CC0 and Wikipedia text is generally CC BY-SA 4.0; the project page does not specify a dataset-package license, so release-specific attribution/share-alike terms must be verified before publication or redistribution.",
        "- Archived run summaries are included for transparency, but their reported source revisions may predate current evaluation fixes. Check each run's manifest/source hashes before using it as current evidence.",
        "- The generated report is an index, not a manuscript-ready claim. Use source-disjoint evaluation, matched candidate pools, query/source-group uncertainty, and explicit method reproduction status in any paper.",
        "",
        "## Refresh commands",
        "",
        "```bash",
        "python tools/run_corrected_research_suite.py",
        "python tools/analyze_paired_synthetic_run.py outputs/corrected_research_runs/<run-id>",
        "python tools/public_dataset_runners.py --dataset locomo --granularity session --seeds 0 --methods spiking_multimodal_memory bm25 semantic_vector_rag --ca3-neuron-backend numpy",
        "python tools/public_dataset_runners.py --dataset fb15k237 --seeds 0 1 2",
        "python tools/wikidata5m_linked_retrieval.py --triples <triples.tsv> --entity-text <entity-text.tsv> --seeds 13 29 47",
        "python tools/generate_evals_report.py",
        "```",
        "",
    ])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outputs", type=Path, default=OUTPUTS)
    parser.add_argument("--report", type=Path, default=REPORT)
    args = parser.parse_args()
    runs = latest_runs(args.outputs)
    text = render_report(runs)
    args.report.write_text(text, encoding="utf-8")
    print(json.dumps({
        "report": str(args.report.resolve()),
        "run_families": len(runs),
        "latest_runs": {family: path.parent.name for family, path, _ in runs},
    }, indent=2))


if __name__ == "__main__":
    main()
