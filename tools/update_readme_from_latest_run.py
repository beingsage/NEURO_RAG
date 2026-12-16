from __future__ import annotations

import json
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
README_PATH = ROOT / "README.MD"
LATEST_RUN_FILE = ROOT / "outputs" / "eval_runs" / "LATEST.txt"


def read_latest_run_dir() -> Path:
    if not LATEST_RUN_FILE.exists():
        raise FileNotFoundError(f"Missing latest run marker: {LATEST_RUN_FILE}")
    target = LATEST_RUN_FILE.read_text(encoding="utf-8").strip()
    run_dir = (ROOT / target).resolve()
    if not run_dir.exists():
        raise FileNotFoundError(f"Latest run directory not found: {run_dir}")
    return run_dir


def load_summary(run_dir: Path) -> dict:
    summary_file = run_dir / "summary.json"
    return json.loads(summary_file.read_text(encoding="utf-8"))


def fmt_metric_value(value):
    if isinstance(value, float):
        if abs(value) >= 1000:
            return f"{value:,.0f}"
        if abs(value) >= 10:
            return f"{value:.2f}"
        if abs(value) >= 1:
            return f"{value:.3f}"
        return f"{value:.4f}"
    return str(value)


def metric_row(name: str, metric_value: str, result: str) -> str:
    return f"| {name} | {metric_value} | {result} |"


def build_overview(run_dir: Path, summary: dict) -> str:
    run_manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))

    summary_rows = summary.get("summary_rows")
    if isinstance(summary_rows, list) and summary_rows:
        rows = []
        for row in summary_rows:
            if not isinstance(row, dict):
                continue
            name = str(row.get("evaluation") or row.get("name") or "Metric")
            key_metric = row.get("key_metric") or row.get("metric") or "n/a"
            result_value = row.get("result") or row.get("status") or "REPORT"
            rows.append(metric_row(name, str(key_metric), str(result_value)))
    else:
        evaluations = summary.get("evaluations", {})
        source_path = ROOT / "spiking_multimodal_memory.py"
        current_source_hash = hashlib.sha256(source_path.read_bytes()).hexdigest()
        current_source = run_manifest.get("source_sha256") == current_source_hash
        recorded_hashes = run_manifest.get("source_hashes")
        if isinstance(recorded_hashes, dict):
            required_hashes = {"spiking_multimodal_memory.py", "benchmark.py"}
            current_hashes = {}
            for relative_path in recorded_hashes:
                source_file = ROOT / relative_path
                current_hashes[relative_path] = (
                    hashlib.sha256(source_file.read_bytes()).hexdigest()
                    if source_file.is_file() else None
                )
            current_source = current_source and required_hashes.issubset(recorded_hashes) and all(
                current_hashes.get(path) == digest
                for path, digest in recorded_hashes.items()
            )
        else:
            current_source = False

        def result(name: str, entry: dict) -> str:
            if not isinstance(entry, dict):
                return "ERROR"
            if entry.get("error"):
                return "ERROR"
            if not current_source:
                return "HISTORICAL / SOURCE MISMATCH"
            status = entry.get("status")
            if status == "NOT_VALIDATED":
                return "NOT VALIDATED"
            if status == "DIAGNOSTIC_ONLY":
                return "DIAGNOSTIC"
            return "REPORT"

        purity = evaluations.get("architecture_purity", {})
        stdp = evaluations.get("stdp_causality", {})
        separation = evaluations.get("pattern_separation", {})
        completion = evaluations.get("system_metrics", {}).get("completion_curve", {})
        polychronous = evaluations.get("polychronous_binding", {})
        cera = evaluations.get("cera", {})
        binding = evaluations.get("binding_index", {})
        temporal_context = evaluations.get("temporal_context", {})
        sequential_context = temporal_context.get("sequential_context", {}) if isinstance(temporal_context, dict) else {}
        shuffled_context = temporal_context.get("shuffled_context_control", {}) if isinstance(temporal_context, dict) else {}
        rows = [
            metric_row("Architecture purity", f"pathways={','.join(purity.get('ca3_input_sources', []))}; delivered={purity.get('ca3_synapse_event_count', 'n/a')} synapse events", result("Architecture purity", purity)),
            metric_row("STDP causality", f"real_minus_shuffled={stdp.get('real_minus_shuffled', 'n/a')}; modes={','.join(stdp.get('per_mode_mean_delta_w', {}).keys())}", result("STDP causality", stdp)),
            metric_row("Pattern separation", f"CA3/DG gain={separation.get('separation_gain_mean', 'n/a')}", result("Pattern separation", separation)),
            metric_row("Completion curve", f"mean={completion.get('mean_completion', 'n/a')}; randomized fields", "REPORT" if current_source else "HISTORICAL / SOURCE MISMATCH"),
            metric_row("Polychronous binding", f"alignment error={polychronous.get('mean_abs_error_ms', 'n/a')}ms", result("Polychronous binding", polychronous)),
            metric_row("CERA", f"heldout episodes={cera.get('heldout_episode_count', 0)}", result("CERA", cera)),
            metric_row("Binding index", f"heldout shuffled-target control; pairs={len(binding.get('binding_index', {}))}", result("Binding index", binding)),
            metric_row("Temporal context", f"sequential MRR={sequential_context.get('mrr', 'n/a')}; shuffled MRR={shuffled_context.get('mrr', 'n/a')}", result("Temporal context", temporal_context)),
        ]

    return "\n".join([
        "## Latest benchmark results",
        "",
        f"- Run ID: `{run_dir.name}`",
        f"- Date: `{run_manifest.get('timestamp_utc', 'unknown')}`",
        f"- Git SHA: `{run_manifest.get('git_sha', 'unknown')}`",
        f"- Source SHA-256: `{run_manifest.get('source_sha256', 'not recorded (legacy run)')}`",
        f"- Evaluation source SHA-256: `{run_manifest.get('evaluation_source_sha256', 'not recorded (legacy run)')}`",
        "",
        "| Evaluation | Key metric | Result |",
        "| --- | --- | --- |",
        *rows,
        "",
    ])


def build_image_gallery(run_dir: Path) -> str:
    figures_dir = run_dir / "figures"
    if not figures_dir.exists():
        return "## Latest figures\n\nNo figures available for the latest run.\n"

    preferred = [
        "summary_bars.png",
        "completion_curve.png",
        "pbg_relation_acc.png",
        "binding_index.png",
        "cera_heatmap.png",
    ]
    files = []
    seen = set()
    for name in preferred:
        path = figures_dir / name
        if path.exists():
            files.append(path)
            seen.add(name)
    for path in sorted(figures_dir.glob("*.png")):
        if path.name not in seen:
            files.append(path)

    if not files:
        return "## Latest figures\n\nNo PNG charts were generated for the latest run.\n"

    gallery = ["## Latest figures", ""]
    for path in files[:5]:
        rel = path.relative_to(ROOT).as_posix()
        gallery.append(f"![{path.name}]({rel})")
    gallery.append("")
    return "\n".join(gallery)


def build_readme() -> str:
    run_dir = read_latest_run_dir()
    summary = load_summary(run_dir)
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))

    generated_section = "\n".join([
        build_overview(run_dir, summary),
        "",
        build_image_gallery(run_dir),
        "",
        f"- Latest run directory: `{manifest.get('run_id', run_dir.name)}`",
        "- Regenerate this section with: `python tools/update_readme_from_latest_run.py`",
        "",
    ])

    current = README_PATH.read_text(encoding="utf-8")
    start_marker = "<!-- AUTO-GENERATED:START -->"
    end_marker = "<!-- AUTO-GENERATED:END -->"
    start = current.find(start_marker)
    end = current.find(end_marker, start + len(start_marker)) if start >= 0 else -1
    if start < 0 or end < 0:
        raise ValueError("README must contain the auto-generated section markers before it can be refreshed.")
    return (
        current[:start]
        + start_marker
        + "\n"
        + generated_section
        + end_marker
        + current[end + len(end_marker):]
    )


def main() -> None:
    updated = build_readme()
    README_PATH.write_text(updated, encoding="utf-8")
    print(f"README updated from latest run: {read_latest_run_dir().name}")


if __name__ == "__main__":
    main()
