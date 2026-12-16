#!/usr/bin/env python3
"""Large-scale orchestration for synthetic and public benchmark sweeps.

This runner is intentionally designed for later execution on Kaggle or other
larger compute resources. It does not do a giant run by default; instead it
accepts a compact matrix of seeds, corpus sizes, and benchmark modes and runs
that matrix deterministically.

Examples:
  python tools/large_scale_research_runner.py --mode baseline \
      --seeds 0 1 2 --corpus-sizes 64 128 256 --output-root outputs/large_scale

  python tools/large_scale_research_runner.py --mode all \
      --seeds 0 1 2 --corpus-sizes 64 128 \
      --capacity-checkpoints 100 500 1000 --public-dataset locomo
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _parse_ints(raw: Sequence[str]) -> List[int]:
    values: List[int] = []
    for token in raw:
        for part in token.split(","):
            value = part.strip()
            if not value:
                continue
            values.append(int(value))
    return values


def _parse_float(raw: str) -> float:
    return float(raw)


def _source_fingerprints() -> Dict[str, str]:
    paths = (
        "benchmark.py",
        "spiking_multimodal_memory.py",
        "run_experiments.py",
        "run_kaggle_experiments.sh",
        "tools/large_scale_research_runner.py",
        "tools/public_dataset_runners.py",
        "tools/run_full_capacity_scaling.py",
        "tools/run_ablation_matrix.py",
        "tools/run_hard_negative_suite.py",
        "tools/run_novelty_diagnostics.py",
        "tools/baseline_retrieval_comparison.py",
        "tools/fb15k237_link_prediction.py",
        "tools/fixed_reader_qa.py",
        "tools/tune_retrieval_validation.py",
        "tools/run_cera_multiseed.py",
        "tools/associative_image_benchmarks.py",
        "tools/create_reproducibility_manifest.py",
        "tools/retrieval_schema.py",
        "tools/cue_protocols.py",
    )
    return {
        relative: hashlib.sha256((ROOT / relative).read_bytes()).hexdigest()
        for relative in paths if (ROOT / relative).is_file()
    }


def _git_revision() -> str:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT,
        capture_output=True, text=True, check=False,
    )
    return result.stdout.strip() if result.returncode == 0 else "unknown"


def _run_command(command: Sequence[str], *, cwd: Path = ROOT) -> subprocess.CompletedProcess[str]:
    print("RUN:", " ".join(command))
    return subprocess.run(list(command), cwd=str(cwd), check=False, capture_output=True, text=True)


def _run_and_capture(command: Sequence[str], *, cwd: Path = ROOT) -> Dict[str, Any]:
    result = _run_command(command, cwd=cwd)
    stdout = result.stdout.strip()
    stderr = result.stderr.strip()
    if stdout:
        print(stdout)
    if stderr:
        print(stderr, file=sys.stderr)
    if result.returncode != 0:
        raise RuntimeError(f"Command failed ({result.returncode}): {' '.join(command)}\nstdout={stdout}\nstderr={stderr}")
    return {"command": list(command), "returncode": result.returncode, "stdout": stdout, "stderr": stderr}


def _run_baseline_matrix(
    seeds: Sequence[int],
    corpus_sizes: Sequence[int],
    *,
    cue_fraction: float,
    use_text: bool,
    include_semantic: bool,
    hybrid_candidate_top_k: int,
    output_root: Path,
) -> List[Dict[str, Any]]:
    entries: List[Dict[str, Any]] = []
    for size in corpus_sizes:
        run_dir = output_root / "baseline" / f"corpus_{size}"
        cmd = [
            sys.executable,
            "run_experiments.py",
            "baseline-comparison",
            "--corpus-size",
            str(size),
            "--seeds",
            *[str(seed) for seed in seeds],
            "--cue-fraction",
            str(cue_fraction),
            "--output-root",
            str(run_dir),
            "--hybrid-candidate-top-k",
            str(hybrid_candidate_top_k),
        ]
        if use_text:
            cmd.append("--use-text")
        else:
            cmd.append("--no-text")
        if include_semantic:
            cmd.append("--semantic-baseline")
        result = _run_and_capture(cmd)
        entries.append({
            "corpus_size": int(size),
            "seeds": [int(seed) for seed in seeds],
            "hybrid_candidate_top_k": int(hybrid_candidate_top_k),
            "output_dir": str(run_dir),
            "command": result["command"],
            "returncode": result["returncode"],
        })
    return entries


def _run_capacity_matrix(
    seeds: Sequence[int],
    checkpoints: Sequence[int],
    *,
    preset: str,
    sample_size: int,
    use_text: bool,
    corpus: str,
    ca3_capacity_only: bool,
    noise_phase_diagram: bool,
    replay_mode: str,
    replay_passes: int,
    replay_duration_ms: float,
    spontaneous_noise_std: float,
    memory_overrides: Sequence[str],
    output_root: Path,
) -> List[Dict[str, Any]]:
    entries: List[Dict[str, Any]] = []
    for seed in seeds:
        run_dir = output_root / "capacity" / f"seed_{seed}"
        cmd = [
            sys.executable,
            "tools/run_full_capacity_scaling.py",
            "--sizes",
            ",".join(str(item) for item in checkpoints),
            "--seeds",
            str(seed),
            "--preset",
            preset,
            "--sample-size",
            str(sample_size),
            "--corpus",
            corpus,
            "--output-root",
            str(run_dir),
        ]
        if ca3_capacity_only:
            cmd.append("--ca3-capacity-only")
        if noise_phase_diagram:
            cmd.append("--noise-phase-diagram")
        if replay_mode != "none":
            cmd.extend(["--replay-mode", replay_mode])
            cmd.extend(["--replay-passes", str(replay_passes)])
            cmd.extend(["--replay-duration-ms", str(replay_duration_ms)])
            cmd.extend(["--spontaneous-noise-std", str(spontaneous_noise_std)])
        for override in memory_overrides:
            cmd.extend(["--override", override])
        if not use_text:
            cmd.append("--no-text")
        result = _run_and_capture(cmd)
        entries.append({
            "seed": int(seed),
            "checkpoints": [int(item) for item in checkpoints],
            "corpus": corpus,
            "ca3_capacity_only": bool(ca3_capacity_only),
            "noise_phase_diagram": bool(noise_phase_diagram),
            "checkpoint_replay": {
                "mode": replay_mode,
                "passes": int(replay_passes),
                "duration_ms": float(replay_duration_ms),
                "spontaneous_noise_std": float(spontaneous_noise_std),
            },
            "memory_overrides": list(memory_overrides),
            "output_dir": str(run_dir),
            "command": result["command"],
            "returncode": result["returncode"],
        })
    return entries


def _run_ablation_matrix(
    seeds: Sequence[int],
    corpus_sizes: Sequence[int],
    *,
    preset: str,
    cue_fraction: float,
    use_text: bool,
    conditions: Sequence[str],
    output_root: Path,
) -> List[Dict[str, Any]]:
    entries: List[Dict[str, Any]] = []
    for size in corpus_sizes:
        run_dir = output_root / "ablation" / f"corpus_{size}"
        cmd = [
            sys.executable,
            "run_experiments.py",
            "ablation",
            "--seeds",
            *[str(seed) for seed in seeds],
            "--corpus-size",
            str(size),
            "--preset",
            preset,
            "--sample-cue-fraction",
            str(cue_fraction),
            "--output-root",
            str(run_dir),
        ]
        if conditions:
            cmd.extend(["--conditions", *conditions])
        if use_text:
            cmd.append("--use-text")
        else:
            cmd.append("--no-text")
        result = _run_and_capture(cmd)
        entries.append({
            "corpus_size": int(size),
            "seeds": [int(seed) for seed in seeds],
            "output_dir": str(run_dir),
            "command": result["command"],
            "returncode": result["returncode"],
        })
    return entries


def _run_hard_negative_suite(
    seeds: Sequence[int],
    *,
    episode_count: int,
    methods: Sequence[str],
    use_text: bool,
    ca3_neuron_backend: str,
    output_root: Path,
) -> Dict[str, Any]:
    output_dir = output_root / "hard_negatives"
    effective_methods = tuple(methods)
    neural_methods = {
        "spiking_multimodal_memory",
        "hybrid_bm25_spiking_rerank",
        "hybrid_semantic_spiking_rerank",
    }
    if ca3_neuron_backend == "numpy" and not (set(effective_methods) & neural_methods):
        effective_methods = (*effective_methods, "spiking_multimodal_memory")
    cmd = [
        sys.executable,
        "tools/run_hard_negative_suite.py",
        "--episodes", str(episode_count),
        "--seeds", *[str(seed) for seed in seeds],
        "--methods", *effective_methods,
        "--ca3-neuron-backend", ca3_neuron_backend,
        "--output-root", str(output_dir),
    ]
    if not use_text:
        cmd.append("--no-text")
    result = _run_and_capture(cmd)
    return {
        "episode_count": int(episode_count),
        "seeds": [int(seed) for seed in seeds],
        "requested_methods": list(methods),
        "methods": list(effective_methods),
        "ca3_neuron_backend": ca3_neuron_backend,
        "output_dir": str(output_dir),
        "command": result["command"],
        "returncode": result["returncode"],
    }


def _run_novelty_diagnostics(
    evaluations: Sequence[str],
    output_root: Path,
) -> Dict[str, Any]:
    diagnostic_root = output_root / "novelty_diagnostics"
    command = [
        sys.executable,
        "tools/run_novelty_diagnostics.py",
        "--output-root", str(diagnostic_root),
    ]
    if evaluations:
        command.extend(["--evaluations", *evaluations])
    result = _run_and_capture(command)
    return {
        "evaluations": list(evaluations) if evaluations else "all",
        "output_dir": str(diagnostic_root),
        "command": result["command"],
        "returncode": result["returncode"],
    }


def _run_public_dataset(
    *,
    dataset: str,
    split: str,
    train_limit: int,
    eval_limit: int,
    seeds: Sequence[int],
    output_root: Path,
    epochs: int,
    dimension: int,
    negative_samples: int,
    batch_size: int,
    learning_rate: float,
    kge_models: Sequence[str],
    qa_reader_model: str = "",
    qa_reader_revision: str = "",
    qa_reader_device: int = -1,
    qa_reader_top_k: int = 5,
    tuning_config: Path | None = None,
    select_kge_epoch: bool = False,
    kge_validation_grid: Path | None = None,
    methods: Sequence[str] | None = None,
    ca3_neuron_backend: str = "python",
    neural_spike_dropout: float = 0.0,
    neural_timing_jitter_ms: float = 0.0,
    neural_value_noise_std: float = 0.0,
    neural_noise_seed: int = 0,
) -> Dict[str, Any]:
    cmd = [
        sys.executable,
        "tools/public_dataset_runners.py",
        "--dataset",
        dataset,
        "--eval-limit",
        str(eval_limit),
        "--seeds",
        *[str(seed) for seed in seeds],
        "--output-root",
        str(output_root / "public" / dataset),
    ]
    if dataset in {"fb15k237", "fb15k-237"}:
        cmd.extend(["--kg-models", *kge_models])
        if select_kge_epoch:
            cmd.append("--select-best-epoch")
        if kge_validation_grid is not None:
            cmd.extend(["--kge-validation-grid", str(kge_validation_grid.resolve())])
        cmd.extend([
            "--epochs", str(epochs),
            "--dimension", str(dimension),
            "--negative-samples", str(negative_samples),
            "--batch-size", str(batch_size),
            "--learning-rate", str(learning_rate),
        ])
    elif dataset == "locomo":
        cmd.extend(["--split", split, "--train-limit", str(train_limit)])
    if dataset in {"locomo", "longmemeval"}:
        if methods:
            cmd.extend(["--methods", *methods])
        cmd.extend(["--ca3-neuron-backend", ca3_neuron_backend])
        cmd.extend([
            "--neural-spike-dropout", str(neural_spike_dropout),
            "--neural-timing-jitter-ms", str(neural_timing_jitter_ms),
            "--neural-value-noise-std", str(neural_value_noise_std),
            "--neural-noise-seed", str(neural_noise_seed),
        ])
    run_reader = dataset in {"locomo", "longmemeval"} and bool(qa_reader_model)
    run_tuner = dataset in {"locomo", "longmemeval"} and tuning_config is not None
    if run_reader:
        cmd.append("--include-reader-contexts")
    result = _run_and_capture(cmd)
    entry = {
        "dataset": dataset,
        "split": "test" if dataset in {"fb15k237", "fb15k-237"} else None,
        "train_limit": None,
        "kge_models": list(kge_models) if dataset in {"fb15k237", "fb15k-237"} else None,
        "kge_training": {
            "epochs": int(epochs),
            "dimension": int(dimension),
            "negative_samples": int(negative_samples),
            "batch_size": int(batch_size),
            "learning_rate": float(learning_rate),
            "epoch_selection": "filtered validation MRR" if select_kge_epoch else None,
        } if dataset in {"fb15k237", "fb15k-237"} else None,
        "eval_limit": int(eval_limit),
        "seeds": [int(seed) for seed in seeds],
        "retrieval_methods": list(methods or []) if dataset in {"locomo", "longmemeval"} else None,
        "neural_retrieval_corruption": ({
            "input_spike_dropout": float(neural_spike_dropout),
            "input_spike_jitter_ms": float(neural_timing_jitter_ms),
            "input_value_noise_std": float(neural_value_noise_std),
            "noise_seed": int(neural_noise_seed),
            "scope": "spiking and spiking-hybrid retrieval methods only",
        } if dataset in {"locomo", "longmemeval"} else None),
        "ca3_neuron_backend": ca3_neuron_backend if dataset in {"locomo", "longmemeval"} else None,
        "output_dir": str(output_root / "public" / dataset),
        "command": result["command"],
        "returncode": result["returncode"],
    }
    if tuning_config is not None and dataset in {"fb15k237", "fb15k-237"}:
        entry["retrieval_tuning"] = {
            "status": "not_applicable",
            "reason": "The public JSONL adapter tuner covers LoCoMo/LongMemEval; FB15k-237 KGE validation selection is separate.",
        }
    if result["returncode"] != 0 or not (run_reader or run_tuner):
        return entry

    marker_name = "LOCOMO_LATEST.txt" if dataset == "locomo" else "LONGMEMEVAL_LATEST.txt"
    marker = output_root / "public" / dataset / marker_name
    if not marker.is_file():
        raise RuntimeError(f"Public runner did not write expected latest-run marker: {marker}")
    run_dir = Path(marker.read_text(encoding="utf-8").strip())
    if run_tuner:
        tuning_output = run_dir / "retrieval_tuning.json"
        tuning_command = [
            sys.executable,
            "tools/tune_retrieval_validation.py",
            "--episodes", str(run_dir / "episodes.jsonl"),
            "--queries", str(run_dir / "queries.jsonl"),
            "--search-space", str(tuning_config.resolve()),
            "--output", str(tuning_output),
        ]
        tuning_result = _run_and_capture(tuning_command)
        entry["retrieval_tuning"] = {
            "search_space": str(tuning_config.resolve()),
            "output": str(tuning_output.resolve()),
            "command": tuning_result["command"],
            "returncode": tuning_result["returncode"],
        }
    if run_reader:
        reader_input = run_dir / "fixed_reader_qa.jsonl"
        if not reader_input.is_file():
            raise RuntimeError(f"Public runner did not export fixed-reader input: {reader_input}")
        reader_output = run_dir / "fixed_reader_qa_results.json"
        reader_command = [
            sys.executable,
            "tools/fixed_reader_qa.py",
            "--input", str(reader_input),
            "--output", str(reader_output),
            "--model", qa_reader_model,
            "--revision", qa_reader_revision,
            "--device", str(qa_reader_device),
            "--top-k", str(qa_reader_top_k),
        ]
        reader_result = _run_and_capture(reader_command)
        entry["fixed_reader_qa"] = {
            "model": qa_reader_model,
            "revision": qa_reader_revision,
            "device": int(qa_reader_device),
            "top_k": int(qa_reader_top_k),
            "input": str(reader_input.resolve()),
            "output": str(reader_output.resolve()),
            "command": reader_result["command"],
            "returncode": reader_result["returncode"],
        }
    return entry


def _save_manifest(output_root: Path, payload: Dict[str, Any]) -> Path:
    output_root.mkdir(parents=True, exist_ok=True)
    manifest_path = output_root / "manifest.json"
    manifest_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a large compute matrix for synthetic and public benchmark sweeps.")
    parser.add_argument("--mode", choices=["baseline", "capacity", "ablation", "hard_negatives", "diagnostics", "public", "all"], default="all")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
    parser.add_argument("--corpus-sizes", nargs="+", type=int, default=[64, 128, 256])
    parser.add_argument("--capacity-checkpoints", nargs="+", type=int, default=[100, 500, 1000])
    parser.add_argument("--capacity-preset", default="fast")
    parser.add_argument("--capacity-sample-size", type=int, default=64)
    parser.add_argument("--capacity-corpus", choices=["diverse_entities", "compact"], default="diverse_entities")
    parser.add_argument("--capacity-ca3-only", action="store_true",
                        help="Skip CA1 relation-head learning when measuring CA3 assembly capacity.")
    parser.add_argument("--capacity-noise-phase-diagram", action="store_true",
                        help="Add value-noise × spike-dropout retrieval cells at each checkpoint.")
    parser.add_argument("--capacity-replay-mode", choices=("none", "record", "spontaneous"), default="none",
                        help="Add explicit checkpoint replay to each capacity run.")
    parser.add_argument("--capacity-replay-passes", type=int, default=1)
    parser.add_argument("--capacity-replay-duration-ms", type=float, default=5.0)
    parser.add_argument("--capacity-spontaneous-noise-std", type=float, default=0.5)
    parser.add_argument("--capacity-override", action="append", default=[], metavar="KEY=VALUE",
                        help="Pass a MultiModalMemory override to each exact capacity run.")
    parser.add_argument("--cue-fraction", type=float, default=0.4)
    parser.add_argument("--baseline-semantic", action="store_true",
                        help="Include pinned MiniLM and MiniLM→CA1 reranking in each matched baseline seed/corpus run.")
    parser.add_argument("--baseline-hybrid-candidate-top-k", type=int, default=100,
                        help="Candidates whose CA1 readouts are decoded by each BM25/MiniLM hybrid reranker.")
    parser.add_argument("--public-neural-spike-dropout", type=float, default=0.0,
                        help="Seeded spike deletion for the spiking method during LoCoMo/LongMemEval evaluation.")
    parser.add_argument("--public-neural-timing-jitter-ms", type=float, default=0.0,
                        help="Seeded input spike timing jitter for the spiking method.")
    parser.add_argument("--public-neural-value-noise-std", type=float, default=0.0,
                        help="Relative numeric cue noise for the spiking method.")
    parser.add_argument("--public-neural-noise-seed", type=int, default=0,
                        help="Base seed for public neural retrieval corruption.")
    parser.add_argument("--public-dataset", choices=["locomo", "longmemeval", "fb15k237", "fb15k-237", "all"], default="locomo")
    parser.add_argument("--public-methods", nargs="+",
                        help="Retrieval methods for LoCoMo/LongMemEval, e.g. bm25 spiking_multimodal_memory hybrid_bm25_spiking_rerank.")
    parser.add_argument("--public-ca3-neuron-backend", choices=("python", "numpy"), default="python",
                        help="LIF membrane backend for spiking and hybrid LoCoMo/LongMemEval retrieval.")
    parser.add_argument("--public-split", choices=["train", "valid", "test"], default="valid")
    parser.add_argument("--public-train-limit", type=int, default=128)
    parser.add_argument("--public-eval-limit", type=int, default=0, help="QA question or KG test-triple limit; 0 runs the full split.")
    parser.add_argument("--public-seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--public-epochs", type=int, default=20, help="KGE epochs when public-dataset is FB15k-237.")
    parser.add_argument("--public-dimension", type=int, default=100, help="KGE dimension for FB15k-237.")
    parser.add_argument("--public-negative-samples", type=int, default=16, help="Negative samples per FB15k-237 training triple.")
    parser.add_argument("--public-batch-size", type=int, default=1024, help="KGE batch size.")
    parser.add_argument("--public-learning-rate", type=float, default=0.001, help="KGE learning rate.")
    parser.add_argument("--public-kge-models", nargs="+", choices=["distmult", "complex"], default=["distmult"])
    parser.add_argument("--public-select-kge-epoch", action="store_true",
                        help="Select FB15k-237 KGE checkpoints by validation MRR; performs a full valid rank pass after each epoch.")
    parser.add_argument("--public-kge-validation-grid", type=Path,
                        help="JSON search grid for FB15k-237 dimension, negatives, batch size, learning rate, and epochs; selected on validation MRR.")
    parser.add_argument("--public-qa-reader-model", default="",
                        help="Optional pinned extractive QA reader model for LoCoMo/LongMemEval end-to-end evaluation.")
    parser.add_argument("--public-qa-reader-revision", default="",
                        help="Immutable model revision; required with --public-qa-reader-model.")
    parser.add_argument("--public-qa-reader-device", type=int, default=-1,
                        help="Transformers device index for the optional QA reader; -1 selects CPU.")
    parser.add_argument("--public-qa-top-k", type=int, default=5,
                        help="Maximum retrieved contexts passed to the optional QA reader.")
    parser.add_argument("--public-tuning-config", type=Path,
                        help="Optional search-space JSON for source-disjoint LoCoMo/LongMemEval retrieval tuning.")
    parser.add_argument("--ablation-preset", default="tuned")
    parser.add_argument("--ablation-conditions", nargs="+", choices=[
        "full_model", "no_delay", "random_delay", "no_stdp",
        "no_assembly_reinforcement", "no_dg_bridge_learning", "no_dg",
        "no_ca3_recurrence", "no_replay", "record_replay", "spontaneous_replay",
    ], help="Optional ablation conditions; explicit replay modes add CA3 simulations.")
    parser.add_argument("--hard-negative-episodes", type=int, default=192,
                        help="Source episode count for the synthetic counterfactual diagnostic (>=167 yields at least 1,000 candidates).")
    parser.add_argument("--hard-negative-methods", nargs="+", choices=[
        "bm25", "dense_vector_rag", "semantic_vector_rag", "graph_rag", "hipporag_ppr",
        "modern_hopfield", "neural_associative_memory", "snn_memory", "spiking_multimodal_memory",
        "hybrid_bm25_spiking_rerank", "hybrid_semantic_spiking_rerank",
    ], default=["bm25", "dense_vector_rag"])
    parser.add_argument("--hard-negative-ca3-neuron-backend", choices=("python", "numpy"), default="python",
                        help="LIF membrane backend for spiking/hybrid methods in the hard-negative suite.")
    parser.add_argument("--diagnostic-evaluations", nargs="+",
                        help="Optional names accepted by tools/run_novelty_diagnostics.py; omitted runs all component checks.")
    parser.add_argument("--output-root", type=Path, default=ROOT / "outputs" / "large_scale_runs")
    parser.add_argument("--gate", action="store_true", help="Fail the run if public benchmark results do not pass the review gate.")
    parser.add_argument("--use-text", action="store_true", default=True)
    parser.add_argument("--no-text", action="store_true", help="Disable text modality in the synthetic generators.")
    args = parser.parse_args()

    if (args.capacity_replay_passes <= 0 or args.capacity_replay_duration_ms <= 0
            or args.capacity_spontaneous_noise_std < 0):
        parser.error("capacity replay passes/duration must be positive and noise must be nonnegative")
    if args.public_qa_top_k <= 0:
        parser.error("--public-qa-top-k must be positive")
    if args.baseline_hybrid_candidate_top_k <= 0:
        parser.error("--baseline-hybrid-candidate-top-k must be positive")
    if (not math.isfinite(args.public_neural_spike_dropout)
            or not 0.0 <= args.public_neural_spike_dropout <= 1.0):
        parser.error("--public-neural-spike-dropout must be in [0, 1]")
    if (not math.isfinite(args.public_neural_timing_jitter_ms)
            or not math.isfinite(args.public_neural_value_noise_std)
            or args.public_neural_timing_jitter_ms < 0.0
            or args.public_neural_value_noise_std < 0.0):
        parser.error("public neural timing/value noise must be nonnegative")
    if args.public_dataset in {"fb15k237", "fb15k-237"} and any((
        args.public_neural_spike_dropout,
        args.public_neural_timing_jitter_ms,
        args.public_neural_value_noise_std,
    )):
        parser.error("public neural retrieval corruption applies to LoCoMo/LongMemEval, not FB15k-237 KGE")
    if args.public_methods and args.public_dataset in {"fb15k237", "fb15k-237"}:
        parser.error("--public-methods applies to LoCoMo/LongMemEval retrieval, not FB15k-237 KGE")
    if (args.public_ca3_neuron_backend != "python"
            and args.public_dataset in {"fb15k237", "fb15k-237"}):
        parser.error("--public-ca3-neuron-backend applies to LoCoMo/LongMemEval retrieval, not FB15k-237 KGE")
    if bool(args.public_qa_reader_model) != bool(args.public_qa_reader_revision):
        parser.error("--public-qa-reader-model and --public-qa-reader-revision must be supplied together")
    if args.public_tuning_config is not None:
        if not args.public_tuning_config.is_file():
            parser.error(f"--public-tuning-config does not exist: {args.public_tuning_config}")
        if args.public_dataset in {"fb15k237", "fb15k-237"}:
            parser.error("--public-tuning-config applies to LoCoMo/LongMemEval retrieval; FB15k-237 KGE selection is separate")
    if args.public_select_kge_epoch and args.public_dataset in {"locomo", "longmemeval"}:
        parser.error("--public-select-kge-epoch applies to FB15k-237")
    if args.public_kge_validation_grid is not None:
        if not args.public_kge_validation_grid.is_file():
            parser.error(f"--public-kge-validation-grid does not exist: {args.public_kge_validation_grid}")
        if args.public_dataset not in {"fb15k237", "fb15k-237", "all"}:
            parser.error("--public-kge-validation-grid applies to FB15k-237")
        try:
            grid_payload = json.loads(args.public_kge_validation_grid.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            parser.error(f"Could not read FB15k-237 validation grid: {exc}")
        if (not isinstance(grid_payload, list) or not grid_payload
                or not all(isinstance(row, dict) for row in grid_payload)):
            parser.error("FB15k-237 validation grid must be a nonempty JSON list of configuration objects")

    use_text = bool(args.use_text) and not bool(args.no_text)
    output_root = Path(args.output_root)
    manifest: Dict[str, Any] = {
        "mode": args.mode,
        "seeds": [int(seed) for seed in args.seeds],
        "corpus_sizes": [int(size) for size in args.corpus_sizes],
        "capacity_checkpoints": [int(value) for value in args.capacity_checkpoints],
        "capacity_corpus": args.capacity_corpus,
        "capacity_ca3_only": bool(args.capacity_ca3_only),
        "capacity_noise_phase_diagram": bool(args.capacity_noise_phase_diagram),
        "capacity_checkpoint_replay": {
            "mode": args.capacity_replay_mode,
            "passes": int(args.capacity_replay_passes),
            "duration_ms": float(args.capacity_replay_duration_ms),
            "spontaneous_noise_std": float(args.capacity_spontaneous_noise_std),
        },
        "capacity_overrides": list(args.capacity_override),
        "ablation_conditions": list(args.ablation_conditions or []),
        "baseline_semantic_enabled": bool(args.baseline_semantic),
        "baseline_hybrid_candidate_top_k": int(args.baseline_hybrid_candidate_top_k),
        "hard_negative_ca3_neuron_backend": args.hard_negative_ca3_neuron_backend,
        "public_neural_retrieval_corruption": {
            "input_spike_dropout": float(args.public_neural_spike_dropout),
            "input_spike_jitter_ms": float(args.public_neural_timing_jitter_ms),
            "input_value_noise_std": float(args.public_neural_value_noise_std),
            "noise_seed": int(args.public_neural_noise_seed),
        },
        "public_methods": list(args.public_methods or []),
        "public_ca3_neuron_backend": args.public_ca3_neuron_backend,
        "public_kge_models": list(args.public_kge_models),
        "public_select_kge_epoch": bool(args.public_select_kge_epoch),
        "public_kge_validation_grid": ({
            "path": str(args.public_kge_validation_grid.resolve()),
            "configurations": grid_payload,
        } if args.public_kge_validation_grid else None),
        "public_qa_reader": ({
            "model": args.public_qa_reader_model,
            "revision": args.public_qa_reader_revision,
            "device": int(args.public_qa_reader_device),
            "top_k": int(args.public_qa_top_k),
        } if args.public_qa_reader_model else None),
        "public_tuning_config": ({
            "path": str(args.public_tuning_config.resolve()),
            "sha256": hashlib.sha256(args.public_tuning_config.read_bytes()).hexdigest(),
        } if args.public_tuning_config else None),
        "use_text": use_text,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_revision": _git_revision(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "source_sha256": _source_fingerprints(),
    }

    if args.mode in {"baseline", "all"}:
        manifest["baseline_runs"] = _run_baseline_matrix(
            args.seeds,
            args.corpus_sizes,
            cue_fraction=args.cue_fraction,
            use_text=use_text,
            include_semantic=bool(args.baseline_semantic),
            hybrid_candidate_top_k=int(args.baseline_hybrid_candidate_top_k),
            output_root=output_root,
        )

    if args.mode in {"hard_negatives", "all"}:
        manifest["hard_negative_run"] = _run_hard_negative_suite(
            args.seeds,
            episode_count=args.hard_negative_episodes,
            methods=args.hard_negative_methods,
            use_text=use_text,
            ca3_neuron_backend=args.hard_negative_ca3_neuron_backend,
            output_root=output_root,
        )

    if args.mode == "diagnostics" or (args.mode == "all" and args.diagnostic_evaluations):
        manifest["novelty_diagnostics"] = _run_novelty_diagnostics(
            args.diagnostic_evaluations or (), output_root
        )

    if args.mode in {"capacity", "all"}:
        manifest["capacity_runs"] = _run_capacity_matrix(
            args.seeds,
            args.capacity_checkpoints,
            preset=args.capacity_preset,
            sample_size=args.capacity_sample_size,
            use_text=use_text,
            corpus=args.capacity_corpus,
            ca3_capacity_only=bool(args.capacity_ca3_only),
            noise_phase_diagram=bool(args.capacity_noise_phase_diagram),
            replay_mode=args.capacity_replay_mode,
            replay_passes=int(args.capacity_replay_passes),
            replay_duration_ms=float(args.capacity_replay_duration_ms),
            spontaneous_noise_std=float(args.capacity_spontaneous_noise_std),
            memory_overrides=args.capacity_override,
            output_root=output_root,
        )

    if args.mode in {"ablation", "all"}:
        manifest["ablation_runs"] = _run_ablation_matrix(
            args.seeds,
            args.corpus_sizes,
            preset=args.ablation_preset,
            cue_fraction=args.cue_fraction,
            use_text=use_text,
            conditions=tuple(args.ablation_conditions or ()),
            output_root=output_root,
        )

    if args.mode in {"public", "all"}:
        if args.public_dataset == "all":
            manifest["public_runs"] = {
                dataset: _run_public_dataset(
                    dataset=dataset,
                    split=args.public_split,
                    train_limit=args.public_train_limit,
                    eval_limit=args.public_eval_limit,
                    seeds=args.public_seeds,
                    output_root=output_root,
                    epochs=args.public_epochs,
                    dimension=args.public_dimension,
                    negative_samples=args.public_negative_samples,
                    batch_size=args.public_batch_size,
                    learning_rate=args.public_learning_rate,
                    kge_models=args.public_kge_models,
                    qa_reader_model=args.public_qa_reader_model,
                    qa_reader_revision=args.public_qa_reader_revision,
                    qa_reader_device=args.public_qa_reader_device,
                    qa_reader_top_k=args.public_qa_top_k,
                    tuning_config=args.public_tuning_config,
                    select_kge_epoch=bool(args.public_select_kge_epoch),
                    kge_validation_grid=args.public_kge_validation_grid,
                    methods=args.public_methods,
                    ca3_neuron_backend=args.public_ca3_neuron_backend,
                    neural_spike_dropout=float(args.public_neural_spike_dropout),
                    neural_timing_jitter_ms=float(args.public_neural_timing_jitter_ms),
                    neural_value_noise_std=float(args.public_neural_value_noise_std),
                    neural_noise_seed=int(args.public_neural_noise_seed),
                )
                for dataset in ("locomo", "longmemeval", "fb15k237")
            }
        else:
            manifest["public_runs"] = [
                _run_public_dataset(
                    dataset=args.public_dataset,
                    split=args.public_split,
                    train_limit=args.public_train_limit,
                    eval_limit=args.public_eval_limit,
                    seeds=args.public_seeds,
                    output_root=output_root,
                    epochs=args.public_epochs,
                    dimension=args.public_dimension,
                    negative_samples=args.public_negative_samples,
                    batch_size=args.public_batch_size,
                    learning_rate=args.public_learning_rate,
                    kge_models=args.public_kge_models,
                    qa_reader_model=args.public_qa_reader_model,
                    qa_reader_revision=args.public_qa_reader_revision,
                    qa_reader_device=args.public_qa_reader_device,
                    qa_reader_top_k=args.public_qa_top_k,
                    tuning_config=args.public_tuning_config,
                    select_kge_epoch=bool(args.public_select_kge_epoch),
                    kge_validation_grid=args.public_kge_validation_grid,
                    methods=args.public_methods,
                    ca3_neuron_backend=args.public_ca3_neuron_backend,
                    neural_spike_dropout=float(args.public_neural_spike_dropout),
                    neural_timing_jitter_ms=float(args.public_neural_timing_jitter_ms),
                    neural_value_noise_std=float(args.public_neural_value_noise_std),
                    neural_noise_seed=int(args.public_neural_noise_seed),
                )
            ]
        if args.gate:
            public_runs = manifest["public_runs"]
            if isinstance(public_runs, dict):
                failures = [name for name, run in public_runs.items() if run.get("returncode") != 0]
                if failures:
                    raise SystemExit(f"Public benchmark gate failed for: {failures}")
            elif public_runs and public_runs[0].get("returncode") != 0:
                raise SystemExit("Public benchmark gate failed.")

    _save_manifest(output_root, manifest)
    print(json.dumps({"output_root": str(output_root), "status": "ok", "mode": args.mode}, indent=2))


if __name__ == "__main__":
    main()
