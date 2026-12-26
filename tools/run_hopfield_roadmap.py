#!/usr/bin/env python3
"""Run one reproducible stage from ``roadmapcodex.md``.

Stage commands dispatch to the stage-specific runners. Stage 4 connects the
existing public retrieval adapters to the shared pinned extractive reader.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _stage4(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(description="Run LongMemEval or LoCoMo retrieval plus one fixed reader.")
    parser.add_argument("--dataset", choices=("longmemeval", "locomo"), default="longmemeval")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--methods", nargs="+", default=["bm25", "semantic_vector_rag", "spiking_multimodal_memory"])
    parser.add_argument("--eval-limit", type=int, default=0)
    parser.add_argument("--granularity", choices=("session", "turn"), default="session")
    parser.add_argument("--no-image-captions", action="store_true")
    parser.add_argument("--ca3-neuron-backend", choices=("python", "numpy"), default="numpy")
    parser.add_argument("--reader-model", default="deepset/minilm-uncased-squad2", help="Hugging Face extractive QA model identifier")
    parser.add_argument("--reader-revision", default="934656cdda79824eabf503ed56e15c01ddbdbe3f", help="immutable model commit hash")
    parser.add_argument("--reader-device", type=int, default=-1, help="-1 CPU; otherwise CUDA index")
    parser.add_argument("--reader-batch-size", type=int, default=16)
    parser.add_argument("--reader-threads", type=int, default=4)
    parser.add_argument("--reader-quantization", choices=("none", "dynamic_int8"), default="none")
    parser.add_argument("--reader-top-k", type=int, default=5)
    parser.add_argument("--output-root", type=Path, default=ROOT / "outputs" / "public_benchmarks")
    args = parser.parse_args(argv)

    from tools.public_dataset_runners import run_locomo_benchmark, run_longmemeval_benchmark
    from tools.fixed_reader_qa import (
        PinnedExtractiveReader,
        _atomic_json,
        _load_rows,
        _sha256,
        evaluate_fixed_reader_qa,
    )

    common = {
        "seeds": tuple(args.seeds),
        "methods": tuple(args.methods),
        "eval_limit": args.eval_limit,
        "include_reader_contexts": True,
        "ca3_neuron_backend": args.ca3_neuron_backend,
        "output_root": args.output_root,
    }
    if args.dataset == "longmemeval":
        retrieval = run_longmemeval_benchmark(**common)
    else:
        retrieval = run_locomo_benchmark(
            **common,
            granularity=args.granularity,
            include_image_captions=not args.no_image_captions,
        )
    retrieval_dir = Path(retrieval["run_dir"])
    reader_input = retrieval_dir / "fixed_reader_qa.jsonl"
    rows = _load_rows(reader_input)
    reader = PinnedExtractiveReader(
        args.reader_model,
        args.reader_revision,
        args.reader_device,
        args.reader_batch_size,
        args.reader_threads,
        args.reader_quantization,
    )
    checkpoint_path = retrieval_dir / "fixed_reader.predictions.checkpoint.json"
    identity = {
        "input_sha256": _sha256(reader_input),
        "model": args.reader_model,
        "revision": args.reader_revision,
        "top_k": int(args.reader_top_k),
        "device": int(args.reader_device),
        "batch_size": int(args.reader_batch_size),
        "torch_threads": int(args.reader_threads),
        "quantization": args.reader_quantization,
        "reader_source_sha256": _sha256(Path(__file__).resolve().parents[0] / "fixed_reader_qa.py"),
    }
    report = evaluate_fixed_reader_qa(
        rows,
        reader,
        top_k=args.reader_top_k,
        checkpoint_path=checkpoint_path,
        checkpoint_identity=identity,
    )
    report["retrieval_run_dir"] = str(retrieval_dir.resolve())
    report["retrieval_summary"] = str((retrieval_dir / "summary.json").resolve())
    report["reader_input_sha256"] = _sha256(reader_input)
    report["generated_at_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    report_path = retrieval_dir / "fixed_reader_report.json"
    _atomic_json(report_path, report)
    manifest_path = retrieval_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest.setdefault("files", []).append(report_path.name)
    manifest["files"].append(checkpoint_path.name)
    manifest["fixed_reader"] = {
        "input": reader_input.name,
        "input_sha256": identity["input_sha256"],
        "report": report_path.name,
        "report_sha256": _sha256(report_path),
        "checkpoint": checkpoint_path.name,
        "checkpoint_sha256": _sha256(checkpoint_path),
        "model": args.reader_model,
        "revision": args.reader_revision,
        "roadmap_wrapper_sha256": _sha256(Path(__file__).resolve()),
    }
    _atomic_json(manifest_path, manifest)
    print(json.dumps({"retrieval_run_dir": str(retrieval_dir.resolve()), "reader_report": str(report_path.resolve())}, indent=2))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in {"-h", "--help"}:
        print(__doc__)
        print("usage: run_hopfield_roadmap.py {stage0,stage1,stage2,stage3,stage4} [stage options]")
        return 0 if args else 2
    stage, stage_args = args[0], args[1:]
    if stage == "stage0":
        from tools.run_hopfield_rewiring_study import main as stage_main
        return stage_main(stage_args)
    if stage in {"stage1", "stage2"}:
        from tools.run_sequential_associative_study import main as stage_main
        return stage_main(["--stage", stage, *stage_args])
    if stage == "stage3":
        from tools.run_wikidata5m_alias_masked_study import main as stage_main
        return stage_main(stage_args)
    if stage == "stage4":
        return _stage4(stage_args)
    raise SystemExit(f"unknown stage {stage!r}; choose stage0, stage1, stage2, stage3, or stage4")


if __name__ == "__main__":
    raise SystemExit(main())
