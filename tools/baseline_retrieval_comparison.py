#!/usr/bin/env python3
"""Compatibility wrapper around the canonical baseline comparison suite."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmark import run_baseline_comparison


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Compare retrieval baselines on the same corpus and queries.")
    parser.add_argument("--corpus-size", type=int, default=64)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--cue-fraction", type=float, default=0.4)
    parser.add_argument("--use-text", action="store_true", default=True)
    parser.add_argument("--no-text", action="store_true")
    parser.add_argument("--semantic-baseline", action="store_true",
                        help="Include pinned MiniLM and MiniLM→CA1 reranking on the shared corpus and queries.")
    parser.add_argument("--hybrid-candidate-top-k", type=int, default=100,
                        help="Number of generated candidates reranked by neural CA1 readout.")
    parser.add_argument("--output-root", type=Path, default=Path("outputs/baselines"))
    args = parser.parse_args()
    summary = run_baseline_comparison(
        corpus_size=args.corpus_size,
        seeds=tuple(args.seeds),
        cue_fraction=args.cue_fraction,
        use_text=bool(args.use_text) and not bool(args.no_text),
        output_root=args.output_root,
        include_semantic=bool(args.semantic_baseline),
        hybrid_candidate_top_k=int(args.hybrid_candidate_top_k),
    )
    print(json.dumps({"metadata": summary["metadata"]}, indent=2))
