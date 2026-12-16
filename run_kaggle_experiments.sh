#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON:-python}"

exec "$PYTHON_BIN" tools/large_scale_research_runner.py \
  --mode all \
  --seeds 0 1 2 3 4 5 6 7 8 9 \
  --corpus-sizes 64 128 256 \
  --capacity-checkpoints 100 500 1000 \
  --capacity-preset fast \
  --capacity-sample-size 64 \
  --capacity-corpus diverse_entities \
  --capacity-ca3-only \
  --capacity-override dg_bridge_gain=60 \
  --capacity-override ca3_recurrent_scale=0.25 \
  --ablation-preset tuned \
  --public-dataset locomo \
  --public-eval-limit 0 \
  --public-seeds 0 1 2 \
  --output-root "$ROOT_DIR/outputs/large_scale_runs" \
  "$@"
