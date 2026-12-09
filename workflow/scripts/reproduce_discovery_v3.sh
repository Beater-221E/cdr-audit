#!/usr/bin/env bash
# Run inside an existing 4-GPU pod, from the repository root.
# Reuses frozen prior study artifacts; a fresh output directory is required.
set -euo pipefail
ROOT=${1:-runs/discovery_v3_reproduction/llm}
PYTHON=${PYTHON:-/home/user/.conda/envs/bias/bin/python}
if [[ -e "$ROOT/prepared/manifest.json" ]]; then
  echo "Prepared output already exists: $ROOT. Use a fresh directory." >&2
  exit 1
fi
"$PYTHON" scripts/prepare_discovery_v3.py --output "$ROOT/prepared"
bash scripts/launch_discovery_v3.sh "$ROOT"
echo "Jobs launched. Once all four shard DONE files exist, run:"
echo "PYTHONPATH=.vendor $PYTHON scripts/report_discovery_v3.py --prepared $ROOT/prepared --run-dir $ROOT --output $ROOT/report"
echo "The report refuses incomplete runs; raw logs and per-request token counts remain in each shard."
