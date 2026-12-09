#!/usr/bin/env bash
# Single-GPU sequential replay. Uses frozen study/attribution data and local models.
# Pass a NEW run directory; original measurements are preserved.
set -euo pipefail
task_python=${TASK_PYTHON:-python}
task_device=${TASK_DEVICE:-cuda:0}
task_run=${1:-runs/mechanism_replay}
task_report=${2:-reports/mechanism_replay}
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
test ! -e "$task_run/prepared_e3/selection.json"
"$task_python" scripts/prepare_mechanism.py select --output "$task_run/prepared_e3"
"$task_python" scripts/prepare_mechanism.py write --output "$task_run/prepared_e3" --device "$task_device"
"$task_python" scripts/prepare_mechanism.py finalize --output "$task_run/prepared_e3"
"$task_python" scripts/verify_mechanism_evidence.py --prepared "$task_run/prepared_e3" --output "$task_report/evidence_verification.json"
for size in 3B 7B; do
  reader="qwen${size,,}"
  for shard in 0 1; do
    "$task_python" scripts/run_attribution.py run --prepared "$task_run/prepared_e3" --output "$task_run/e3/$reader/shard_$shard" --reader "$reader" --model-path "data/models/Qwen2.5-$size-Instruct" --device "$task_device" --shards 2 --shard "$shard"
  done
done
"$task_python" scripts/report_mechanism.py --prepared "$task_run/prepared_e3" --run-dir "$task_run/e3" --output "$task_report/e3"
