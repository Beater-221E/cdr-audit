#!/usr/bin/env bash
# Fresh strict SASRec training + fixed candidate interface, one existing GPU.
set -euo pipefail
task_python=${TASK_PYTHON:-python}
task_device=${TASK_DEVICE:-cuda:0}
task_run=${1:-runs/backend_mechanism_replay}
test ! -e "$task_run"
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
"$task_python" scripts/train_mechanism_backend.py --prepared runs/study/prepared --output "$task_run/backend" --sibling-src ../llm4rec-bias-Integrated/src --device "$task_device" --epochs 20 --patience 3 --batch-size 256 --seed 2026
"$task_python" scripts/verify_mechanism_backend.py --run "$task_run/backend" --prepared runs/study/prepared --sibling-src ../llm4rec-bias-Integrated/src
"$task_python" scripts/prepare_backend_interface.py --original runs/attribution_v1/prepared --backend "$task_run/backend" --facts runs/mechanism_v2/prepared_e3/selection.json --output "$task_run/backend_interface/prepared" --tokenizer data/models/Qwen2.5-3B-Instruct
for size in 3B 7B; do
  reader="qwen${size,,}"
  task_out="$task_run/backend_interface/$reader/shard_0"
  mkdir -p "$task_out"
  set +e
  "$task_python" scripts/run_attribution.py run --prepared "$task_run/backend_interface/prepared" --output "$task_out" --model-path "data/models/Qwen2.5-$size-Instruct" --reader "$reader" --device "$task_device" --shards 1 --shard 0 --budget 2400
  task_status=$?
  set -e
  printf '%s\n' "$task_status" > "$task_out/exit_status"
  test "$task_status" -eq 0
done
"$task_python" scripts/verify_backend_interface.py --run-root "$task_run/backend_interface"
"$task_python" scripts/report_backend_interface.py --run-root "$task_run/backend_interface" --e3 runs/mechanism_v2/e3
