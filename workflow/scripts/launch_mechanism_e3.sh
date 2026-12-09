#!/usr/bin/env bash
# Run inside the existing four-GPU pod, from agent4rec. No pod lifecycle changes.
set -euo pipefail
task_python=${TASK_PYTHON:-/home/user/.conda/envs/bias/bin/python}
task_base=${1:-runs/mechanism_v2}
test -f "$task_base/prepared_e3/cases.json"
for spec in 'qwen3b 3B 0 0' 'qwen3b 3B 1 1' 'qwen7b 7B 2 0' 'qwen7b 7B 3 1'; do
  read -r reader size gpu shard <<< "$spec"
  out="$task_base/e3/$reader/shard_$shard"
  mkdir -p "$out"
  if test -f "$out/pid" && kill -0 "$(cat "$out/pid")" 2>/dev/null; then
    echo "Already running: $out"
    continue
  fi
  if test -f "$out/DONE.json"; then echo "Complete: $out"; continue; fi
  nohup env OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 "$task_python" -u scripts/run_attribution.py run --prepared "$task_base/prepared_e3" --output "$out" --model-path "data/models/Qwen2.5-$size-Instruct" --reader "$reader" --device "cuda:$gpu" --shards 2 --shard "$shard" > "$out/process.log" 2>&1 < /dev/null &
  echo "$!" > "$out/pid"
  echo "Started $out on GPU $gpu"
done
