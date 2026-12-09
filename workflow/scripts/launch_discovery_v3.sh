#!/usr/bin/env bash
set -euo pipefail
task_python=${TASK_PYTHON:-/home/user/.conda/envs/bias/bin/python}
task_root=${1:-runs/discovery_v3/llm}
test -f "$task_root/prepared/cases.json"
for spec in 'qwen3b 3B 0 0' 'qwen3b 3B 1 1' 'qwen7b 7B 2 0' 'qwen7b 7B 3 1'; do
 read -r reader size gpu shard <<< "$spec"
 task_out="$task_root/$reader/shard_$shard"
 mkdir -p "$task_out"
 if test -f "$task_out/DONE.json"; then echo "Complete $task_out"; continue; fi
 if test -f "$task_out/pid" && kill -0 "$(cat "$task_out/pid")" 2>/dev/null; then echo "Running $task_out"; continue; fi
 nohup env OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 "$task_python" -u scripts/run_attribution.py run --prepared "$task_root/prepared" --output "$task_out" --model-path "data/models/Qwen2.5-$size-Instruct" --reader "$reader" --device "cuda:$gpu" --shards 2 --shard "$shard" > "$task_out/process.log" 2>&1 < /dev/null &
 echo "$!" > "$task_out/pid"
 echo "Started $task_out GPU $gpu"
done
