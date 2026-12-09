#!/usr/bin/env bash
# Frozen before launch; use nohup. One reader per existing GPU.
set -u
cd /home/user/agent4rec
reader="$1"
gpu="$2"
out="runs/mechanism_v2/backend_interface/$reader/shard_0"
mkdir -p "$out"
printf '%s\n' "$$" > "$out/wrapper_pid"
export CUDA_VISIBLE_DEVICES="$gpu"
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=1
model="data/models/Qwen2.5-3B-Instruct"
if [[ "$reader" == qwen7b ]]; then model="data/models/Qwen2.5-7B-Instruct"; fi
/home/user/.conda/envs/bias/bin/python -u scripts/run_attribution.py run \
  --prepared runs/mechanism_v2/backend_interface/prepared --output "$out" \
  --model-path "$model" --reader "$reader" --device cuda:0 --shards 1 --shard 0 --budget 2400
status=$?
printf '%s\n' "$status" > "$out/exit_status"
exit "$status"
