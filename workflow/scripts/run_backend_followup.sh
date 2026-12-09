#!/usr/bin/env bash
# Run one shard on one already allocated GPU; launch with nohup from the pod.
set -u
cd /home/user/agent4rec
backend_followup_reader="$1"
backend_followup_gpu="$2"
backend_followup_shard="$3"
backend_followup_out="runs/mechanism_v2/backend_followup/$backend_followup_reader/shard_$backend_followup_shard"
mkdir -p "$backend_followup_out"
printf '%s\n' "$$" > "$backend_followup_out/wrapper_pid"
export CUDA_VISIBLE_DEVICES="$backend_followup_gpu"
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=1
backend_followup_model="data/models/Qwen2.5-3B-Instruct"
if [[ "$backend_followup_reader" == qwen7b ]]; then backend_followup_model="data/models/Qwen2.5-7B-Instruct"; fi
/home/user/.conda/envs/bias/bin/python -u scripts/run_attribution.py run \
  --prepared runs/mechanism_v2/backend_followup/prepared --output "$backend_followup_out" \
  --model-path "$backend_followup_model" --reader "$backend_followup_reader" --device cuda:0 \
  --shards 2 --shard "$backend_followup_shard" --budget 2400
backend_followup_status=$?
printf '%s\n' "$backend_followup_status" > "$backend_followup_out/exit_status"
exit "$backend_followup_status"
