#!/usr/bin/env bash
set -u
cd /home/user/agent4rec
provenance_reader="$1"
provenance_gpu="$2"
provenance_shard="$3"
provenance_out="runs/mechanism_v2/provenance_cross/$provenance_reader/shard_$provenance_shard"
mkdir -p "$provenance_out"
printf '%s\n' "$$" > "$provenance_out/wrapper_pid"
export CUDA_VISIBLE_DEVICES="$provenance_gpu"
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=1
provenance_model="data/models/Qwen2.5-3B-Instruct"
if [[ "$provenance_reader" == qwen7b ]]; then provenance_model="data/models/Qwen2.5-7B-Instruct"; fi
/home/user/.conda/envs/bias/bin/python -u scripts/run_attribution.py run \
  --prepared runs/mechanism_v2/provenance_cross/prepared --output "$provenance_out" \
  --model-path "$provenance_model" --reader "$provenance_reader" --device cuda:0 \
  --shards 2 --shard "$provenance_shard" --budget 2400
provenance_status=$?
printf '%s\n' "$provenance_status" > "$provenance_out/exit_status"
exit "$provenance_status"
