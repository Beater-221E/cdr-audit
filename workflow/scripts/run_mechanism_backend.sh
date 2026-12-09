#!/usr/bin/env bash
# Run under nohup; records exit status even on training/evaluation failure.
set -u
cd /home/user/agent4rec
out="${1:-runs/mechanism_v2/backend}"
mkdir -p "$out"
printf '%s\n' "$$" > "$out/wrapper_pid"
export CUDA_VISIBLE_DEVICES=0
/home/user/.conda/envs/bias/bin/python -u scripts/train_mechanism_backend.py --output "$out"
status=$?
printf '%s\n' "$status" > "$out/exit_status"
exit "$status"
