#!/usr/bin/env bash
set -u
cd /home/user/agent4rec
out=reports/discovery_v3/backend/freshness_controls
printf '%s\n' "$$" > "$out/wrapper_pid"
CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 /home/user/.conda/envs/bias/bin/python -u scripts/discover_freshness_controls.py --phase run --device cuda:0
status=$?
printf '%s\n' "$status" > "$out/exit_status"
exit "$status"
