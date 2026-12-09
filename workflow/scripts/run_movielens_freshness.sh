#!/usr/bin/env bash
set -u
cd /home/user/agent4rec || exit 2
OUT=${1:-reports/discovery_v3/movielens100k}
printf '%s\n' "$$" > "$OUT/wrapper_pid"
export CUDA_VISIBLE_DEVICES=0
export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
/home/user/.conda/envs/bias/bin/python scripts/discover_movielens_freshness.py --phase run --output "$OUT" --device cuda:0
status=$?
printf '%s\n' "$status" > "$OUT/exit_status"
exit "$status"
