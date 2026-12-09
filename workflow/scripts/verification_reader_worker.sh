#!/usr/bin/env bash
set -u
task_out=$1
shift
env OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 /home/user/.conda/envs/bias/bin/python -u scripts/run_verification_reader.py --output "$task_out" "$@"
task_status=$?
printf '%s\n' "$task_status" > "$task_out/exit_status"
exit "$task_status"
