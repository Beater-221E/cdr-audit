#!/usr/bin/env bash
set -u
task_kind=${1:?writer or reader}
task_output=${2:?output directory}
shift 2
if test "$task_kind" = writer; then
 task_script=scripts/run_memory_boundary_writer.py
else
 task_script=scripts/run_verification_reader.py
fi
env OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false /home/user/.conda/envs/bias/bin/python -u "$task_script" --output "$task_output" "$@"
task_status=$?
printf '%s\n' "$task_status" > "$task_output/exit_status"
exit "$task_status"
