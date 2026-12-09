#!/usr/bin/env bash
set -euo pipefail
# Execute from this repository on an already allocated GPU pod.
task_root=${1:?Provide a fresh runs/ output directory}
task_python=${TASK_PYTHON:-/home/user/.conda/envs/bias/bin/python}
task_check=${2:-}
if test -n "$task_check" && test "$task_check" != --check-only; then
 printf 'Only --check-only is accepted as the second argument.\n' >&2
 exit 2
fi
test ! -e "$task_root"
task_report="reports/${task_root##*/}"
test ! -e "$task_report"
"$task_python" scripts/check_memory_boundary_dependencies.py
"$task_python" -m py_compile scripts/prepare_memory_boundary.py scripts/score_memory_boundary.py \
 scripts/prepare_memory_boundary_text.py scripts/run_memory_boundary_api.py scripts/report_memory_boundary.py \
 scripts/check_memory_boundary_dependencies.py reports/memory_boundary_v6/backend_analysis.py
bash -n scripts/run_memory_boundary_api_pipeline.sh
if test "$task_check" = --check-only; then
 printf 'Frozen input/source hashes, package imports, local tokenizer, and shell/Python syntax checked; no inference or API calls.\n'
 exit 0
fi
if test -z "${TRITONAI_API_KEY:-}"; then test -s "${TRITONAI_KEY_FILE:-/tmp/agent4rec_triton_api_key}"; fi
"$task_python" -u scripts/prepare_memory_boundary.py --output "$task_root/prepared" \
 --data ../llm4rec-bias-Integrated/data/processed/amazon23 --previous runs/verification_v5/prepared --per-domain 400
"$task_python" -u scripts/score_memory_boundary.py --prepared "$task_root/prepared" --output "$task_root/backend" \
 --reference runs/verification_v5/backend --content runs/verification_v5/llm/prepared/content.npz \
 --sibling-src ../llm4rec-bias-Integrated/src --device cuda:0 --batch-size 512
"$task_python" -u reports/memory_boundary_v6/backend_analysis.py --backend "$task_root/backend" \
 --prepared "$task_root/prepared" --output "$task_report" --bootstrap 10000 --seed 20261108
"$task_python" -u scripts/prepare_memory_boundary_text.py select --prepared "$task_root/prepared" \
 --backend "$task_root/backend" --output "$task_root/llm/prepared" --model-path data/models/Qwen2.5-7B-Instruct
bash scripts/run_memory_boundary_api_pipeline.sh "$task_root"

