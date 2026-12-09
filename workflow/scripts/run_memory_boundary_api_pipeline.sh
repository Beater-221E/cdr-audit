#!/usr/bin/env bash
set -euo pipefail
# Run inside an existing pod. Credentials come from the environment or a private
# temporary file; they are never arguments, repository files, or shell output.
task_root=${1:-runs/memory_boundary_v6}
task_python=${TASK_PYTHON:-/home/user/.conda/envs/bias/bin/python}
task_key_file=${TRITONAI_KEY_FILE:-/tmp/agent4rec_triton_api_key}
task_api_root="$task_root/llm"
trap 'task_exit=$?; printf "%s\n" "$task_exit" > "$task_api_root/pipeline_exit_status"' EXIT
test -f "$task_root/backend/DONE.json"
test -f "$task_api_root/prepared/writer_jobs.json"
mkdir -p "$task_api_root/writer/shard_0" "$task_api_root/glm53/shard_0" "$task_api_root/glm53flash/shard_0"
if ! test -f "$task_api_root/writer/shard_0/DONE.json"; then
 "$task_python" -u scripts/run_memory_boundary_api.py writer --prepared "$task_api_root/prepared" \
   --output "$task_api_root/writer/shard_0" --model api-glm-5.3 --key-file "$task_key_file" \
   --concurrency 6 --requests-per-minute 90 --http-retries 3 --retry-transport-failures \
   > "$task_api_root/writer/shard_0/process.log" 2>&1
 printf '0\n' > "$task_api_root/writer/shard_0/exit_status"
fi
if ! test -f "$task_api_root/prepared/DONE.json"; then
 "$task_python" -u scripts/prepare_memory_boundary_text.py finalize --prepared "$task_root/prepared" \
   --backend "$task_root/backend" --output "$task_api_root/prepared" > "$task_api_root/finalize.log" 2>&1
fi
if ! test -f "$task_api_root/glm53/shard_0/DONE.json"; then
 "$task_python" -u scripts/run_memory_boundary_api.py reader --prepared "$task_api_root/prepared" \
   --output "$task_api_root/glm53/shard_0" --model api-glm-5.3 --reader glm53 \
   --key-file "$task_key_file" --concurrency 6 --requests-per-minute 90 \
   > "$task_api_root/glm53/shard_0/process.log" 2>&1
 printf '0\n' > "$task_api_root/glm53/shard_0/exit_status"
fi
if ! test -f "$task_api_root/glm53flash/shard_0/DONE.json"; then
 "$task_python" -u scripts/run_memory_boundary_api.py reader --prepared "$task_api_root/prepared" \
   --output "$task_api_root/glm53flash/shard_0" --model api-glm-5.3-flash --reader glm53flash \
   --key-file "$task_key_file" --concurrency 6 --requests-per-minute 90 --auxiliary-only \
   --methods cf_none cf_recent128 cf_summary128 cf_retrieved128 cf_compressed128 \
   > "$task_api_root/glm53flash/shard_0/process.log" 2>&1
 printf '0\n' > "$task_api_root/glm53flash/shard_0/exit_status"
fi
test -f "$task_api_root/glm53/shard_0/DONE.json"
test -f "$task_api_root/glm53flash/shard_0/DONE.json"
printf 'All API writer and reader stages completed.\n'
"$task_python" -u scripts/report_memory_boundary.py --run "$task_api_root" \
  --prepared "$task_api_root/prepared" --output "reports/${task_root##*/}/results" \
  > "$task_api_root/report.log" 2>&1
