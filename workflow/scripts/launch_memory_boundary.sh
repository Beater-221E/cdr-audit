#!/usr/bin/env bash
set -euo pipefail
cd /home/user/agent4rec
task_stage=${1:?writer or qwen7b or qwen3b}
task_shards=${2:?number of idle GPUs in this existing pod}
task_root=${3:-runs/memory_boundary_v6/llm}
task_extra=()
if test "$task_stage" = writer; then
 task_kind=writer
 task_model=data/models/Qwen2.5-7B-Instruct
 test -f "$task_root/prepared/writer_jobs.json"
elif test "$task_stage" = qwen7b; then
 task_kind=reader
 task_model=data/models/Qwen2.5-7B-Instruct
 task_extra=(--reader qwen7b --budget 6144)
 test -f "$task_root/prepared/DONE.json"
elif test "$task_stage" = qwen3b; then
 task_kind=reader
 task_model=data/models/Qwen2.5-3B-Instruct
 task_extra=(--reader qwen3b --budget 6144 --methods cf_none cf_summary128 cf_recent128 cf_retrieved128 cf_compressed128)
 test -f "$task_root/prepared/DONE.json"
else
 echo 'Unknown stage' >&2; exit 2
fi
for ((task_shard=0; task_shard<task_shards; task_shard++)); do
 task_out="$task_root/$task_stage/shard_$task_shard"
 mkdir -p "$task_out"
 if test -f "$task_out/DONE.json"; then echo "Complete $task_out"; continue; fi
 if test -f "$task_out/pid" && kill -0 "$(cat "$task_out/pid")" 2>/dev/null; then echo "Already running $task_out"; continue; fi
 nohup bash scripts/memory_boundary_worker.sh "$task_kind" "$task_out" --prepared "$task_root/prepared" --model-path "$task_model" --device "cuda:$task_shard" --shards "$task_shards" --shard "$task_shard" --batch-size 8 "${task_extra[@]}" > "$task_out/process.log" 2>&1 < /dev/null &
 echo "$!" > "$task_out/pid"
 echo "Started $task_out on GPU $task_shard"
done
