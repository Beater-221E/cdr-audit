#!/usr/bin/env bash
set -euo pipefail
cd /home/user/agent4rec
task_reader=${1:?qwen7b or vicuna7b}
task_shards=${2:?number of GPUs on this existing pod}
task_root=${3:-runs/verification_v5/llm}
test -f "$task_root/prepared/DONE.json"
task_extra=()
if test "$task_reader" = qwen7b; then
 task_model=data/models/Qwen2.5-7B-Instruct
elif test "$task_reader" = vicuna7b; then
 task_model=../driving-modality-interference/data/checkpoints/lmdrive/vicuna-7b-v1.5-16k
 task_extra=(--chat-template-file configs/verification_v5/vicuna_single_turn.jinja --methods v5_AB_aligned v5_AB_permuted_1701 v5_AB_permuted_1702 v5_AB_permuted_1703)
else
 echo 'Unknown reader' >&2; exit 2
fi
for ((task_shard=0; task_shard<task_shards; task_shard++)); do
 task_out="$task_root/$task_reader/shard_$task_shard"
 mkdir -p "$task_out"
 if test -f "$task_out/DONE.json"; then echo "Complete $task_out"; continue; fi
 if test -f "$task_out/pid" && kill -0 "$(cat "$task_out/pid")" 2>/dev/null; then echo "Already running $task_out"; continue; fi
 nohup bash scripts/verification_reader_worker.sh "$task_out" --prepared "$task_root/prepared" --model-path "$task_model" --reader "$task_reader" --device "cuda:$task_shard" --shards "$task_shards" --shard "$task_shard" --batch-size 8 --budget 2400 "${task_extra[@]}" > "$task_out/process.log" 2>&1 < /dev/null &
 echo "$!" > "$task_out/pid"
 echo "Started $task_out on GPU $task_shard"
done
