#!/usr/bin/env bash
# Execute inside the existing four-GPU pod after checking all GPUs are idle.
set -euo pipefail
cd /home/user/agent4rec
for backend_followup_spec in "qwen3b 0 0" "qwen3b 1 1" "qwen7b 2 0" "qwen7b 3 1"; do
  read -r backend_followup_reader backend_followup_gpu backend_followup_shard <<< "$backend_followup_spec"
  backend_followup_out="runs/mechanism_v2/backend_followup/$backend_followup_reader/shard_$backend_followup_shard"
  if [[ -e "$backend_followup_out/wrapper_pid" || -e "$backend_followup_out/config.json" ]]; then
    echo "Refusing to launch an existing shard: $backend_followup_out" >&2
    exit 1
  fi
done
for backend_followup_spec in "qwen3b 0 0" "qwen3b 1 1" "qwen7b 2 0" "qwen7b 3 1"; do
  read -r backend_followup_reader backend_followup_gpu backend_followup_shard <<< "$backend_followup_spec"
  backend_followup_out="runs/mechanism_v2/backend_followup/$backend_followup_reader/shard_$backend_followup_shard"
  mkdir -p "$backend_followup_out"
  nohup bash scripts/run_backend_followup.sh "$backend_followup_reader" "$backend_followup_gpu" "$backend_followup_shard" \
    > "$backend_followup_out/process.log" 2>&1 < /dev/null &
  printf '%s %s %s\n' "$backend_followup_reader" "$backend_followup_shard" "$!"
done
