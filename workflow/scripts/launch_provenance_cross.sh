#!/usr/bin/env bash
# Run inside the existing four-GPU pod only after checking it is idle.
set -euo pipefail
cd /home/user/agent4rec
for provenance_spec in "qwen3b 0 0" "qwen3b 1 1" "qwen7b 2 0" "qwen7b 3 1"; do
  read -r provenance_reader provenance_gpu provenance_shard <<< "$provenance_spec"
  provenance_out="runs/mechanism_v2/provenance_cross/$provenance_reader/shard_$provenance_shard"
  if [[ -e "$provenance_out/wrapper_pid" || -e "$provenance_out/config.json" ]]; then
    echo "Refusing existing shard: $provenance_out" >&2
    exit 1
  fi
done
for provenance_spec in "qwen3b 0 0" "qwen3b 1 1" "qwen7b 2 0" "qwen7b 3 1"; do
  read -r provenance_reader provenance_gpu provenance_shard <<< "$provenance_spec"
  provenance_out="runs/mechanism_v2/provenance_cross/$provenance_reader/shard_$provenance_shard"
  mkdir -p "$provenance_out"
  nohup bash scripts/run_provenance_cross.sh "$provenance_reader" "$provenance_gpu" "$provenance_shard" \
    > "$provenance_out/process.log" 2>&1 < /dev/null &
  printf '%s %s %s\n' "$provenance_reader" "$provenance_shard" "$!"
done
