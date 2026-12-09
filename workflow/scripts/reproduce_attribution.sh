#!/usr/bin/env bash
# Reproduce development E0/E1/E2 on an existing GPU. Never creates a pod.
set -euo pipefail
cd "$(dirname "$0")/.."
attribution_python="${ATTRIBUTION_PYTHON:-python}"
attribution_output="${1:-runs/attribution_reproduction}"
attribution_device="${ATTRIBUTION_DEVICE:-cuda:0}"
attribution_3b="${ATTRIBUTION_MODEL_3B:-data/models/Qwen2.5-3B-Instruct}"
attribution_7b="${ATTRIBUTION_MODEL_7B:-data/models/Qwen2.5-7B-Instruct}"
if [[ -e "$attribution_output" ]]; then
  echo "Choose a new output directory: $attribution_output" >&2
  exit 1
fi
export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
mkdir -p "$attribution_output/reports"
"$attribution_python" scripts/run_attribution.py prepare --output "$attribution_output/prepared"
"$attribution_python" scripts/analyze_attribution_candidates.py --output "$attribution_output/reports/e0"
"$attribution_python" scripts/analyze_attribution_random_seeds.py --output "$attribution_output/reports/e0/random_seed_sensitivity"
for attribution_reader in qwen3b qwen7b; do
  attribution_model="$attribution_3b"
  if [[ "$attribution_reader" == qwen7b ]]; then attribution_model="$attribution_7b"; fi
  for attribution_shard in 0 1; do
    "$attribution_python" scripts/run_attribution.py run \
      --prepared "$attribution_output/prepared" \
      --output "$attribution_output/$attribution_reader/shard_$attribution_shard" \
      --model-path "$attribution_model" --reader "$attribution_reader" \
      --device "$attribution_device" --shards 2 --shard "$attribution_shard" --budget 2400
  done
done
"$attribution_python" scripts/verify_attribution.py --prepared "$attribution_output/prepared" --run-root "$attribution_output" --output "$attribution_output/reports/verification.json"
"$attribution_python" scripts/report_attribution.py --run-dir "$attribution_output" --output "$attribution_output/reports"
echo "Completed: $attribution_output/reports/results.html"
