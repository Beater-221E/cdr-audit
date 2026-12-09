#!/usr/bin/env bash
# Rebuild the follow-up on one existing GPU, processing four shards serially.
set -euo pipefail
cd "$(dirname "$0")/.."
study_python="${STUDY_PYTHON:-python}"
study_output="${1:-runs/study_reproduction}"
study_data="${STUDY_DATA_ROOT:-../llm4rec-bias-Integrated/data/processed/amazon14}"
study_model="${STUDY_MODEL_PATH:-data/models/Qwen2.5-3B-Instruct}"
study_pilot_requests="${STUDY_PILOT_REQUESTS:-runs/prepared/requests.json}"
study_device="${STUDY_DEVICE:-cuda:0}"
if [[ -e "$study_output" ]]; then
  echo "Output already exists; choose a new directory: $study_output" >&2
  exit 1
fi
if [[ ! -f "$study_pilot_requests" ]]; then
  echo "Missing original pilot request registry: $study_pilot_requests" >&2
  echo "Retain it to exclude previously examined pilot users from follow-up test selection." >&2
  exit 1
fi
export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
mkdir -p "$study_output/reports"
cp reports/study/experiment_plan.json "$study_output/reports/experiment_plan.json"
cp reports/study/output_policy.json "$study_output/reports/output_policy.json"
"$study_python" scripts/analyze_cohort.py \
  --data-root "$study_data" --output "$study_output/cohort" \
  --pilot-requests "$study_pilot_requests" --seed 2026
"$study_python" scripts/prepare_study.py \
  --cohort "$study_output/cohort/frozen" --output "$study_output/prepared" --per-stratum 16
"$study_python" scripts/analyze_offline.py \
  --prepared "$study_output/prepared" --output "$study_output/reports" --draws 2000 --seed 1105
for study_shard in 0 1 2 3; do
  "$study_python" scripts/run_study.py \
    --prepared "$study_output/prepared" --output "$study_output/shard_$study_shard" \
    --model-path "$study_model" --device "$study_device" --budget 2400 \
    --shards 4 --shard "$study_shard"
done
"$study_python" scripts/verify_study.py \
  --run-root "$study_output" --prepared "$study_output/prepared" \
  --model-path "$study_model" --output "$study_output/reports/verification.json"
"$study_python" scripts/report_study.py \
  --study "$study_output" --output "$study_output/reports" \
  --plan "$study_output/reports/experiment_plan.json" --replicates 2000
echo "Completed study report: $study_output/reports/REPORT.md"
