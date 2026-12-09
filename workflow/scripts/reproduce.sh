#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
pilot_python="${PILOT_PYTHON:-python}"
pilot_output="${1:-runs/reproduction}"
pilot_data="${PILOT_DATA_ROOT:-../llm4rec-bias-Integrated/data/processed/amazon14}"
pilot_model="${PILOT_MODEL_PATH:-data/models/Qwen2.5-3B-Instruct}"
export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
"$pilot_python" -m personal_rec.run prepare --data-root "$pilot_data" --output "$pilot_output/prepared" --users 8 --seed 2026 --candidates 50
"$pilot_python" -m personal_rec.run evaluate --prepared "$pilot_output/prepared" --output "$pilot_output/evaluation" --model-path "$pilot_model" --device "${PILOT_DEVICE:-cuda:0}" --methods cf_direct llm_summary agent_summary_cf llm_raw llm_retrieval agent_cf content_direct agent_summary_content --budgets 2400 4000
"$pilot_python" scripts/verify_run.py --run "$pilot_output/evaluation" --prepared "$pilot_output/prepared" --model-path "$pilot_model"
"$pilot_python" scripts/report.py --run "$pilot_output/evaluation" --prepared "$pilot_output/prepared"
