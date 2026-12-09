#!/usr/bin/env bash
# Requires the existing local data/model artifacts and an authorized existing GPU pod.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
v10_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
v10_python="${V10_PYTHON:-$PROJECT_HOME/.conda/envs/bias/bin/python}"
v10_pod="${V10_POD:-user-1928703}"
v10_gpu="${V10_GPU:-1}"
cd "$v10_root"
"$v10_python" -B scripts/analyze_feature_salience_v10.py --self-test
# Prepared input and run configuration are frozen. Completed inference is resumed/skipped.
kubectl exec "$v10_pod" -- env CUDA_VISIBLE_DEVICES="$v10_gpu" \
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  /home/user/.conda/envs/bias/bin/python -B -u \
  /home/user/agent4rec/scripts/run_feature_salience_v10.py
"$v10_python" -B scripts/analyze_feature_salience_v10.py --require-complete
