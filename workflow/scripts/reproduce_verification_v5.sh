#!/usr/bin/env bash
# Execute inside an existing idle four-GPU pod. No downloads or pod lifecycle actions.
set -euo pipefail
verification_repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
cd "$verification_repo"
verification_root_arg=${1:?Usage: bash scripts/reproduce_verification_v5.sh NEW_OUTPUT_ROOT [--check-only]}
verification_mode=${2:-run}
if [[ "$verification_mode" != run && "$verification_mode" != --check-only ]]; then
  echo 'Second argument must be --check-only or omitted.' >&2; exit 2
fi
verification_python=/home/user/.conda/envs/bias/bin/python
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
verification_root=$("$verification_python" -c 'import os,sys; print(os.path.abspath(sys.argv[1]))' "$verification_root_arg")
if [[ -e "$verification_root" ]]; then
  echo "Fresh output directory required; already exists: $verification_root" >&2; exit 2
fi
for verification_file in \
  ../llm4rec-bias-Integrated/data/processed/amazon23/Industrial_and_Scientific/interactions.jsonl \
  ../llm4rec-bias-Integrated/data/processed/amazon23/Office_Products/interactions.jsonl \
  data/models/Qwen2.5-7B-Instruct/config.json \
  ../driving-modality-interference/data/checkpoints/lmdrive/vicuna-7b-v1.5-16k/config.json \
  configs/verification_v5/vicuna_single_turn.jinja; do
  test -r "$verification_file" || { echo "Missing local input: $verification_file" >&2; exit 2; }
done
# These calls only validate argument parsers; they do not load a model or run inference.
for verification_script in prepare_verification_v5.py train_verification_backend.py verify_verification_backend.py prepare_verification_cases.py report_verification_v5.py; do
  "$verification_python" "scripts/$verification_script" --help >/dev/null
done
if [[ "$verification_mode" == --check-only ]]; then
  echo 'Syntax, parser paths and local input checks passed; no experiment was run.'; exit 0
fi
"$verification_python" -c 'import torch; assert torch.cuda.device_count() >= 4, "Run inside an existing pod with at least four visible GPUs"'
mkdir -p "$verification_root/stages"
run_stage() {
  local verification_stage=$1
  shift
  local verification_stage_dir="$verification_root/stages/$verification_stage"
  mkdir -p "$verification_stage_dir"
  echo "Starting $verification_stage; log: $verification_stage_dir/process.log"
  if "$@" >"$verification_stage_dir/process.log" 2>&1; then
    printf '0\n' >"$verification_stage_dir/exit_status"
  else
    local verification_status=$?
    printf '%s\n' "$verification_status" >"$verification_stage_dir/exit_status"
    tail -n 25 "$verification_stage_dir/process.log" >&2
    echo "Stage failed: $verification_stage (exit $verification_status)" >&2
    return "$verification_status"
  fi
}
wait_reader() {
  local verification_reader=$1 verification_shards=$2
  local verification_done verification_shard verification_out verification_status verification_pid
  while :; do
    verification_done=0
    for ((verification_shard=0; verification_shard<verification_shards; verification_shard++)); do
      verification_out="$verification_root/llm/$verification_reader/shard_$verification_shard"
      verification_status=''
      if [[ -s "$verification_out/exit_status" ]]; then
        verification_status=$(<"$verification_out/exit_status")
        if [[ "$verification_status" != 0 ]]; then
          tail -n 25 "$verification_out/process.log" >&2
          echo "Reader failed: $verification_out (exit $verification_status)" >&2; return 1
        fi
        if [[ ! -f "$verification_out/DONE.json" ]]; then
          echo "Reader exited without DONE.json: $verification_out" >&2; return 1
        fi
      fi
      if [[ -f "$verification_out/DONE.json" && "$verification_status" == 0 ]]; then
        verification_done=$((verification_done+1)); continue
      fi
      if [[ ! -s "$verification_out/pid" ]]; then
        echo "Reader missing PID: $verification_out" >&2; return 1
      fi
      verification_pid=$(<"$verification_out/pid")
      if ! kill -0 "$verification_pid" 2>/dev/null; then
        # Recheck both files in case the worker completed during the status read.
        if [[ -f "$verification_out/DONE.json" && -s "$verification_out/exit_status" && "$(<"$verification_out/exit_status")" == 0 ]]; then
          verification_done=$((verification_done+1)); continue
        fi
        echo "Reader process disappeared before successful completion: $verification_out" >&2; return 1
      fi
    done
    if [[ "$verification_done" == "$verification_shards" ]]; then
      echo "Completed $verification_reader ($verification_shards shards)."; return 0
    fi
    sleep 10
  done
}
run_stage prepare "$verification_python" -u scripts/prepare_verification_v5.py --output "$verification_root/prepared" --per-domain 400
run_stage backend "$verification_python" -u scripts/train_verification_backend.py --prepared "$verification_root/prepared" --output "$verification_root/backend" --device cuda:0 --seed 20261106 --epochs 10 --patience 2 --batch-size 512
run_stage backend_reload "$verification_python" -u scripts/verify_verification_backend.py --prepared "$verification_root/prepared" --backend "$verification_root/backend" --device cuda:0 --batch-size 512
run_stage cases "$verification_python" -u scripts/prepare_verification_cases.py --prepared "$verification_root/prepared" --backend "$verification_root/backend" --output "$verification_root/llm/prepared"
run_stage launch_qwen bash scripts/launch_verification_readers.sh qwen7b 4 "$verification_root/llm"
wait_reader qwen7b 4
run_stage launch_vicuna bash scripts/launch_verification_readers.sh vicuna7b 2 "$verification_root/llm"
wait_reader vicuna7b 2
run_stage report "$verification_python" -u scripts/report_verification_v5.py --run "$verification_root/llm" --prepared "$verification_root/llm/prepared" --output "$verification_root/report"
printf 'complete\n' >"$verification_root/COMPLETE"
echo "Verification completed. Report: $verification_root/report/results.html"
