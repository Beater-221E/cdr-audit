#!/usr/bin/env bash
set -euo pipefail
cd /home/user/agent4rec
PYTHON=/home/user/.conda/envs/bias/bin/python
MODEL=../driving-modality-interference/data/checkpoints/lmdrive/vicuna-7b-v1.5-16k
TEMPLATE=configs/verification_v5/vicuna_single_turn.jinja
SMOKE_ROOT=runs/verification_v5/smoke/vicuna_batch8_bosfixed
mkdir -p "$SMOKE_ROOT"
"$PYTHON" -u scripts/run_verification_reader.py \
  --output "$SMOKE_ROOT/tokenizer" --model-path "$MODEL" \
  --reader vicuna7b --chat-template-file "$TEMPLATE" --tokenizer-only
"$PYTHON" -u scripts/run_verification_reader.py \
  --prepared runs/attribution_v1/prepared --output "$SMOKE_ROOT/reader" \
  --model-path "$MODEL" --reader vicuna7b --device cuda:1 \
  --chat-template-file "$TEMPLATE" --limit-requests 2 --batch-size 8 --budget 4096
