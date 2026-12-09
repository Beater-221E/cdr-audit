#!/usr/bin/env bash
set -euo pipefail
cd /home/user/agent4rec
PYTHON=/home/user/.conda/envs/bias/bin/python
RUN_ROOT=runs/local_qwen25_7b_v1
MODEL_ROOT=data/models/Qwen2.5-7B-Instruct
mkdir -p "$RUN_ROOT"
if [[ "${1:-}" == manifest ]]; then
  "$PYTHON" -B scripts/serve_local_qwen_v4.py --model-path "$MODEL_ROOT" --manifest "$RUN_ROOT/model_manifest_v4.json" --manifest-only > "$RUN_ROOT/manifest_v4.log"
  exit 0
fi
if [[ "${1:-}" == v7 ]]; then
  SERVER_LABEL=server_v7_v4
  SERVER_PORT=18080
  GPUS=(0 1 2 3)
elif [[ "${1:-}" == v8 ]]; then
  SERVER_LABEL=server_v8_v4
  SERVER_PORT=18081
  GPUS=(0 1)
else
  echo 'Expected manifest, v7 or v8' >&2
  exit 2
fi
mkdir -p "$RUN_ROOT/$SERVER_LABEL"
test -f "$RUN_ROOT/model_manifest_v4.json"
if [[ -e "$RUN_ROOT/$SERVER_LABEL/pid" ]] && kill -0 "$(cat "$RUN_ROOT/$SERVER_LABEL/pid")" 2>/dev/null \
  && [[ "$(ps -p "$(cat "$RUN_ROOT/$SERVER_LABEL/pid")" -o stat=)" != Z* ]]; then
  echo 'Server PID is still alive; refusing duplicate launch' >&2
  exit 2
fi
if [[ -e "$RUN_ROOT/$SERVER_LABEL/server.log" ]]; then
  mv "$RUN_ROOT/$SERVER_LABEL/server.log" "$RUN_ROOT/$SERVER_LABEL/server.previous.$(date +%s).log"
fi
nohup "$PYTHON" -B -u scripts/serve_local_qwen_v4.py --model-path "$MODEL_ROOT" \
  --manifest "$RUN_ROOT/model_manifest_v4.json" --output "$RUN_ROOT/$SERVER_LABEL" \
  --host 0.0.0.0 --port "$SERVER_PORT" --gpus "${GPUS[@]}" --batch-size 4 --batch-wait-ms 50 \
  > "$RUN_ROOT/$SERVER_LABEL/server.log" 2>&1 < /dev/null &
echo "$!" > "$RUN_ROOT/$SERVER_LABEL/pid"
cat "$RUN_ROOT/$SERVER_LABEL/pid"
