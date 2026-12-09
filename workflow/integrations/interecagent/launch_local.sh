#!/usr/bin/env bash
set -euo pipefail
cd /home/user/agent4rec
rec_python=/home/user/.conda/envs/bias/bin/python
rec_run=runs/interecagent_reproduction/local_server
mkdir -p "$rec_run"
if [[ -e "$rec_run/pid" ]] && kill -0 "$(cat "$rec_run/pid")" 2>/dev/null \
  && [[ "$(ps -p "$(cat "$rec_run/pid")" -o stat=)" != Z* ]]; then
  echo 'Recorded server process is still alive; refusing duplicate launch' >&2
  exit 2
fi
"$rec_python" - <<'PY'
import socket
with socket.socket() as sock:
    sock.bind(('0.0.0.0',18090))
PY
nohup "$rec_python" -B -u integrations/interecagent/serve_local.py \
  --model-path data/models/Qwen2.5-7B-Instruct \
  --reference-manifest runs/local_qwen25_7b_v1/model_manifest_v4.json \
  --output "$rec_run" --gpu 1 --host 0.0.0.0 --port 18090 \
  > "$rec_run/server.log" 2>&1 < /dev/null &
echo "$!" > "$rec_run/pid"
cat "$rec_run/pid"
