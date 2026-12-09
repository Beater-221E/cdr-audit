#!/usr/bin/env bash
set -euo pipefail
cd /home/user/agent4rec
task_out=runs/verification_v5/backend
mkdir -p "$task_out"
test -f runs/verification_v5/prepared/DONE.json
if test -f "$task_out/DONE"; then echo 'Backend complete'; exit 0; fi
if test -f "$task_out/pid" && kill -0 "$(cat "$task_out/pid")" 2>/dev/null; then echo 'Backend process already exists'; exit 0; fi
nohup bash runs/verification_v5/backend_launch.sh > "$task_out/process.log" 2>&1 < /dev/null &
echo "$!" > "$task_out/pid"
echo 'Started verification backend on allocated GPU 0'
