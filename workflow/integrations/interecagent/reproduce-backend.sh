#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export UV_CACHE_DIR="$PWD/.cache/interecagent-uv"
export TMPDIR="$PWD/.cache/interecagent-tmp"
export HF_HOME="$PWD/.cache/interecagent-hf"
export XDG_CACHE_HOME="$PWD/.cache/interecagent-xdg"
export UV_LINK_MODE=copy
mkdir -p "$UV_CACHE_DIR" "$TMPDIR" "$HF_HOME" "$XDG_CACHE_HOME"
uv_binary="$PWD/.cache/interecagent-bootstrap/bin/uv"
dependency_file=integrations/interecagent/requirements-backend.txt
if [[ -f integrations/interecagent/requirements-backend.lock.txt ]]; then
  dependency_file=integrations/interecagent/requirements-backend.lock.txt
fi
"$uv_binary" pip install --python .venvs/interecagent/bin/python \
  --index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl/cpu \
  -c integrations/interecagent/requirements-cpu-contracts.lock.txt -r "$dependency_file"
"$uv_binary" pip check --python .venvs/interecagent/bin/python
"$uv_binary" pip freeze --python .venvs/interecagent/bin/python \
  > integrations/interecagent/requirements-backend.lock.txt
PYTHONDONTWRITEBYTECODE=1 .venvs/interecagent/bin/python integrations/interecagent/smoke_backend.py "$@"
