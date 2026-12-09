#!/usr/bin/env bash
# All installs/caches stay in this checkout. No LLM or model download is performed
# by the final contract checker. Package/interpreter installation needs network.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export PIP_CACHE_DIR="$PWD/.cache/interecagent-pip"
export UV_CACHE_DIR="$PWD/.cache/interecagent-uv"
export UV_PYTHON_INSTALL_DIR="$PWD/.cache/interecagent-python"
export TMPDIR="$PWD/.cache/interecagent-tmp"
export HF_HOME="$PWD/.cache/interecagent-huggingface"
export XDG_CACHE_HOME="$PWD/.cache/interecagent-xdg"
export UV_LINK_MODE=copy
mkdir -p "$PIP_CACHE_DIR" "$UV_CACHE_DIR" "$UV_PYTHON_INSTALL_DIR" "$TMPDIR" \
  "$HF_HOME" "$XDG_CACHE_HOME"
if [[ ! -x .cache/interecagent-bootstrap/bin/uv ]]; then
  "${BOOTSTRAP_PYTHON:-/opt/miniconda/bin/python}" -m venv .cache/interecagent-bootstrap
  .cache/interecagent-bootstrap/bin/python -m pip install uv==0.13.7
fi
uv_binary="$PWD/.cache/interecagent-bootstrap/bin/uv"
if [[ ! -x .venvs/interecagent/bin/python ]]; then
  "$uv_binary" venv --python 3.9 --managed-python .venvs/interecagent
fi
dependency_file=integrations/interecagent/requirements-cpu-contracts.txt
if [[ -f integrations/interecagent/requirements-cpu-contracts.lock.txt ]]; then
  dependency_file=integrations/interecagent/requirements-cpu-contracts.lock.txt
fi
"$uv_binary" pip install --python .venvs/interecagent/bin/python \
  --index-strategy unsafe-best-match \
  --extra-index-url https://download.pytorch.org/whl/cpu \
  -r "$dependency_file"
"$uv_binary" pip check --python .venvs/interecagent/bin/python
if [[ ! -f integrations/interecagent/requirements-cpu-contracts.lock.txt ]]; then
  "$uv_binary" pip freeze --python .venvs/interecagent/bin/python \
    > integrations/interecagent/requirements-cpu-contracts.lock.txt
fi
PYTHONDONTWRITEBYTECODE=1 .venvs/interecagent/bin/python \
  integrations/interecagent/check_upstream_contracts.py \
  --output reports/interecagent_reproduction/upstream_contracts.json
