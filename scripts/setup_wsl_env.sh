#!/usr/bin/env bash
# Set up the isolated cft-llm Python/CUDA/Unsloth environment on WSL ext4.
# Heavy artifacts (venv, uv cache, HF cache, runs) live under WORK_DIR so C:\ stays free.
set -euo pipefail

WORK_DIR="${CFT_LLM_WORK_DIR:-/root/cft-llm-work}"
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_DIR="$WORK_DIR/venv"

export PATH="/root/.local/bin:/usr/local/cuda-12.9/bin:$PATH"
export UV_CACHE_DIR="$WORK_DIR/uv-cache"
export HF_HOME="$WORK_DIR/hf-cache"
export CUDA_DEVICE_ORDER="PCI_BUS_ID"

if [ ! -f /usr/include/python3.12/Python.h ]; then
  echo "== Installing python3.12-dev (required by Triton CUDA driver) =="
  apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq python3.12-dev
fi

mkdir -p "$WORK_DIR" "$UV_CACHE_DIR" "$HF_HOME" "$WORK_DIR/runs" "$WORK_DIR/datasets"

if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi

if [ ! -x "$VENV_DIR/bin/python" ]; then
  uv venv --python 3.12 "$VENV_DIR"
fi

echo "== Installing PyTorch (cu129) =="
uv pip install --python "$VENV_DIR/bin/python" \
  --index-url https://download.pytorch.org/whl/cu129 \
  --extra-index-url https://pypi.org/simple \
  --index-strategy unsafe-best-match \
  torch torchvision

echo "== Installing Unsloth + math/data/test stack =="
uv pip install --python "$VENV_DIR/bin/python" \
  unsloth mpmath sympy pytest openai httpx

echo "== Installing cft-llm (editable) =="
uv pip install --python "$VENV_DIR/bin/python" --no-deps -e "$REPO_DIR"

echo "== Done: $VENV_DIR =="
"$VENV_DIR/bin/python" -m cft_llm.env_check --require-ml --require-unsloth
