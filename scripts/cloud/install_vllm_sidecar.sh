#!/usr/bin/env bash
# Install an isolated vLLM sidecar venv beside the Unsloth training venv.
# Keeps SFT/GRPO Unsloth dependencies untouched while accelerating benchmark_v2
# evaluation by ~20-50x via PagedAttention + continuous batching + FlashAttention.
set -euo pipefail

WORK_DIR="${CFT_LLM_WORK_DIR:-/workspace/cft-llm-work}"
export PATH="$HOME/.local/bin:$PATH"
export UV_CACHE_DIR="$WORK_DIR/uv-cache"
mkdir -p "$UV_CACHE_DIR"

if [ ! -x "$WORK_DIR/venv_vllm/bin/python" ]; then
  uv venv --python 3.11 "$WORK_DIR/venv_vllm"
fi
uv pip install --python "$WORK_DIR/venv_vllm/bin/python" \
  "vllm" "mpmath>=1.3" "sympy>=1.13" "numpy>=1.26"

"$WORK_DIR/venv_vllm/bin/python" -c "import vllm, torch; print('VLLM_SIDECAR_OK', vllm.__version__, torch.__version__)"
