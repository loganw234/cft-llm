#!/usr/bin/env bash
# Bootstrap a fresh cloud GPU pod (RunPod H200/H100/A100, Ubuntu 22.04/24.04)
# for reproducible cft-llm evaluation and multi-seed training replication.
#
# Usage:
#   bash scripts/cloud/bootstrap_pod.sh [--work-dir /workspace/cft-llm-work]
set -euo pipefail

WORK_DIR="${CFT_LLM_WORK_DIR:-/workspace/cft-llm-work}"
REPOS_DIR="/workspace/repos"
REPO_URL="https://github.com/loganw234/cft-llm.git"
AUTHORITY_URL="https://github.com/loganw234/cft-fp256.git"
AUTHORITY_COMMIT="6196267e59ca32a8128d7285ab7ff6b220fb3726"
PYTHON_VER="3.11"

while [ $# -gt 0 ]; do
  case "$1" in
    --work-dir)         WORK_DIR="$2"; shift 2;;
    --repos-dir)        REPOS_DIR="$2"; shift 2;;
    --repo-url)         REPO_URL="$2"; shift 2;;
    --authority-url)    AUTHORITY_URL="$2"; shift 2;;
    --authority-commit) AUTHORITY_COMMIT="$2"; shift 2;;
    --python)           PYTHON_VER="$2"; shift 2;;
    *)                  echo "Unknown option: $1" >&2; exit 2;;
  esac
done

mkdir -p "$WORK_DIR" "$REPOS_DIR"

echo "== [1/4] System tools & GPU check =="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
apt-get update -qq && apt-get install -y -qq tmux git curl "python${PYTHON_VER}-dev" build-essential >/dev/null 2>&1 || true

echo "== [2/4] Clone cft-llm and pinned cft-fp256 @ ${AUTHORITY_COMMIT:0:8} =="
if [ ! -d "$REPOS_DIR/cft-llm/.git" ]; then
  git clone --depth 1 "$REPO_URL" "$REPOS_DIR/cft-llm"
else
  git -C "$REPOS_DIR/cft-llm" pull --ff-only
fi

if [ ! -d "$REPOS_DIR/cft-fp256/.git" ]; then
  git clone "$AUTHORITY_URL" "$REPOS_DIR/cft-fp256"
fi
git -C "$REPOS_DIR/cft-fp256" fetch --all --quiet || true
git -C "$REPOS_DIR/cft-fp256" checkout --detach "$AUTHORITY_COMMIT"
git -C "$REPOS_DIR/cft-fp256" rev-parse HEAD

echo "== [3/4] Create uv venv with Unsloth + TRL + mpmath stack =="
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="$HOME/.local/bin:$PATH"
export UV_CACHE_DIR="$WORK_DIR/uv-cache"
export HF_HOME="$WORK_DIR/hf-cache"
mkdir -p "$UV_CACHE_DIR" "$HF_HOME"

if [ ! -x "$WORK_DIR/venv/bin/python" ]; then
  uv venv --python "$PYTHON_VER" "$WORK_DIR/venv"
fi
uv pip install --python "$WORK_DIR/venv/bin/python" \
  "mpmath>=1.3" "sympy>=1.13" "pytest>=8.0" "numpy>=1.26" "matplotlib>=3.8" \
  "unsloth" "bitsandbytes" "accelerate" "peft" "trl" "datasets"

echo "== [4/4] Verify authority, Triton CUDA kernel, and Unsloth =="
export CFT_FP256_DIR="$REPOS_DIR/cft-fp256"
export PYTHONPATH="$REPOS_DIR/cft-llm"
"$WORK_DIR/venv/bin/python" -m cft_llm.env_check --require-ml --require-unsloth

echo "== [5/5] Install isolated vLLM sidecar venv for ~30x faster batched eval =="
CFT_LLM_WORK_DIR="$WORK_DIR" bash "$REPOS_DIR/cft-llm/scripts/cloud/install_vllm_sidecar.sh"
echo "== BOOTSTRAP COMPLETE =="
