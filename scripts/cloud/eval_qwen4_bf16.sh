#!/usr/bin/env bash
# Evaluate unquantized BF16 Qwen/Qwen4-35B-A3B (midrange MoE reference: 35B / 3B active
# + 20B n-gram embeddings + 2B MTP, ~114 GB on disk) on benchmark_v2 (90 tasks) using a
# single H200 NVL (143 GB) via an isolated vLLM nightly sidecar (>= 0.36.0).
#
# Runs:
#   1. 5 seeds (42..46) at max_new_tokens=8192  -> eval_multiseed (pass@1, pass@3, pass@5)
#   2. 1 seed  (42)     at max_new_tokens=16384 -> eval_16k (direct comparison to local GGUF 16k)
#   3. Re-aggregates cloud_v2_results.json so Qwen4-35B-A3B BF16 sits alongside all checkpoints.
set -euo pipefail

WORK_DIR="${CFT_LLM_WORK_DIR:-/workspace/cft-llm-work}"
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
EVAL_SEEDS="${EVAL_SEEDS:-42 43 44 45 46}"
INSTALL_ONLY=0

while [ $# -gt 0 ]; do
  case "$1" in
    --work-dir)     WORK_DIR="$2"; shift 2;;
    --eval-seeds)   EVAL_SEEDS="$2"; shift 2;;
    --install-only) INSTALL_ONLY=1; shift;;
    *)              echo "Unknown option: $1" >&2; exit 2;;
  esac
done

export PATH="$HOME/.local/bin:$PATH"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONPATH="$REPO_DIR${PYTHONPATH:+:$PYTHONPATH}"
export CFT_FP256_DIR="${CFT_FP256_DIR:-/workspace/repos/cft-fp256}"
export UV_CACHE_DIR="$WORK_DIR/uv-cache"
export VLLM_ENGINE_READY_TIMEOUT_S=3600
export PYTHONUNBUFFERED=1

VENV_Q4="$WORK_DIR/venv_vllm_qwen4"
if [ ! -x "$VENV_Q4/bin/python" ]; then
  echo "== Installing isolated vLLM nightly sidecar for Qwen4-35B-A3B into $VENV_Q4 =="
  uv venv --python 3.12 "$VENV_Q4"
  uv pip install --python "$VENV_Q4/bin/python" -U vllm \
    --torch-backend=auto \
    --extra-index-url https://wheels.vllm.ai/nightly
  uv pip install --python "$VENV_Q4/bin/python" \
    "tiktoken" "mpmath>=1.3" "sympy>=1.13" "numpy>=1.26"
fi

"$VENV_Q4/bin/python" -c "import vllm, tiktoken; from vllm.model_executor.models.registry import ModelRegistry; archs=ModelRegistry.get_supported_archs(); print('VLLM_QWEN4_OK', vllm.__version__, 'Qwen4MoeForConditionalGeneration:', 'Qwen4MoeForConditionalGeneration' in archs)"

if [ "$INSTALL_ONLY" = "1" ]; then
  echo "== --install-only requested; venv_vllm_qwen4 ready =="
  exit 0
fi

# Prefer /dev/shm RAM disk if >= 120 GiB free so 114 GB BF16 weights never crowd a 140 GB pod volume.
SHM_AVAIL_KB=$(df -k /dev/shm | awk 'NR==2 {print $4}')
CLEANUP_SHM=0
if [ "${SHM_AVAIL_KB:-0}" -ge 125829120 ]; then
  export HF_HOME="/dev/shm/hf-cache-qwen4"
  mkdir -p "$HF_HOME"
  CLEANUP_SHM=1
  echo "== Using RAM disk HF_HOME=$HF_HOME (${SHM_AVAIL_KB} KiB free on /dev/shm) =="
else
  export HF_HOME="$WORK_DIR/hf-cache"
  mkdir -p "$HF_HOME"
  echo "== Using volume HF_HOME=$HF_HOME =="
fi

cleanup() {
  if [ "$CLEANUP_SHM" = "1" ] && [ -d "/dev/shm/hf-cache-qwen4" ]; then
    rm -rf /dev/shm/hf-cache-qwen4
  fi
}
trap cleanup EXIT

CLOUD_RUNS="$WORK_DIR/cloud_runs"
mkdir -p "$CLOUD_RUNS/eval_multiseed" "$CLOUD_RUNS/eval_16k"

echo "== [1/2] Qwen/Qwen4-35B-A3B (BF16) benchmark_v2 8,192 cap x seeds=[$EVAL_SEEDS] =="
# shellcheck disable=SC2086
"$VENV_Q4/bin/python" -m cft_llm.eval.runner_vllm \
  --suite v2 \
  --model Qwen/Qwen4-35B-A3B \
  --model-key qwen4-35b-a3b-bf16 \
  --arm base --stage base \
  --out-dir "$CLOUD_RUNS/eval_multiseed/qwen4-35b-a3b-bf16__base__base" \
  --seeds $EVAL_SEEDS \
  --max-seq-length 10240 --max-new-tokens 8192 \
  --gpu-memory-utilization 0.92 \
  --trust-remote-code --language-model-only

echo "== [2/2] Qwen/Qwen4-35B-A3B (BF16) benchmark_v2 16,384 cap x seed=42 =="
"$VENV_Q4/bin/python" -m cft_llm.eval.runner_vllm \
  --suite v2 \
  --model Qwen/Qwen4-35B-A3B \
  --model-key qwen4-35b-a3b-bf16 \
  --arm base --stage base \
  --out-dir "$CLOUD_RUNS/eval_16k/qwen4-35b-a3b-bf16__base__base__tok16384__seed42" \
  --seeds 42 \
  --max-seq-length 18432 --max-new-tokens 16384 \
  --gpu-memory-utilization 0.92 \
  --trust-remote-code --language-model-only

echo "== Re-aggregating cloud_v2_results.json =="
AGG_PY="$WORK_DIR/venv/bin/python"
[ -x "$AGG_PY" ] || AGG_PY="$VENV_Q4/bin/python"
"$AGG_PY" -m cft_llm.eval.cloud_helper aggregate \
  --runs-root "$CLOUD_RUNS" \
  --out-json "$CLOUD_RUNS/cloud_v2_results.json"

touch "$CLOUD_RUNS/DONE_QWEN4_BF16"
echo "== QWEN4-35B-A3B BF16 EVAL COMPLETE =="
