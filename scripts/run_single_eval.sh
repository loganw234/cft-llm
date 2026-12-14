#!/usr/bin/env bash
# Run a single eval job on a specified GPU with strict VRAM cap (no WDDM spillover).
# Usage: bash scripts/run_single_eval.sh <gpu_idx> <model_key> <arm> <stage> [batch_size] [max_new_tokens] [adapter] [suite]
set -euo pipefail

GPU_IDX="${1:?gpu_idx required}"
MODEL_KEY="${2:?model_key required}"
ARM="${3:?arm required}"
STAGE="${4:?stage required}"
BATCH_SIZE="${5:-1}"
MAX_NEW="${6:-8192}"
ADAPTER="${7:-}"
SUITE="${8:-v1}"

WORK_DIR="${CFT_LLM_WORK_DIR:-/root/cft-llm-work}"
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="$WORK_DIR/venv/bin/python"

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="$GPU_IDX"
export HF_HOME="$WORK_DIR/hf-cache"
export PYTHONPATH="$REPO_DIR${PYTHONPATH:+:$PYTHONPATH}"

TS="$(date +%Y%m%d-%H%M%S)"
SUITE_TAG=""
if [ "$SUITE" != "v1" ]; then
  SUITE_TAG="-${SUITE}"
fi
OUT_DIR="$WORK_DIR/runs/eval/${TS}-${MODEL_KEY}-${ARM}-${STAGE}-tok${MAX_NEW}${SUITE_TAG}"
mkdir -p "$OUT_DIR"
cd "$WORK_DIR"

EXTRA_ARGS=()
if [ -n "$ADAPTER" ]; then
  EXTRA_ARGS+=(--adapter "$ADAPTER")
fi

echo "== [GPU $GPU_IDX] Eval ${MODEL_KEY} arm=${ARM} stage=${STAGE} bs=${BATCH_SIZE} max_new=${MAX_NEW} -> ${OUT_DIR} =="
"$PYTHON" -m cft_llm.eval.runner \
  --suite "$SUITE" \
  --model "$MODEL_KEY" --arm "$ARM" --stage "$STAGE" \
  --max-seq-length 10240 --max-new-tokens "$MAX_NEW" --batch-size "$BATCH_SIZE" \
  --vram-fraction 0.78 \
  "${EXTRA_ARGS[@]}" \
  --out-dir "$OUT_DIR" \
  > "$OUT_DIR/eval.log" 2>&1

tail -n 12 "$OUT_DIR/eval.log"
