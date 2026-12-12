#!/usr/bin/env bash
# Run Verifiable GRPO from an SFT adapter and immediately evaluate on the frozen 30-task benchmark.
# Usage: bash scripts/run_grpo_arm.sh <gpu_idx> <model_key> <arm> <sft_adapter_dir> <dataset_dir> [max_steps] [eval_batch_size]
set -euo pipefail

GPU_IDX="${1:?gpu index required (0 or 1)}"
MODEL_KEY="${2:?model key required (qwen3-1.7b or qwen3-4b)}"
ARM="${3:?arm required (cftl-only, cfta-only, or combined)}"
SFT_ADAPTER="${4:?starting SFT adapter dir required}"
DATASET_DIR="${5:?matched dataset root dir required}"
MAX_STEPS="${6:-60}"
EVAL_BS="${7:-4}"

WORK_DIR="${CFT_LLM_WORK_DIR:-/root/cft-llm-work}"
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="$WORK_DIR/venv/bin/python"

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="$GPU_IDX"
export HF_HOME="$WORK_DIR/hf-cache"
export PYTHONPATH="$REPO_DIR${PYTHONPATH:+:$PYTHONPATH}"

TS="$(date +%Y%m%d-%H%M%S)"
GRPO_OUT="$WORK_DIR/runs/grpo/${TS}-${MODEL_KEY}-${ARM}"
EVAL_OUT="$WORK_DIR/runs/eval/${TS}-${MODEL_KEY}-${ARM}-grpo-tok8192"
mkdir -p "$GRPO_OUT" "$EVAL_OUT"

cd "$WORK_DIR"

echo "== [GPU $GPU_IDX] GRPO ${MODEL_KEY} / ${ARM} -> ${GRPO_OUT} =="
"$PYTHON" -m cft_llm.train.grpo \
  --model "$MODEL_KEY" \
  --arm "$ARM" \
  --adapter "$SFT_ADAPTER" \
  --dataset "$DATASET_DIR/$ARM/grpo.jsonl" \
  --max-steps "$MAX_STEPS" \
  --vram-fraction 0.78 \
  --out-dir "$GRPO_OUT" \
  > "$GRPO_OUT/train.log" 2>&1

echo "== [GPU $GPU_IDX] EVAL ${MODEL_KEY} / ${ARM} (GRPO) -> ${EVAL_OUT} =="
"$PYTHON" -m cft_llm.eval.runner \
  --model "$MODEL_KEY" \
  --arm "$ARM" \
  --stage grpo \
  --adapter "$GRPO_OUT/adapter" \
  --max-seq-length 10240 \
  --max-new-tokens 8192 \
  --batch-size "$EVAL_BS" \
  --vram-fraction 0.78 \
  --out-dir "$EVAL_OUT" \
  > "$EVAL_OUT/eval.log" 2>&1

echo "== [GPU $GPU_IDX] DONE ${MODEL_KEY} / ${ARM} (GRPO + EVAL) =="
tail -n 10 "$EVAL_OUT/eval.log"
