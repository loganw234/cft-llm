#!/usr/bin/env bash
# Train one compute-matched SFT arm and immediately evaluate it on the frozen 30-task benchmark.
# Usage: bash scripts/run_sft_arm.sh <gpu_idx> <model_key> <arm> <dataset_dir> [epochs] [eval_batch_size]
set -euo pipefail

GPU_IDX="${1:?gpu index required (0 or 1)}"
MODEL_KEY="${2:?model key required (qwen3-1.7b or qwen3-4b)}"
ARM="${3:?arm required (cftl-only, cfta-only, or combined)}"
DATASET_DIR="${4:?matched dataset root dir required}"
EPOCHS="${5:-2}"
EVAL_BS="${6:-2}"

WORK_DIR="${CFT_LLM_WORK_DIR:-/root/cft-llm-work}"
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="$WORK_DIR/venv/bin/python"

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="$GPU_IDX"
export HF_HOME="$WORK_DIR/hf-cache"
export PYTHONPATH="$REPO_DIR${PYTHONPATH:+:$PYTHONPATH}"

TS="$(date +%Y%m%d-%H%M%S)"
SFT_OUT="$WORK_DIR/runs/sft/${TS}-${MODEL_KEY}-${ARM}"
EVAL_OUT="$WORK_DIR/runs/eval/${TS}-${MODEL_KEY}-${ARM}-sft-tok8192"
mkdir -p "$SFT_OUT" "$EVAL_OUT"

cd "$WORK_DIR"

echo "== [GPU $GPU_IDX] SFT ${MODEL_KEY} / ${ARM} -> ${SFT_OUT} =="
"$PYTHON" -m cft_llm.train.sft \
  --model "$MODEL_KEY" \
  --arm "$ARM" \
  --dataset "$DATASET_DIR/$ARM/sft.jsonl" \
  --max-seq-length 8192 \
  --batch-size 1 \
  --grad-accum 8 \
  --epochs "$EPOCHS" \
  --vram-fraction 0.78 \
  --out-dir "$SFT_OUT" \
  > "$SFT_OUT/train.log" 2>&1

tail -n 5 "$SFT_OUT/train.log"

echo "== [GPU $GPU_IDX] EVAL ${MODEL_KEY} / ${ARM} (SFT) -> ${EVAL_OUT} =="
"$PYTHON" -m cft_llm.eval.runner \
  --model "$MODEL_KEY" \
  --arm "$ARM" \
  --stage sft \
  --adapter "$SFT_OUT/adapter" \
  --max-seq-length 10240 \
  --max-new-tokens 8192 \
  --batch-size "$EVAL_BS" \
  --vram-fraction 0.78 \
  --out-dir "$EVAL_OUT" \
  > "$EVAL_OUT/eval.log" 2>&1

echo "== [GPU $GPU_IDX] DONE ${MODEL_KEY} / ${ARM} (SFT + EVAL) =="
tail -n 10 "$EVAL_OUT/eval.log"
