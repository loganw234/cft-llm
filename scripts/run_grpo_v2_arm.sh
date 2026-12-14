#!/usr/bin/env bash
# Run GRPO v2 (Merged-SFT KL-anchored Dr.GRPO + balanced family prompts + exact
# .cftl goal verifiers + concise-pass tie-breaker) and immediately evaluate on
# the frozen 30-task benchmark.
# Usage: bash scripts/run_grpo_v2_arm.sh <gpu_idx> <model_key> <arm> <sft_adapter_dir> <dataset_dir> [max_steps] [eval_batch_size]
set -euo pipefail

GPU_IDX="${1:?gpu index required (0 or 1)}"
MODEL_KEY="${2:?model key required (qwen3-1.7b or qwen3-4b)}"
ARM="${3:?arm required (cftl-only, cfta-only, or combined)}"
SFT_ADAPTER="${4:?starting SFT adapter dir required}"
DATASET_DIR="${5:?matched dataset root dir required}"
MAX_STEPS="${6:-35}"
EVAL_BS="${7:-2}"

WORK_DIR="${CFT_LLM_WORK_DIR:-/root/cft-llm-work}"
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="$WORK_DIR/venv/bin/python"

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="$GPU_IDX"
export HF_HOME="$WORK_DIR/hf-cache"
export PYTHONPATH="$REPO_DIR${PYTHONPATH:+:$PYTHONPATH}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export UNSLOTH_LORA_BASE_INT8=0

# GPU 0 (RTX 4070 12 GiB) serves Windows DWM (~0.8 GiB); GPU 1 (RTX 5060 Ti 16 GiB) has no display overhead.
VRAM_FRAC="${8:-0.78}"
if [ -z "${8:-}" ] && [ "$GPU_IDX" = "1" ]; then
  VRAM_FRAC="0.86"
fi

TS="$(date +%Y%m%d-%H%M%S)"
GRPO_OUT="$WORK_DIR/runs/grpo_v2/${TS}-${MODEL_KEY}-${ARM}"
EVAL_OUT="$WORK_DIR/runs/eval/${TS}-${MODEL_KEY}-${ARM}-grpo-v2-tok8192"
mkdir -p "$GRPO_OUT" "$EVAL_OUT"

cd "$WORK_DIR"

echo "== [GPU $GPU_IDX] GRPO-v2 (SFT-KL) ${MODEL_KEY} / ${ARM} -> ${GRPO_OUT} =="
"$PYTHON" -m cft_llm.train.grpo \
  --model "$MODEL_KEY" \
  --arm "$ARM" \
  --adapter "$SFT_ADAPTER" \
  --merge-sft-for-kl \
  --dataset "$DATASET_DIR/$ARM/grpo.jsonl" \
  --max-ref-assistant-chars 26000 \
  --stratified-per-family 45 \
  --concise-bonus 0.10 \
  --beta 0.04 \
  --grad-accum 16 \
  --lr 3e-6 \
  --max-steps "$MAX_STEPS" \
  --stage-label grpo-v2 \
  --vram-fraction "$VRAM_FRAC" \
  --out-dir "$GRPO_OUT" \
  > "$GRPO_OUT/train.log" 2>&1

echo "== [GPU $GPU_IDX] EVAL ${MODEL_KEY} / ${ARM} (GRPO-v2) -> ${EVAL_OUT} =="
"$PYTHON" -m cft_llm.eval.runner \
  --model "$MODEL_KEY" \
  --arm "$ARM" \
  --stage grpo-v2 \
  --adapter "$GRPO_OUT/adapter" \
  --max-seq-length 10240 \
  --max-new-tokens 8192 \
  --batch-size "$EVAL_BS" \
  --vram-fraction "$VRAM_FRAC" \
  --out-dir "$EVAL_OUT" \
  > "$EVAL_OUT/eval.log" 2>&1

echo "== [GPU $GPU_IDX] DONE ${MODEL_KEY} / ${ARM} (GRPO-v2 + EVAL) =="
tail -n 10 "$EVAL_OUT/eval.log"
