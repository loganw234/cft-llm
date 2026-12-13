#!/usr/bin/env bash
# Run STaR / Rejection-Sampled SFT (Expert Iteration) from an SFT adapter and
# immediately evaluate on the frozen 30-task benchmark.
# Usage: bash scripts/run_star_arm.sh <gpu_idx> <model_key> <arm> <sft_adapter_dir> <dataset_dir> [sample_bs] [eval_bs]
set -euo pipefail

GPU_IDX="${1:?gpu index required (0 or 1)}"
MODEL_KEY="${2:?model key required (qwen3-1.7b or qwen3-4b)}"
ARM="${3:?arm required (cftl-only, cfta-only, or combined)}"
SFT_ADAPTER="${4:?starting SFT adapter dir required}"
DATASET_DIR="${5:?matched dataset root dir required}"
SAMPLE_BS="${6:-4}"
EVAL_BS="${7:-2}"

WORK_DIR="${CFT_LLM_WORK_DIR:-/root/cft-llm-work}"
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="$WORK_DIR/venv/bin/python"

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="$GPU_IDX"
export HF_HOME="$WORK_DIR/hf-cache"
export PYTHONPATH="$REPO_DIR${PYTHONPATH:+:$PYTHONPATH}"

TS="$(date +%Y%m%d-%H%M%S)"
STAR_OUT="$WORK_DIR/runs/star/${TS}-${MODEL_KEY}-${ARM}"
EVAL_OUT="$WORK_DIR/runs/eval/${TS}-${MODEL_KEY}-${ARM}-star-tok8192"
mkdir -p "$STAR_OUT" "$EVAL_OUT"

cd "$WORK_DIR"

echo "== [GPU $GPU_IDX] STaR / RFT ${MODEL_KEY} / ${ARM} -> ${STAR_OUT} =="
"$PYTHON" -m cft_llm.train.star \
  --model "$MODEL_KEY" \
  --arm "$ARM" \
  --adapter "$SFT_ADAPTER" \
  --dataset "$DATASET_DIR/$ARM/grpo.jsonl" \
  --sft-replay "$DATASET_DIR/$ARM/sft.jsonl" \
  --replay-ratio 0.5 \
  --stratified-per-family 45 \
  --max-ref-assistant-chars 26000 \
  --num-samples 4 \
  --keep-top-k 2 \
  --sample-batch-size "$SAMPLE_BS" \
  --max-completion-length 4096 \
  --epochs 2.0 \
  --lr 5e-5 \
  --vram-fraction 0.78 \
  --out-dir "$STAR_OUT" \
  > "$STAR_OUT/train.log" 2>&1

echo "== [GPU $GPU_IDX] EVAL ${MODEL_KEY} / ${ARM} (STaR) -> ${EVAL_OUT} =="
"$PYTHON" -m cft_llm.eval.runner \
  --model "$MODEL_KEY" \
  --arm "$ARM" \
  --stage star \
  --adapter "$STAR_OUT/adapter" \
  --max-seq-length 10240 \
  --max-new-tokens 8192 \
  --batch-size "$EVAL_BS" \
  --vram-fraction 0.78 \
  --out-dir "$EVAL_OUT" \
  > "$EVAL_OUT/eval.log" 2>&1

echo "== [GPU $GPU_IDX] DONE ${MODEL_KEY} / ${ARM} (STaR + EVAL) =="
tail -n 10 "$EVAL_OUT/eval.log"
