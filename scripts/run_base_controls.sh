#!/usr/bin/env bash
# Run unmodified base control evaluations in parallel across both GPUs:
#   GPU 0 (RTX 4070 12 GiB):    Qwen/Qwen3-1.7B (bf16, batch_size=2, max_new_tokens=8192, vram_cap=0.78)
#   GPU 1 (RTX 5060 Ti 16 GiB): Qwen/Qwen3-4B   (bf16, batch_size=1, max_new_tokens=8192, vram_cap=0.78)
set -euo pipefail

WORK_DIR="${CFT_LLM_WORK_DIR:-/root/cft-llm-work}"
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="$WORK_DIR/venv/bin/python"

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export HF_HOME="$WORK_DIR/hf-cache"
export PYTHONPATH="$REPO_DIR${PYTHONPATH:+:$PYTHONPATH}"

MAX_NEW="${MAX_NEW_TOKENS:-8192}"
MAX_SEQ="${MAX_SEQ_LENGTH:-10240}"
BS_17B="${BATCH_SIZE_17B:-2}"
BS_4B="${BATCH_SIZE_4B:-1}"

TS="$(date +%Y%m%d-%H%M%S)"
OUT_17B="$WORK_DIR/runs/eval/${TS}-qwen3-1.7b-base-base-tok${MAX_NEW}"
OUT_4B="$WORK_DIR/runs/eval/${TS}-qwen3-4b-base-base-tok${MAX_NEW}"
mkdir -p "$OUT_17B" "$OUT_4B"

# Keep Unsloth's transient compiled cache inside WORK_DIR, never inside the git repo.
cd "$WORK_DIR"

echo "== Launching base controls in parallel (max_new_tokens=${MAX_NEW}, max_seq=${MAX_SEQ}) =="
echo "   GPU 0 (4070):    qwen3-1.7b (batch=${BS_17B}, vram_cap=0.85) -> $OUT_17B"
echo "   GPU 1 (5060 Ti): qwen3-4b   (batch=${BS_4B}, vram_cap=0.88) -> $OUT_4B"

CUDA_VISIBLE_DEVICES=0 "$PYTHON" -m cft_llm.eval.runner \
  --model qwen3-1.7b --arm base --stage base \
  --max-seq-length "$MAX_SEQ" --max-new-tokens "$MAX_NEW" --batch-size "$BS_17B" \
  --vram-fraction 0.78 \
  --out-dir "$OUT_17B" \
  > "$OUT_17B/eval.log" 2>&1 &
PID0=$!

CUDA_VISIBLE_DEVICES=1 "$PYTHON" -m cft_llm.eval.runner \
  --model qwen3-4b --arm base --stage base \
  --max-seq-length "$MAX_SEQ" --max-new-tokens "$MAX_NEW" --batch-size "$BS_4B" \
  --vram-fraction 0.78 \
  --out-dir "$OUT_4B" \
  > "$OUT_4B/eval.log" 2>&1 &
PID1=$!

RC0=0; RC1=0
wait "$PID0" || RC0=$?
echo "== GPU 0 (qwen3-1.7b) finished rc=$RC0 =="
tail -n 12 "$OUT_17B/eval.log"

wait "$PID1" || RC1=$?
echo "== GPU 1 (qwen3-4b) finished rc=$RC1 =="
tail -n 12 "$OUT_4B/eval.log"

if [ "$RC0" -ne 0 ] || [ "$RC1" -ne 0 ]; then
  echo "ERROR: one or both base control runs failed (rc0=$RC0, rc1=$RC1)" >&2
  exit 1
fi
echo "== Both base controls complete =="
