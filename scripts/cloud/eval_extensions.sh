#!/usr/bin/env bash
# High-ROI cloud evaluation extensions on benchmark_v2 (90 tasks) via vLLM sidecar:
#   1. Expanded 16,384-token thinking-cap sweep (eval_16k):
#        - All 20 bundled checkpoints x seed 42 (skips the 8 already done in Phase 2)
#        - 3 seeds (42, 43, 44) on the top 6 headline checkpoints -> 16k mean +/- std & pass@3
#   2. Same-family Qwen3 scaling ladder (zero-shot):
#        - Qwen/Qwen3-8B, Qwen/Qwen3-14B, Qwen/Qwen3-32B
#        - Each evaluated x 5 seeds (42..46) @ 8,192 cap (pass@1/3/5) + 1 seed (42) @ 16,384 cap
#        - Weights staged one-at-a-time in /dev/shm when >= 80 GiB free so pod volume stays clean.
#   3. Re-aggregates cloud_v2_results.json.
set -euo pipefail

WORK_DIR="${CFT_LLM_WORK_DIR:-/workspace/cft-llm-work}"
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
EVAL_SEEDS="${EVAL_SEEDS:-42 43 44 45 46}"
SEEDS_16K_TOP="${SEEDS_16K_TOP:-42 43 44}"

while [ $# -gt 0 ]; do
  case "$1" in
    --work-dir)      WORK_DIR="$2"; shift 2;;
    --eval-seeds)    EVAL_SEEDS="$2"; shift 2;;
    --seeds-16k-top) SEEDS_16K_TOP="$2"; shift 2;;
    *)               echo "Unknown option: $1" >&2; exit 2;;
  esac
done

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONPATH="$REPO_DIR${PYTHONPATH:+:$PYTHONPATH}"
export CFT_FP256_DIR="${CFT_FP256_DIR:-/workspace/repos/cft-fp256}"
export PYTHONUNBUFFERED=1

VLLM_PY="$WORK_DIR/venv_vllm/bin/python"
[ -x "$VLLM_PY" ] || { echo "FATAL: missing vLLM sidecar at $VLLM_PY" >&2; exit 2; }

CLOUD_RUNS="$WORK_DIR/cloud_runs"
BUNDLE_DIR="$WORK_DIR/cloud_bundle"
mkdir -p "$CLOUD_RUNS/eval_multiseed" "$CLOUD_RUNS/eval_16k"

# ======================================================================
# EXTENSION 2: Full 20-checkpoint 16k sweep + 3-seed 16k on top 6 ckpts
# ======================================================================
export HF_HOME="$WORK_DIR/hf-cache"
echo "== [EXT 2a] All 20 checkpoints x seed 42 @ 16,384 cap (skips Phase 2 done) =="
"$VLLM_PY" -m cft_llm.eval.runner_vllm \
  --suite v2 \
  --batch-manifest "$BUNDLE_DIR/checkpoints.json" \
  --bundle-dir "$BUNDLE_DIR" \
  --out-root "$CLOUD_RUNS/eval_16k" \
  --out-suffix "__tok16384" \
  --seeds 42 \
  --max-seq-length 18432 --max-new-tokens 16384 \
  --gpu-memory-utilization 0.92

TOP7_16K=(
  "qwen3-4b__base__base"
  "qwen3-4b__combined__sft"
  "qwen3-4b__combined__star"
  "qwen3-4b__combined__grpo"
  "qwen3-4b__combined__grpo-v2"
  "qwen3-4b__cftl-only__grpo"
  "qwen3-1.7b__combined__grpo-v2"
)
echo "== [EXT 2b] Top 7 headline checkpoints x seeds=[$SEEDS_16K_TOP] @ 16,384 cap =="
# shellcheck disable=SC2086
"$VLLM_PY" -m cft_llm.eval.runner_vllm \
  --suite v2 \
  --batch-manifest "$BUNDLE_DIR/checkpoints.json" \
  --bundle-dir "$BUNDLE_DIR" \
  --only-ids "${TOP7_16K[@]}" \
  --out-root "$CLOUD_RUNS/eval_16k" \
  --out-suffix "__tok16384" \
  --seeds $SEEDS_16K_TOP \
  --max-seq-length 18432 --max-new-tokens 16384 \
  --gpu-memory-utilization 0.92

# ======================================================================
# EXTENSION 1: Same-family Qwen3 scaling ladder (8B, 14B, 32B zero-shot)
# ======================================================================
SHM_AVAIL_KB=$(df -k /dev/shm | awk 'NR==2 {print $4}')
USE_SHM=0
if [ "${SHM_AVAIL_KB:-0}" -ge 83886080 ]; then
  USE_SHM=1
fi

SCALING_MODELS=(
  "Qwen/Qwen3-8B:qwen3-8b"
  "Qwen/Qwen3-14B:qwen3-14b"
  "Qwen/Qwen3-32B:qwen3-32b"
)

for SPEC in "${SCALING_MODELS[@]}"; do
  HF_ID="${SPEC%%:*}"
  SLUG="${SPEC##*:}"
  if [ "$USE_SHM" = "1" ]; then
    export HF_HOME="/dev/shm/hf-cache-${SLUG}"
    mkdir -p "$HF_HOME"
  else
    export HF_HOME="$WORK_DIR/hf-cache"
  fi

  echo "== [EXT 1] $HF_ID ($SLUG) benchmark_v2 8,192 cap x seeds=[$EVAL_SEEDS] =="
  # shellcheck disable=SC2086
  "$VLLM_PY" -m cft_llm.eval.runner_vllm \
    --suite v2 \
    --model "$HF_ID" \
    --model-key "$SLUG" \
    --arm base --stage base \
    --out-dir "$CLOUD_RUNS/eval_multiseed/${SLUG}__base__base" \
    --seeds $EVAL_SEEDS \
    --max-seq-length 10240 --max-new-tokens 8192 \
    --gpu-memory-utilization 0.92

  echo "== [EXT 1] $HF_ID ($SLUG) benchmark_v2 16,384 cap x seed=42 =="
  "$VLLM_PY" -m cft_llm.eval.runner_vllm \
    --suite v2 \
    --model "$HF_ID" \
    --model-key "$SLUG" \
    --arm base --stage base \
    --out-dir "$CLOUD_RUNS/eval_16k/${SLUG}__base__base__tok16384__seed42" \
    --seeds 42 \
    --max-seq-length 18432 --max-new-tokens 16384 \
    --gpu-memory-utilization 0.92

  if [ "$USE_SHM" = "1" ] && [ -d "/dev/shm/hf-cache-${SLUG}" ]; then
    rm -rf "/dev/shm/hf-cache-${SLUG}"
  fi
done

echo "== Re-aggregating cloud_v2_results.json =="
AGG_PY="$WORK_DIR/venv/bin/python"
[ -x "$AGG_PY" ] || AGG_PY="$VLLM_PY"
"$AGG_PY" -m cft_llm.eval.cloud_helper aggregate \
  --runs-root "$CLOUD_RUNS" \
  --out-json "$CLOUD_RUNS/cloud_v2_results.json"

touch "$CLOUD_RUNS/DONE_EXTENSIONS"
echo "== SCALING LADDER + EXPANDED 16K EXTENSIONS COMPLETE =="
