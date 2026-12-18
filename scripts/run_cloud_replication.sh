#!/usr/bin/env bash
# End-to-end resumable H100 80GB replication & statistical rigor runner on benchmark_v2 (90 tasks).
#
# Runs all 3 planned rigor checks (~6-7h total on 1x H100 80GB, ~$27-$31 at $4.39/hr):
#   Phase 1 (eval-multiseed):  All bundled local checkpoints x 5 seeds (42..46) on benchmark_v2 (90 tasks, 8k cap, bs=30) -> pass@1..5
#   Phase 2 (eval-16k):        Top 8 checkpoints x seed 42 on benchmark_v2 (90 tasks, 16,384 cap, bs=15)
#   Phase 3 (train-multiseed): 3-seed SFT -> GRPO training replication (seeds 101,202,303) of the 4 headline arms + v2 eval
#   Phase 4 (aggregate):       Produces compact cloud_v2_results.json (mean +/- std + exact pass@1/3/5 for v2_90, v1_30, v2_new_60)
#
# Usage:
#   # On local machine (WSL cft-gpu) BEFORE renting H100:
#   python -m cft_llm.eval.cloud_helper package --out-tar /root/cft-llm-work/cloud_bundle/adapters.tar.gz
#
#   # On rented H100 (after cloning cft-llm + cft-fp256 @ 6196267e and uploading adapters.tar.gz):
#   bash scripts/run_cloud_replication.sh --phase all --tar /workspace/adapters.tar.gz --work-dir /workspace/cft-llm-work
set -euo pipefail

PHASE="all"
TAR_PATH=""
WORK_DIR="${CFT_LLM_WORK_DIR:-/workspace/cft-llm-work}"
EVAL_BS_8K=30
EVAL_BS_16K=15
GRPO_BS=4
GRPO_GA=4
EVAL_SEEDS="42 43 44 45 46"
TRAIN_SEEDS="101 202 303"
SFT_MAX_SEQ_LENGTH=8192
VRAM_FRAC="0.92"

while [ $# -gt 0 ]; do
  case "$1" in
    --phase)              PHASE="$2"; shift 2;;
    --tar)                TAR_PATH="$2"; shift 2;;
    --work-dir)           WORK_DIR="$2"; shift 2;;
    --bs-8k)              EVAL_BS_8K="$2"; shift 2;;
    --bs-16k)             EVAL_BS_16K="$2"; shift 2;;
    --grpo-bs)            GRPO_BS="$2"; shift 2;;
    --grpo-ga)            GRPO_GA="$2"; shift 2;;
    --eval-seeds)         EVAL_SEEDS="$2"; shift 2;;
    --train-seeds)        TRAIN_SEEDS="$2"; shift 2;;
    --sft-max-seq-length) SFT_MAX_SEQ_LENGTH="$2"; shift 2;;
    --historical-6144)    SFT_MAX_SEQ_LENGTH=6144; shift 1;;
    *)                    echo "Unknown option: $1" >&2; exit 2;;
  esac
done

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-$WORK_DIR/venv/bin/python}"
if [ ! -x "$PYTHON" ]; then
  PYTHON="$(command -v python3)"
fi
VLLM_PYTHON="${VLLM_PYTHON:-$WORK_DIR/venv_vllm/bin/python}"
USE_VLLM=0
if [ -x "$VLLM_PYTHON" ]; then
  USE_VLLM=1
fi

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export HF_HOME="$WORK_DIR/hf-cache"
export PYTHONPATH="$REPO_DIR${PYTHONPATH:+:$PYTHONPATH}"

CLOUD_RUNS="$WORK_DIR/cloud_runs"
BUNDLE_DIR="$WORK_DIR/cloud_bundle"
DATASET_DIR="$WORK_DIR/datasets/v2_matched"
mkdir -p "$CLOUD_RUNS" "$HF_HOME"

echo "== Cloud Replication Runner =="
echo "   phase=$PHASE work_dir=$WORK_DIR python=$PYTHON use_vllm=$USE_VLLM"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

# Step 0a: Rebuild exact v2_matched dataset from packaged repo corpus if absent.
if [ ! -f "$DATASET_DIR/dataset_manifest.json" ]; then
  echo "== Rebuilding frozen v2_matched dataset from packaged data/deepseek_verified =="
  "$PYTHON" -m cft_llm.data.build_datasets \
    --cftl-pools "$REPO_DIR/data/deepseek_verified/cftl.jsonl.gz" \
    --cfta-pools "$REPO_DIR/data/deepseek_verified/cfta.jsonl.gz" \
    --n-sft 1800 --n-grpo 300 --max-sft-assistant-chars 24000 --seed 2026 \
    --out-dir "$DATASET_DIR"
fi

# Step 0b: Unpack & prepare local checkpoints if tarball provided.
if [ -n "$TAR_PATH" ] && [ ! -f "$BUNDLE_DIR/checkpoints.json" ]; then
  "$PYTHON" -m cft_llm.eval.cloud_helper prepare-cloud --tar "$TAR_PATH" --work-dir "$WORK_DIR"
fi

run_eval_vllm_if_missing() {
  local out_dir="$1"; shift
  if [ -f "$out_dir/summary.json" ]; then
    echo "   [SKIP already done] $out_dir"
    return 0
  fi
  mkdir -p "$out_dir"
  echo "   [RUN vLLM] $out_dir"
  "$VLLM_PYTHON" -m cft_llm.eval.runner_vllm "$@" --out-dir "$out_dir" > "$out_dir/eval.log" 2>&1
  tail -n 6 "$out_dir/eval.log"
}

run_eval_if_missing() {
  local out_dir="$1"; shift
  if [ -f "$out_dir/summary.json" ]; then
    echo "   [SKIP already done] $out_dir"
    return 0
  fi
  mkdir -p "$out_dir"
  echo "   [RUN] $out_dir"
  "$PYTHON" -m cft_llm.eval.runner "$@" --out-dir "$out_dir" > "$out_dir/eval.log" 2>&1
  tail -n 6 "$out_dir/eval.log"
}

# ======================================================================
# PHASE 1: Multi-seed benchmark_v2 (90 tasks, 8,192 cap) on all local ckpts
# ======================================================================
if [ "$PHASE" = "all" ] || [ "$PHASE" = "eval-multiseed" ]; then
  echo "== PHASE 1: Multi-seed benchmark_v2 (90 tasks, 8k cap, seeds=[$EVAL_SEEDS], vllm=$USE_VLLM) =="
  [ -f "$BUNDLE_DIR/checkpoints.json" ] || { echo "FATAL: missing $BUNDLE_DIR/checkpoints.json (pass --tar)" >&2; exit 2; }
  if [ "$USE_VLLM" = "1" ]; then
    # Batch mode: loads Qwen3-1.7B ONCE and Qwen3-4B ONCE with dynamic LoRA + continuous batching!
    # shellcheck disable=SC2086
    "$VLLM_PYTHON" -m cft_llm.eval.runner_vllm \
      --suite v2 \
      --batch-manifest "$BUNDLE_DIR/checkpoints.json" \
      --bundle-dir "$BUNDLE_DIR" \
      --out-root "$CLOUD_RUNS/eval_multiseed" \
      --seeds $EVAL_SEEDS \
      --max-seq-length 10240 --max-new-tokens 8192 \
      --gpu-memory-utilization "$VRAM_FRAC"
  else
    while IFS=$'\t' read -r CID MKEY ARM STAGE ADAPTER_REL; do
      EXTRA=()
      if [ "$ADAPTER_REL" != "NONE" ]; then
        EXTRA+=(--adapter "$BUNDLE_DIR/$ADAPTER_REL")
      fi
      for SEED in $EVAL_SEEDS; do
        OUT="$CLOUD_RUNS/eval_multiseed/${CID}__seed${SEED}"
        run_eval_if_missing "$OUT" \
          --suite v2 --model "$MKEY" --arm "$ARM" --stage "$STAGE" \
          --max-seq-length 10240 --max-new-tokens 8192 --batch-size "$EVAL_BS_8K" \
          --seed "$SEED" --vram-fraction "$VRAM_FRAC" "${EXTRA[@]}"
      done
    done < <("$PYTHON" -c "import json; d=json.load(open('$BUNDLE_DIR/checkpoints.json')); [print(f\"{c['id']}\t{c['model_key']}\t{c['arm']}\t{c['stage']}\t{c['bundled_adapter'] or 'NONE'}\") for c in d['checkpoints']]")
  fi
fi

# ======================================================================
# PHASE 2: 16,384-token thinking-cap eval on benchmark_v2 (top 8 ckpts)
# ======================================================================
if [ "$PHASE" = "all" ] || [ "$PHASE" = "eval-16k" ]; then
  echo "== PHASE 2: 16,384-token thinking-cap eval on benchmark_v2 (90 tasks, vllm=$USE_VLLM) =="
  [ -f "$BUNDLE_DIR/checkpoints.json" ] || { echo "FATAL: missing $BUNDLE_DIR/checkpoints.json (pass --tar)" >&2; exit 2; }
  TOP_IDS=(
    "qwen3-4b__base__base"
    "qwen3-4b__cftl-only__grpo"
    "qwen3-4b__cfta-only__grpo"
    "qwen3-4b__combined__sft"
    "qwen3-4b__combined__grpo"
    "qwen3-4b__combined__grpo-v2"
    "qwen3-1.7b__combined__grpo-v2"
    "qwen3-1.7b__cfta-only__grpo"
  )
  if [ "$USE_VLLM" = "1" ]; then
    "$VLLM_PYTHON" -m cft_llm.eval.runner_vllm \
      --suite v2 \
      --batch-manifest "$BUNDLE_DIR/checkpoints.json" \
      --bundle-dir "$BUNDLE_DIR" \
      --only-ids "${TOP_IDS[@]}" \
      --out-root "$CLOUD_RUNS/eval_16k" \
      --out-suffix "__tok16384" \
      --seeds 42 \
      --max-seq-length 18432 --max-new-tokens 16384 \
      --gpu-memory-utilization "$VRAM_FRAC"
  else
    for WANT in "${TOP_IDS[@]}"; do
      LINE=$("$PYTHON" -c "import json; d=json.load(open('$BUNDLE_DIR/checkpoints.json')); m=[c for c in d['checkpoints'] if c['id']=='$WANT']; print(f\"{m[0]['id']}\t{m[0]['model_key']}\t{m[0]['arm']}\t{m[0]['stage']}\t{m[0]['bundled_adapter'] or 'NONE'}\" if m else '')")
      [ -n "$LINE" ] || continue
      IFS=$'\t' read -r CID MKEY ARM STAGE ADAPTER_REL <<< "$LINE"
      EXTRA=()
      if [ "$ADAPTER_REL" != "NONE" ]; then
        EXTRA+=(--adapter "$BUNDLE_DIR/$ADAPTER_REL")
      fi
      OUT="$CLOUD_RUNS/eval_16k/${CID}__tok16384__seed42"
      run_eval_if_missing "$OUT" \
        --suite v2 --model "$MKEY" --arm "$ARM" --stage "$STAGE" \
        --max-seq-length 18432 --max-new-tokens 16384 --batch-size "$EVAL_BS_16K" \
        --seed 42 --vram-fraction "$VRAM_FRAC" "${EXTRA[@]}"
    done
  fi
fi

# ======================================================================
# PHASE 3: 3-seed SFT -> GRPO training replication of 4 headline arms
# ======================================================================
if [ "$PHASE" = "all" ] || [ "$PHASE" = "train-multiseed" ]; then
  echo "== PHASE 3: 3-seed training replication (seeds=[$TRAIN_SEEDS]) of 4 headline arms =="
  # Tuple format: model_key arm grpo_mode (v1 or v2)
  ARMS=(
    "qwen3-4b combined v2"
    "qwen3-4b cftl-only v1"
    "qwen3-1.7b combined v2"
    "qwen3-1.7b cfta-only v1"
  )
  for SPEC in "${ARMS[@]}"; do
    read -r MKEY ARM GMODE <<< "$SPEC"
    for SEED in $TRAIN_SEEDS; do
      SFT_DIR="$CLOUD_RUNS/train_multiseed/${MKEY}__${ARM}__sft__seed${SEED}"
      if [ ! -f "$SFT_DIR/sft_summary.json" ]; then
        mkdir -p "$SFT_DIR"
        echo "   [TRAIN SFT] $MKEY / $ARM seed=$SEED"
        "$PYTHON" -m cft_llm.train.sft \
          --model "$MKEY" --arm "$ARM" \
          --dataset "$DATASET_DIR/$ARM/sft.jsonl" \
          --max-seq-length "$SFT_MAX_SEQ_LENGTH" \
          --epochs 2.0 --batch-size 4 --grad-accum 2 --lr 2e-4 \
          --seed "$SEED" --vram-fraction "$VRAM_FRAC" \
          --out-dir "$SFT_DIR" > "$SFT_DIR/train.log" 2>&1
      fi
      if [ "$USE_VLLM" = "1" ]; then
        run_eval_vllm_if_missing "$SFT_DIR/eval_v2" \
          --suite v2 --model "$MKEY" --arm "$ARM" --stage sft \
          --adapter "$SFT_DIR/adapter" \
          --max-seq-length 10240 --max-new-tokens 8192 \
          --seeds "$SEED" --gpu-memory-utilization "$VRAM_FRAC"
      else
        run_eval_if_missing "$SFT_DIR/eval_v2" \
          --suite v2 --model "$MKEY" --arm "$ARM" --stage sft \
          --adapter "$SFT_DIR/adapter" \
          --max-seq-length 10240 --max-new-tokens 8192 --batch-size "$EVAL_BS_8K" \
          --seed "$SEED" --vram-fraction "$VRAM_FRAC"
      fi

      if [ "$GMODE" = "v2" ]; then
        GRPO_STAGE="grpo-v2"
        GRPO_DIR="$CLOUD_RUNS/train_multiseed/${MKEY}__${ARM}__grpo-v2__seed${SEED}"
        if [ ! -f "$GRPO_DIR/grpo_summary.json" ]; then
          mkdir -p "$GRPO_DIR"
          echo "   [TRAIN GRPO-v2] $MKEY / $ARM seed=$SEED"
          "$PYTHON" -m cft_llm.train.grpo \
            --model "$MKEY" --arm "$ARM" --adapter "$SFT_DIR/adapter" \
            --merge-sft-for-kl --dataset "$DATASET_DIR/$ARM/grpo.jsonl" \
            --max-ref-assistant-chars 26000 --stratified-per-family 45 \
            --concise-bonus 0.10 --beta 0.04 --batch-size "$GRPO_BS" --grad-accum "$GRPO_GA" \
            --lr 3e-6 --max-steps 35 --stage-label grpo-v2 \
            --seed "$SEED" --vram-fraction "$VRAM_FRAC" \
            --out-dir "$GRPO_DIR" > "$GRPO_DIR/train.log" 2>&1
        fi
      else
        GRPO_STAGE="grpo"
        GRPO_DIR="$CLOUD_RUNS/train_multiseed/${MKEY}__${ARM}__grpo__seed${SEED}"
        if [ ! -f "$GRPO_DIR/grpo_summary.json" ]; then
          mkdir -p "$GRPO_DIR"
          echo "   [TRAIN GRPO-v1] $MKEY / $ARM seed=$SEED"
          "$PYTHON" -m cft_llm.train.grpo \
            --model "$MKEY" --arm "$ARM" --adapter "$SFT_DIR/adapter" \
            --dataset "$DATASET_DIR/$ARM/grpo.jsonl" \
            --max-ref-assistant-chars 14000 --beta 0.0 --batch-size "$GRPO_BS" --grad-accum "$GRPO_GA" \
            --lr 3e-6 --max-steps 35 --stage-label grpo \
            --seed "$SEED" --vram-fraction "$VRAM_FRAC" \
            --out-dir "$GRPO_DIR" > "$GRPO_DIR/train.log" 2>&1
        fi
      fi
      if [ "$USE_VLLM" = "1" ]; then
        run_eval_vllm_if_missing "$GRPO_DIR/eval_v2" \
          --suite v2 --model "$MKEY" --arm "$ARM" --stage "$GRPO_STAGE" \
          --adapter "$GRPO_DIR/adapter" \
          --max-seq-length 10240 --max-new-tokens 8192 \
          --seeds "$SEED" --gpu-memory-utilization "$VRAM_FRAC"
      else
        run_eval_if_missing "$GRPO_DIR/eval_v2" \
          --suite v2 --model "$MKEY" --arm "$ARM" --stage "$GRPO_STAGE" \
          --adapter "$GRPO_DIR/adapter" \
          --max-seq-length 10240 --max-new-tokens 8192 --batch-size "$EVAL_BS_8K" \
          --seed "$SEED" --vram-fraction "$VRAM_FRAC"
      fi
    done
  done
fi

# ======================================================================
# PHASE 4: Aggregate all cloud results into a single compact JSON
# ======================================================================
echo "== PHASE 4: Aggregating cloud results =="
"$PYTHON" -m cft_llm.eval.cloud_helper aggregate \
  --runs-root "$CLOUD_RUNS" \
  --out-json "$CLOUD_RUNS/cloud_v2_results.json"

echo "== ALL REQUESTED PHASES COMPLETE =="
echo "   Download $CLOUD_RUNS/cloud_v2_results.json (and optional per-run summaries) back to cft-llm/docs/!"
