#!/usr/bin/env bash
# Zero-idle master cloud runner designed to execute inside a detached `tmux` session.
#
# Runs Phase 3 (3-seed SFT -> GRPO training replication from packaged repo data) FIRST
# so the GPU saturates immediately while `adapters.tar.gz` finishes uploading, then
# flows straight into Phase 1 (5-seed benchmark_v2 eval -> pass@1/3/5) and Phase 2
# (16,384-token thinking-cap eval) and Phase 4 aggregation.
#
# Usage (on cloud pod):
#   tmux new-session -d -s cft-cloud bash /workspace/repos/cft-llm/scripts/cloud/run_all_tmux.sh \
#     --tar /workspace/adapters.tar.gz --bs-8k 45 --bs-16k 30
set -euo pipefail

WORK_DIR="${CFT_LLM_WORK_DIR:-/workspace/cft-llm-work}"
REPOS_DIR="/workspace/repos"
TAR_PATH="/workspace/adapters.tar.gz"
BS_8K=45
BS_16K=30
EVAL_SEEDS="42 43 44 45 46"
TRAIN_SEEDS="101 202 303"
WAIT_FOR_SENTINEL=1

while [ $# -gt 0 ]; do
  case "$1" in
    --work-dir)     WORK_DIR="$2"; shift 2;;
    --repos-dir)    REPOS_DIR="$2"; shift 2;;
    --tar)          TAR_PATH="$2"; shift 2;;
    --bs-8k)        BS_8K="$2"; shift 2;;
    --bs-16k)       BS_16K="$2"; shift 2;;
    --eval-seeds)   EVAL_SEEDS="$2"; shift 2;;
    --train-seeds)  TRAIN_SEEDS="$2"; shift 2;;
    --no-wait)      WAIT_FOR_SENTINEL=0; shift;;
    *)              echo "Unknown option: $1" >&2; exit 2;;
  esac
done

export CFT_FP256_DIR="$REPOS_DIR/cft-fp256"
export CFT_LLM_WORK_DIR="$WORK_DIR"
export HF_HOME="$WORK_DIR/hf-cache"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export UNSLOTH_LORA_BASE_INT8=0
export PYTHONUNBUFFERED=1

LOG="$WORK_DIR/cloud_master.log"
mkdir -p "$WORK_DIR/cloud_runs"
exec > >(tee -a "$LOG") 2>&1

echo "=== [$(date -u +%FT%TZ)] Cloud Master Run Starting (bs8k=$BS_8K bs16k=$BS_16K) ==="

# Phase 3 first: zero wait for uploaded adapters.tar.gz!
bash "$REPOS_DIR/cft-llm/scripts/run_cloud_replication.sh" \
  --phase train-multiseed \
  --work-dir "$WORK_DIR" \
  --bs-8k "$BS_8K" \
  --train-seeds "$TRAIN_SEEDS"

# Wait for upload sentinel if uploading adapters.tar.gz in parallel.
if [ "$WAIT_FOR_SENTINEL" = "1" ]; then
  while [ ! -f "${TAR_PATH}.ready" ]; do
    echo "[$(date -u +%FT%TZ)] Waiting for ${TAR_PATH}.ready..."
    sleep 10
  done
fi

# Phase 1: 5-seed benchmark_v2 (90 tasks -> pass@1/3/5) across all bundled checkpoints
bash "$REPOS_DIR/cft-llm/scripts/run_cloud_replication.sh" \
  --phase eval-multiseed \
  --tar "$TAR_PATH" \
  --work-dir "$WORK_DIR" \
  --bs-8k "$BS_8K" \
  --eval-seeds "$EVAL_SEEDS"

# Phase 2: 16,384-token thinking-cap eval on top 8 checkpoints
bash "$REPOS_DIR/cft-llm/scripts/run_cloud_replication.sh" \
  --phase eval-16k \
  --tar "$TAR_PATH" \
  --work-dir "$WORK_DIR" \
  --bs-16k "$BS_16K"

touch "$WORK_DIR/cloud_runs/DONE_ALL"
echo "=== [$(date -u +%FT%TZ)] CLOUD MASTER RUN COMPLETE ==="
