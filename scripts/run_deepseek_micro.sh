#!/usr/bin/env bash
# Generate DeepSeek-verified atomic micro-programs (1 concept = 1 minimal runnable program).
# Usage: bash scripts/run_deepseek_micro.sh <language: cftl|cfta> <count> [workers] [seed]
set -euo pipefail

LANG_NAME="${1:?language required: cftl or cfta}"
COUNT="${2:-400}"
WORKERS="${3:-12}"
SEED="${4:-7001}"
WORK_DIR="${CFT_LLM_WORK_DIR:-/root/cft-llm-work}"
MODEL="${DEEPSEEK_MODEL:-deepseek-reasoner}"

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="$WORK_DIR/venv/bin/python"
export PYTHONPATH="$REPO_DIR${PYTHONPATH:+:$PYTHONPATH}"

ENV_FILE="$WORK_DIR/.deepseek.env"
if [ -f "$ENV_FILE" ]; then
  set +x
  RAW_ENV="$(tr -d '\r' < "$ENV_FILE")"
  if echo "$RAW_ENV" | grep -q 'DEEPSEEK_API_KEY='; then
    eval "$RAW_ENV"
    export DEEPSEEK_API_KEY
  else
    export DEEPSEEK_API_KEY="$(echo "$RAW_ENV" | head -n 1 | tr -d '[:space:]')"
  fi
fi

if [ -z "${DEEPSEEK_API_KEY:-}" ]; then
  echo "ERROR: DEEPSEEK_API_KEY not found in environment or $ENV_FILE" >&2
  exit 2
fi

OUT_FILE="$WORK_DIR/datasets/deepseek_micro_pool/${LANG_NAME}.jsonl"
echo "== DeepSeek micro-idioms: lang=${LANG_NAME} count=${COUNT} model=${MODEL} workers=${WORKERS} =="
"$PYTHON" -m cft_llm.data.deepseek_micro \
  --language "$LANG_NAME" \
  --count "$COUNT" \
  --model "$MODEL" \
  --workers "$WORKERS" \
  --seed "$SEED" \
  --max-tokens 8192 \
  --out-file "$OUT_FILE"
