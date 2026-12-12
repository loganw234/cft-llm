#!/usr/bin/env bash
# Generate DeepSeek-reasoner verified `<think>` traces for procedural spec/goal tasks.
# Usage: bash scripts/run_deepseek_spec_traces.sh <language: cftl|cfta> <limit> [workers] [in_pool] [out_file]
set -euo pipefail

LANG_NAME="${1:?language required: cftl or cfta}"
LIMIT="${2:-300}"
WORKERS="${3:-10}"
WORK_DIR="${CFT_LLM_WORK_DIR:-/root/cft-llm-work}"
IN_POOL="${4:-$WORK_DIR/datasets/procedural_pool/${LANG_NAME}.jsonl}"
OUT_FILE="${5:-$WORK_DIR/datasets/deepseek_spec_pool/${LANG_NAME}.jsonl}"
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

echo "== DeepSeek spec-traces: lang=${LANG_NAME} limit=${LIMIT} model=${MODEL} workers=${WORKERS} =="
"$PYTHON" -m cft_llm.data.deepseek_spec_traces \
  --language "$LANG_NAME" \
  --input-pool "$IN_POOL" \
  --out-file "$OUT_FILE" \
  --limit "$LIMIT" \
  --model "$MODEL" \
  --workers "$WORKERS" \
  --max-tokens 16384
