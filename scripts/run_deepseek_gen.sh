#!/usr/bin/env bash
# Run DeepSeek API synthetic data generation with 4-tier mechanical verification.
# Expects DEEPSEEK_API_KEY in /root/cft-llm-work/.deepseek.env (untracked, outside git repo).
# Usage: bash scripts/run_deepseek_gen.sh <language: cftl|cfta> <count> [out_file] [workers] [seed]
set -euo pipefail

LANG_NAME="${1:?language required: cftl or cfta}"
COUNT="${2:?count required}"
WORK_DIR="${CFT_LLM_WORK_DIR:-/root/cft-llm-work}"
OUT_FILE="${3:-$WORK_DIR/datasets/deepseek_pool/${LANG_NAME}.jsonl}"
WORKERS="${4:-6}"
SEED="${5:-2026}"
MODEL="${DEEPSEEK_MODEL:-deepseek-reasoner}"

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="$WORK_DIR/venv/bin/python"
export PYTHONPATH="$REPO_DIR${PYTHONPATH:+:$PYTHONPATH}"

ENV_FILE="$WORK_DIR/.deepseek.env"
if [ -f "$ENV_FILE" ]; then
  # Support either `export DEEPSEEK_API_KEY=...`, `DEEPSEEK_API_KEY=...`, or raw key on one line.
  set +x
  # Strip any Windows CRLF line endings cleanly in memory.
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

echo "== DeepSeek verified generation: lang=${LANG_NAME} count=${COUNT} model=${MODEL} workers=${WORKERS} =="
"$PYTHON" -m cft_llm.data.deepseek_gen \
  --language "$LANG_NAME" \
  --count "$COUNT" \
  --model "$MODEL" \
  --workers "$WORKERS" \
  --seed "$SEED" \
  --max-tokens 16384 \
  --out-file "$OUT_FILE"
