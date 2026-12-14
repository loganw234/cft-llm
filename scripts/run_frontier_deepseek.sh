#!/usr/bin/env bash
# Evaluate DeepSeek frontier models (deepseek-reasoner + deepseek-chat) zero-shot on the frozen 30-task benchmark.
set -euo pipefail

WORK_DIR="${CFT_LLM_WORK_DIR:-/root/cft-llm-work}"
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="$WORK_DIR/venv/bin/python"

set -a
source "$WORK_DIR/.deepseek.env"
set +a

export PYTHONPATH="$REPO_DIR${PYTHONPATH:+:$PYTHONPATH}"
cd "$WORK_DIR"

SUITE="${1:-v1}"

for MODEL in deepseek-chat deepseek-reasoner; do
  "$PYTHON" -m cft_llm.eval.eval_api --suite "$SUITE" --model "$MODEL" --max-new-tokens 8192 --workers 6
done
