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
REASONER_MAX_TOK="${2:-8192}"

"$PYTHON" -m cft_llm.eval.eval_api --suite "$SUITE" --model deepseek-chat --max-new-tokens 8192 --workers 8 --timeout 300
"$PYTHON" -m cft_llm.eval.eval_api --suite "$SUITE" --model deepseek-reasoner --max-new-tokens "$REASONER_MAX_TOK" --workers 8 --timeout 600
