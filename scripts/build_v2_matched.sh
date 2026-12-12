#!/usr/bin/env bash
# Freeze the compute-matched v2_matched SFT (1600/arm) + GRPO (300/arm) datasets
# strictly from mechanically verified DeepSeek-reasoner pools, verifying zero
# leakage against cft_llm/benchmark/heldout_hashes.json.
set -euo pipefail

WORK_DIR="${CFT_LLM_WORK_DIR:-/root/cft-llm-work}"
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="$WORK_DIR/venv/bin/python"
export PYTHONPATH="$REPO_DIR${PYTHONPATH:+:$PYTHONPATH}"

DS="$WORK_DIR/datasets"
OUT_DIR="${OUT_DIR:-$DS/v2_matched}"

echo "== Building v2_matched (n_sft=1800, n_grpo=300, max_sft_assistant_chars=24000) -> $OUT_DIR =="
"$PYTHON" -m cft_llm.data.build_datasets \
  --cftl-pools \
    "$DS/deepseek_pool/cftl.jsonl" \
    "$DS/deepseek_micro_pool/cftl.jsonl" \
    "$DS/deepseek_spec_pool/cftl.jsonl" \
    "$DS/deepseek_spec_pool/cftl_v2.jsonl" \
    "$DS/deepseek_goal_pool/cftl.jsonl" \
  --cfta-pools \
    "$DS/deepseek_pool/cfta.jsonl" \
    "$DS/deepseek_micro_pool/cfta.jsonl" \
    "$DS/deepseek_spec_pool/cfta.jsonl" \
    "$DS/deepseek_spec_pool/cfta_v2.jsonl" \
    "$DS/deepseek_goal_pool/cfta.jsonl" \
  --n-sft 1800 \
  --n-grpo 300 \
  --max-sft-assistant-chars 24000 \
  --seed 2026 \
  --out-dir "$OUT_DIR"
