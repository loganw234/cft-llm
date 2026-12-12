#!/usr/bin/env bash
# Generate verified procedural .cftl and .cfta training pools under /root/cft-llm-work/datasets/
# and verify zero leakage against heldout_hashes.json.
set -euo pipefail

WORK_DIR="${CFT_LLM_WORK_DIR:-/root/cft-llm-work}"
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="$WORK_DIR/venv/bin/python"

export PYTHONPATH="$REPO_DIR${PYTHONPATH:+:$PYTHONPATH}"

CFTL_COUNT="${CFTL_COUNT:-500}"
CFTA_COUNT="${CFTA_COUNT:-500}"
WORKERS="${WORKERS:-6}"
SEED="${SEED:-2026}"
OUT_DIR="${OUT_DIR:-$WORK_DIR/datasets/procedural_pool}"

echo "== Generating verified procedural pools (cftl=${CFTL_COUNT}, cfta=${CFTA_COUNT}, workers=${WORKERS}, seed=${SEED}) =="
"$PYTHON" -m cft_llm.data.procedural \
  --cftl-count "$CFTL_COUNT" \
  --cfta-count "$CFTA_COUNT" \
  --seed "$SEED" \
  --workers "$WORKERS" \
  --out-dir "$OUT_DIR"
