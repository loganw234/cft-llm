#!/usr/bin/env bash
# Regenerate all README benchmark charts under docs/assets/.
# Pass --sync to refresh docs/results.json from /root/cft-llm-work/runs/eval/ first.
set -euo pipefail

WORK_DIR="${CFT_LLM_WORK_DIR:-/root/cft-llm-work}"
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-$WORK_DIR/venv/bin/python}"
[ -x "$PYTHON" ] || PYTHON="python3"

export PYTHONPATH="$REPO_DIR${PYTHONPATH:+:$PYTHONPATH}"

SYNC_FLAG=()
if [ "${1:-}" = "--sync" ]; then
  SYNC_FLAG=(--sync-from-runs)
fi

"$PYTHON" -m cft_llm.eval.plot_results "${SYNC_FLAG[@]}"
