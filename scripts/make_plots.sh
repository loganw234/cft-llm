#!/usr/bin/env bash
# Regenerate all README benchmark charts under docs/assets/ (or --assets-dir / ASSETS_DIR).
# Pass --sync to refresh docs/results.json from /root/cft-llm-work/runs/eval/ first.
set -euo pipefail

WORK_DIR="${CFT_LLM_WORK_DIR:-/root/cft-llm-work}"
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-$WORK_DIR/venv/bin/python}"
[ -x "$PYTHON" ] || PYTHON="python3"

export PYTHONPATH="$REPO_DIR${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE="${PYTHONDONTWRITEBYTECODE:-1}"
# Isolate from host site matplotlibrc so PNGs reproduce byte-identically (Round 2 F-09)
unset MATPLOTLIBRC || true

EXTRA_ARGS=()
if [ -n "${ASSETS_DIR:-}" ]; then
  EXTRA_ARGS+=(--assets-dir "$ASSETS_DIR")
fi
while [ $# -gt 0 ]; do
  case "$1" in
    --sync) EXTRA_ARGS+=(--sync-from-runs); shift;;
    *)      EXTRA_ARGS+=("$1"); shift;;
  esac
done

"$PYTHON" -m cft_llm.eval.plot_results "${EXTRA_ARGS[@]}"
