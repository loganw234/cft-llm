#!/usr/bin/env bash
# Build and mechanically validate the cft-llm RO-Crate 1.2 publication & audit crates.
#
# USAGE
#   bash scripts/build_rocrate.sh                     # build both audit (~140 MB) & full (~4 GB) crates + zips
#   bash scripts/build_rocrate.sh --audit-only        # build only lightweight audit crate + zip
#   bash scripts/build_rocrate.sh --full-only         # build only full 4 GB publication crate + zip
#   bash scripts/build_rocrate.sh --allow-dirty       # allow building from dirty working tree (dev only)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
WORK_DIR="${CFT_LLM_WORK_DIR:-/root/cft-llm-work}"
OUT_ROOT="${ROCRATE_OUT_DIR:-$WORK_DIR/ro-crate}"
VERSION="${CRATE_VERSION:-1.0.0}"

if [ -z "${PYTHON:-}" ]; then
  if [ -x "$WORK_DIR/venv/bin/python" ]; then
    PYTHON="$WORK_DIR/venv/bin/python"
  else
    PYTHON="python3"
  fi
fi

export PYTHONPATH="$REPO_DIR${PYTHONPATH:+:$PYTHONPATH}"

BUILD_AUDIT=1
BUILD_FULL=1
EXTRA_ARGS=()

while [ $# -gt 0 ]; do
  case "$1" in
    --audit-only) BUILD_FULL=0; shift;;
    --full-only)  BUILD_AUDIT=0; shift;;
    *)            EXTRA_ARGS+=("$1"); shift;;
  esac
done

mkdir -p "$OUT_ROOT"

if [ "$BUILD_AUDIT" = 1 ]; then
  echo "== Building lightweight RO-Crate 1.2 (audit profile, --no-adapters) =="
  "$PYTHON" -m cft_llm.rocrate build \
    --out-dir "$OUT_ROOT/cft-llm-v${VERSION}-audit" \
    --work-dir "$WORK_DIR" \
    --crate-version "$VERSION" \
    --no-adapters \
    --zip \
    "${EXTRA_ARGS[@]}"
fi

if [ "$BUILD_FULL" = 1 ]; then
  echo "== Building full self-contained RO-Crate 1.2 (full profile, all 42 LoRA adapters) =="
  "$PYTHON" -m cft_llm.rocrate build \
    --out-dir "$OUT_ROOT/cft-llm-v${VERSION}-full" \
    --work-dir "$WORK_DIR" \
    --crate-version "$VERSION" \
    --zip \
    "${EXTRA_ARGS[@]}"
fi

if [ "$BUILD_AUDIT" = 1 ] && [ "$BUILD_FULL" = 1 ]; then
  echo "== Verifying cross-profile core_experiment_sha256 parity (audit == full) =="
  "$PYTHON" -c "import json, sys; from pathlib import Path
a = json.loads(Path('$OUT_ROOT/cft-llm-v${VERSION}-audit/payload_manifest.json').read_text())['core_experiment_sha256']
f = json.loads(Path('$OUT_ROOT/cft-llm-v${VERSION}-full/payload_manifest.json').read_text())['core_experiment_sha256']
print('audit core_experiment_sha256:', a)
print('full  core_experiment_sha256:', f)
if a != f:
    print('ERROR: audit and full core_experiment_sha256 diverged!', file=sys.stderr)
    sys.exit(1)
print('OK: exact cross-profile core_experiment_sha256 match!')"
fi

echo "== RO-Crate builds complete in $OUT_ROOT =="
ls -lh "$OUT_ROOT"
