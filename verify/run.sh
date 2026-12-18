#!/usr/bin/env bash
# Front-door verification runner for cft-llm (HonestFramework §§3-7, §10).
#
# USAGE
#   bash verify/run.sh                     every stage
#   bash verify/run.sh --budget quick      authority + unit tests + negative controls
#   bash verify/run.sh --budget full       every stage including CUDA/Unsloth GPU probe
#   bash verify/run.sh --only authority    by name (refuses unknown names)
#   bash verify/run.sh --skip ml-gpu
#   bash verify/run.sh --require-all       any skipped stage FAILS the run
#   bash verify/run.sh --list              stages, with * on what would run
#   bash verify/run.sh --resume            continue the most recent run (same commit only)
#   bash verify/run.sh --fresh             force a new run id
set -uo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(cd "$SCRIPT_DIR/.." && pwd)
WORK_DIR="${CFT_LLM_WORK_DIR:-/root/cft-llm-work}"
STATEROOT="${STATEROOT:-$ROOT/verify/runs}"

if [ -z "${PYTHON:-}" ]; then
  if [ -x "$WORK_DIR/venv/bin/python" ]; then
    PYTHON="$WORK_DIR/venv/bin/python"
  else
    PYTHON="python3"
  fi
fi

export HF_HOME="${HF_HOME:-$WORK_DIR/hf-cache}"
export CUDA_DEVICE_ORDER="${CUDA_DEVICE_ORDER:-PCI_BUS_ID}"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE="${PYTHONDONTWRITEBYTECODE:-1}"
# Keep pytest from writing .pytest_cache inside read-only / sealed RO-Crate directories
if [ "$STATEROOT" != "$ROOT/verify/runs" ]; then
  export PYTEST_ADDOPTS="-p no:cacheprovider${PYTEST_ADDOPTS:+ $PYTEST_ADDOPTS}"
fi

ONLY=""; SKIP=""; REQUIRE_ALL=0; LIST=0; RESUME=""; FRESH=0; BUDGET=""

# Named cuts (validated against derived STAGELIST below).
BUDGET_QUICK=authority,unit,controls,controls-spec,controls-leak,controls-crate
BUDGET_FULL=""

die () { echo "FATAL: $*" >&2; exit 2; }

while [ $# -gt 0 ]; do
  case "$1" in
    --only)        [ $# -ge 2 ] || die "--only needs a list"; ONLY="$ONLY,$2"; shift 2;;
    --skip)        [ $# -ge 2 ] || die "--skip needs a list"; SKIP="$SKIP,$2"; shift 2;;
    --budget)      [ $# -ge 2 ] || die "--budget needs quick or full"
                   case "$2" in
                     quick) BUDGET=quick; ONLY="$ONLY,$BUDGET_QUICK";;
                     full)  BUDGET=full;;
                     *) die "--budget: unknown budget '$2' (quick, full)";;
                   esac; shift 2;;
    --require-all) REQUIRE_ALL=1; shift;;
    --list)        LIST=1; shift;;
    --resume)      if [ $# -gt 1 ] && [[ ${2:-} != --* ]]; then RESUME=$2; shift 2
                   else RESUME=last; shift; fi;;
    --fresh)       FRESH=1; shift;;
    -h|--help)     sed -n '2,14p' "$0"; exit 0;;
    *)             die "unknown option $1";;
  esac
done

in_list() {
  case ",$2," in *",$1,"*) return 0;; esac
  return 1
}

# §4: derive the stage list from the `stage` calls themselves.
SELF="${BASH_SOURCE[0]}"
STAGELIST=$(grep -E '^stage [a-z0-9-]+ "' "$SELF" | awk '{print $2}' | tr '\n' ' ')
STAGELIST="${STAGELIST% }"

if [ "$LIST" = 1 ]; then
  while IFS=$'\t' read -r _nm _ds; do
    if [ -z "$ONLY" ] || in_list "$_nm" "$ONLY"; then _mk="*"; else _mk=" "; fi
    printf '%s %-16s%s\n' "$_mk" "$_nm" "$_ds"
  done < <(grep -E '^stage [a-z0-9-]+ "' "$SELF" \
      | sed -E 's/^stage ([a-z0-9-]+) +"([^"]*)".*/\1\t\2/')
  echo
  if [ -n "$ONLY" ]; then
    printf '* = would run%s. Unmarked stages are NOT in this selection.\n' \
        "${BUDGET:+ under --budget $BUDGET}"
  else
    echo "* = would run: every stage (no --only, no --budget)."
  fi
  exit 0
fi

# §5: refuse unknown stage names loudly.
check_names() {
  local n
  for n in $(echo "$2" | tr ',' ' '); do
    [ -z "$n" ] && continue
    case " $STAGELIST " in
      *" $n "*) ;;
      *) echo "ERROR: $1 names unknown stage '$n'" >&2
         echo "       stages: $STAGELIST" >&2
         exit 2;;
    esac
  done
}
check_names --only "$ONLY"
check_names --skip "$SKIP"

# §6: run identity = timestamp + commit; --resume refuses cross-commit reuse.
COMMIT=$(git -C "$ROOT" rev-parse --short HEAD 2>/dev/null || echo nogit)
if [ -n "$RESUME" ] && [ "$FRESH" = 1 ]; then
  die "--resume and --fresh are contradictory"
fi
if [ -n "$RESUME" ]; then
  if [ "$RESUME" = last ]; then
    RUNID=$(ls -1 "$STATEROOT" 2>/dev/null | sort | tail -n 1)
    [ -n "$RUNID" ] || die "--resume: no previous run under $STATEROOT"
  else
    RUNID=$RESUME
  fi
  case "$RUNID" in
    *-"$COMMIT") ;;
    *) die "run $RUNID was a different commit than $COMMIT; use --fresh.";;
  esac
else
  RUNID="$(date +%Y%m%d-%H%M%S)-$COMMIT"
fi
RUNDIR="$STATEROOT/$RUNID"
mkdir -p "$RUNDIR"
STAGE_TMP="$(mktemp -d)"
trap 'rm -rf "$STAGE_TMP"' EXIT
JSONL="$RUNDIR/stages.jsonl"
FULL_COMMIT="$(git -C "$ROOT" rev-parse HEAD 2>/dev/null || echo "$COMMIT")"

# Positive interpreter liveness probe (Round 2 F-07: blocks inert PYTHON=/bin/true and /bin/false)
PY_PROBE="$("$PYTHON" -c "import sys; print(f'CFT_PY_OK {sys.version.split()[0]}')" 2>/dev/null || true)"
case "$PY_PROBE" in
  "CFT_PY_OK "*) PY_VERSION="${PY_PROBE#CFT_PY_OK }" ;;
  *) die "PYTHON=$PYTHON failed positive interpreter liveness probe (got: '$PY_PROBE')" ;;
esac
RUN_NONCE="$("$PYTHON" -c "import secrets; print(secrets.token_hex(8))")"

PASSED=0; FAILED=0; SKIPPED=0; CACHED=0
note () { echo "   $*"; }

echo "== run $RUNID"
echo "   commit $COMMIT ($FULL_COMMIT), python $PYTHON ($PY_VERSION)"
echo "   state in $RUNDIR"
[ -n "$BUDGET" ] && echo "   budget $BUDGET"

STAGE_EXPECT_TOKEN=""

stage() {
  local name=$1 desc=$2; shift 3
  local t0 t1 rc verdict reason="" expect_tok="$STAGE_EXPECT_TOKEN"
  STAGE_EXPECT_TOKEN=""

  if [ -n "$ONLY" ] && ! in_list "$name" "$ONLY"; then
    return 0
  fi
  if [ -f "$RUNDIR/$name.ok" ]; then
    CACHED=$((CACHED+1))
    note "$(printf '%-16s %-7s %s' "$name" "ok" "(passed earlier in this run)")"
    echo "{\"run_id\":\"$RUNID\",\"commit\":\"$FULL_COMMIT\",\"python\":\"$PYTHON\",\"python_version\":\"$PY_VERSION\",\"stage\":\"$name\",\"verdict\":\"ok-cached\"}" >> "$JSONL"
    return 0
  fi
  if in_list "$name" "$SKIP"; then
    verdict=SKIP; reason="requested"
  elif [ -n "${STAGE_SKIP_REASON:-}" ]; then
    verdict=SKIP; reason=$STAGE_SKIP_REASON
  fi
  if [ "${verdict:-}" = SKIP ]; then
    SKIPPED=$((SKIPPED+1))
    note "$(printf '%-16s %-7s %s' "$name" "SKIP" "$reason")"
    echo "{\"run_id\":\"$RUNID\",\"commit\":\"$FULL_COMMIT\",\"python\":\"$PYTHON\",\"python_version\":\"$PY_VERSION\",\"stage\":\"$name\",\"verdict\":\"skip\",\"reason\":\"$reason\"}" >> "$JSONL"
    [ "$REQUIRE_ALL" = 1 ] && FAILED=$((FAILED+1))
    STAGE_SKIP_REASON=""
    return 0
  fi

  t0=$(date +%s)
  (cd "$STAGE_TMP" && "$@") > "$RUNDIR/$name.log" 2>&1
  rc=$?
  t1=$(date +%s)

  if [ "$rc" -eq 0 ] && [ ! -s "$RUNDIR/$name.log" ]; then
    echo "FAIL: stage $name exited 0 with empty output (possible inert interpreter)" >> "$RUNDIR/$name.log"
    rc=97
  fi
  if [ "$rc" -eq 0 ] && [ -n "$expect_tok" ] && ! grep -qF "$expect_tok" "$RUNDIR/$name.log"; then
    echo "FAIL: stage $name exited 0 without expected positive token '$expect_tok'" >> "$RUNDIR/$name.log"
    rc=98
  fi

  if [ "$rc" -eq 0 ]; then
    : > "$RUNDIR/$name.ok"
    PASSED=$((PASSED+1))
    note "$(printf '%-16s %-7s %ss  %s' "$name" "ok" "$((t1-t0))" "$desc")"
    echo "{\"run_id\":\"$RUNID\",\"commit\":\"$FULL_COMMIT\",\"python\":\"$PYTHON\",\"python_version\":\"$PY_VERSION\",\"stage\":\"$name\",\"verdict\":\"ok\",\"seconds\":$((t1-t0))}" >> "$JSONL"
  else
    : > "$RUNDIR/$name.fail"
    FAILED=$((FAILED+1))
    note "$(printf '%-16s %-7s rc=%s  see %s' "$name" "FAIL" "$rc" "$RUNDIR/$name.log")"
    echo "{\"run_id\":\"$RUNID\",\"commit\":\"$FULL_COMMIT\",\"python\":\"$PYTHON\",\"python_version\":\"$PY_VERSION\",\"stage\":\"$name\",\"verdict\":\"fail\",\"rc\":$rc}" >> "$JSONL"
  fi
}

need_py_mod () {
  "$PYTHON" -c "import importlib.util, sys; sys.exit(0 if importlib.util.find_spec('$1') is not None else 1)" >/dev/null 2>&1 || STAGE_SKIP_REASON="$2"
}

# ======================================================================
# THE STAGES (single source of truth; --list and validation grep these)
# ======================================================================

stage authority "pinned cft-fp256 commit, lang version, and core imports" -- \
  "$PYTHON" -m cft_llm.env_check --authority-only

stage unit "pytest suite including authority negative controls" -- \
  "$PYTHON" -m pytest -q "$ROOT/tests"

# §3: permanent negative controls against real detectors (Round 1 F-08 + Round 2 F-07:
# NO shell exit-code inversion AND positive per-run nonce token verified in log, so
# neither PYTHON=/bin/false nor PYTHON=/bin/true can ever produce a passing receipt).
STAGE_EXPECT_TOKEN="CONTROL_VERIFIED controls $RUN_NONCE"
stage controls "negative control: sabotaged authority commit pin refused by code" -- \
  "$PYTHON" -c "import sys; from cft_llm.authority import AuthorityDriftError, load_authority
try:
    load_authority(expected_commit='0'*40)
    print('BUG: drifted commit was accepted')
    sys.exit(1)
except AuthorityDriftError as e:
    print('Refused as expected:', e.code, e)
    if e.code == 'authority-commit-drift':
        print('CONTROL_VERIFIED controls $RUN_NONCE')
        sys.exit(0)
    sys.exit(1)
except Exception as e:
    print('UNEXPECTED CRASH IN CONTROL:', type(e).__name__, e)
    sys.exit(1)"

STAGE_EXPECT_TOKEN="CONTROL_VERIFIED controls-spec $RUN_NONCE"
stage controls-spec "negative control: sign-flipped Lorenz-63 fails textbook spec oracle" -- \
  "$PYTHON" -c "import sys; from fractions import Fraction; import mpmath; from cft_llm.authority import load_authority; from cft_llm.verify import CftlSpecTask, score_cftl_spec
try:
    auth = load_authority()
    src = 'system l63\nformat fp64\nround rne\nstate x, y, z\nparam sigma = 10, rho = 28, beta = 8/3\nd/dt x = sigma * (y - x)\nd/dt y = fma(x, rho - z, -y)\nd/dt z = fma(x, y, (beta * z))\nstep rk4, h = 1/100\n'
    ref = lambda s, n: [mpmath.mpf('1.012565749731786'), mpmath.mpf('1.259920008819660'), mpmath.mpf('0.984891042159918')]
    v = score_cftl_spec(auth, src, CftlSpecTask('plant', 1, [[Fraction(1), Fraction(1), Fraction(1)]], ref, rel_tol=1e-9))
    print(v)
    if (not v.passed and v.failure_code == 'oracle-mismatch'):
        print('CONTROL_VERIFIED controls-spec $RUN_NONCE')
        sys.exit(0)
    sys.exit(1)
except Exception as e:
    print('UNEXPECTED CRASH IN CONTROL:', type(e).__name__, e)
    sys.exit(1)"

STAGE_EXPECT_TOKEN="CONTROL_VERIFIED controls-leak $RUN_NONCE"
stage controls-leak "negative control: planted held-out hash in training pool refused by code" -- \
  "$PYTHON" -c "import sys, tempfile; from pathlib import Path; from cft_llm.benchmark import load_heldout_hashes_v2; from cft_llm.data.build_datasets import DataLeakageError, build_arm_datasets
try:
    h = sorted(load_heldout_hashes_v2())[0]
    caught = 0
    # 1. Planted .cftl canonical_hash collision
    try:
        with tempfile.TemporaryDirectory() as td:
            build_arm_datasets([{'id': 'p1', 'language': 'cftl', 'canonical_hash': h, 'messages': []}], [], Path(td), n_sft=2, n_grpo=2)
    except DataLeakageError as e:
        if e.code == 'data-leakage-detected':
            caught += 1
    # 2. Planted .cfta structure_hash collision
    try:
        with tempfile.TemporaryDirectory() as td:
            build_arm_datasets([], [{'id': 'p2', 'language': 'cfta', 'canonical_hash': '0'*64, 'structure_hash': h, 'messages': []}], Path(td), n_sft=2, n_grpo=2)
    except DataLeakageError as e:
        if e.code == 'data-leakage-detected':
            caught += 1
    if caught == 2:
        print('Refused both cftl canonical_hash and cfta structure_hash leaks:', h[:16])
        print('CONTROL_VERIFIED controls-leak $RUN_NONCE')
        sys.exit(0)
    print('BUG: leaked held-out hash was accepted; caught=', caught)
    sys.exit(1)
except Exception as e:
    print('UNEXPECTED CRASH IN CONTROL:', type(e).__name__, e)
    sys.exit(1)"

STAGE_EXPECT_TOKEN="CONTROL_VERIFIED controls-crate $RUN_NONCE"
stage controls-crate "negative control: tampered RO-Crate payload refused by integrity code" -- \
  "$PYTHON" -c "import sys, tempfile; from pathlib import Path; from cft_llm.rocrate.manifest import build_crate_manifest, build_payload_manifest, verify_manifests, write_crate_manifest, write_payload_manifest; from cft_llm.rocrate.schema import CrateIntegrityError
try:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        f = root / 'payload.txt'
        f.write_text('clean\n', encoding='utf-8')
        pm = build_payload_manifest(root, crate_version='1.0.0', crate_profile='audit', cft_llm_commit='a'*40, cft_fp256_commit='6196267e59ca32a8128d7285ab7ff6b220fb3726')
        write_payload_manifest(root, pm)
        cm = build_crate_manifest(root, payload_manifest=pm, registered_audits=[])
        write_crate_manifest(root, cm)
        f.write_text('TAMPERED\n', encoding='utf-8')
        verify_manifests(root)
    print('BUG: tampered RO-Crate payload was accepted')
    sys.exit(1)
except CrateIntegrityError as e:
    print('Refused as expected:', e.code, e)
    if e.code == 'crate-manifest-mismatch':
        print('CONTROL_VERIFIED controls-crate $RUN_NONCE')
        sys.exit(0)
    sys.exit(1)
except Exception as e:
    print('UNEXPECTED CRASH IN CONTROL:', type(e).__name__, e)
    sys.exit(1)"

stage benchmark "all 30 benchmark_v1 reference solutions pass and heldout_hashes.json matches" -- \
  "$PYTHON" -m cft_llm.benchmark.freeze --check

stage benchmark-v2 "all 90 benchmark_v2 reference solutions pass with 0% training leakage" -- \
  "$PYTHON" -m cft_llm.benchmark.freeze_v2 --check

need_py_mod torch "torch not installed in $PYTHON"
need_py_mod unsloth "unsloth not installed in $PYTHON"
stage ml-gpu "CUDA bf16 compute probe on every visible GPU + Unsloth import" -- \
  "$PYTHON" -m cft_llm.env_check --require-ml --require-unsloth

# ======================================================================

echo "== summary"
echo "   passed $PASSED, failed $FAILED, skipped $SKIPPED, cached $CACHED"
echo "   record $JSONL"
if [ "$FAILED" -ne 0 ]; then
  echo "== FAILED"
  exit 1
fi
if [ "$SKIPPED" -ne 0 ] && [ "$REQUIRE_ALL" != 1 ]; then
  echo "== PASSED, with $SKIPPED skipped by name above"
  echo "   (--require-all makes a skip a failure)"
  exit 0
fi
echo "== PASSED"
exit 0
