"""Generate and verify the frozen held-out benchmark manifest & hash registry.

HonestFramework §§3, 4, 6:
- `--write`: runs every benchmark task's reference solution (refusing to freeze
  if any reference fails!), hashes all cft-fp256/programs/ .cftl and .cfta files
  plus all benchmark definitions & references, and writes `heldout_hashes.json`.
- `--check`: recomputes everything and fails if `heldout_hashes.json` has drifted
  or if any benchmark reference fails.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

from ..authority import CFT_FP256_COMMIT, load_authority
from ..prompts import PROMPT_VERSION, prompt_bundle_sha256
from ..verify import verify_cfta, verify_cftl
from .reference_solutions import REFERENCE_SOLUTIONS
from .suite import build_benchmark

MANIFEST_PATH = Path(__file__).resolve().parent / "heldout_hashes.json"


def compute_frozen_manifest() -> dict[str, object]:
    auth = load_authority()
    tasks = build_benchmark()

    # 1. Verify every benchmark task has a reference solution and passes it!
    task_ids = [t.task_id for t in tasks]
    missing_refs = sorted(set(task_ids) - set(REFERENCE_SOLUTIONS))
    extra_refs = sorted(set(REFERENCE_SOLUTIONS) - set(task_ids))
    if missing_refs or extra_refs:
        raise RuntimeError(
            f"reference solution mismatch: missing={missing_refs}, extra={extra_refs}"
        )

    bench_ref_hashes: set[str] = set()
    task_records = []
    for task in tasks:
        ref_src = REFERENCE_SOLUTIONS[task.task_id]
        # Score with empty known_hashes so explore reference solutions can be validated.
        verdict = task.score_fn(auth, ref_src, frozenset())
        if not verdict.passed:
            raise RuntimeError(
                f"benchmark reference FAILED its own task {task.task_id}: "
                f"code={verdict.failure_code} detail={verdict.failure_detail} metrics={verdict.metrics}"
            )
        if verdict.canonical_hash:
            bench_ref_hashes.add(verdict.canonical_hash)
        rec = task.spec_fingerprint()
        rec["reference_canonical_hash"] = verdict.canonical_hash
        rec["reference_reward"] = verdict.reward
        task_records.append(rec)

    # 2. Hash EVERY .cftl and .cfta file in cft-fp256/programs/ so training data
    #    generation can mechanically refuse any leak from the authority repo.
    programs_dir = auth.repo_root / "programs"
    cftl_hashes: set[str] = set()
    cfta_img_hashes: set[str] = set()
    cfta_struct_hashes: set[str] = set()
    cftl_files = sorted(programs_dir.rglob("*.cftl"))
    cfta_files = sorted(programs_dir.rglob("*.cfta"))

    for p in cftl_files:
        try:
            sys_obj = auth.lang.compile_text(p.read_bytes(), p.name)
        except auth.lang.Refusal:
            continue
        cftl_hashes.add(hashlib.sha256(sys_obj.graph.to_bytes()).hexdigest())

    for p in cfta_files:
        chk, _prog = verify_cfta(auth, p.read_bytes(), source_name=p.name)
        if chk.assemble_ok:
            if chk.image_sha256:
                cfta_img_hashes.add(chk.image_sha256)
            if chk.structure_sha256:
                cfta_struct_hashes.add(chk.structure_sha256)

    manifest_body = {
        "schema_version": 1,
        "cft_fp256_commit": CFT_FP256_COMMIT,
        "prompt_version": PROMPT_VERSION,
        "prompt_bundle_sha256": prompt_bundle_sha256(),
        "n_tasks": len(tasks),
        "counts_by_family": {
            f: sum(1 for t in tasks if t.family == f) for f in ("spec", "goal", "explore")
        },
        "counts_by_language": {
            lang: sum(1 for t in tasks if t.language == lang) for lang in ("cftl", "cfta")
        },
        "counts_by_slice": {
            sl: sum(1 for t in tasks if t.slice_name == sl)
            for sl in ("shared", "cftl-native", "cfta-native")
        },
        "tasks": task_records,
        "cft_fp256_cftl_file_count": len(cftl_files),
        "cft_fp256_cfta_file_count": len(cfta_files),
        "cft_fp256_cftl_hashes": sorted(cftl_hashes),
        "cft_fp256_cfta_image_hashes": sorted(cfta_img_hashes),
        "cft_fp256_cfta_structure_hashes": sorted(cfta_struct_hashes),
        "benchmark_reference_hashes": sorted(bench_ref_hashes),
    }
    body_bytes = json.dumps(manifest_body, indent=2, sort_keys=True).encode("utf-8")
    manifest_body["benchmark_manifest_sha256"] = hashlib.sha256(body_bytes).hexdigest()
    return manifest_body


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Freeze or verify the held-out benchmark manifest.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--write", action="store_true", help="Write heldout_hashes.json.")
    group.add_argument("--check", action="store_true", help="Verify heldout_hashes.json matches live suite.")
    args = parser.parse_args(argv)

    manifest = compute_frozen_manifest()
    rendered = json.dumps(manifest, indent=2, sort_keys=True) + "\n"

    if args.write:
        MANIFEST_PATH.write_text(rendered, encoding="utf-8", newline="\n")
        print(
            f"Wrote {MANIFEST_PATH} ({manifest['n_tasks']} tasks, "
            f"{len(manifest['cft_fp256_cftl_hashes'])} cftl + "
            f"{len(manifest['cft_fp256_cfta_image_hashes'])} cfta held-out hashes, "
            f"sha256={manifest['benchmark_manifest_sha256'][:16]})"
        )
        return 0

    if not MANIFEST_PATH.exists():
        print(f"ERROR: {MANIFEST_PATH} does not exist; run --write first", file=sys.stderr)
        return 1
    existing = MANIFEST_PATH.read_text(encoding="utf-8")
    if existing != rendered:
        print(
            f"ERROR: {MANIFEST_PATH} has drifted from live benchmark suite! "
            f"live_sha={manifest['benchmark_manifest_sha256']}",
            file=sys.stderr,
        )
        return 1
    print(
        f"OK: {MANIFEST_PATH} verified ({manifest['n_tasks']} tasks, "
        f"sha256={manifest['benchmark_manifest_sha256'][:16]})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
