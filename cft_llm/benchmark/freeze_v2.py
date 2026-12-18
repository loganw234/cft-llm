"""Generate and verify the frozen 90-task benchmark_v2 manifest & leakage audit.

HonestFramework §§3, 4, 6:
- Validates EVERY reference solution across all 90 tasks (30 v1 + 60 v2_new).
- Mechanically audits 0% canonical/structure hash collision between the 60 new
  v2 reference solutions and ALL 4,689 packaged training traces under
  `data/deepseek_verified/` plus `cft-fp256/programs/`.
- Writes or checks `cft_llm/benchmark/benchmark_v2_manifest.json`.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys

from ..authority import CFT_FP256_COMMIT, load_authority
from ..prompts import PROMPT_VERSION, prompt_bundle_sha256
from ..verify import extract_program, verify_cfta, verify_cftl
from .reference_solutions import REFERENCE_SOLUTIONS
from .reference_solutions_v2 import REFERENCE_SOLUTIONS_V2
from .suite import build_benchmark, load_heldout_hashes
from .suite_v2 import build_benchmark_v2, build_benchmark_v2_new

MANIFEST_V2_PATH = Path(__file__).resolve().parent / "benchmark_v2_manifest.json"


def _load_packaged_training_hashes(
    repo_root: Path,
    *,
    auth: Any | None = None,
    recompute: bool = False,
) -> tuple[set[str], int]:
    """Load all canonical/structure hashes from packaged data/deepseek_verified/*.jsonl.gz.

    F-09 hardening: refuses if either packaged corpus file is missing, and optionally
    recomputes canonical/structure hashes directly from source code via pinned authority.
    """
    hashes: set[str] = set()
    n_rows = 0
    for lang, fname in (("cftl", "cftl.jsonl.gz"), ("cfta", "cfta.jsonl.gz")):
        p = repo_root / "data" / "deepseek_verified" / fname
        if not p.exists():
            raise FileNotFoundError(f"benchmark_v2-corpus-missing: required packaged pool not found: {p}")
        with gzip.open(p, "rt", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                n_rows += 1
                rec = json.loads(line)
                for k in ("canonical_hash", "structure_hash"):
                    if rec.get(k):
                        hashes.add(str(rec[k]))
                if recompute and auth is not None and rec.get("code"):
                    if lang == "cftl":
                        chk, _ = verify_cftl(auth, rec["code"], do_compile=False)
                        if not chk.parse_ok or not chk.graph_sha256:
                            raise RuntimeError(f"corpus-recompute-failed: {rec.get('id')} ({chk.refusal_code})")
                        if rec.get("canonical_hash") and chk.graph_sha256 != rec["canonical_hash"]:
                            raise RuntimeError(f"corpus-hash-mismatch: {rec.get('id')}")
                        hashes.add(chk.graph_sha256)
                    else:
                        chk, _ = verify_cfta(auth, rec["code"])
                        if not chk.assemble_ok or not chk.image_sha256:
                            raise RuntimeError(f"corpus-recompute-failed: {rec.get('id')} ({chk.refusal_code})")
                        if rec.get("canonical_hash") and chk.image_sha256 != rec["canonical_hash"]:
                            raise RuntimeError(f"corpus-hash-mismatch: {rec.get('id')}")
                        hashes.add(chk.image_sha256)
                        if chk.structure_sha256:
                            hashes.add(chk.structure_sha256)
    return hashes, n_rows


def compute_frozen_manifest_v2(*, recompute_corpus_hashes: bool = False) -> dict[str, object]:
    auth = load_authority()
    repo_root = Path(__file__).resolve().parents[2]
    v1_tasks = build_benchmark()
    v2_new_tasks = build_benchmark_v2_new()
    all_tasks = build_benchmark_v2()
    v1_ids = {t.task_id for t in v1_tasks}

    all_refs = {**REFERENCE_SOLUTIONS, **REFERENCE_SOLUTIONS_V2}
    task_ids = [t.task_id for t in all_tasks]
    if len(set(task_ids)) != len(task_ids):
        raise RuntimeError("benchmark_v2 contains duplicate task_id values")
    missing_refs = sorted(set(task_ids) - set(all_refs))
    extra_refs = sorted(set(all_refs) - set(task_ids))
    if missing_refs or extra_refs:
        raise RuntimeError(f"reference solution mismatch: missing={missing_refs}, extra={extra_refs}")

    v1_heldout = load_heldout_hashes()
    train_hashes, n_train_checked = _load_packaged_training_hashes(
        repo_root, auth=auth, recompute=recompute_corpus_hashes
    )

    v2_ref_hashes: set[str] = set()
    v2_struct_hashes: set[str] = set()
    task_records = []
    leaks: list[str] = []

    for task in all_tasks:
        ref_src = all_refs[task.task_id]
        is_v2_new = task.task_id not in v1_ids
        verdict = task.score_fn(auth, ref_src, frozenset())
        if not verdict.passed:
            raise RuntimeError(
                f"benchmark_v2 reference FAILED its own task {task.task_id}: "
                f"code={verdict.failure_code} detail={verdict.failure_detail} metrics={verdict.metrics}"
            )
        struct_hash = None
        if task.language == "cfta":
            ext = extract_program(ref_src, expected_lang="cfta")
            if ext.ok:
                chk, _ = verify_cfta(auth, ext.source)
                struct_hash = chk.structure_sha256

        if is_v2_new:
            if verdict.canonical_hash:
                if verdict.canonical_hash in train_hashes:
                    leaks.append(f"{task.task_id}: canonical_hash collides with packaged training corpus")
                if verdict.canonical_hash in v1_heldout:
                    leaks.append(f"{task.task_id}: canonical_hash collides with v1 heldout/programs")
                if verdict.canonical_hash in v2_ref_hashes:
                    leaks.append(f"{task.task_id}: duplicate canonical_hash within v2_new")
                v2_ref_hashes.add(verdict.canonical_hash)
            if struct_hash:
                if struct_hash in train_hashes:
                    leaks.append(f"{task.task_id}: structure_hash collides with packaged training corpus")
                if struct_hash in v1_heldout:
                    leaks.append(f"{task.task_id}: structure_hash collides with v1 heldout/programs")
                v2_struct_hashes.add(struct_hash)

        rec = task.spec_fingerprint()
        rec["subset"] = "v2_new" if is_v2_new else "v1"
        rec["reference_canonical_hash"] = verdict.canonical_hash
        rec["reference_reward"] = verdict.reward
        task_records.append(rec)

    if leaks:
        raise RuntimeError("benchmark_v2-leakage-refused:\n  " + "\n  ".join(leaks))

    manifest_body = {
        "schema_version": 2,
        "cft_fp256_commit": CFT_FP256_COMMIT,
        "prompt_version": PROMPT_VERSION,
        "prompt_bundle_sha256": prompt_bundle_sha256(),
        "n_tasks": len(all_tasks),
        "n_v1_tasks": len(v1_tasks),
        "n_v2_new_tasks": len(v2_new_tasks),
        "training_corpus_rows_audited": n_train_checked,
        "counts_by_family": {
            f: sum(1 for t in all_tasks if t.family == f) for f in ("spec", "goal", "explore")
        },
        "counts_by_language": {
            lang: sum(1 for t in all_tasks if t.language == lang) for lang in ("cftl", "cfta")
        },
        "counts_by_slice": {
            sl: sum(1 for t in all_tasks if t.slice_name == sl)
            for sl in ("shared", "cftl-native", "cfta-native")
        },
        "tasks": task_records,
        "v2_new_reference_hashes": sorted(v2_ref_hashes),
        "v2_new_reference_structure_hashes": sorted(v2_struct_hashes),
    }
    body_bytes = json.dumps(manifest_body, indent=2, sort_keys=True).encode("utf-8")
    manifest_body["benchmark_v2_manifest_sha256"] = hashlib.sha256(body_bytes).hexdigest()
    return manifest_body


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Freeze or verify the 90-task benchmark_v2 manifest.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--write", action="store_true", help="Write benchmark_v2_manifest.json.")
    group.add_argument("--check", action="store_true", help="Verify benchmark_v2_manifest.json matches live suite.")
    parser.add_argument(
        "--recompute-corpus-hashes",
        action="store_true",
        help="Recompute canonical/structure hashes directly from source code across all 4,689 training rows.",
    )
    args = parser.parse_args(argv)

    manifest = compute_frozen_manifest_v2(recompute_corpus_hashes=args.recompute_corpus_hashes)
    rendered = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    if args.write:
        MANIFEST_V2_PATH.write_text(rendered, encoding="utf-8")
        print(
            f"Wrote {MANIFEST_V2_PATH} (n_tasks={manifest['n_tasks']} "
            f"[{manifest['n_v1_tasks']} v1 + {manifest['n_v2_new_tasks']} v2_new], "
            f"audited_train_rows={manifest['training_corpus_rows_audited']}, "
            f"sha={manifest['benchmark_v2_manifest_sha256'][:12]})"
        )
        return 0

    if not MANIFEST_V2_PATH.exists():
        print(f"MISSING {MANIFEST_V2_PATH}", file=sys.stderr)
        return 1
    existing = MANIFEST_V2_PATH.read_text(encoding="utf-8")
    if existing != rendered:
        print(f"DRIFT in {MANIFEST_V2_PATH}: recomputed manifest differs!", file=sys.stderr)
        return 1
    print(
        f"OK {MANIFEST_V2_PATH} (n_tasks={manifest['n_tasks']}, "
        f"sha={manifest['benchmark_v2_manifest_sha256'][:12]})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
