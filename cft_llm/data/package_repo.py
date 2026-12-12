"""Package verified DeepSeek datasets into compact gzipped JSONL under repo `data/`
and verify byte-for-byte reproduction of the frozen `v2_matched` manifest.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import tempfile
from typing import Any

from ..authority import CFT_FP256_COMMIT, DEFAULT_WORK_DIR
from ..benchmark import load_heldout_hashes
from ..benchmark.freeze import MANIFEST_PATH
from .build_datasets import _check_and_dedup, _load_jsonl_files, build_arm_datasets


def _write_deterministic_gz(path: Path, rows: list[dict[str, Any]]) -> tuple[str, int]:
    payload = ("\n".join(json.dumps(r, sort_keys=True) for r in rows) + "\n").encode("utf-8")
    raw_sha = hashlib.sha256(payload).hexdigest()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fh:
        with gzip.GzipFile(filename="", mode="wb", fileobj=fh, mtime=0) as gz:
            gz.write(payload)
    return raw_sha, path.stat().st_size


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Package verified DeepSeek pools into repo data/.")
    parser.add_argument("--work-datasets", default=str(DEFAULT_WORK_DIR / "datasets"))
    parser.add_argument("--repo-data", default=str(Path(__file__).resolve().parents[2] / "data"))
    args = parser.parse_args(argv)

    ds = Path(args.work_datasets)
    out = Path(args.repo_data)
    heldout = load_heldout_hashes()

    cftl_sources = [
        str(ds / "deepseek_pool" / "cftl.jsonl"),
        str(ds / "deepseek_micro_pool" / "cftl.jsonl"),
        str(ds / "deepseek_spec_pool" / "cftl.jsonl"),
        str(ds / "deepseek_spec_pool" / "cftl_v2.jsonl"),
        str(ds / "deepseek_goal_pool" / "cftl.jsonl"),
    ]
    cfta_sources = [
        str(ds / "deepseek_pool" / "cfta.jsonl"),
        str(ds / "deepseek_micro_pool" / "cfta.jsonl"),
        str(ds / "deepseek_spec_pool" / "cfta.jsonl"),
        str(ds / "deepseek_spec_pool" / "cfta_v2.jsonl"),
        str(ds / "deepseek_goal_pool" / "cfta.jsonl"),
    ]

    cftl_clean = _check_and_dedup(_load_jsonl_files(cftl_sources), "cftl", heldout)
    cfta_clean = _check_and_dedup(_load_jsonl_files(cfta_sources), "cfta", heldout)

    cftl_gz = out / "deepseek_verified" / "cftl.jsonl.gz"
    cfta_gz = out / "deepseek_verified" / "cfta.jsonl.gz"
    cftl_sha, cftl_bytes = _write_deterministic_gz(cftl_gz, cftl_clean)
    cfta_sha, cfta_bytes = _write_deterministic_gz(cfta_gz, cfta_clean)

    # Copy frozen v2_matched manifest and verify exact byte-for-byte reproduction from .jsonl.gz!
    src_manifest_path = ds / "v2_matched" / "dataset_manifest.json"
    expected_manifest = json.loads(src_manifest_path.read_text(encoding="utf-8"))
    dst_manifest_path = out / "v2_matched" / "dataset_manifest.json"
    dst_manifest_path.parent.mkdir(parents=True, exist_ok=True)
    dst_manifest_path.write_text(src_manifest_path.read_text(encoding="utf-8"), encoding="utf-8", newline="\n")

    with tempfile.TemporaryDirectory() as td:
        rebuilt = build_arm_datasets(
            _load_jsonl_files([str(cftl_gz)]),
            _load_jsonl_files([str(cfta_gz)]),
            Path(td),
            n_sft=expected_manifest["n_sft"],
            n_grpo=expected_manifest["n_grpo"],
            seed=expected_manifest["seed"],
            max_sft_assistant_chars=expected_manifest["max_sft_assistant_chars"],
            heldout_hashes=heldout,
        )
        for arm in ("cftl-only", "cfta-only", "combined"):
            for k in ("sft_sha256", "grpo_sha256"):
                got = rebuilt["arms"][arm][k]
                exp = expected_manifest["arms"][arm][k]
                if got != exp:
                    raise RuntimeError(f"manifest-repro-mismatch: {arm}.{k} got {got} != expected {exp}")

    bench_manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    corpus_meta = {
        "schema_version": 1,
        "cft_fp256_commit": CFT_FP256_COMMIT,
        "benchmark_manifest_sha256": bench_manifest["benchmark_manifest_sha256"],
        "heldout_hash_count": len(heldout),
        "files": {
            "cftl.jsonl.gz": {
                "count": len(cftl_clean),
                "uncompressed_sha256": cftl_sha,
                "gzip_bytes": cftl_bytes,
            },
            "cfta.jsonl.gz": {
                "count": len(cfta_clean),
                "uncompressed_sha256": cfta_sha,
                "gzip_bytes": cfta_bytes,
            },
        },
        "v2_matched_repro_verified": True,
    }
    (out / "deepseek_verified" / "corpus_manifest.json").write_text(
        json.dumps(corpus_meta, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    print(json.dumps(corpus_meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
