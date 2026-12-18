"""Build token/example-matched SFT and GRPO datasets for all 3 trained arms with hard anti-leakage gate.

HonestFramework §§2, 3, 6:
- Refuses by name (`data-leakage-detected`) if ANY example in any input pool
  matches ANY hash in `heldout_hashes.json` (benchmark references OR any file in
  `cft-fp256/programs/`).
- Builds compute-matched arms:
    cftl-only : N_sft .cftl SFT + N_grpo .cftl GRPO prompts
    cfta-only : N_sft .cfta SFT + N_grpo .cfta GRPO prompts
    combined  : N_sft/2 .cftl + N_sft/2 .cfta SFT (exact same total N_sft!)
                and N_grpo/2 .cftl + N_grpo/2 .cfta GRPO prompts
- Writes a SHA-256 `dataset_manifest.json` pinning exact counts, token budgets,
  source breakdown, and held-out manifest SHA-256.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import random
from typing import Any

from ..authority import CFT_FP256_COMMIT, DEFAULT_WORK_DIR
from ..benchmark import load_heldout_hashes, load_heldout_hashes_v2
from ..benchmark.freeze import MANIFEST_PATH


class DataLeakageError(RuntimeError):
    """Raised when a training candidate collides with a held-out benchmark or authority hash."""

    code: str = "data-leakage-detected"


def _approx_tokens(rec: dict[str, Any]) -> int:
    """Fast character-based token proxy (chars/4) when tokenizer is absent."""
    total_chars = sum(len(m.get("content", "")) for m in rec.get("messages", []))
    return max(1, total_chars // 4)


def _check_and_dedup(
    records: list[dict[str, Any]],
    expected_lang: str,
    heldout: frozenset[str],
) -> list[dict[str, Any]]:
    seen: set[str] = set()
    clean: list[dict[str, Any]] = []
    for rec in records:
        if rec.get("language") != expected_lang:
            raise ValueError(f"record {rec.get('id')} has language={rec.get('language')}, expected {expected_lang}")
        ch = rec.get("canonical_hash")
        sh = rec.get("structure_hash")
        if not ch:
            raise ValueError(f"record {rec.get('id')} missing canonical_hash")
        if ch in heldout or (sh and sh in heldout):
            raise DataLeakageError(
                f"data-leakage-detected: record {rec.get('id')} hash ({ch} / {sh}) matches heldout_hashes.json"
            )
        if ch in seen:
            continue
        seen.add(ch)
        clean.append(rec)
    return clean


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> str:
    text = "\n".join(json.dumps(r, sort_keys=True) for r in rows) + ("\n" if rows else "")
    path.write_text(text, encoding="utf-8", newline="\n")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _assistant_chars(rec: dict[str, Any]) -> int:
    for m in reversed(rec.get("messages", [])):
        if m.get("role") == "assistant":
            return len(m.get("content", ""))
    return 0


def _split_sft_grpo(
    rows: list[dict[str, Any]],
    n_sft: int,
    n_grpo: int,
    rng: random.Random,
    max_sft_assistant_chars: int,
    lang: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    eligible = [r for r in rows if _assistant_chars(r) <= max_sft_assistant_chars]
    overflow = [r for r in rows if _assistant_chars(r) > max_sft_assistant_chars]
    rng.shuffle(eligible)
    rng.shuffle(overflow)
    if len(eligible) < n_sft:
        raise ValueError(
            f"{lang} pool has {len(eligible)} SFT-length-safe examples (<= {max_sft_assistant_chars} chars), need {n_sft}"
        )
    sft = eligible[:n_sft]
    rem = eligible[n_sft:] + overflow
    rng.shuffle(rem)
    if len(rem) < n_grpo:
        raise ValueError(f"{lang} pool has {len(rem)} remaining examples for GRPO, need {n_grpo}")
    grpo = rem[:n_grpo]
    return sft, grpo


def _normalized_prompt_key(rec: dict[str, Any]) -> str:
    """Return normalized (system, user) prompt key for prompt-disjoint splitting (F-05)."""
    parts = [
        f"{m.get('role','')}:{' '.join(str(m.get('content','')).split())}"
        for m in rec.get("messages", [])
        if m.get("role") in ("system", "user")
    ]
    if parts:
        return "\n".join(parts)
    return " ".join(str(rec.get("prompt", "")).split())


def _split_sft_grpo_disjoint_prompts(
    rows: list[dict[str, Any]],
    n_sft: int,
    n_grpo: int,
    rng: random.Random,
    max_sft_assistant_chars: int,
    lang: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Group by normalized prompt before splitting so SFT and GRPO share zero prompts (F-05)."""
    by_prompt: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_prompt.setdefault(_normalized_prompt_key(r), []).append(r)

    keys = list(by_prompt.keys())
    rng.shuffle(keys)

    sft: list[dict[str, Any]] = []
    grpo_candidates: list[dict[str, Any]] = []
    used_for_sft: set[str] = set()

    for k in keys:
        grp = by_prompt[k]
        elig = [r for r in grp if _assistant_chars(r) <= max_sft_assistant_chars]
        if elig and len(sft) < n_sft:
            take = elig[: n_sft - len(sft)]
            sft.extend(take)
            used_for_sft.add(k)
        else:
            grpo_candidates.extend(grp)

    if len(sft) < n_sft:
        raise ValueError(f"{lang} prompt-disjoint pool has {len(sft)} SFT-eligible examples, need {n_sft}")

    rng.shuffle(grpo_candidates)
    if len(grpo_candidates) < n_grpo:
        raise ValueError(f"{lang} prompt-disjoint pool has {len(grpo_candidates)} GRPO examples, need {n_grpo}")
    grpo = grpo_candidates[:n_grpo]
    return sft, grpo


def build_arm_datasets(
    cftl_pool: list[dict[str, Any]],
    cfta_pool: list[dict[str, Any]],
    out_dir: Path,
    *,
    n_sft: int,
    n_grpo: int,
    seed: int = 2026,
    max_sft_assistant_chars: int = 20000,
    heldout_hashes: frozenset[str] | None = None,
    disjoint_prompts: bool = False,
) -> dict[str, Any]:
    """Verify zero leakage against full v1+v2 heldout registry, deduplicate, and build splits."""
    if n_sft % 2 != 0 or n_grpo % 2 != 0:
        raise ValueError(f"n_sft ({n_sft}) and n_grpo ({n_grpo}) must be even for exact 50/50 combined split")

    # F-09 hardening: enforce unified v1+v2 held-out registry by default.
    heldout = heldout_hashes if heldout_hashes is not None else load_heldout_hashes_v2()
    v1_count = len(load_heldout_hashes())
    if not heldout:
        raise RuntimeError("heldout_hashes is empty; freeze benchmark first before building datasets")

    cftl_clean = _check_and_dedup(cftl_pool, "cftl", heldout)
    cfta_clean = _check_and_dedup(cfta_pool, "cfta", heldout)

    need = n_sft + n_grpo
    if len(cftl_clean) < need:
        raise ValueError(f"cftl pool has {len(cftl_clean)} unique verified examples, need {need}")
    if len(cfta_clean) < need:
        raise ValueError(f"cfta pool has {len(cfta_clean)} unique verified examples, need {need}")

    rng = random.Random(seed)
    splitter = _split_sft_grpo_disjoint_prompts if disjoint_prompts else _split_sft_grpo
    cftl_sft, cftl_grpo = splitter(cftl_clean, n_sft, n_grpo, rng, max_sft_assistant_chars, "cftl")
    cfta_sft, cfta_grpo = splitter(cfta_clean, n_sft, n_grpo, rng, max_sft_assistant_chars, "cfta")

    comb_sft = cftl_sft[: n_sft // 2] + cfta_sft[: n_sft // 2]
    comb_grpo = cftl_grpo[: n_grpo // 2] + cfta_grpo[: n_grpo // 2]
    rng.shuffle(comb_sft)
    rng.shuffle(comb_grpo)

    out_dir.mkdir(parents=True, exist_ok=True)
    arms = {
        "cftl-only": (cftl_sft, cftl_grpo),
        "cfta-only": (cfta_sft, cfta_grpo),
        "combined": (comb_sft, comb_grpo),
    }
    arm_meta: dict[str, Any] = {}
    for arm_name, (sft_rows, grpo_rows) in arms.items():
        arm_dir = out_dir / arm_name
        arm_dir.mkdir(parents=True, exist_ok=True)
        sft_sha = _write_jsonl(arm_dir / "sft.jsonl", sft_rows)
        grpo_sha = _write_jsonl(arm_dir / "grpo.jsonl", grpo_rows)
        fam_counts: dict[str, int] = {}
        src_counts: dict[str, int] = {}
        for r in sft_rows:
            f = str(r.get("family", "unknown"))
            s = str(r.get("source", "unknown"))
            fam_counts[f] = fam_counts.get(f, 0) + 1
            src_counts[s] = src_counts.get(s, 0) + 1
        arm_meta[arm_name] = {
            "sft_count": len(sft_rows),
            "grpo_count": len(grpo_rows),
            "sft_approx_tokens": sum(_approx_tokens(r) for r in sft_rows),
            "grpo_approx_tokens": sum(_approx_tokens(r) for r in grpo_rows),
            "sft_sha256": sft_sha,
            "grpo_sha256": grpo_sha,
            "sft_by_lang": {
                "cftl": sum(1 for r in sft_rows if r["language"] == "cftl"),
                "cfta": sum(1 for r in sft_rows if r["language"] == "cfta"),
            },
            "sft_by_family": fam_counts,
            "sft_by_source": src_counts,
        }

    bench_manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    manifest = {
        "schema_version": 2,
        "cft_fp256_commit": CFT_FP256_COMMIT,
        "benchmark_manifest_sha256": bench_manifest["benchmark_manifest_sha256"],
        # Keep historical v1 heldout_hash_count key byte-identical for v2_matched reproduction
        # when using default legacy split, while strictly checking the full v1+v2 union above.
        "heldout_hash_count": v1_count if not disjoint_prompts else len(heldout),
        "seed": seed,
        "n_sft": n_sft,
        "n_grpo": n_grpo,
        "max_sft_assistant_chars": max_sft_assistant_chars,
        "pool_counts_clean": {"cftl": len(cftl_clean), "cfta": len(cfta_clean)},
        "arms": arm_meta,
    }
    if disjoint_prompts:
        manifest["prompt_disjoint"] = True
        manifest["heldout_v2_hash_count"] = len(heldout)
    manifest_text = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    (out_dir / "dataset_manifest.json").write_text(manifest_text, encoding="utf-8", newline="\n")
    return manifest


def _load_jsonl_files(paths: list[str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for p in paths:
        path = Path(p)
        if path.suffix == ".gz":
            raw = gzip.decompress(path.read_bytes()).decode("utf-8")
        else:
            raw = path.read_text(encoding="utf-8")
        for line in raw.splitlines():
            if line.strip():
                rows.append(json.loads(line))
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build leak-checked, matched arm datasets.")
    parser.add_argument("--cftl-pools", nargs="+", required=True)
    parser.add_argument("--cfta-pools", nargs="+", required=True)
    parser.add_argument("--n-sft", type=int, default=300)
    parser.add_argument("--n-grpo", type=int, default=60)
    parser.add_argument("--max-sft-assistant-chars", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--disjoint-prompts",
        action="store_true",
        help="Group by normalized prompt before SFT/GRPO splitting so zero prompts overlap (F-05).",
    )
    parser.add_argument("--out-dir", default=str(DEFAULT_WORK_DIR / "datasets" / "v1_matched"))
    args = parser.parse_args(argv)

    manifest = build_arm_datasets(
        _load_jsonl_files(args.cftl_pools),
        _load_jsonl_files(args.cfta_pools),
        Path(args.out_dir),
        n_sft=args.n_sft,
        n_grpo=args.n_grpo,
        seed=args.seed,
        max_sft_assistant_chars=args.max_sft_assistant_chars,
        disjoint_prompts=args.disjoint_prompts,
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
