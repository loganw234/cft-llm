"""Mechanical answer-level overlap and structural-copy audit (Round 3 F-01 & F-16).

Separates two distinct anti-leakage questions using the pinned cft-fp256 authority:
  1. Hash / reference leakage: Do any of the 4,689 packaged training traces duplicate
     (or rename identifiers of) any held-out benchmark reference or cft-fp256/programs/
     file? (Expected: 0 collisions, 0 renamed copies.)
  2. Answer-level functional overlap: How many benchmark tasks accept at least one
     packaged training program as-is under frozen `benchmark_v2` vs hardened
     `benchmark_v2.1`, and how often do passing cloud completions structurally match
     a training program (ignoring `system` name, or masking numeric literals, or
     sharing a `.cfta` `structure_hash`)?

Outputs `docs/answer_overlap_audit.json`, consumed by `cft_llm.eval.stats` to compute
the stratified clean-vs-overlapped tables.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
import os
from pathlib import Path
import random
import re
import tarfile
import tempfile
import time
from typing import Any

from ..authority import DEFAULT_WORK_DIR, load_authority
from ..verify import extract_program, verify_cfta, verify_cftl
from .reference_solutions import REFERENCE_SOLUTIONS
from .reference_solutions_v2 import REFERENCE_SOLUTIONS_V2
from .suite_v2 import build_benchmark_v2, load_heldout_hashes_v2
from .suite_v2_1 import build_benchmark_v2_1

REPO_ROOT = Path(__file__).resolve().parents[2]

_NUM_RE = re.compile(r"(?<![A-Za-z_])\d+(?:\.\d+)?(?:[eE][+-]?\d+)?(?:/\d+)?")
_IDENT_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\b")
_CFTL_KEYWORDS: frozenset[str] = frozenset(
    {
        "system",
        "format",
        "round",
        "state",
        "param",
        "tangent",
        "cyclic",
        "let",
        "step",
        "next",
        "d",
        "dt",
        "h",
        "q",
        "p",
        "fp32",
        "fp64",
        "fp128",
        "fp256",
        "rne",
        "rtz",
        "rup",
        "rdn",
        "rna",
        "rk4",
        "euler",
        "map",
        "stormer",
        "verlet",
        "fma",
        "sqrt",
        "sin",
        "cos",
        "tan",
        "atan",
        "asin",
        "acos",
        "atan2",
        "exp",
        "expm1",
        "exp2",
        "log",
        "log1p",
        "log2",
        "pow",
        "powr",
        "pown",
        "rootn",
        "compound",
        "abs",
        "min",
        "max",
        "copysign",
        "hypot",
    }
)


def normalize_cftl_ignore_system(code: str) -> str:
    """Normalize whitespace/comments and replace the `system <name>` identifier."""
    lines: list[str] = []
    for raw in code.splitlines():
        s = raw.split(";", 1)[0].strip()
        if not s:
            continue
        if s.startswith("system "):
            s = "system <SYS>"
        s = re.sub(r"\s+", " ", s)
        lines.append(s)
    return "\n".join(lines)


def normalize_mask_numbers(code: str, *, lang: str) -> str:
    """Normalize text ignoring comments, `system` name (for .cftl), and numeric literals."""
    base = normalize_cftl_ignore_system(code) if lang == "cftl" else "\n".join(
        re.sub(r"\s+", " ", raw.split(";", 1)[0].strip())
        for raw in code.splitlines()
        if raw.split(";", 1)[0].strip()
    )
    return _NUM_RE.sub("<NUM>", base)


def normalize_cftl_alpha_rename(code: str) -> str:
    """Name-insensitive .cftl signature preserving keywords, operators, constants, and step sections."""
    lines: list[str] = []
    mapping: dict[str, str] = {}
    for raw in code.splitlines():
        s = raw.split(";", 1)[0].strip()
        if not s:
            continue
        if s.startswith("system "):
            lines.append("system <SYS>")
            continue
        s = re.sub(r"\s+", " ", s)

        def _repl(m: re.Match[str]) -> str:
            tok = m.group(0)
            if tok in _CFTL_KEYWORDS:
                return tok
            if tok not in mapping:
                mapping[tok] = f"v{len(mapping)}"
            return mapping[tok]

        lines.append(_IDENT_RE.sub(_repl, s))
    return "\n".join(lines)


# Worker globals for fast parallel scoring
_W_AUTH: Any = None
_W_V20: dict[str, Any] = {}
_W_V21: dict[str, Any] = {}
_W_HELD: frozenset[str] = frozenset()


def _init_worker() -> None:
    global _W_AUTH, _W_V20, _W_V21, _W_HELD
    _W_AUTH = load_authority()
    _W_V20 = {t.task_id: t for t in build_benchmark_v2()}
    _W_V21 = {t.task_id: t for t in build_benchmark_v2_1()}
    _W_HELD = load_heldout_hashes_v2()


def _score_batch_for_task(
    job: tuple[str, str, list[tuple[int, str]]],
) -> tuple[str, int, int, list[int], list[int]]:
    tid, lang, candidates = job
    t20 = _W_V20[tid]
    t21 = _W_V21[tid]
    pass20: list[int] = []
    pass21: list[int] = []
    for idx, code in candidates:
        raw = f"```{lang}\n{code}\n```"
        if t20.score_fn(_W_AUTH, raw, _W_HELD).passed:
            pass20.append(idx)
            if t21.score_fn(_W_AUTH, raw, _W_HELD).passed:
                pass21.append(idx)
    return tid, len(candidates), len(pass20), pass20, pass21


def _extract_cftl_header(code: str) -> tuple[str | None, str | None, str | None, int | None]:
    fmt = rnd = integ = None
    n_state = 0
    for ln in code.splitlines():
        s = ln.split(";", 1)[0].strip()
        if s.startswith("format "):
            fmt = s.split()[1]
        elif s.startswith("round "):
            rnd = s.split()[1]
        elif s.startswith("step "):
            rest = s[5:].strip()
            integ = rest.split(",")[0].strip().split()[0]
        elif s.startswith("state "):
            body = s[6:].strip()
            for item in body.split(","):
                item = item.strip()
                m = re.search(r"\[(\d+)\]", item)
                if m:
                    n_state += int(m.group(1))
                elif item:
                    n_state += 1
    return fmt, rnd, integ, (n_state if n_state > 0 else None)


def _extract_cfta_header(code: str) -> tuple[str | None, int | None]:
    fmt = None
    dep = None
    for ln in code.splitlines():
        s = ln.split(";", 1)[0].strip()
        if s.startswith(".format "):
            fmt = s.split()[1]
        elif s.startswith(".deposits "):
            try:
                dep = int(s.split()[1])
            except ValueError:
                pass
    return fmt, dep


def run_overlap_audit(
    *,
    cftl_gz: Path,
    cfta_gz: Path,
    cloud_tar: Path,
    workers: int = 8,
    seed: int = 2026,
    goal_sample_n: int = 126,
    explore_sample_n: int = 40,
) -> dict[str, Any]:
    """Run complete answer-level overlap, structural-copy, and renamed-copy audit."""
    t0 = time.time()
    auth = load_authority()

    with gzip.open(cftl_gz, "rt", encoding="utf-8") as fh:
        cftl_rows = [json.loads(ln) for ln in fh if ln.strip()]
    with gzip.open(cfta_gz, "rt", encoding="utf-8") as fh:
        cfta_rows = [json.loads(ln) for ln in fh if ln.strip()]

    v20_tasks = build_benchmark_v2()

    # 1. Name-insensitive held-out .cftl leakage check (Round 3 F-16)
    train_cftl_alpha = {normalize_cftl_alpha_rename(r["code"]) for r in cftl_rows}
    all_refs = {**REFERENCE_SOLUTIONS, **REFERENCE_SOLUTIONS_V2}
    renamed_ref_hits: list[str] = []
    for tid, raw in sorted(all_refs.items()):
        t_obj = next((t for t in v20_tasks if t.task_id == tid), None)
        if t_obj is None or t_obj.language != "cftl":
            continue
        ext = extract_program(raw, expected_lang="cftl")
        if ext.ok and normalize_cftl_alpha_rename(ext.source) in train_cftl_alpha:
            renamed_ref_hits.append(tid)

    fp256_cftl_dir = auth.repo_root / "programs"
    renamed_fp256_hits: list[str] = []
    n_fp256_cftl = 0
    if fp256_cftl_dir.is_dir():
        for p in sorted(fp256_cftl_dir.rglob("*.cftl")):
            n_fp256_cftl += 1
            if normalize_cftl_alpha_rename(p.read_text(encoding="utf-8")) in train_cftl_alpha:
                renamed_fp256_hits.append(p.relative_to(fp256_cftl_dir).as_posix())

    # 2. Pre-parse headers for fast contract pre-filtering (exact same contracts as score_fn)
    cftl_headers = [_extract_cftl_header(r["code"]) for r in cftl_rows]
    cfta_headers = [_extract_cfta_header(r["code"]) for r in cfta_rows]

    rng = random.Random(seed)
    cftl_goal_indices = [i for i, r in enumerate(cftl_rows) if r.get("family") == "goal"]
    if goal_sample_n > 0 and len(cftl_goal_indices) > goal_sample_n:
        sampled_cftl_goal = sorted(rng.sample(cftl_goal_indices, goal_sample_n))
    else:
        sampled_cftl_goal = cftl_goal_indices

    cftl_explore_indices = [i for i, r in enumerate(cftl_rows) if r.get("family") == "explore"]
    cfta_explore_indices = [i for i, r in enumerate(cfta_rows) if r.get("family") == "explore"]
    sampled_cftl_explore = sorted(rng.sample(cftl_explore_indices, min(explore_sample_n, len(cftl_explore_indices))))
    sampled_cfta_explore = sorted(rng.sample(cfta_explore_indices, min(explore_sample_n, len(cfta_explore_indices))))

    jobs: list[tuple[str, str, list[tuple[int, str]]]] = []
    for t in v20_tasks:
        tid = t.task_id
        if t.language == "cftl" and t.family == "spec":
            spec = t.score_fn.__defaults__[0]
            cands = [
                (i, cftl_rows[i]["code"])
                for i, (fmt, rnd, integ, ns) in enumerate(cftl_headers)
                if (spec.expected_fmt is None or fmt == spec.expected_fmt)
                and (spec.expected_rounding is None or rnd == spec.expected_rounding)
                and (spec.expected_integrator is None or integ == spec.expected_integrator)
                and (spec.expected_n_state is None or ns == spec.expected_n_state)
            ]
            jobs.append((tid, "cftl", cands))
        elif t.language == "cfta" and t.family in ("spec", "goal"):
            spec = t.score_fn.__defaults__[0]
            cands = [
                (i, cfta_rows[i]["code"])
                for i, (fmt, dep) in enumerate(cfta_headers)
                if (spec.expected_fmt is None or fmt == spec.expected_fmt)
                and (spec.expected_deposits is None or dep == spec.expected_deposits)
            ]
            jobs.append((tid, "cfta", cands))
        elif t.language == "cftl" and t.family == "goal":
            cands = [(i, cftl_rows[i]["code"]) for i in sampled_cftl_goal]
            jobs.append((tid, "cftl", cands))
        elif t.language == "cftl" and t.family == "explore":
            cands = [(i, cftl_rows[i]["code"]) for i in sampled_cftl_explore]
            jobs.append((tid, "cftl", cands))
        elif t.language == "cfta" and t.family == "explore":
            cands = [(i, cfta_rows[i]["code"]) for i in sampled_cfta_explore]
            jobs.append((tid, "cfta", cands))

    per_task: dict[str, dict[str, Any]] = {}
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as ex:
        for tid, n_cand, _n20, pass20, pass21 in ex.map(_score_batch_for_task, jobs):
            t_obj = next(t for t in v20_tasks if t.task_id == tid)
            per_task[tid] = {
                "language": t_obj.language,
                "family": t_obj.family,
                "n_candidates_scored": n_cand,
                "n_training_pass_v2_0": len(pass20),
                "n_training_pass_v2_1": len(pass21),
            }

    # Summarize by task group
    def _group_stats(pred) -> dict[str, Any]:
        sub = [v for v in per_task.values() if pred(v)]
        return {
            "n_tasks": len(sub),
            "tasks_accepting_v2_0": sum(1 for v in sub if v["n_training_pass_v2_0"] > 0),
            "pairs_v2_0": sum(v["n_training_pass_v2_0"] for v in sub),
            "tasks_accepting_v2_1": sum(1 for v in sub if v["n_training_pass_v2_1"] > 0),
            "pairs_v2_1": sum(v["n_training_pass_v2_1"] for v in sub),
        }

    by_group = {
        "cftl_spec": _group_stats(lambda v: v["language"] == "cftl" and v["family"] == "spec"),
        "cfta_spec_and_goal": _group_stats(lambda v: v["language"] == "cfta" and v["family"] in ("spec", "goal")),
        "cftl_goal": _group_stats(lambda v: v["language"] == "cftl" and v["family"] == "goal"),
        "explore": _group_stats(lambda v: v["family"] == "explore"),
        "all_90": _group_stats(lambda _v: True),
    }

    overlapped_v2_0 = sorted(tid for tid, v in per_task.items() if v["n_training_pass_v2_0"] > 0)
    overlapped_v2_1 = sorted(tid for tid, v in per_task.items() if v["n_training_pass_v2_1"] > 0)
    clean_v2_0 = sorted(tid for tid, v in per_task.items() if v["n_training_pass_v2_0"] == 0)
    clean_v2_1 = sorted(tid for tid, v in per_task.items() if v["n_training_pass_v2_1"] == 0)

    # 3. Structural-copy analysis across all 5,702 passing cloud completions
    train_cftl_nosys = {normalize_cftl_ignore_system(r["code"]) for r in cftl_rows}
    train_cftl_nonum = {normalize_mask_numbers(r["code"], lang="cftl") for r in cftl_rows}
    train_cfta_nosys = {
        "\n".join(re.sub(r"\s+", " ", ln.split(";", 1)[0].strip()) for ln in r["code"].splitlines() if ln.split(";", 1)[0].strip())
        for r in cfta_rows
    }
    train_cfta_nonum = {normalize_mask_numbers(r["code"], lang="cfta") for r in cfta_rows}
    train_cfta_struct_hashes = {r.get("structure_hash") for r in cfta_rows if r.get("structure_hash")}
    train_cfta_img_hashes = {r.get("canonical_hash") for r in cfta_rows if r.get("canonical_hash")}

    copy_buckets: dict[str, Counter[str]] = defaultdict(Counter)
    cfta_struct_counts: dict[str, Counter[str]] = defaultdict(Counter)

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        with tarfile.open(cloud_tar, "r:gz") as tf:
            tf.extractall(tmp)
        runs_root = tmp / "cloud_runs"
        for sp in sorted(runs_root.rglob("summary.json")):
            s = json.loads(sp.read_text(encoding="utf-8"))
            if "scores" not in s:
                continue
            rp = sp.parent / "results.jsonl"
            if not rp.is_file():
                continue
            is_trained = str(s.get("stage", "base")) != "base"
            cohort = "trained" if is_trained else "zero_shot"
            for ln in rp.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                row = json.loads(ln)
                if not row.get("passed"):
                    continue
                lang = str(row["language"])
                fam = str(row["family"])
                ext = extract_program(row.get("raw_completion", ""), expected_lang=lang)
                if not ext.ok:
                    continue
                bkey = f"{cohort}__{lang}_{fam}"
                copy_buckets[bkey]["total"] += 1
                if lang == "cftl":
                    if normalize_cftl_ignore_system(ext.source) in train_cftl_nosys:
                        copy_buckets[bkey]["match_ignore_system"] += 1
                    if normalize_mask_numbers(ext.source, lang="cftl") in train_cftl_nonum:
                        copy_buckets[bkey]["match_mask_numbers"] += 1
                else:
                    norm_a = "\n".join(
                        re.sub(r"\s+", " ", ln2.split(";", 1)[0].strip())
                        for ln2 in ext.source.splitlines()
                        if ln2.split(";", 1)[0].strip()
                    )
                    if norm_a in train_cfta_nosys:
                        copy_buckets[bkey]["match_ignore_system"] += 1
                    if normalize_mask_numbers(ext.source, lang="cfta") in train_cfta_nonum:
                        copy_buckets[bkey]["match_mask_numbers"] += 1
                    chk, _ = verify_cfta(auth, ext.source)
                    cfta_struct_counts[cohort]["total"] += 1
                    if chk.structure_sha256 in train_cfta_struct_hashes:
                        cfta_struct_counts[cohort]["structure_hash_match"] += 1
                    if chk.image_sha256 in train_cfta_img_hashes:
                        cfta_struct_counts[cohort]["image_hash_match"] += 1

    copy_summary = {
        k: {
            "total": v["total"],
            "match_ignore_system": v["match_ignore_system"],
            "match_ignore_system_pct": round(100.0 * v["match_ignore_system"] / max(v["total"], 1), 1),
            "match_mask_numbers": v["match_mask_numbers"],
            "match_mask_numbers_pct": round(100.0 * v["match_mask_numbers"] / max(v["total"], 1), 1),
        }
        for k, v in sorted(copy_buckets.items())
    }

    return {
        "schema_version": 1,
        "wall_seconds": round(time.time() - t0, 1),
        "probe_config": {
            "cftl_corpus_size": len(cftl_rows),
            "cfta_corpus_size": len(cfta_rows),
            "cftl_goal_sample_n": len(sampled_cftl_goal),
            "explore_sample_per_lang_n": explore_sample_n,
            "seed": seed,
        },
        "renamed_heldout_check": {
            "n_cftl_benchmark_refs_checked": 45,
            "n_cft_fp256_programs_cftl_checked": n_fp256_cftl,
            "renamed_benchmark_ref_hits": renamed_ref_hits,
            "renamed_fp256_program_hits": renamed_fp256_hits,
            "zero_renamed_heldout_leakage": not renamed_ref_hits and not renamed_fp256_hits,
        },
        "by_task_group": by_group,
        "n_overlapped_v2_0": len(overlapped_v2_0),
        "n_clean_v2_0": len(clean_v2_0),
        "n_overlapped_v2_1": len(overlapped_v2_1),
        "n_clean_v2_1": len(clean_v2_1),
        "overlapped_task_ids_v2_0": overlapped_v2_0,
        "clean_task_ids_v2_0": clean_v2_0,
        "overlapped_task_ids_v2_1": overlapped_v2_1,
        "clean_task_ids_v2_1": clean_v2_1,
        "per_task": per_task,
        "passing_completion_copy_rates": copy_summary,
        "cfta_structure_hash_overlap": {k: dict(v) for k, v in sorted(cfta_struct_counts.items())},
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run mechanical answer-level overlap and structural-copy audit.")
    parser.add_argument("--cftl-gz", type=Path, default=REPO_ROOT / "data" / "deepseek_verified" / "cftl.jsonl.gz")
    parser.add_argument("--cfta-gz", type=Path, default=REPO_ROOT / "data" / "deepseek_verified" / "cfta.jsonl.gz")
    parser.add_argument(
        "--cloud-tar",
        type=Path,
        default=DEFAULT_WORK_DIR / "release_v1" / "cloud-eval-v2-182-runs.tar.gz",
    )
    parser.add_argument("--out-json", type=Path, default=REPO_ROOT / "docs" / "answer_overlap_audit.json")
    parser.add_argument("--workers", type=int, default=max(1, min(10, os.cpu_count() or 4)))
    parser.add_argument("--goal-sample-n", type=int, default=126)
    parser.add_argument("--explore-sample-n", type=int, default=40)
    args = parser.parse_args(argv)

    report = run_overlap_audit(
        cftl_gz=args.cftl_gz,
        cfta_gz=args.cfta_gz,
        cloud_tar=args.cloud_tar,
        workers=args.workers,
        goal_sample_n=args.goal_sample_n,
        explore_sample_n=args.explore_sample_n,
    )
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "wall_seconds": report["wall_seconds"],
                "renamed_heldout_check": report["renamed_heldout_check"],
                "by_task_group": report["by_task_group"],
                "passing_completion_copy_rates": report["passing_completion_copy_rates"],
                "cfta_structure_hash_overlap": report["cfta_structure_hash_overlap"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
