"""Deterministic rescoring of all archived runs under hardened benchmark_v2.1 (F-01 & F-02).

Reads the raw evaluation archives (182 H200 cloud v2 runs + 14 frontier runs + local v1 runs),
re-scores every row with `build_benchmark_v2_1()` + `score_completion_with_cap()`, and emits:
  - `docs/cloud_v2_1_results.json` (same schema as `docs/cloud_v2_results.json`, audited under v2.1)
  - `docs/frontier_v2_1_results.json` (frontier v2 baselines audited under v2.1)
  - `docs/v2_0_vs_v2_1_delta.json` (exact task-level & group-level comparison between frozen v2.0 and hardened v2.1)
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tarfile
import tempfile
import time
from typing import Any

from ..authority import DEFAULT_WORK_DIR, load_authority
from ..eval.cloud_helper import aggregate_eval_summaries, score_completion_with_cap
from .suite import build_benchmark
from .suite_v2 import load_heldout_hashes_v2
from .suite_v2_1 import build_benchmark_v2_1

REPO_ROOT = Path(__file__).resolve().parents[2]

_WORKER_AUTH: Any = None
_WORKER_TASKS: dict[str, Any] = {}
_WORKER_HELDOUT: frozenset[str] = frozenset()


def _init_worker() -> None:
    global _WORKER_AUTH, _WORKER_TASKS, _WORKER_HELDOUT
    _WORKER_AUTH = load_authority()
    _WORKER_TASKS = {t.task_id: t for t in build_benchmark_v2_1()}
    _WORKER_HELDOUT = load_heldout_hashes_v2()


def _score_job(
    job: tuple[str, str, str, int, int, str | None, bool],
) -> tuple[str, bool, float, str | None, str | None]:
    cache_key, tid, raw_completion, gen_tokens, max_new_tokens, finish_reason, use_cap = job
    task = _WORKER_TASKS[tid]
    if use_cap:
        v = score_completion_with_cap(
            task=task,
            auth=_WORKER_AUTH,
            raw_completion=raw_completion,
            heldout_hashes=_WORKER_HELDOUT,
            gen_tokens=gen_tokens,
            max_new_tokens=max_new_tokens,
            finish_reason=finish_reason,
        )
    else:
        v = task.score_fn(_WORKER_AUTH, raw_completion, _WORKER_HELDOUT)
    return (cache_key, bool(v.passed), float(v.reward), v.failure_code, v.failure_detail)


def _row_cache_key(
    tid: str,
    raw_completion: str,
    gen_tokens: int,
    max_new_tokens: int,
    finish_reason: str | None,
    use_cap: bool,
) -> str:
    h = hashlib.sha256(raw_completion.encode("utf-8")).hexdigest()[:24]
    return f"{tid}|{h}|{gen_tokens}|{max_new_tokens}|{finish_reason or ''}|{int(use_cap)}"


def _summarize_rows(records: list[dict[str, Any]], *, v1_ids: set[str]) -> dict[str, Any]:
    """Compute exact summary.json scores dict with canonical family:language cell keys."""
    def _agg(rows: list[dict[str, Any]]) -> dict[str, Any]:
        if not rows:
            return {"n": 0, "passed": 0, "pass_rate": 0.0, "mean_reward": 0.0}
        n = len(rows)
        passed = sum(1 for r in rows if r["passed"])
        mean_rew = sum(float(r["reward"]) for r in rows) / n
        return {
            "n": n,
            "passed": passed,
            "pass_rate": round(passed / n, 4),
            "mean_reward": round(mean_rew, 4),
        }

    by_family: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_language: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_slice: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_cell: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_subset: dict[str, list[dict[str, Any]]] = defaultdict(list)
    failure_codes: Counter[str] = Counter()

    for r in records:
        by_family[r["family"]].append(r)
        by_language[r["language"]].append(r)
        by_slice[r["slice_name"]].append(r)
        by_cell[f"{r['family']}:{r['language']}"].append(r)
        sub = r.get("subset") or ("v1" if r["task_id"] in v1_ids else "v2_new")
        by_subset[sub].append(r)
        if not r["passed"]:
            failure_codes[r.get("failure_code") or "unknown"] += 1

    out: dict[str, Any] = {
        "overall": _agg(records),
        "by_family": {k: _agg(by_family[k]) for k in ("spec", "goal", "explore")},
        "by_language": {k: _agg(by_language[k]) for k in ("cftl", "cfta")},
        "by_slice": {k: _agg(by_slice[k]) for k in ("shared", "cftl-native", "cfta-native")},
        "by_cell": {k: _agg(by_cell[k]) for k in sorted(by_cell)},
        "failure_codes": dict(sorted(failure_codes.items(), key=lambda kv: (-kv[1], kv[0]))),
    }
    if by_subset:
        out["by_subset"] = {k: _agg(by_subset[k]) for k in sorted(by_subset)}
    return out


HARDENED_ORACLE_TASKS: frozenset[str] = frozenset(
    {"cfta_goal_compensated_sum3", "v2_cfta_goal_compensated_lin3"}
)


def _rescore_cloud_archive(
    cloud_tar: Path,
    out_cloud_json: Path,
    *,
    workers: int,
) -> dict[str, Any]:
    """Rescore all 182 H200 benchmark_v2 runs under v2.1 and aggregate."""
    v1_ids = {t.task_id for t in build_benchmark()}

    per_task_flips: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"v2_0_passes": 0, "v2_1_passes": 0, "flipped_fail_codes": Counter()}
    )
    total_rows = 0
    total_v2_0_pass = 0
    total_v2_1_pass = 0

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        with tarfile.open(cloud_tar, "r:gz") as tf:
            tf.extractall(tmp)

        runs_root = tmp / "cloud_runs"
        summary_files = sorted(runs_root.rglob("summary.json"))

        # Pass 1: collect all unique passing rows to verify in parallel.
        loaded_runs: list[tuple[Path, Path, dict[str, Any], int, list[dict[str, Any]]]] = []
        unique_jobs: dict[str, tuple[str, str, str, int, int, str | None, bool]] = {}

        for sp in summary_files:
            run_dir = sp.parent
            rp = run_dir / "results.jsonl"
            if not rp.is_file():
                continue
            summary = json.loads(sp.read_text(encoding="utf-8"))
            max_tok = int(summary.get("gen_kwargs", {}).get("max_new_tokens", 8192))
            rows = [json.loads(line) for line in rp.read_text(encoding="utf-8").splitlines() if line.strip()]
            loaded_runs.append((sp, rp, summary, max_tok, rows))
            for row in rows:
                total_rows += 1
                tid = row["task_id"]
                if row.get("passed"):
                    total_v2_0_pass += 1
                    per_task_flips[tid]["v2_0_passes"] += 1
                # Rescore all v2.0 passes PLUS all rows (including v2.0 failures) on the two
                # lane-hardened cancellation tasks so v2.1 rewards are 100% pure non-hybrid (F-05).
                if row.get("passed") or tid in HARDENED_ORACLE_TASKS:
                    raw_comp = row.get("raw_completion", "")
                    gen_tok = int(row.get("gen_tokens", 0))
                    fr = row.get("finish_reason")
                    ck = _row_cache_key(tid, raw_comp, gen_tok, max_tok, fr, True)
                    if ck not in unique_jobs:
                        unique_jobs[ck] = (ck, tid, raw_comp, gen_tok, max_tok, fr, True)

        t0 = time.time()
        print(
            f"[rescore_v2_1] Cloud: {len(loaded_runs)} runs, {total_rows} rows, "
            f"{total_v2_0_pass} v2.0 passes ({len(unique_jobs)} unique completions) on {workers} workers...",
            flush=True,
        )
        verdicts: dict[str, tuple[bool, float, str | None, str | None]] = {}
        job_list = list(unique_jobs.values())
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as ex:
            for done_idx, (ck, passed, reward, fcode, fdetail) in enumerate(
                ex.map(_score_job, job_list, chunksize=8), start=1
            ):
                verdicts[ck] = (passed, reward, fcode, fdetail)
                if done_idx % 1000 == 0 or done_idx == len(job_list):
                    print(
                        f"   cloud scored {done_idx}/{len(job_list)} ({time.time() - t0:.1f}s)",
                        flush=True,
                    )

        # Pass 2: apply exact v2.1 verdicts and re-aggregate.
        for sp, rp, summary, max_tok, rows in loaded_runs:
            new_rows: list[dict[str, Any]] = []
            for row in rows:
                tid = row["task_id"]
                was_passed = bool(row.get("passed"))
                if was_passed or tid in HARDENED_ORACLE_TASKS:
                    ck = _row_cache_key(
                        tid,
                        row.get("raw_completion", ""),
                        int(row.get("gen_tokens", 0)),
                        max_tok,
                        row.get("finish_reason"),
                        True,
                    )
                    passed, reward, fcode, fdetail = verdicts[ck]
                    new_row = dict(row)
                    new_row["passed"] = passed
                    new_row["reward"] = reward
                    new_row["failure_code"] = fcode
                    new_row["failure_detail"] = fdetail
                    if passed:
                        total_v2_1_pass += 1
                        per_task_flips[tid]["v2_1_passes"] += 1
                    elif was_passed:
                        per_task_flips[tid]["flipped_fail_codes"][fcode or "unknown"] += 1
                    new_rows.append(new_row)
                else:
                    new_rows.append(row)

            rp.write_text(
                "\n".join(json.dumps(r) for r in new_rows) + "\n",
                encoding="utf-8",
            )
            summary["scores"] = _summarize_rows(new_rows, v1_ids=v1_ids)
            summary["benchmark_version"] = "v2.1"
            sp.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

        eval_summaries = sorted(
            p for p in runs_root.rglob("summary.json")
            if "scores" in json.loads(p.read_text(encoding="utf-8"))
        )
        agg = aggregate_eval_summaries(eval_summaries)
        agg["benchmark_version"] = "v2.1"
        out_cloud_json.parent.mkdir(parents=True, exist_ok=True)
        out_cloud_json.write_text(json.dumps(agg, indent=2) + "\n", encoding="utf-8")

    # Compare against committed docs/cloud_v2_results.json group-by-group
    orig_agg = json.loads((REPO_ROOT / "docs" / "cloud_v2_results.json").read_text(encoding="utf-8"))
    orig_map = {
        (g["phase"], g["model_key"], g["arm"], g["stage"], g["max_new_tokens"]): g
        for g in orig_agg["groups"]
    }
    group_deltas = []
    for g in agg["groups"]:
        key = (g["phase"], g["model_key"], g["arm"], g["stage"], g["max_new_tokens"])
        og = orig_map.get(key)
        if og is None:
            continue
        p0 = float(og["overall_pass_rate"]["mean"])
        p1 = float(g["overall_pass_rate"]["mean"])
        r0 = float(og["overall_mean_reward"]["mean"])
        r1 = float(g["overall_mean_reward"]["mean"])
        if abs(p1 - p0) > 1e-9 or abs(r1 - r0) > 1e-9:
            group_deltas.append(
                {
                    "phase": g["phase"],
                    "model_key": g["model_key"],
                    "arm": g["arm"],
                    "stage": g["stage"],
                    "max_new_tokens": g["max_new_tokens"],
                    "n_seeds": g["n_seeds"],
                    "v2_0_pass_rate": round(p0, 4),
                    "v2_1_pass_rate": round(p1, 4),
                    "delta_pp": round(100.0 * (p1 - p0), 2),
                    "v2_0_mean_reward": round(r0, 4),
                    "v2_1_mean_reward": round(r1, 4),
                }
            )

    task_flips_clean = {
        tid: {
            "v2_0_passes": d["v2_0_passes"],
            "v2_1_passes": d["v2_1_passes"],
            "flips": d["v2_0_passes"] - d["v2_1_passes"],
            "failure_codes": dict(d["flipped_fail_codes"]),
        }
        for tid, d in sorted(per_task_flips.items())
        if d["v2_0_passes"] != d["v2_1_passes"]
    }

    return {
        "total_rows": total_rows,
        "total_v2_0_passes": total_v2_0_pass,
        "total_v2_1_passes": total_v2_1_pass,
        "total_flips": total_v2_0_pass - total_v2_1_pass,
        "affected_tasks": task_flips_clean,
        "affected_groups_count": len(group_deltas),
        "group_deltas": group_deltas,
    }


def _rescore_frontier_archive(
    local_frontier_tar: Path,
    out_frontier_json: Path,
    *,
    workers: int,
) -> dict[str, Any]:
    """Rescore all 7 frontier v2 runs under v2.1 (both native and strict <=8,192)."""
    v1_ids = {t.task_id for t in build_benchmark()}

    orig_f2 = json.loads((REPO_ROOT / "docs" / "frontier_v2_results.json").read_text(encoding="utf-8"))
    orig_by_key = {m["model_key"]: m for m in orig_f2["models"]}

    dir_to_key = {
        "20261214-062004-gemini-4-neon-base-zeroshot-v2": "gemini-4-neon",
        "20261214-062004-gemini-flash-base-zeroshot-v2": "gemini-flash",
        "20261214-062004-gemini-pro-base-zeroshot-v2": "gemini-pro",
        "20261214-052205-deepseek-reasoner-base-tok65536-v2": "deepseek-reasoner",
        "20261214-052133-deepseek-chat-base-tok8192-v2": "deepseek-chat",
        "20261214-052137-qwen4-35b-a3b-base-tok16384-v2": "qwen4-35b-a3b",
        "20261214-062004-gemini-flash-lite-base-zeroshot-v2": "gemini-flash-lite",
    }

    per_task_flips: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"v2_0_passes": 0, "v2_1_passes": 0, "flipped_fail_codes": Counter()}
    )
    updated_models: list[dict[str, Any]] = []
    model_deltas: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        with tarfile.open(local_frontier_tar, "r:gz") as tf:
            tf.extractall(tmp)

        ef_root = tmp / "eval_frontier"
        loaded_models: list[tuple[str, list[dict[str, Any]]]] = []
        unique_jobs: dict[str, tuple[str, str, str, int, int, str | None, bool]] = {}

        for dname, mkey in dir_to_key.items():
            rp = ef_root / dname / "results.jsonl"
            if not rp.is_file():
                continue
            rows = [json.loads(ln) for ln in rp.read_text(encoding="utf-8").splitlines() if ln.strip()]
            loaded_models.append((mkey, rows))
            for row in rows:
                tid = row["task_id"]
                if row.get("passed"):
                    per_task_flips[tid]["v2_0_passes"] += 1
                if row.get("passed") or tid in HARDENED_ORACLE_TASKS:
                    raw_comp = row.get("raw_completion", "")
                    ck = _row_cache_key(tid, raw_comp, 0, 0, None, False)
                    if ck not in unique_jobs:
                        unique_jobs[ck] = (ck, tid, raw_comp, 0, 0, None, False)

        t0 = time.time()
        print(
            f"[rescore_v2_1] Frontier: {len(loaded_models)} models, {len(unique_jobs)} unique passing rows on {workers} workers...",
            flush=True,
        )
        verdicts: dict[str, tuple[bool, float, str | None, str | None]] = {}
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as ex:
            for ck, passed, reward, fcode, fdetail in ex.map(_score_job, list(unique_jobs.values()), chunksize=4):
                verdicts[ck] = (passed, reward, fcode, fdetail)
        print(f"   frontier scored in {time.time() - t0:.1f}s", flush=True)

        for mkey, rows in loaded_models:
            new_rows: list[dict[str, Any]] = []
            strict_rows: list[dict[str, Any]] = []

            for row in rows:
                tid = row["task_id"]
                was_passed = bool(row.get("passed"))
                if was_passed or tid in HARDENED_ORACLE_TASKS:
                    ck = _row_cache_key(tid, row.get("raw_completion", ""), 0, 0, None, False)
                    passed, reward, fcode, fdetail = verdicts[ck]
                    nr = dict(row)
                    nr["passed"] = passed
                    nr["reward"] = reward
                    nr["failure_code"] = fcode
                    nr["failure_detail"] = fdetail
                    if passed:
                        per_task_flips[tid]["v2_1_passes"] += 1
                    elif was_passed:
                        per_task_flips[tid]["flipped_fail_codes"][fcode or "unknown"] += 1
                else:
                    nr = dict(row)
                new_rows.append(nr)

                tok = int(
                    nr.get("output_tokens")
                    or (nr.get("usage") or {}).get("completion_tokens")
                    or nr.get("gen_tokens")
                    or 0
                )
                sr = dict(nr)
                if tok > 8192:
                    sr["passed"] = False
                    sr["reward"] = 0.0
                    sr["failure_code"] = "unclosed-think"
                strict_rows.append(sr)

            nat_scores = _summarize_rows(new_rows, v1_ids=v1_ids)
            str_scores = _summarize_rows(strict_rows, v1_ids=v1_ids)
            om = dict(orig_by_key[mkey])
            om["v2_0_native_passed"] = om["native_passed"]
            om["v2_0_strict_8k_passed"] = om["strict_8k_passed"]
            om["native_passed"] = nat_scores["overall"]["passed"]
            om["native_pass_rate"] = nat_scores["overall"]["pass_rate"]
            om["native_mean_reward"] = nat_scores["overall"]["mean_reward"]
            om["strict_8k_passed"] = str_scores["overall"]["passed"]
            om["strict_8k_pass_rate"] = str_scores["overall"]["pass_rate"]
            om["strict_8k_mean_reward"] = str_scores["overall"]["mean_reward"]
            om["scores_native"] = nat_scores
            updated_models.append(om)
            model_deltas.append(
                {
                    "model_key": mkey,
                    "display_name": om["display_name"],
                    "v2_0_native": om["v2_0_native_passed"],
                    "v2_1_native": om["native_passed"],
                    "native_flips": om["v2_0_native_passed"] - om["native_passed"],
                    "v2_0_strict_8k": om["v2_0_strict_8k_passed"],
                    "v2_1_strict_8k": om["strict_8k_passed"],
                    "strict_8k_flips": om["v2_0_strict_8k_passed"] - om["strict_8k_passed"],
                }
            )

    updated_models.sort(key=lambda m: (-m["native_passed"], -m["strict_8k_passed"]))
    out_payload = {
        "suite": "v2.1",
        "n_tasks": 90,
        "cft_fp256_commit": orig_f2["cft_fp256_commit"],
        "n_models": len(updated_models),
        "models": updated_models,
    }
    out_frontier_json.write_text(json.dumps(out_payload, indent=2) + "\n", encoding="utf-8")

    return {
        "models": model_deltas,
        "affected_tasks": {
            tid: {
                "v2_0_passes": d["v2_0_passes"],
                "v2_1_passes": d["v2_1_passes"],
                "flips": d["v2_0_passes"] - d["v2_1_passes"],
                "failure_codes": dict(d["flipped_fail_codes"]),
            }
            for tid, d in sorted(per_task_flips.items())
            if d["v2_0_passes"] != d["v2_1_passes"]
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Rescore all archived runs under hardened benchmark_v2.1.")
    parser.add_argument(
        "--release-dir",
        type=Path,
        default=DEFAULT_WORK_DIR / "release_v1",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "docs",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=max(1, min(10, os.cpu_count() or 4)),
    )
    args = parser.parse_args(argv)

    load_authority()
    cloud_tar = args.release_dir / "cloud-eval-v2-182-runs.tar.gz"
    local_tar = args.release_dir / "local-and-frontier-evals.tar.gz"

    cloud_delta = _rescore_cloud_archive(
        cloud_tar, args.out_dir / "cloud_v2_1_results.json", workers=args.workers
    )
    frontier_delta = _rescore_frontier_archive(
        local_tar, args.out_dir / "frontier_v2_1_results.json", workers=args.workers
    )

    delta_report = {
        "schema_version": 1,
        "comparison": "frozen benchmark_v2 (v2.0) vs hardened audited benchmark_v2.1 (F-01 + F-02)",
        "cloud_182_runs": cloud_delta,
        "frontier_7_models": frontier_delta,
    }
    out_delta = args.out_dir / "v2_0_vs_v2_1_delta.json"
    out_delta.write_text(json.dumps(delta_report, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "cloud_total_v2_0": cloud_delta["total_v2_0_passes"],
                "cloud_total_v2_1": cloud_delta["total_v2_1_passes"],
                "cloud_flips": cloud_delta["total_flips"],
                "cloud_affected_tasks": cloud_delta["affected_tasks"],
                "frontier_deltas": frontier_delta["models"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
