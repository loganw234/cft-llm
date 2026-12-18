"""Exact zero-dependency statistical analysis for cft-llm benchmark evaluations (F-04, F-10).

Recomputes every hypothesis test cited in documentation directly from raw archived
`results.jsonl` and `summary.json` files (never from rounded summary prose):
  1. Paired Student's t-test, Welch's two-sample t-test, exact two-sided sign-flip
     permutation test, and Holm-Bonferroni multiplicity adjustment across all 6 pairs
     of 4B combined post-training stages (SFT, STaR, GRPO v1, GRPO v2).
  2. Exact two-sided McNemar binomial tests on task-level pass@5 (90 paired tasks)
     and matched-seed 8k vs 16k comparisons (exact seed intersection, e.g. seeds 42..44
     for Qwen3-4B base = 270 paired task evaluations).
  3. Phase 3 multi-seed training replication paired SFT -> GRPO analysis (pooled
     across all 12 arm-seed pairs plus per-arm breakdowns).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import itertools
import json
import math
from pathlib import Path
import statistics
import tarfile
import tempfile
from typing import Any

from ..authority import DEFAULT_WORK_DIR

REPO_ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# Pure-Python exact special functions (zero scipy dependency)
# ---------------------------------------------------------------------------


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction evaluation for regularized incomplete beta (Lentz)."""
    max_iter = 200
    eps = 3.0e-12
    fpmin = 1.0e-30
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _betainc(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def student_t_two_sided_p(t_stat: float, df: float) -> float:
    """Exact two-sided p-value for Student's t distribution with `df` degrees of freedom."""
    if df <= 0.0:
        return 1.0
    if not math.isfinite(t_stat):
        return 0.0
    if t_stat == 0.0:
        return 1.0
    x = df / (df + t_stat * t_stat)
    return max(0.0, min(1.0, _betainc(0.5 * df, 0.5, x)))


def paired_t_test(xs: list[float], ys: list[float]) -> dict[str, Any]:
    """Paired two-sided t-test on matched vectors `(xs, ys)` (delta = y - x)."""
    assert len(xs) == len(ys) and len(xs) >= 2
    diffs = [y - x for x, y in zip(xs, ys)]
    n = len(diffs)
    mean_d = statistics.mean(diffs)
    sd_d = statistics.stdev(diffs)
    se_d = sd_d / math.sqrt(n)
    if se_d == 0.0:
        t_stat = 0.0 if mean_d == 0.0 else math.copysign(math.inf, mean_d)
        p_val = 1.0 if mean_d == 0.0 else 0.0
    else:
        t_stat = mean_d / se_d
        p_val = student_t_two_sided_p(t_stat, n - 1)
    return {
        "n": n,
        "df": n - 1,
        "mean_x": round(statistics.mean(xs), 6),
        "mean_y": round(statistics.mean(ys), 6),
        "mean_diff_y_minus_x": round(mean_d, 6),
        "mean_diff_pp": round(100.0 * mean_d, 3),
        "sd_diff": round(sd_d, 6),
        "t_stat": round(t_stat, 4) if math.isfinite(t_stat) else None,
        "p_value": round(p_val, 6),
    }


def welch_t_test(xs: list[float], ys: list[float]) -> dict[str, Any]:
    """Unpaired two-sided Welch t-test (delta = y - x)."""
    assert len(xs) >= 2 and len(ys) >= 2
    mx, my = statistics.mean(xs), statistics.mean(ys)
    vx, vy = statistics.variance(xs), statistics.variance(ys)
    nx, ny = len(xs), len(ys)
    se2 = vx / nx + vy / ny
    if se2 == 0.0:
        t_stat = 0.0 if my == mx else math.copysign(math.inf, my - mx)
        p_val = 1.0 if my == mx else 0.0
        df = float(nx + ny - 2)
    else:
        t_stat = (my - mx) / math.sqrt(se2)
        num = se2 * se2
        den = (vx / nx) ** 2 / (nx - 1) + (vy / ny) ** 2 / (ny - 1)
        df = num / den
        p_val = student_t_two_sided_p(t_stat, df)
    return {
        "df": round(df, 4),
        "t_stat": round(t_stat, 4) if math.isfinite(t_stat) else None,
        "p_value": round(p_val, 6),
    }


def exact_sign_flip_p(xs: list[float], ys: list[float]) -> float:
    """Exact two-sided paired sign-flip permutation p-value over all 2^n sign flips."""
    diffs = [y - x for x, y in zip(xs, ys)]
    n = len(diffs)
    if n == 0 or n > 20:
        raise ValueError(f"exact_sign_flip_p expects 1 <= n <= 20, got {n}")
    obs = abs(sum(diffs))
    ge = 0
    total = 1 << n
    for signs in itertools.product((-1.0, 1.0), repeat=n):
        val = abs(sum(s * d for s, d in zip(signs, diffs)))
        if val >= obs - 1e-12:
            ge += 1
    return round(ge / total, 6)


def exact_mcnemar_test(a_pass: list[bool], b_pass: list[bool]) -> dict[str, Any]:
    """Exact two-sided McNemar binomial test on paired binary outcomes."""
    assert len(a_pass) == len(b_pass)
    n = len(a_pass)
    both = sum(1 for a, b in zip(a_pass, b_pass) if a and b)
    a_only = sum(1 for a, b in zip(a_pass, b_pass) if a and not b)
    b_only = sum(1 for a, b in zip(a_pass, b_pass) if not a and b)
    neither = n - both - a_only - b_only
    disc = a_only + b_only
    if disc == 0:
        p_val = 1.0
    else:
        k = min(a_only, b_only)
        tail = sum(math.comb(disc, i) for i in range(0, k + 1)) / float(1 << disc)
        p_val = min(1.0, 2.0 * tail)
    return {
        "n_pairs": n,
        "a_passed": both + a_only,
        "b_passed": both + b_only,
        "a_rate": round((both + a_only) / max(n, 1), 6),
        "b_rate": round((both + b_only) / max(n, 1), 6),
        "both_pass": both,
        "a_only_pass": a_only,
        "b_only_pass": b_only,
        "neither_pass": neither,
        "discordant": disc,
        "exact_mcnemar_p": round(p_val, 6),
    }


def holm_bonferroni(p_values: list[float]) -> list[float]:
    """Holm-Bonferroni step-down family-wise adjusted p-values (preserving input order)."""
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        cand = (m - rank) * p_values[idx]
        running_max = max(running_max, cand)
        adjusted[idx] = round(min(1.0, running_max), 6)
    return adjusted


# ---------------------------------------------------------------------------
# Run loader & report generator
# ---------------------------------------------------------------------------


def _load_runs_from_cloud_tar(
    cloud_tar: Path,
) -> dict[tuple[str, str, str, str, int, int], dict[str, Any]]:
    """Load all 182 raw runs keyed by (phase, model_key, arm, stage, max_new_tokens, seed)."""
    out: dict[tuple[str, str, str, str, int, int], dict[str, Any]] = {}
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        with tarfile.open(cloud_tar, "r:gz") as tf:
            tf.extractall(tmp)
        runs_root = tmp / "cloud_runs"
        for sp in sorted(runs_root.rglob("summary.json")):
            s = json.loads(sp.read_text(encoding="utf-8"))
            if "scores" not in s or "overall" not in s["scores"]:
                continue
            rp = sp.parent / "results.jsonl"
            if not rp.is_file():
                continue
            phase = "eval"
            for part in sp.parts:
                if part in ("eval_multiseed", "eval_16k", "train_multiseed"):
                    phase = part
                    break
            key = (
                phase,
                str(s["model_key"]),
                str(s["arm"]),
                str(s["stage"]),
                int(s.get("gen_kwargs", {}).get("max_new_tokens", 8192)),
                int(s.get("seed", 0)),
            )
            rows = [json.loads(ln) for ln in rp.read_text(encoding="utf-8").splitlines() if ln.strip()]
            out[key] = {
                "summary": s,
                "rows_by_task": {str(r["task_id"]): r for r in rows},
            }
    return out


def compute_stats_summary(cloud_tar: Path) -> dict[str, Any]:
    """Compute full exact statistical summary from the raw 182-run cloud archive."""
    runs = _load_runs_from_cloud_tar(cloud_tar)

    # 1. All 6 pairwise comparisons on Qwen3-4B combined 8k pass@1 across seeds 42..46 (F-04)
    seeds_5 = [42, 43, 44, 45, 46]
    stages_4b = ("sft", "star", "grpo", "grpo-v2")
    stage_vecs: dict[str, list[float]] = {}
    for st in stages_4b:
        stage_vecs[st] = [
            float(runs[("eval_multiseed", "qwen3-4b", "combined", st, 8192, sd)]["summary"]["scores"]["overall"]["pass_rate"])
            for sd in seeds_5
        ]

    pairwise_4b: list[dict[str, Any]] = []
    for st_a, st_b in itertools.combinations(stages_4b, 2):
        va, vb = stage_vecs[st_a], stage_vecs[st_b]
        pt = paired_t_test(va, vb)
        wt = welch_t_test(va, vb)
        sf = exact_sign_flip_p(va, vb)
        pairwise_4b.append(
            {
                "stage_a": st_a,
                "stage_b": st_b,
                "seeds": seeds_5,
                "rates_a": va,
                "rates_b": vb,
                "paired_t": pt,
                "welch_t": wt,
                "exact_sign_flip_p": sf,
            }
        )
    holm_paired = holm_bonferroni([p["paired_t"]["p_value"] for p in pairwise_4b])
    holm_welch = holm_bonferroni([p["welch_t"]["p_value"] for p in pairwise_4b])
    holm_sf = holm_bonferroni([p["exact_sign_flip_p"] for p in pairwise_4b])
    for row, hp, hw, hsf in zip(pairwise_4b, holm_paired, holm_welch, holm_sf):
        row["holm_adjusted_paired_t_p"] = hp
        row["holm_adjusted_welch_t_p"] = hw
        row["holm_adjusted_sign_flip_p"] = hsf

    # 2. Exact McNemar pass@5 tests across all 90 tasks (F-04)
    def _pass5_vector(model_key: str, arm: str, stage: str) -> dict[str, bool]:
        by_t: dict[str, bool] = {}
        for sd in seeds_5:
            rows = runs[("eval_multiseed", model_key, arm, stage, 8192, sd)]["rows_by_task"]
            for tid, rec in rows.items():
                by_t[tid] = by_t.get(tid, False) or bool(rec["passed"])
        return by_t

    mcnemar_pairs = [
        ("qwen3-1.7b_combined_grpo_vs_qwen3-4b_base", ("qwen3-1.7b", "combined", "grpo"), ("qwen3-4b", "base", "base")),
        ("qwen3-1.7b_combined_sft_vs_qwen3-4b_base", ("qwen3-1.7b", "combined", "sft"), ("qwen3-4b", "base", "base")),
        ("qwen3-4b_combined_sft_vs_qwen3-4b_base", ("qwen3-4b", "combined", "sft"), ("qwen3-4b", "base", "base")),
        ("qwen3-4b_combined_grpo_vs_qwen3-4b_combined_sft", ("qwen3-4b", "combined", "grpo"), ("qwen3-4b", "combined", "sft")),
        ("qwen3-4b_combined_grpo_v2_vs_qwen3-4b_combined_grpo", ("qwen3-4b", "combined", "grpo-v2"), ("qwen3-4b", "combined", "grpo")),
    ]
    mcnemar_pass5: dict[str, Any] = {}
    for label, a_spec, b_spec in mcnemar_pairs:
        va_map = _pass5_vector(*a_spec)
        vb_map = _pass5_vector(*b_spec)
        tids = sorted(set(va_map) & set(vb_map))
        res = exact_mcnemar_test([va_map[t] for t in tids], [vb_map[t] for t in tids])
        res["model_a"] = "/".join(a_spec)
        res["model_b"] = "/".join(b_spec)
        mcnemar_pass5[label] = res

    # 3. Matched-seed 8k vs 16k comparisons (F-10)
    by_ckpt_16k: dict[tuple[str, str, str], list[int]] = defaultdict(list)
    for (phase, mkey, arm, stage, max_tok, seed) in runs:
        if phase == "eval_16k" and max_tok == 16384:
            by_ckpt_16k[(mkey, arm, stage)].append(seed)

    matched_8k_vs_16k: list[dict[str, Any]] = []
    for (mkey, arm, stage), seeds_16 in sorted(by_ckpt_16k.items()):
        matched_seeds = sorted(
            sd for sd in seeds_16 if ("eval_multiseed", mkey, arm, stage, 8192, sd) in runs
        )
        if not matched_seeds:
            continue
        a_bits: list[bool] = []
        b_bits: list[bool] = []
        unclosed_8k: list[int] = []
        unclosed_16k: list[int] = []
        for sd in matched_seeds:
            r8 = runs[("eval_multiseed", mkey, arm, stage, 8192, sd)]
            r16 = runs[("eval_16k", mkey, arm, stage, 16384, sd)]
            unclosed_8k.append(int(r8["summary"]["scores"]["failure_codes"].get("unclosed-think", 0)))
            unclosed_16k.append(int(r16["summary"]["scores"]["failure_codes"].get("unclosed-think", 0)))
            for tid in sorted(set(r8["rows_by_task"]) & set(r16["rows_by_task"])):
                a_bits.append(bool(r8["rows_by_task"][tid]["passed"]))
                b_bits.append(bool(r16["rows_by_task"][tid]["passed"]))
        mc = exact_mcnemar_test(a_bits, b_bits)
        matched_8k_vs_16k.append(
            {
                "model_key": mkey,
                "arm": arm,
                "stage": stage,
                "matched_seeds": matched_seeds,
                "n_matched_seeds": len(matched_seeds),
                "pass_8k_of_total": f"{mc['a_passed']}/{mc['n_pairs']}",
                "pass_16k_of_total": f"{mc['b_passed']}/{mc['n_pairs']}",
                "rate_8k": mc["a_rate"],
                "rate_16k": mc["b_rate"],
                "delta_pp": round(100.0 * (mc["b_rate"] - mc["a_rate"]), 3),
                "exact_mcnemar_p": mc["exact_mcnemar_p"],
                "unclosed_think_mean_8k": round(statistics.mean(unclosed_8k), 3),
                "unclosed_think_mean_16k": round(statistics.mean(unclosed_16k), 3),
                "mcnemar_detail": mc,
            }
        )

    # 4. Phase 3 multi-seed training replication SFT -> GRPO paired analysis (F-10)
    train_seeds = [101, 202, 303]
    p3_arms = [
        ("qwen3-4b", "combined", "grpo-v2"),
        ("qwen3-4b", "cftl-only", "grpo"),
        ("qwen3-1.7b", "combined", "grpo-v2"),
        ("qwen3-1.7b", "cfta-only", "grpo"),
    ]
    pooled_sft: list[float] = []
    pooled_grpo: list[float] = []
    pooled_4b_sft_rew: list[float] = []
    pooled_4b_grpo_rew: list[float] = []
    pooled_4b_sft_pass: list[float] = []
    pooled_4b_grpo_pass: list[float] = []
    p3_per_arm: list[dict[str, Any]] = []
    for mkey, arm, gstage in p3_arms:
        s_vec = []
        g_vec = []
        s_rew_vec = []
        g_rew_vec = []
        seed_rows = []
        for sd in train_seeds:
            s_ov = runs[("train_multiseed", mkey, arm, "sft", 8192, sd)]["summary"]["scores"]["overall"]
            g_ov = runs[("train_multiseed", mkey, arm, gstage, 8192, sd)]["summary"]["scores"]["overall"]
            rs = float(s_ov["pass_rate"])
            rg = float(g_ov["pass_rate"])
            rws = float(s_ov["mean_reward"])
            rwg = float(g_ov["mean_reward"])
            s_vec.append(rs)
            g_vec.append(rg)
            s_rew_vec.append(rws)
            g_rew_vec.append(rwg)
            pooled_sft.append(rs)
            pooled_grpo.append(rg)
            if mkey == "qwen3-4b":
                pooled_4b_sft_pass.append(rs)
                pooled_4b_grpo_pass.append(rg)
                pooled_4b_sft_rew.append(rws)
                pooled_4b_grpo_rew.append(rwg)
            seed_rows.append(
                {
                    "seed": sd,
                    "sft_pass_rate": rs,
                    f"{gstage}_pass_rate": rg,
                    "delta_pass_pp": round(100.0 * (rg - rs), 2),
                    "sft_mean_reward": rws,
                    f"{gstage}_mean_reward": rwg,
                    "delta_reward": round(rwg - rws, 4),
                }
            )
        p3_per_arm.append(
            {
                "model_key": mkey,
                "arm": arm,
                "grpo_stage": gstage,
                "per_seed": seed_rows,
                "pass_rate_paired_t": paired_t_test(s_vec, g_vec),
                "pass_rate_exact_sign_flip_p": exact_sign_flip_p(s_vec, g_vec),
                "mean_reward_paired_t": paired_t_test(s_rew_vec, g_rew_vec),
                "mean_reward_exact_sign_flip_p": exact_sign_flip_p(s_rew_vec, g_rew_vec),
            }
        )

    return {
        "schema_version": 1,
        "source_archive": cloud_tar.name,
        "n_raw_runs_loaded": len(runs),
        "qwen3_4b_combined_8k_pairwise": {
            "seeds": seeds_5,
            "per_stage_vectors": stage_vecs,
            "min_unadjusted_paired_t_p": min(p["paired_t"]["p_value"] for p in pairwise_4b),
            "min_holm_adjusted_paired_t_p": min(p["holm_adjusted_paired_t_p"] for p in pairwise_4b),
            "any_unadjusted_p_lt_0_05": any(p["paired_t"]["p_value"] < 0.05 for p in pairwise_4b),
            "pairs": pairwise_4b,
        },
        "mcnemar_pass_at_5": mcnemar_pass5,
        "matched_seed_8k_vs_16k": matched_8k_vs_16k,
        "phase3_train_multiseed_sft_vs_grpo": {
            "n_pairs_pooled_all_4_arms": len(pooled_sft),
            "pooled_all_pass_rate_paired_t": paired_t_test(pooled_sft, pooled_grpo),
            "pooled_all_pass_rate_exact_sign_flip_p": exact_sign_flip_p(pooled_sft, pooled_grpo),
            "pooled_4b_n_pairs": len(pooled_4b_sft_pass),
            "pooled_4b_pass_rate_paired_t": paired_t_test(pooled_4b_sft_pass, pooled_4b_grpo_pass),
            "pooled_4b_pass_rate_exact_sign_flip_p": exact_sign_flip_p(pooled_4b_sft_pass, pooled_4b_grpo_pass),
            "pooled_4b_mean_reward_paired_t": paired_t_test(pooled_4b_sft_rew, pooled_4b_grpo_rew),
            "pooled_4b_mean_reward_exact_sign_flip_p": exact_sign_flip_p(pooled_4b_sft_rew, pooled_4b_grpo_rew),
            "per_arm": p3_per_arm,
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compute exact statistical tests from archived cloud eval runs.")
    parser.add_argument(
        "--cloud-tar",
        type=Path,
        default=DEFAULT_WORK_DIR / "release_v1" / "cloud-eval-v2-182-runs.tar.gz",
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=REPO_ROOT / "docs" / "stats_summary.json",
    )
    args = parser.parse_args(argv)
    summary = compute_stats_summary(args.cloud_tar)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote exact statistical summary ({summary['n_raw_runs_loaded']} runs) -> {args.out_json}")
    print(
        f"  4B combined 8k pairwise: min unadjusted paired t p = {summary['qwen3_4b_combined_8k_pairwise']['min_unadjusted_paired_t_p']}, "
        f"min Holm-adjusted p = {summary['qwen3_4b_combined_8k_pairwise']['min_holm_adjusted_paired_t_p']}"
    )
    print(
        f"  1.7B combined GRPO vs 4B base pass@5 McNemar p = "
        f"{summary['mcnemar_pass_at_5']['qwen3-1.7b_combined_grpo_vs_qwen3-4b_base']['exact_mcnemar_p']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
