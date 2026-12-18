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
import random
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


def wilcoxon_signed_rank_test(xs: list[float], ys: list[float]) -> dict[str, Any]:
    """Two-sided Wilcoxon signed-rank test (zero-diff dropped, tie-corrected normal approx)."""
    assert len(xs) == len(ys)
    diffs = [y - x for x, y in zip(xs, ys) if abs(y - x) > 1e-12]
    n = len(diffs)
    if n == 0:
        return {"n_nonzero": 0, "w_stat": 0.0, "z_stat": 0.0, "p_value": 1.0}

    # Assign average ranks to absolute differences
    indexed = sorted(enumerate(diffs), key=lambda pair: abs(pair[1]))
    ranks = [0.0] * n
    tie_counts: list[int] = []
    i = 0
    while i < n:
        j = i + 1
        while j < n and abs(abs(indexed[j][1]) - abs(indexed[i][1])) <= 1e-12:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        for k in range(i, j):
            ranks[indexed[k][0]] = avg_rank
        if j - i > 1:
            tie_counts.append(j - i)
        i = j

    r_plus = sum(r for d, r in zip(diffs, ranks) if d > 0)
    r_minus = sum(r for d, r in zip(diffs, ranks) if d < 0)
    w_stat = min(r_plus, r_minus)
    mean_w = n * (n + 1) / 4.0
    var_w = n * (n + 1) * (2 * n + 1) / 24.0
    tie_corr = sum(t * (t * t - 1) for t in tie_counts) / 48.0
    var_w = max(0.0, var_w - tie_corr)
    if var_w <= 0.0:
        return {"n_nonzero": n, "w_stat": round(w_stat, 4), "z_stat": 0.0, "p_value": 1.0}
    z_stat = (w_stat - mean_w) / math.sqrt(var_w)
    p_val = math.erfc(abs(z_stat) / math.sqrt(2.0))
    return {
        "n_nonzero": n,
        "w_stat": round(w_stat, 4),
        "z_stat": round(z_stat, 4),
        "p_value": round(max(0.0, min(1.0, p_val)), 6),
    }


def bootstrap_mean_diff_ci(
    xs: list[float],
    ys: list[float],
    *,
    n_boot: int = 20000,
    seed: int = 2026,
    scale: float = 100.0,
) -> dict[str, Any]:
    """Deterministic paired percentile bootstrap 95% CI for mean(y - x) * scale."""
    assert len(xs) == len(ys) and len(xs) >= 2
    diffs = [scale * (y - x) for x, y in zip(xs, ys)]
    n = len(diffs)
    rng = random.Random(seed)
    boot_means = [
        sum(diffs[rng.randrange(n)] for _ in range(n)) / n
        for _ in range(n_boot)
    ]
    boot_means.sort()
    lo_idx = int(0.025 * n_boot)
    hi_idx = min(n_boot - 1, int(0.975 * n_boot))
    return {
        "n_units": n,
        "n_boot": n_boot,
        "seed": seed,
        "point_estimate": round(statistics.mean(diffs), 3),
        "ci95_low": round(boot_means[lo_idx], 3),
        "ci95_high": round(boot_means[hi_idx], 3),
    }


def _effective_size_from_ladder(
    score: float,
    ladder: list[tuple[float, float]],
) -> float | None:
    """Log-linear parameter-size interpolation along sorted (params_B, pass_rate) ladder."""
    pts = sorted(ladder, key=lambda pair: pair[0])
    for (p0, s0), (p1, s1) in zip(pts, pts[1:]):
        if s0 <= score <= s1 and s1 > s0:
            frac = (score - s0) / (s1 - s0)
            return round(p0 * ((p1 / p0) ** frac), 2)
    return None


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


def compute_stats_summary(
    cloud_tar: Path,
    *,
    overlap_json: Path | None = None,
) -> dict[str, Any]:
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

    # Helper accessors over 5-seed 8k eval runs
    all_task_ids = sorted(
        runs[("eval_multiseed", "qwen3-4b", "base", "base", 8192, 42)]["rows_by_task"].keys()
    )
    task_meta = {
        tid: {
            "family": str(runs[("eval_multiseed", "qwen3-4b", "base", "base", 8192, 42)]["rows_by_task"][tid]["family"]),
            "language": str(runs[("eval_multiseed", "qwen3-4b", "base", "base", 8192, 42)]["rows_by_task"][tid]["language"]),
        }
        for tid in all_task_ids
    }

    def _seed_pass_rates(model_key: str, arm: str, stage: str, tids: list[str] | None = None) -> list[float]:
        subset = tids if tids is not None else all_task_ids
        out_v: list[float] = []
        for sd in seeds_5:
            rows = runs[("eval_multiseed", model_key, arm, stage, 8192, sd)]["rows_by_task"]
            out_v.append(sum(1 for t in subset if rows[t]["passed"]) / len(subset))
        return out_v

    def _seed_mean_rewards(model_key: str, arm: str, stage: str, tids: list[str] | None = None) -> list[float]:
        subset = tids if tids is not None else all_task_ids
        out_v: list[float] = []
        for sd in seeds_5:
            rows = runs[("eval_multiseed", model_key, arm, stage, 8192, sd)]["rows_by_task"]
            out_v.append(sum(float(rows[t]["reward"]) for t in subset) / len(subset))
        return out_v

    def _task_mean_pass_rates(model_key: str, arm: str, stage: str, tids: list[str] | None = None) -> list[float]:
        subset = tids if tids is not None else all_task_ids
        return [
            sum(
                1
                for sd in seeds_5
                if runs[("eval_multiseed", model_key, arm, stage, 8192, sd)]["rows_by_task"][t]["passed"]
            )
            / len(seeds_5)
            for t in subset
        ]

    def _task_mean_rewards(model_key: str, arm: str, stage: str, tids: list[str] | None = None) -> list[float]:
        subset = tids if tids is not None else all_task_ids
        return [
            sum(
                float(runs[("eval_multiseed", model_key, arm, stage, 8192, sd)]["rows_by_task"][t]["reward"])
                for sd in seeds_5
            )
            / len(seeds_5)
            for t in subset
        ]

    # 2. Exact McNemar pass@5 tests across all 90 tasks (Round 1 F-04 + Round 3 F-03)
    def _pass5_vector(model_key: str, arm: str, stage: str) -> dict[str, bool]:
        by_t: dict[str, bool] = {}
        for sd in seeds_5:
            rows = runs[("eval_multiseed", model_key, arm, stage, 8192, sd)]["rows_by_task"]
            for tid, rec in rows.items():
                by_t[tid] = by_t.get(tid, False) or bool(rec["passed"])
        return by_t

    mcnemar_pairs = [
        ("qwen3-1.7b_combined_grpo_vs_qwen3-4b_base", ("qwen3-1.7b", "combined", "grpo"), ("qwen3-4b", "base", "base")),
        ("qwen3-1.7b_cftl-only_grpo_vs_qwen3-4b_base", ("qwen3-1.7b", "cftl-only", "grpo"), ("qwen3-4b", "base", "base")),
        ("qwen3-1.7b_combined_sft_vs_qwen3-4b_base", ("qwen3-1.7b", "combined", "sft"), ("qwen3-4b", "base", "base")),
        ("qwen3-4b_combined_sft_vs_qwen3-4b_base", ("qwen3-4b", "combined", "sft"), ("qwen3-4b", "base", "base")),
        ("qwen3-4b_combined_grpo_vs_qwen3-4b_combined_sft", ("qwen3-4b", "combined", "grpo"), ("qwen3-4b", "combined", "sft")),
        ("qwen3-4b_combined_grpo_v2_vs_qwen3-4b_combined_grpo", ("qwen3-4b", "combined", "grpo-v2"), ("qwen3-4b", "combined", "grpo")),
        ("qwen3-4b_combined_star_vs_qwen3-8b_base", ("qwen3-4b", "combined", "star"), ("qwen3-8b", "base", "base")),
        ("qwen3-4b_combined_grpo_vs_qwen3-8b_base", ("qwen3-4b", "combined", "grpo"), ("qwen3-8b", "base", "base")),
        ("qwen3-4b_combined_sft_vs_qwen3-8b_base", ("qwen3-4b", "combined", "sft"), ("qwen3-8b", "base", "base")),
        ("qwen3-4b_combined_grpo_v2_vs_qwen3-8b_base", ("qwen3-4b", "combined", "grpo-v2"), ("qwen3-8b", "base", "base")),
        ("qwen3-4b_combined_grpo_v2_vs_qwen3-14b_base", ("qwen3-4b", "combined", "grpo-v2"), ("qwen3-14b", "base", "base")),
        ("qwen3-4b_combined_star_vs_qwen3-14b_base", ("qwen3-4b", "combined", "star"), ("qwen3-14b", "base", "base")),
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

    # 3. Matched-seed 8k vs 16k comparisons (Round 1 F-10 + Round 3 F-03 seed paired t & byte identity)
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
        seed_rates_8k: list[float] = []
        seed_rates_16k: list[float] = []
        unclosed_8k: list[int] = []
        unclosed_16k: list[int] = []
        n_identical_raw = 0
        for sd in matched_seeds:
            r8 = runs[("eval_multiseed", mkey, arm, stage, 8192, sd)]
            r16 = runs[("eval_16k", mkey, arm, stage, 16384, sd)]
            seed_rates_8k.append(float(r8["summary"]["scores"]["overall"]["pass_rate"]))
            seed_rates_16k.append(float(r16["summary"]["scores"]["overall"]["pass_rate"]))
            unclosed_8k.append(int(r8["summary"]["scores"]["failure_codes"].get("unclosed-think", 0)))
            unclosed_16k.append(int(r16["summary"]["scores"]["failure_codes"].get("unclosed-think", 0)))
            for tid in sorted(set(r8["rows_by_task"]) & set(r16["rows_by_task"])):
                a_bits.append(bool(r8["rows_by_task"][tid]["passed"]))
                b_bits.append(bool(r16["rows_by_task"][tid]["passed"]))
                if r8["rows_by_task"][tid].get("raw_completion") == r16["rows_by_task"][tid].get("raw_completion"):
                    n_identical_raw += 1
        mc = exact_mcnemar_test(a_bits, b_bits)
        entry_16k: dict[str, Any] = {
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
            "seed_paired_t": paired_t_test(seed_rates_8k, seed_rates_16k) if len(matched_seeds) >= 2 else None,
            "identical_completion_pairs": n_identical_raw,
            "identical_completion_rate": round(n_identical_raw / max(len(a_bits), 1), 4),
            "unclosed_think_mean_8k": round(statistics.mean(unclosed_8k), 3),
            "unclosed_think_mean_16k": round(statistics.mean(unclosed_16k), 3),
            "mcnemar_detail": mc,
        }
        matched_8k_vs_16k.append(entry_16k)

    # 4. Headline scaling & task-level paired tests (Round 3 F-03 + F-01 family/strata tables)
    base8_seeds = _seed_pass_rates("qwen3-8b", "base", "base")
    base8_tasks = _task_mean_pass_rates("qwen3-8b", "base", "base")
    vs_8b_all4: dict[str, Any] = {}
    for st in ("star", "grpo", "sft", "grpo-v2"):
        s_vec = _seed_pass_rates("qwen3-4b", "combined", st)
        t_vec = _task_mean_pass_rates("qwen3-4b", "combined", st)
        t_pt = paired_t_test(base8_tasks, t_vec)
        vs_8b_all4[st] = {
            "pass_count": f"{int(round(sum(s_vec) * len(all_task_ids)))}/{len(seeds_5) * len(all_task_ids)}",
            "qwen3_8b_pass_count": f"{int(round(sum(base8_seeds) * len(all_task_ids)))}/{len(seeds_5) * len(all_task_ids)}",
            "seed_paired_t": paired_t_test(base8_seeds, s_vec),
            "seed_welch_t": welch_t_test(base8_seeds, s_vec),
            "seed_exact_sign_flip_p": exact_sign_flip_p(base8_seeds, s_vec),
            "task_level_paired_t": t_pt,
            "task_level_bonferroni_4_p": round(min(1.0, 4.0 * t_pt["p_value"]), 6),
            "task_level_wilcoxon": wilcoxon_signed_rank_test(base8_tasks, t_vec),
            "task_level_bootstrap_95ci_pp": bootstrap_mean_diff_ci(base8_tasks, t_vec, scale=100.0),
            "pass_at_5_mcnemar": mcnemar_pass5[f"qwen3-4b_combined_{st.replace('-', '_')}_vs_qwen3-8b_base"],
        }

    # STaR vs Qwen3-14B (pass@1 and mean_reward — fixes F-03 0.72 -> exact 0.761 paired t / 0.714 Welch)
    star_pass_seeds = _seed_pass_rates("qwen3-4b", "combined", "star")
    q14_pass_seeds = _seed_pass_rates("qwen3-14b", "base", "base")
    star_pass_tasks = _task_mean_pass_rates("qwen3-4b", "combined", "star")
    q14_pass_tasks = _task_mean_pass_rates("qwen3-14b", "base", "base")
    star_rew_seeds = _seed_mean_rewards("qwen3-4b", "combined", "star")
    q14_rew_seeds = _seed_mean_rewards("qwen3-14b", "base", "base")
    star_rew_tasks = _task_mean_rewards("qwen3-4b", "combined", "star")
    q14_rew_tasks = _task_mean_rewards("qwen3-14b", "base", "base")

    star_vs_14b = {
        "pass_rate": {
            "seed_paired_t": paired_t_test(q14_pass_seeds, star_pass_seeds),
            "seed_welch_t": welch_t_test(q14_pass_seeds, star_pass_seeds),
            "task_level_paired_t": paired_t_test(q14_pass_tasks, star_pass_tasks),
            "task_level_wilcoxon": wilcoxon_signed_rank_test(q14_pass_tasks, star_pass_tasks),
            "task_level_bootstrap_95ci_pp": bootstrap_mean_diff_ci(q14_pass_tasks, star_pass_tasks, scale=100.0),
        },
        "mean_reward": {
            "seed_paired_t": paired_t_test(q14_rew_seeds, star_rew_seeds),
            "seed_welch_t": welch_t_test(q14_rew_seeds, star_rew_seeds),
            "task_level_paired_t": paired_t_test(q14_rew_tasks, star_rew_tasks),
            "task_level_bootstrap_95ci": bootstrap_mean_diff_ci(q14_rew_tasks, star_rew_tasks, scale=1.0),
        },
    }

    # Per-family 8k pass counts and GRPO v2 vs 14B pass@5 breakdown (Round 3 F-01)
    cell_groups: list[tuple[str, list[str]]] = [
        ("cftl:spec", [t for t in all_task_ids if task_meta[t]["language"] == "cftl" and task_meta[t]["family"] == "spec"]),
        ("cfta:spec", [t for t in all_task_ids if task_meta[t]["language"] == "cfta" and task_meta[t]["family"] == "spec"]),
        ("cftl:goal", [t for t in all_task_ids if task_meta[t]["language"] == "cftl" and task_meta[t]["family"] == "goal"]),
        ("cfta:goal", [t for t in all_task_ids if task_meta[t]["language"] == "cfta" and task_meta[t]["family"] == "goal"]),
        ("cftl:explore", [t for t in all_task_ids if task_meta[t]["language"] == "cftl" and task_meta[t]["family"] == "explore"]),
        ("cfta:explore", [t for t in all_task_ids if task_meta[t]["language"] == "cfta" and task_meta[t]["family"] == "explore"]),
        ("all_spec_48", [t for t in all_task_ids if task_meta[t]["family"] == "spec"]),
        ("all_90", list(all_task_ids)),
    ]
    p5_grpo_v2 = _pass5_vector("qwen3-4b", "combined", "grpo-v2")
    p5_q14 = _pass5_vector("qwen3-14b", "base", "base")
    key_models_family = [
        ("qwen3-1.7b_base", ("qwen3-1.7b", "base", "base")),
        ("qwen3-1.7b_combined_grpo", ("qwen3-1.7b", "combined", "grpo")),
        ("qwen3-4b_base", ("qwen3-4b", "base", "base")),
        ("qwen3-8b_base", ("qwen3-8b", "base", "base")),
        ("qwen3-4b_combined_star", ("qwen3-4b", "combined", "star")),
        ("qwen3-4b_combined_grpo_v2", ("qwen3-4b", "combined", "grpo-v2")),
        ("qwen3-14b_base", ("qwen3-14b", "base", "base")),
        ("qwen3-32b_base", ("qwen3-32b", "base", "base")),
    ]
    per_family_8k: dict[str, Any] = {}
    for cname, tids in cell_groups:
        n_rows = len(tids) * len(seeds_5)
        counts_by_model: dict[str, Any] = {}
        for mlabel, mspec in key_models_family:
            s_vec = _seed_pass_rates(*mspec, tids=tids)
            passed_cnt = int(round(sum(s_vec) * len(tids)))
            counts_by_model[mlabel] = {
                "passed": passed_cnt,
                "total": n_rows,
                "pass_rate": round(passed_cnt / n_rows, 4),
            }
        mc_14b = exact_mcnemar_test([p5_grpo_v2[t] for t in tids], [p5_q14[t] for t in tids])
        per_family_8k[cname] = {
            "n_tasks": len(tids),
            "models": counts_by_model,
            "star_vs_8b_seed_paired_t": paired_t_test(
                _seed_pass_rates("qwen3-8b", "base", "base", tids=tids),
                _seed_pass_rates("qwen3-4b", "combined", "star", tids=tids),
            ),
            "star_vs_8b_task_paired_t": paired_t_test(
                _task_mean_pass_rates("qwen3-8b", "base", "base", tids=tids),
                _task_mean_pass_rates("qwen3-4b", "combined", "star", tids=tids),
            ),
            "grpo_v2_vs_14b_pass5": mc_14b,
        }

    # Stratified clean vs overlapped analysis (if docs/answer_overlap_audit.json is present)
    stratified_overlap: dict[str, Any] | None = None
    ov_path = overlap_json if overlap_json is not None else (REPO_ROOT / "docs" / "answer_overlap_audit.json")
    if ov_path.is_file():
        ov_data = json.loads(ov_path.read_text(encoding="utf-8"))
        overlapped_v20 = sorted(ov_data.get("overlapped_task_ids_v2_0", []))
        clean_v20 = sorted(t for t in all_task_ids if t not in set(overlapped_v20))
        strata_map = {
            "all_90": list(all_task_ids),
            "spec_48": [t for t in all_task_ids if task_meta[t]["family"] == "spec"],
            "clean_no_as_is_training_answer_v2_0": clean_v20,
            "overlapped_as_is_training_answer_v2_0": overlapped_v20,
        }
        stratified_overlap = {"source_overlap_audit": ov_path.name, "strata": {}}
        for sname, tids in strata_map.items():
            if not tids:
                continue
            ladder_specs = [
                (1.7, "qwen3-1.7b"),
                (4.0, "qwen3-4b"),
                (8.0, "qwen3-8b"),
                (14.0, "qwen3-14b"),
                (32.0, "qwen3-32b"),
            ]
            ladder_rates: dict[str, float] = {}
            ladder_pts: list[tuple[float, float]] = []
            for p_b, mk in ladder_specs:
                r = statistics.mean(_seed_pass_rates(mk, "base", "base", tids=tids))
                ladder_rates[mk] = round(r, 4)
                ladder_pts.append((p_b, r))
            star_s = _seed_pass_rates("qwen3-4b", "combined", "star", tids=tids)
            q8_s = _seed_pass_rates("qwen3-8b", "base", "base", tids=tids)
            q14_s = _seed_pass_rates("qwen3-14b", "base", "base", tids=tids)
            q4b_s = _seed_pass_rates("qwen3-4b", "base", "base", tids=tids)
            g17_s = _seed_pass_rates("qwen3-1.7b", "combined", "grpo", tids=tids)
            sft17_s = _seed_pass_rates("qwen3-1.7b", "combined", "sft", tids=tids)
            star_t = _task_mean_pass_rates("qwen3-4b", "combined", "star", tids=tids)
            q8_t = _task_mean_pass_rates("qwen3-8b", "base", "base", tids=tids)
            q14_t = _task_mean_pass_rates("qwen3-14b", "base", "base", tids=tids)
            star_rw_t = _task_mean_rewards("qwen3-4b", "combined", "star", tids=tids)
            q14_rw_t = _task_mean_rewards("qwen3-14b", "base", "base", tids=tids)
            star_mean = statistics.mean(star_s)
            eff_b = _effective_size_from_ladder(star_mean, ladder_pts)
            n_tot = len(tids) * len(seeds_5)
            stratified_overlap["strata"][sname] = {
                "n_tasks": len(tids),
                "zero_shot_ladder": ladder_rates,
                "qwen3_4b_combined_star_pass_rate": round(star_mean, 4),
                "qwen3_4b_combined_star_effective_params_b": eff_b,
                "qwen3_4b_combined_star_compression_x": round(eff_b / 4.0, 2) if eff_b is not None else None,
                "star_vs_8b_seed_paired_t": paired_t_test(q8_s, star_s),
                "star_vs_8b_task_paired_t": paired_t_test(q8_t, star_t),
                "star_vs_14b_task_paired_t": paired_t_test(q14_t, star_t),
                "star_vs_14b_reward_task_paired_t": paired_t_test(q14_rw_t, star_rw_t),
                "grpo_v2_vs_14b_pass5": exact_mcnemar_test(
                    [p5_grpo_v2[t] for t in tids], [p5_q14[t] for t in tids]
                ),
                "qwen3_1.7b_combined_grpo_pass_rate": round(statistics.mean(g17_s), 4),
                "qwen3_1.7b_combined_sft_pass_rate": round(statistics.mean(sft17_s), 4),
                "star_extra_passes_over_4b_base": int(round((star_mean - statistics.mean(q4b_s)) * n_tot)),
            }

    # 5. Phase 3 multi-seed training replication SFT -> GRPO paired analysis (F-10)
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

    # 6. Exact unrounded group means directly from raw results.jsonl (Round 3 F-11b: avoids double rounding)
    by_group_rows: dict[tuple[str, str, str, str, int], list[dict[str, Any]]] = defaultdict(list)
    for (phase, mkey, arm, stage, max_tok, _seed), rdata in sorted(runs.items()):
        by_group_rows[(phase, mkey, arm, stage, max_tok)].extend(rdata["rows_by_task"].values())

    unrounded_group_means: dict[str, dict[str, Any]] = {}
    for (phase, mkey, arm, stage, max_tok), grows in sorted(by_group_rows.items()):
        n_rows = len(grows)
        n_pass = sum(1 for r in grows if r["passed"])
        mean_rew = sum(float(r["reward"]) for r in grows) / max(n_rows, 1)
        gkey = f"{phase}|{mkey}|{arm}|{stage}|{max_tok}"
        unrounded_group_means[gkey] = {
            "n_rows": n_rows,
            "passed": n_pass,
            "pass_rate": round(n_pass / max(n_rows, 1), 6),
            "mean_reward": round(mean_rew, 6),
        }

    out_summary: dict[str, Any] = {
        "schema_version": 2,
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
        "headline_comparisons": {
            "note": (
                "STaR is the highest-scoring of four Qwen3-4B combined post-training checkpoints "
                "(STaR, GRPO v1, SFT, GRPO v2) evaluated on benchmark_v2; all four are reported "
                "below with task-level (n=90) paired t, Wilcoxon, bootstrap 95% CI, and Bonferroni-4 "
                "multiplicity adjustment alongside 5-seed summary tests (Round 3 F-03)."
            ),
            "best_4b_combined_checkpoint": "star",
            "n_4b_combined_checkpoints": 4,
            "four_4b_combined_vs_qwen3_8b_8k": vs_8b_all4,
            "qwen3_4b_combined_star_vs_qwen3_14b_8k": star_vs_14b,
            "per_family_8k": per_family_8k,
        },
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
        "unrounded_group_means": unrounded_group_means,
    }
    if stratified_overlap is not None:
        out_summary["stratified_clean_vs_overlapped"] = stratified_overlap
    return out_summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compute exact statistical tests from archived cloud eval runs.")
    parser.add_argument(
        "--cloud-tar",
        type=Path,
        default=DEFAULT_WORK_DIR / "release_v1" / "cloud-eval-v2-182-runs.tar.gz",
    )
    parser.add_argument(
        "--overlap-json",
        type=Path,
        default=None,
        help="Optional path to docs/answer_overlap_audit.json for clean vs overlapped strata.",
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=REPO_ROOT / "docs" / "stats_summary.json",
    )
    args = parser.parse_args(argv)
    summary = compute_stats_summary(args.cloud_tar, overlap_json=args.overlap_json)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote exact statistical summary ({summary['n_raw_runs_loaded']} runs) -> {args.out_json}")
    print(
        f"  4B combined 8k pairwise: min unadjusted paired t p = {summary['qwen3_4b_combined_8k_pairwise']['min_unadjusted_paired_t_p']}, "
        f"min Holm-adjusted p = {summary['qwen3_4b_combined_8k_pairwise']['min_holm_adjusted_paired_t_p']}"
    )
    star_vs_8b = summary["headline_comparisons"]["four_4b_combined_vs_qwen3_8b_8k"]["star"]
    print(
        f"  4B STaR vs 8B: seed paired t p = {star_vs_8b['seed_paired_t']['p_value']}, "
        f"task-level paired t p = {star_vs_8b['task_level_paired_t']['p_value']} "
        f"(Bonf-4 = {star_vs_8b['task_level_bonferroni_4_p']}, Wilcoxon p = {star_vs_8b['task_level_wilcoxon']['p_value']})"
    )
    print(
        f"  1.7B combined GRPO vs 4B base pass@5 McNemar p = "
        f"{summary['mcnemar_pass_at_5']['qwen3-1.7b_combined_grpo_vs_qwen3-4b_base']['exact_mcnemar_p']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
