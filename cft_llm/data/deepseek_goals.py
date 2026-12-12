"""Generate mechanically verified `goal`-family .cftl and .cfta datasets via DeepSeek.

Every .cftl goal example is verified by our mechanical goal scorers
(`precision-divergence`, `rounding-divergence`, `positive-lyapunov`) and
checked against `heldout_hashes.json`.

Every .cfta goal example is verified against an independent `mpmath` oracle,
strict instruction budget (`insn_count <= max_insns`), forbidden IEEE-754 flags
(`invalid`, `divzero`, `overflow`), and `heldout_hashes.json` — and carries
exact `grpo_oracle` probe metadata for Verifiable RL.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from fractions import Fraction
import json
import os
from pathlib import Path
import random
import sys
import time
from typing import Any

import mpmath

from ..authority import load_authority
from ..benchmark import load_heldout_hashes
from ..prompts import system_prompt_for
from ..verify import (
    CftaSpecTask,
    extract_program,
    score_cfta_spec,
    score_cftl_goal_positive_lyapunov,
    score_cftl_goal_precision_divergence,
    score_cftl_goal_rounding_divergence,
    verify_cfta,
)


def _pick_frac(rng: random.Random, num_lo: int, num_hi: int, denoms: tuple[int, ...]) -> Fraction:
    while True:
        n = rng.randint(num_lo, num_hi)
        if n == 0:
            continue
        return Fraction(n, rng.choice(denoms))


def _frac_str(f: Fraction) -> str:
    return str(f.numerator) if f.denominator == 1 else f"{f.numerator}/{f.denominator}"


# ======================================================================
# CFTL Goal job builders
# ======================================================================

def _build_cftl_goal_job(idx: int, rng: random.Random) -> dict[str, Any]:
    kind = ("goal_prec_map", "goal_prec_flow", "goal_rnd_map", "goal_rnd_flow", "goal_lyap_3d", "goal_lyap_4d")[idx % 6]
    tag = rng.randint(100, 9999)
    if kind == "goal_prec_map":
        steps = rng.choice((60, 80, 100))
        prompt = (
            f"Design an original bounded CFTL (.cftl) discrete map (`step map`, `format fp64`, `round rne`, seed-hint #{tag}) "
            f"whose `fp64` and `fp256` trajectories starting from standard unit-interval probes both stay bounded (`|state| <= 10`) "
            f"yet diverge from each other by at least `0.01` within {steps} steps. "
            f"Avoid trivial copies of standard textbook maps by varying parameters, coupling, or piecewise/trig structure. "
            f"Output the complete runnable program inside a single ```cftl ... ``` block."
        )
        return {"idx": idx, "kind": kind, "prompt": prompt, "steps": steps, "min_div": 1e-2, "bound": 10.0, "allowed_int": ("map",)}
    if kind == "goal_prec_flow":
        steps = rng.choice((500, 600, 750))
        prompt = (
            f"Design an original bounded autonomous CFTL (.cftl) ODE flow (`step rk4` or `stormer-verlet`, `format fp64`, `round rne`, seed-hint #{tag}) "
            f"whose `fp64` and `fp256` trajectories both remain bounded (`|state| <= 200`) over {steps} steps "
            f"yet diverge by at least `1e-6` due to chaotic sensitivity or strong nonlinear phase drift. "
            f"Output the complete runnable program inside a single ```cftl ... ``` block."
        )
        return {"idx": idx, "kind": kind, "prompt": prompt, "steps": steps, "min_div": 1e-6, "bound": 200.0, "allowed_int": ("rk4", "stormer-verlet")}
    if kind == "goal_rnd_map":
        steps = rng.choice((80, 100, 120))
        prompt = (
            f"Design an original bounded CFTL (.cftl) discrete map (`step map`, `format fp64`, seed-hint #{tag}) "
            f"whose `round rne` and `round rdn` trajectories remain bounded (`|state| <= 20`) over {steps} steps "
            f"yet diverge by at least `1e-4`. Output the complete runnable program inside a single ```cftl ... ``` block."
        )
        return {"idx": idx, "kind": kind, "prompt": prompt, "steps": steps, "min_div": 1e-4, "bound": 20.0}
    if kind == "goal_rnd_flow":
        steps = rng.choice((300, 400, 500))
        prompt = (
            f"Design an original bounded CFTL (.cftl) ODE flow (`step rk4`, `format fp64`, seed-hint #{tag}) "
            f"whose `round rne` and `round rdn` trajectories remain bounded (`|state| <= 200`) over {steps} steps "
            f"yet diverge by at least `1e-4`. Output the complete runnable program inside a single ```cftl ... ``` block."
        )
        return {"idx": idx, "kind": kind, "prompt": prompt, "steps": steps, "min_div": 1e-4, "bound": 200.0}
    if kind == "goal_lyap_3d":
        steps = 450
        prompt = (
            f"Design an original bounded 3-state autonomous chaotic CFTL (.cftl) ODE flow (`format fp64`, `round rne`, `step rk4`, seed-hint #{tag}) "
            f"declaring a variational tangent vector (`tangent v`) whose trajectories stay bounded (`|state| <= 200`) over {steps} steps "
            f"and exhibit a verified positive finite-time Lyapunov exponent (FTLE >= 0.12). "
            f"Vary attractor family/parameters (e.g., Chen, Lu, Thomas, Rabinovich-Fabrikant, Sprott, Halvorsen, Dadras, Aizawa, or custom). "
            f"Output the complete runnable program inside a single ```cftl ... ``` block."
        )
        return {"idx": idx, "kind": kind, "prompt": prompt, "steps": steps, "min_lyap": 0.12, "bound": 200.0}

    steps = 450
    prompt = (
        f"Design an original bounded 3D or 4D chaotic/hyperchaotic CFTL (.cftl) ODE flow (`format fp64`, `round rne`, `step rk4`, seed-hint #{tag}) "
        f"with `tangent v` whose trajectories remain bounded (`|state| <= 200`) over {steps} steps and achieve a positive FTLE >= 0.10. "
        f"Output the complete runnable program inside a single ```cftl ... ``` block."
    )
    return {"idx": idx, "kind": kind, "prompt": prompt, "steps": steps, "min_lyap": 0.10, "bound": 200.0}


# ======================================================================
# CFTA Goal job builders (with exact mpmath oracles + strict insn budgets!)
# ======================================================================

def _build_cfta_goal_job(idx: int, rng: random.Random) -> dict[str, Any]:
    kind = (
        "goal_approx_poly",
        "goal_overflow_safe",
        "goal_compensated",
        "goal_tight_newton",
        "goal_branchless_opt",
        "goal_compact_iter",
    )[idx % 6]

    if kind == "goal_approx_poly":
        fn_name = rng.choice(("cos", "atan", "log1p", "tanh", "expm1", "lorentz"))
        a = _pick_frac(rng, 1, 5, (2, 4))
        af = float(a)
        a_inputs = [Fraction(-1, 2), Fraction(-1, 4), Fraction(0), Fraction(1, 4), Fraction(1, 2)]
        if fn_name == "cos":
            desc = f"cos(({_frac_str(a)}) * r0)"
            oracle = lambda x, _b, _c, av=a: [mpmath.cos((mpmath.mpf(av.numerator) / av.denominator) * mpmath.mpf(x))]
            max_insns, rel_tol = 14, 5e-4
        elif fn_name == "atan":
            desc = f"atan(({_frac_str(a)}) * r0)"
            oracle = lambda x, _b, _c, av=a: [mpmath.atan((mpmath.mpf(av.numerator) / av.denominator) * mpmath.mpf(x))]
            max_insns, rel_tol = 16, 2e-3
        elif fn_name == "log1p":
            a = _pick_frac(rng, 1, 3, (2, 4))
            desc = f"log(1 + ({_frac_str(a)}) * r0)"
            oracle = lambda x, _b, _c, av=a: [mpmath.log1p((mpmath.mpf(av.numerator) / av.denominator) * mpmath.mpf(x))]
            max_insns, rel_tol = 16, 2e-3
        elif fn_name == "tanh":
            desc = f"tanh(({_frac_str(a)}) * r0)"
            oracle = lambda x, _b, _c, av=a: [mpmath.tanh((mpmath.mpf(av.numerator) / av.denominator) * mpmath.mpf(x))]
            max_insns, rel_tol = 16, 2e-3
        elif fn_name == "expm1":
            desc = f"exp(({_frac_str(a)}) * r0) - 1"
            oracle = lambda x, _b, _c, av=a: [mpmath.expm1((mpmath.mpf(av.numerator) / av.denominator) * mpmath.mpf(x))]
            max_insns, rel_tol = 16, 1e-3
        else:
            desc = f"1 / (1 + ({_frac_str(a)}) * r0^2)"
            oracle = lambda x, _b, _c, av=a: [mpmath.mpf(1) / (1 + (mpmath.mpf(av.numerator) / av.denominator) * mpmath.mpf(x) ** 2)]
            max_insns, rel_tol = 16, 1e-3
        prompt = (
            f"Write a compact CFTA (.cfta) program in `fp64` that approximates `{desc}` for `r0 in [-0.5, 0.5]` "
            f"to absolute/relative error <= {rel_tol:g} using a Horner/Padé polynomial with `fma` (inline `.const` only, no `.bank external`), "
            f"deposits the result (`.deposits 1`), and halts in **at most {max_insns} instructions**. "
            f"Output inside a single ```cfta ... ``` block."
        )
        return {
            "idx": idx, "kind": f"cfta_{kind}_{fn_name}", "prompt": prompt,
            "oracle_fn": oracle, "a_inputs": a_inputs, "b_inputs": None, "c_inputs": None,
            "expected_fmt": "fp64", "expected_deposits": 1, "max_insns": max_insns, "rel_tol": rel_tol,
            "forbidden_flags": ("invalid", "divzero", "overflow"),
        }

    if kind == "goal_overflow_safe":
        variant = rng.choice(("weighted_norm", "scaled_rms"))
        w = _pick_frac(rng, 1, 7, (2, 4))
        if variant == "weighted_norm":
            prompt = (
                f"Write an overflow- and underflow-safe CFTA (.cfta) program in `fp64` that computes the weighted Euclidean norm "
                f"`sqrt(r0^2 + ({_frac_str(w)})^2 * r1^2)` without overflowing on inputs around `1e200` or underflowing to zero on inputs around `1e-200` "
                f"(by normalizing by `max(|r0|, |({_frac_str(w)})*r1|)` before squaring, using `recip_seed`/`rsqrt_seed` + Newton refinement). "
                f"Deposit the result (`.deposits 1`) and halt in at most 36 instructions (zero `overflow`, `divzero`, or `invalid` flags). "
                f"Output inside a single ```cfta ... ``` block."
            )
            oracle = lambda a, b, _c, wv=w: [
                mpmath.hypot(mpmath.mpf(a), (mpmath.mpf(wv.numerator) / wv.denominator) * mpmath.mpf(b))
            ]
            max_insns = 36
        else:
            prompt = (
                f"Write an overflow- and underflow-safe CFTA (.cfta) program in `fp64` that computes the scaled root-mean-square "
                f"`({_frac_str(w)}) * sqrt((r0^2 + r1^2) / 2)` without overflowing on `1e200` or underflowing on `1e-200`. "
                f"Deposit the result (`.deposits 1`) and halt in at most 36 instructions (zero `overflow`, `divzero`, or `invalid` flags). "
                f"Output inside a single ```cfta ... ``` block."
            )
            oracle = lambda a, b, _c, wv=w: [
                (mpmath.mpf(wv.numerator) / wv.denominator) * mpmath.hypot(mpmath.mpf(a), mpmath.mpf(b)) / mpmath.sqrt(2)
            ]
            max_insns = 36
        return {
            "idx": idx, "kind": f"cfta_{kind}_{variant}", "prompt": prompt,
            "oracle_fn": oracle,
            "a_inputs": ["3e200", "3e-200", Fraction(3), Fraction(-5)],
            "b_inputs": ["4e200", "4e-200", Fraction(4), Fraction(12)],
            "c_inputs": None,
            "expected_fmt": "fp64", "expected_deposits": 1, "max_insns": max_insns, "rel_tol": 1e-10,
            "forbidden_flags": ("invalid", "divzero", "overflow"),
        }

    if kind == "goal_compensated":
        s = _pick_frac(rng, -9, 9, (1, 2, 4, 8))
        b = _pick_frac(rng, -7, 7, (1, 2, 4, 8))
        prompt = (
            f"Write a cancellation-proof CFTA (.cfta) program in `fp64` using `augadd` and `augerr` that computes "
            f"`({_frac_str(s)}) * (r0 + r1 + r2) + ({_frac_str(b)})` accurately to `1e-12` even under catastrophic cancellation "
            f"(e.g., `(1e18, 3, -1e18)` or `(-1e17, -2.5, 1e17)`). "
            f"Deposit the result (`.deposits 1`) and halt in **at most 14 instructions**. "
            f"Output inside a single ```cfta ... ``` block."
        )
        oracle = lambda x, y, z, sv=s, bv=b: [
            (mpmath.mpf(sv.numerator) / sv.denominator) * (mpmath.mpf(x) + mpmath.mpf(y) + mpmath.mpf(z))
            + (mpmath.mpf(bv.numerator) / bv.denominator)
        ]
        return {
            "idx": idx, "kind": f"cfta_{kind}", "prompt": prompt,
            "oracle_fn": oracle,
            "a_inputs": ["1e18", "-1e17", Fraction(1, 2), "1e16"],
            "b_inputs": [Fraction(3), Fraction(-5, 2), Fraction(1, 4), Fraction(7)],
            "c_inputs": ["-1e18", "1e17", Fraction(-1, 2), "-1e16"],
            "expected_fmt": "fp64", "expected_deposits": 1, "max_insns": 14, "rel_tol": 1e-11,
            "forbidden_flags": ("invalid", "divzero", "overflow"),
        }

    if kind == "goal_tight_newton":
        c = _pick_frac(rng, 1, 7, (2, 4))
        s = _pick_frac(rng, 1, 7, (2, 4))
        sub = rng.choice(("inv_shift", "inv_sqrt_shift"))
        if sub == "inv_shift":
            prompt = (
                f"Write a compact CFTA (.cfta) program in `fp64` that computes `({_frac_str(s)}) / (r0 + {_frac_str(c)})` "
                f"for `r0 in [0.5, 8.0]` to relative error <= 1e-12 using `recip_seed` and Newton refinement inside `repeat`, "
                f"deposits the result (`.deposits 1`), and halts in **at most 16 instructions**. "
                f"Output inside a single ```cfta ... ``` block."
            )
            oracle = lambda a, _b, _c, sv=s, cv=c: [
                (mpmath.mpf(sv.numerator) / sv.denominator) / (mpmath.mpf(a) + (mpmath.mpf(cv.numerator) / cv.denominator))
            ]
            max_insns = 16
        else:
            prompt = (
                f"Write a compact CFTA (.cfta) program in `fp64` that computes `({_frac_str(s)}) / sqrt(r0 + {_frac_str(c)})` "
                f"for `r0 in [0.5, 8.0]` to relative error <= 1e-12 using `rsqrt_seed` and Newton refinement inside `repeat`, "
                f"deposits the result (`.deposits 1`), and halts in **at most 18 instructions**. "
                f"Output inside a single ```cfta ... ``` block."
            )
            oracle = lambda a, _b, _c, sv=s, cv=c: [
                (mpmath.mpf(sv.numerator) / sv.denominator) / mpmath.sqrt(mpmath.mpf(a) + (mpmath.mpf(cv.numerator) / cv.denominator))
            ]
            max_insns = 18
        return {
            "idx": idx, "kind": f"cfta_{kind}_{sub}", "prompt": prompt,
            "oracle_fn": oracle,
            "a_inputs": [Fraction(1, 2), Fraction(2), Fraction(9, 2), Fraction(7)],
            "b_inputs": None, "c_inputs": None,
            "expected_fmt": "fp64", "expected_deposits": 1, "max_insns": max_insns, "rel_tol": 1e-11,
            "forbidden_flags": ("invalid", "divzero", "overflow"),
        }

    if kind == "goal_branchless_opt":
        s = _pick_frac(rng, 1, 7, (2, 4))
        prompt = (
            f"Write an ultra-compact branchless CFTA (.cfta) program in `fp64` that computes `({_frac_str(s)}) * median(r0, r1, r2)` "
            f"(the middle value of `r0, r1, r2`, e.g. via `min`/`max` comparisons), "
            f"deposits the result (`.deposits 1`), and halts in **at most 10 instructions**. "
            f"Output inside a single ```cfta ... ``` block."
        )
        oracle = lambda a, b, c, sv=s: [
            (mpmath.mpf(sv.numerator) / sv.denominator) * sorted([mpmath.mpf(a), mpmath.mpf(b), mpmath.mpf(c)])[1]
        ]
        return {
            "idx": idx, "kind": f"cfta_{kind}_median3", "prompt": prompt,
            "oracle_fn": oracle,
            "a_inputs": [Fraction(1), Fraction(5), Fraction(-2), Fraction(3, 2)],
            "b_inputs": [Fraction(4), Fraction(2), Fraction(-5), Fraction(3, 2)],
            "c_inputs": [Fraction(2), Fraction(9), Fraction(1), Fraction(-1)],
            "expected_fmt": "fp64", "expected_deposits": 1, "max_insns": 10, "rel_tol": 1e-12,
            "forbidden_flags": ("invalid", "divzero", "overflow"),
        }

    # goal_compact_iter: compact repeat-loop Horner/recurrence with strict instruction cap
    n_steps = rng.choice((5, 7, 9, 10))
    alpha = _pick_frac(rng, 1, 3, (2, 4))
    beta = _pick_frac(rng, -3, 3, (2, 4))
    prompt = (
        f"Write a compact CFTA (.cfta) program in `fp64` using `repeat {n_steps}` that starts at `x = r0` and iterates "
        f"`x <- ({_frac_str(alpha)}) * x + ({_frac_str(beta)}) * r1 + r2` for exactly {n_steps} iterations, "
        f"deposits the final `x` (`.deposits 1`), and halts in **at most 12 instructions**. "
        f"Output inside a single ```cfta ... ``` block."
    )
    def _iter_oracle(a, b, c, al=alpha, be=beta, ns=n_steps):
        x = mpmath.mpf(a)
        am = mpmath.mpf(al.numerator) / al.denominator
        bm = mpmath.mpf(be.numerator) / be.denominator
        bv, cv = mpmath.mpf(b), mpmath.mpf(c)
        for _ in range(ns):
            x = am * x + bm * bv + cv
        return [x]
    return {
        "idx": idx, "kind": f"cfta_{kind}_affine", "prompt": prompt,
        "oracle_fn": _iter_oracle,
        "a_inputs": [Fraction(1), Fraction(-1, 2), Fraction(3, 4), Fraction(2)],
        "b_inputs": [Fraction(1, 2), Fraction(1), Fraction(-1, 4), Fraction(-1)],
        "c_inputs": [Fraction(1, 4), Fraction(-1, 8), Fraction(1, 2), Fraction(3, 8)],
        "expected_fmt": "fp64", "expected_deposits": 1, "max_insns": 12, "rel_tol": 1e-11,
        "forbidden_flags": ("invalid", "divzero", "overflow"),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate mechanically verified goal-family datasets via DeepSeek.")
    parser.add_argument("--language", choices=("cftl", "cfta"), required=True)
    parser.add_argument("--count", type=int, default=500)
    parser.add_argument("--model", default="deepseek-reasoner")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--seed", type=int, default=8001)
    parser.add_argument("--max-tokens", type=int, default=16384)
    parser.add_argument("--out-file", required=True)
    args = parser.parse_args(argv)

    api_key = os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        print("ERROR: DEEPSEEK_API_KEY environment variable is not set", file=sys.stderr)
        return 2

    from openai import OpenAI

    auth = load_authority()
    heldout = load_heldout_hashes()
    rng = random.Random(args.seed)
    sys_prompt = system_prompt_for(args.language)
    client = OpenAI(api_key=api_key, base_url="https://api.deepseek.com")

    out_path = Path(args.out_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rej_path = out_path.with_suffix(".rejected.jsonl")

    seen: set[str] = set()
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                if row.get("canonical_hash"):
                    seen.add(row["canonical_hash"])

    jobs = [
        _build_cftl_goal_job(i, rng) if args.language == "cftl" else _build_cfta_goal_job(i, rng)
        for i in range(args.count)
    ]

    def _call_one(job: dict[str, Any]) -> dict[str, Any]:
        t0 = time.time()
        try:
            resp = client.chat.completions.create(
                model=args.model,
                messages=[
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": job["prompt"]},
                ],
                max_tokens=args.max_tokens,
            )
            msg = resp.choices[0].message
            return {
                "job": job,
                "content": msg.content or "",
                "reasoning": getattr(msg, "reasoning_content", None) or "",
                "usage": resp.usage.model_dump() if resp.usage else {},
                "seconds": round(time.time() - t0, 2),
                "error": None,
            }
        except Exception as exc:
            return {
                "job": job,
                "content": "",
                "reasoning": "",
                "usage": {},
                "seconds": round(time.time() - t0, 2),
                "error": f"{type(exc).__name__}: {exc}",
            }

    accepted = 0
    reject_counts: Counter[str] = Counter()
    total_in = 0
    total_cached = 0
    total_out = 0

    with (
        out_path.open("a", encoding="utf-8") as fout,
        rej_path.open("a", encoding="utf-8") as frej,
        ThreadPoolExecutor(max_workers=args.workers) as pool,
    ):
        futures = [pool.submit(_call_one, j) for j in jobs]
        for done_n, fut in enumerate(as_completed(futures), 1):
            res = fut.result()
            job = res["job"]
            u = res["usage"]
            total_in += int(u.get("prompt_tokens", 0))
            total_cached += int(u.get("prompt_cache_hit_tokens", 0))
            total_out += int(u.get("completion_tokens", 0))

            if res["error"]:
                reject_counts["api-error"] += 1
                frej.write(json.dumps({"idx": job["idx"], "kind": job["kind"], "reason": "api-error", "error": res["error"]}) + "\n")
                frej.flush()
            else:
                ok = False
                fail_code = "verify-failed"
                c_hash: str | None = None
                s_hash: str | None = None
                metrics: dict[str, Any] = {}
                grpo_oracle: dict[str, Any] | None = None

                ext = extract_program(res["content"], expected_lang=args.language)
                if not ext.ok:
                    fail_code = ext.refusal_code or "extract-error"
                elif args.language == "cftl":
                    k = job["kind"]
                    if k.startswith("goal_prec"):
                        v = score_cftl_goal_precision_divergence(
                            auth, res["content"],
                            steps=job["steps"], min_divergence=job["min_div"],
                            max_bound=job["bound"], allowed_integrators=job["allowed_int"],
                        )
                    elif k.startswith("goal_rnd"):
                        v = score_cftl_goal_rounding_divergence(
                            auth, res["content"],
                            steps=job["steps"], min_divergence=job["min_div"], max_bound=job["bound"],
                        )
                    else:
                        v = score_cftl_goal_positive_lyapunov(
                            auth, res["content"],
                            steps=job["steps"], min_lyapunov=job["min_lyap"], max_bound=job["bound"],
                        )
                    c_hash = v.canonical_hash
                    metrics = v.metrics
                    if not v.passed:
                        fail_code = v.failure_code or "goal-failed"
                    elif not c_hash or c_hash in heldout:
                        fail_code = "heldout-leak"
                    elif c_hash in seen:
                        fail_code = "duplicate"
                    else:
                        ok = True
                else:
                    spec_task = CftaSpecTask(
                        task_id=f"ds_goal_{job['idx']}",
                        a_inputs=job["a_inputs"],
                        b_inputs=job["b_inputs"],
                        c_inputs=job["c_inputs"],
                        oracle_fn=job["oracle_fn"],
                        expected_fmt=job["expected_fmt"],
                        expected_deposits=job["expected_deposits"],
                        rel_tol=job["rel_tol"],
                        abs_tol=job["rel_tol"],
                        max_insns=job["max_insns"],
                        forbidden_flags=job["forbidden_flags"],
                    )
                    v = score_cfta_spec(auth, res["content"], spec_task)
                    chk, _p = verify_cfta(auth, ext.source)
                    c_hash = chk.image_sha256
                    s_hash = chk.structure_sha256
                    metrics = {**v.metrics, "fmt": chk.fmt, "insn_count": chk.insn_count, "max_deposits": chk.max_deposits}
                    if not v.passed:
                        fail_code = v.failure_code or "goal-failed"
                    elif not c_hash or c_hash in heldout or (s_hash and s_hash in heldout):
                        fail_code = "heldout-leak"
                    elif c_hash in seen:
                        fail_code = "duplicate"
                    else:
                        ok = True
                        grpo_oracle = {
                            "a_inputs": [str(x) for x in job["a_inputs"]],
                            "b_inputs": [str(x) for x in job["b_inputs"]] if job["b_inputs"] is not None else None,
                            "c_inputs": [str(x) for x in job["c_inputs"]] if job["c_inputs"] is not None else None,
                            "max_insns": job["max_insns"],
                            "rel_tol": job["rel_tol"],
                            "forbidden_flags": list(job["forbidden_flags"]),
                        }

                if not ok:
                    reject_counts[fail_code] += 1
                    frej.write(
                        json.dumps({"idx": job["idx"], "kind": job["kind"], "reason": fail_code, "canonical_hash": c_hash, "usage": u}) + "\n"
                    )
                    frej.flush()
                else:
                    assert c_hash is not None
                    seen.add(c_hash)
                    assistant_text = (
                        f"<think>\n{res['reasoning'].strip()}\n</think>\n\n```{args.language}\n{ext.source.rstrip()}\n```"
                        if res["reasoning"].strip()
                        else f"```{args.language}\n{ext.source.rstrip()}\n```"
                    )
                    rec: dict[str, Any] = {
                        "id": f"ds_goal_{args.language}_{int(time.time())}_{job['idx']:05d}",
                        "source": f"deepseek-goal:{args.model}",
                        "template": job["kind"],
                        "family": "goal",
                        "language": args.language,
                        "canonical_hash": c_hash,
                        "structure_hash": s_hash,
                        "prompt": job["prompt"],
                        "code": ext.source,
                        "messages": [
                            {"role": "system", "content": sys_prompt},
                            {"role": "user", "content": job["prompt"]},
                            {"role": "assistant", "content": assistant_text},
                        ],
                        "metrics": metrics,
                        "usage": u,
                    }
                    if grpo_oracle is not None:
                        rec["grpo_oracle"] = grpo_oracle
                    fout.write(json.dumps(rec) + "\n")
                    fout.flush()
                    accepted += 1

            if done_n % 20 == 0 or done_n == len(jobs):
                print(
                    f"  [{done_n}/{len(jobs)}] accepted={accepted} rejected={dict(reject_counts)} "
                    f"tokens(in={total_in}, cached={total_cached}, out={total_out})"
                )
                sys.stdout.flush()

    print(
        f"== DeepSeek goal {args.language} complete: accepted={accepted}/{len(jobs)}, "
        f"rejections={dict(reject_counts)}, out={out_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
