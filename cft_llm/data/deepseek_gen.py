"""Bulk synthetic dataset generator backed by DeepSeek API + 4-tier mechanical verification.

HonestFramework §§1, 3, 6:
- Every DeepSeek completion is verified mechanically through cft_golden + cftc
  (parse, canonical/disasm round-trip, compile/loader, execution/non-degeneracy,
  and held-out hash anti-leakage) before entering the verified JSONL pool.
- Unverified / rejected items are logged separately with their exact refusal codes
  so generation yield and cost stay auditable.
- Uses DeepSeek's OpenAI-compatible API (`https://api.deepseek.com`) with
  `DEEPSEEK_API_KEY` from the environment; static language specs sit in the
  system prompt to maximize DeepSeek's automatic prompt cache hit rate.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import random
import sys
import time
from typing import Any

from ..authority import DEFAULT_WORK_DIR, load_authority
from ..benchmark import load_heldout_hashes
from ..prompts import system_prompt_for
from ..verify import (
    extract_program,
    score_cfta_explore,
    score_cftl_explore,
    score_cftl_goal_positive_lyapunov,
    score_cftl_goal_precision_divergence,
    score_cftl_goal_rounding_divergence,
    verify_cfta,
    verify_cftl,
)


CFTL_TOPIC_SEEDS: tuple[tuple[str, str], ...] = (
    ("explore", "a 2D nonlinear predator-prey or competing-species ODE in fp64 with rk4 using rational parameters and fma"),
    ("explore", "a 3D autonomous chaotic or oscillatory ODE in fp64 with rk4 and a tangent vector `tangent v`"),
    ("explore", "a 2D separable Hamiltonian oscillator with nonlinear coupling potential in fp64 using `stormer-verlet`"),
    ("explore", "a 1D periodic 10-site `cyclic` reaction-diffusion or coupled-oscillator lattice in fp64 with rk4"),
    ("explore", "a nonlinear ODE in fp64 using `exp`, `log1p`, or `expm1` (e.g., chemical kinetics, neuron, or thermal model)"),
    ("explore", "a nonlinear ODE in fp64 using `sin`, `cos`, or `atan` (e.g., coupled pendula, phase-locked loop, or Josephson junction)"),
    ("explore", "a bounded 2D nonlinear discrete map (`step map`) in fp64 using `fma` and `select` or `sin`/`cos`"),
    ("explore", "a high-precision fp256 ODE flow with `sqrt` or `div` (e.g., central-force, drag, or relativistic oscillator)"),
    ("explore", "a directed-rounding (`round rdn` or `round rup`) nonlinear ODE flow with `let` bindings and `fma`"),
    ("explore", "a 2D excitable neuron model (e.g., FitzHugh-Nagumo or Morris-Lecar-like cubic/tanh/atan system) in fp64 with rk4"),
    ("explore", "a 3D epidemiological SEIR or biochemical Michaelis-Menten / Brusselator-style bounded ODE in fp64 with rk4"),
    ("explore", "a 1D periodic 8-site `cyclic` Kuramoto phase-oscillator ring (`sin(u[i+1] - u[i])`) in fp64 with rk4"),
    ("explore", "a 3D separable Hamiltonian system (`q = (x, y, z), p = (px, py, pz)`) with bounded anharmonic potential using `stormer-verlet` in fp128"),
    ("explore", "a piecewise-smooth nonlinear oscillator or Chua-like circuit using `select`, `abs`, `min`, or `max` in fp64 with rk4"),
    ("explore", "a 3D coupled nonlinear discrete map (`step map`) in fp64 combining rational fractions and trigonometric wrapping"),
    ("explore", "a 4D coupled oscillator (e.g., two nonlinearly coupled Van der Pol or Duffing oscillators) in fp64 with rk4 and `tangent v`"),
    ("explore", "a 1D periodic 12-site `cyclic` discrete coupled map lattice (`step map`) in fp64 with nonlinear neighbor coupling"),
    ("explore", "a single-precision `fp32` nonlinear bounded ODE with `round rtz` and `let` subexpressions integrated by `rk4`"),
    ("explore", "a quad-precision `fp128` 2D orbital / central-force or Toda-lattice separable Hamiltonian with `stormer-verlet`"),
    ("explore", "a 2D rational-nonlinearity gene-regulatory / Hill-function toggle oscillator (`1 / (1 + x*x)`) in fp64 with rk4"),
    ("explore", "a 3D rigid-body Euler rotation or magnetic-dipole precession ODE with weak nonlinear damping in fp64 with rk4"),
    ("goal_prec", "a bounded discrete map (`step map`, fp64) whose fp64 and fp256 orbits stay <= 10 yet diverge by >= 0.01 in 80 steps"),
    ("goal_rnd", "a bounded CFTL system (fp64) whose `rne` and `rdn` trajectories stay <= 100 yet diverge by >= 1e-4 in 100 steps"),
    ("goal_lyap", "a bounded autonomous CFTL flow (`fp64`, `rk4`) with `tangent v` that stays <= 200 over 500 steps and has positive FTLE >= 0.15"),
)

CFTA_TOPIC_SEEDS: tuple[tuple[str, str], ...] = (
    ("explore", "a self-contained fp64 CFTA polynomial/rational approximation (e.g., Padé or Chebyshev) of a smooth function using `fma`"),
    ("explore", "a self-contained fp64 CFTA iterative numerical solver using `repeat` (e.g., Newton/Halley root finder, AGM, or continued fraction)"),
    ("explore", "a self-contained fp64 CFTA branchless numeric transform combining `cmplt`/`cmple`/`select`/`abs`/`copysign`/`min`/`max`"),
    ("explore", "a self-contained fp64 CFTA per-lane scratch memory filter or recurrence using `stx`/`ldx` with post-step inside `repeat`"),
    ("explore", "a self-contained fp64 CFTA compensated arithmetic kernel using `augadd` and `augerr` to preserve small terms"),
    ("explore", "a self-contained fp64 CFTA bit-level IEEE-754 manipulation kernel combining integer opcodes (`iand`/`ior`/`ixor`/`ishr`/`iadd`) with float arithmetic"),
    ("explore", "a self-contained fp64 CFTA multi-step dynamical integrator (e.g., RK2 midpoint or leapfrog) running a `repeat` loop on streams `r0, r1, r2`"),
    ("explore", "a self-contained fp64 CFTA vector norm / dot-product / weighted running average kernel using `fma` and `rsqrt_seed`"),
    ("explore", "a self-contained fp64 CFTA multi-deposit (`.deposits 2`) complex-number arithmetic or 2D rotation/reflection kernel on `(r0, r1, r2)`"),
    ("explore", "a self-contained fp64 CFTA multi-deposit (`.deposits 2`) compensated Dekker/TwoSum or TwoProd kernel emitting both `(hi, lo)`"),
    ("explore", "a self-contained fp64 CFTA Clenshaw recurrence for Chebyshev polynomial evaluation using `repeat` and `fma`"),
    ("explore", "a self-contained fp64 CFTA iterative Babylonian / Newton square-root or cube-root refinement using `recip_seed` and `repeat`"),
    ("explore", "a self-contained fp64 CFTA 3-output (`.deposits 3`) 3D vector normalization or Householder/Givens transform using `rsqrt_seed` and `fma`"),
    ("explore", "a self-contained fp64 CFTA piecewise cubic Hermite / smoothstep / sigmoid rational clamp using `min`, `max`, `select`, and `fma`"),
    ("explore", "a self-contained fp64 CFTA scratch-memory (`stx`/`ldx`) moving-average or 2-pass variance / energy accumulator over 6-10 steps"),
    ("explore", "a self-contained fp64 CFTA Kahan-Babuška compensated summation loop over a generated sequence using `repeat`, `augadd`, and `augerr`"),
    ("explore", "a self-contained fp128 high-precision CFTA Horner or Newton reciprocal refinement kernel using `fma` and `repeat`"),
    ("explore", "a self-contained fp32 compact CFTA activation/filter kernel (e.g., Swish/GELU rational approx or biquad step) using `fma` and `recip_seed`"),
    ("explore", "a self-contained fp64 CFTA 2D chaotic map (e.g., coupled trig-free rational or piecewise tent/baker map) iterated via `repeat` and emitting `.deposits 2`"),
    ("explore", "a self-contained fp64 CFTA continued-fraction or Gauss-Legendre / arithmetic-geometric mean (AGM) iteration using `repeat` and `rsqrt_seed`"),
)


def _make_user_prompt(language: str, kind: str, topic: str, variant_idx: int) -> str:
    if language == "cftl":
        return (
            f"Design an original, self-contained CFTL (.cftl) program (variation #{variant_idx}) for {topic}.\n"
            f"First state a concise mathematical description (2-3 lines), then output the complete verified program "
            f"inside a single ```cftl ... ``` code block. Make sure every declared parameter/let is used and the system stays finite."
        )
    return (
        f"Design an original, self-contained CFTA (.cfta) program (variation #{variant_idx}) for {topic}.\n"
        f"First state a concise specification of what it computes on streams `r0, r1, r2` (2-3 lines), "
        f"then output the complete program inside a single ```cfta ... ``` code block. "
        f"Do not use `.bank external`; keep all constants inline with `.const`."
    )


def _verify_generated(
    auth,
    language: str,
    kind: str,
    raw_content: str,
    heldout: frozenset[str],
    seen: set[str],
) -> tuple[bool, str | None, str | None, dict[str, Any]]:
    ext = extract_program(raw_content, expected_lang=language)
    if not ext.ok:
        return False, ext.refusal_code, None, {}

    if language == "cftl":
        if kind == "goal_prec":
            v = score_cftl_goal_precision_divergence(auth, raw_content, steps=80, min_divergence=1e-2, max_bound=10.0)
        elif kind == "goal_rnd":
            v = score_cftl_goal_rounding_divergence(auth, raw_content, steps=100, min_divergence=1e-4, max_bound=100.0)
        elif kind == "goal_lyap":
            v = score_cftl_goal_positive_lyapunov(auth, raw_content, steps=500, min_lyapunov=0.15, max_bound=200.0)
        else:
            v = score_cftl_explore(auth, raw_content, known_hashes=heldout | seen, steps=48, min_step_ops=5)
        if not v.passed:
            return False, v.failure_code, v.canonical_hash, v.metrics
        if v.canonical_hash in heldout:
            return False, "heldout-leak", v.canonical_hash, v.metrics
        if v.canonical_hash in seen:
            return False, "duplicate", v.canonical_hash, v.metrics
        return True, None, v.canonical_hash, v.metrics

    v = score_cfta_explore(auth, raw_content, known_hashes=heldout | seen, min_insns=5)
    if not v.passed:
        return False, v.failure_code, v.canonical_hash, v.metrics
    chk, _prog = verify_cfta(auth, ext.source)
    if not chk.assemble_ok or chk.image_sha256 in heldout or chk.structure_sha256 in heldout:
        return False, "heldout-leak", chk.image_sha256, v.metrics
    if chk.image_sha256 in seen or chk.structure_sha256 in seen:
        return False, "duplicate", chk.image_sha256, v.metrics
    return True, None, chk.image_sha256, {**v.metrics, "structure_hash": chk.structure_sha256}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate verified .cftl/.cfta datasets via DeepSeek API.")
    parser.add_argument("--language", choices=("cftl", "cfta"), required=True)
    parser.add_argument("--count", type=int, default=100, help="Number of DeepSeek API calls to issue.")
    parser.add_argument("--model", default="deepseek-reasoner", help="DeepSeek model (deepseek-reasoner or deepseek-chat).")
    parser.add_argument("--workers", type=int, default=6, help="Concurrent API workers.")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--out-file", required=True, help="Output verified JSONL path.")
    parser.add_argument("--reject-file", default=None, help="Optional JSONL path for rejected attempts.")
    args = parser.parse_args(argv)

    api_key = os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        print("ERROR: DEEPSEEK_API_KEY environment variable is not set", file=sys.stderr)
        return 2

    from openai import OpenAI

    auth = load_authority()
    heldout = load_heldout_hashes()
    rng = random.Random(args.seed)
    topics = CFTL_TOPIC_SEEDS if args.language == "cftl" else CFTA_TOPIC_SEEDS
    sys_prompt = system_prompt_for(args.language)

    client = OpenAI(api_key=api_key, base_url="https://api.deepseek.com")

    out_path = Path(args.out_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rej_path = Path(args.reject_file) if args.reject_file else out_path.with_suffix(".rejected.jsonl")

    # Load any existing hashes so incremental runs never duplicate.
    seen: set[str] = set()
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                if row.get("canonical_hash"):
                    seen.add(row["canonical_hash"])
                if row.get("structure_hash"):
                    seen.add(row["structure_hash"])

    jobs = []
    for i in range(args.count):
        kind, topic = topics[i % len(topics)]
        user_prompt = _make_user_prompt(args.language, kind, topic, i + 1 + rng.randint(0, 9999))
        jobs.append((i, kind, topic, user_prompt))

    def _call_one(job: tuple[int, str, str, str]) -> dict[str, Any]:
        idx, kind, topic, user_prompt = job
        t0 = time.time()
        try:
            resp = client.chat.completions.create(
                model=args.model,
                messages=[
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                max_tokens=args.max_tokens,
            )
            msg = resp.choices[0].message
            content = msg.content or ""
            reasoning = getattr(msg, "reasoning_content", None) or ""
            usage = resp.usage.model_dump() if resp.usage else {}
            return {
                "idx": idx,
                "kind": kind,
                "topic": topic,
                "user_prompt": user_prompt,
                "content": content,
                "reasoning": reasoning,
                "usage": usage,
                "seconds": round(time.time() - t0, 2),
                "error": None,
            }
        except Exception as exc:
            return {
                "idx": idx,
                "kind": kind,
                "topic": topic,
                "user_prompt": user_prompt,
                "content": "",
                "reasoning": "",
                "usage": {},
                "seconds": round(time.time() - t0, 2),
                "error": f"{type(exc).__name__}: {exc}",
            }

    accepted = 0
    reject_counts: Counter[str] = Counter()
    total_prompt_tok = 0
    total_cached_tok = 0
    total_comp_tok = 0

    with (
        out_path.open("a", encoding="utf-8") as fout,
        rej_path.open("a", encoding="utf-8") as frej,
        ThreadPoolExecutor(max_workers=args.workers) as pool,
    ):
        futures = [pool.submit(_call_one, j) for j in jobs]
        for done_n, fut in enumerate(as_completed(futures), 1):
            res = fut.result()
            u = res["usage"]
            total_prompt_tok += int(u.get("prompt_tokens", 0))
            total_comp_tok += int(u.get("completion_tokens", 0))
            total_cached_tok += int(u.get("prompt_cache_hit_tokens", 0))

            if res["error"]:
                reject_counts["api-error"] += 1
                frej.write(json.dumps({"reason": "api-error", **res}) + "\n")
                frej.flush()
            else:
                ok, fail_code, c_hash, metrics = _verify_generated(
                    auth, args.language, res["kind"], res["content"], heldout, seen
                )
                if not ok:
                    code = fail_code or "verify-failed"
                    reject_counts[code] += 1
                    frej.write(
                        json.dumps({"reason": code, "canonical_hash": c_hash, "metrics": metrics, **res}) + "\n"
                    )
                    frej.flush()
                else:
                    assert c_hash is not None
                    seen.add(c_hash)
                    if metrics.get("structure_hash"):
                        seen.add(metrics["structure_hash"])

                    ext = extract_program(res["content"], expected_lang=args.language)
                    assistant_text = (
                        f"<think>\n{res['reasoning'].strip()}\n</think>\n\n```{args.language}\n{ext.source.rstrip()}\n```"
                        if res["reasoning"].strip()
                        else f"```{args.language}\n{ext.source.rstrip()}\n```"
                    )
                    record = {
                        "id": f"ds_{args.language}_{int(time.time())}_{res['idx']:05d}",
                        "source": f"deepseek:{args.model}",
                        "template": res["kind"],
                        "family": "goal" if res["kind"].startswith("goal_") else "explore",
                        "language": args.language,
                        "canonical_hash": c_hash,
                        "structure_hash": metrics.get("structure_hash"),
                        "prompt": res["user_prompt"],
                        "code": ext.source,
                        "messages": [
                            {"role": "system", "content": sys_prompt},
                            {"role": "user", "content": res["user_prompt"]},
                            {"role": "assistant", "content": assistant_text},
                        ],
                        "metrics": metrics,
                        "usage": u,
                    }
                    fout.write(json.dumps(record) + "\n")
                    fout.flush()
                    accepted += 1

            if done_n % 10 == 0 or done_n == len(jobs):
                print(
                    f"  [{done_n}/{len(jobs)}] accepted={accepted} rejected={dict(reject_counts)} "
                    f"tokens(in={total_prompt_tok}, cached={total_cached_tok}, out={total_comp_tok})"
                )
                sys.stdout.flush()

    print(
        f"== DeepSeek {args.language} generation complete: accepted={accepted}/{len(jobs)}, "
        f"rejections={dict(reject_counts)}, out={out_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
