"""Generate mechanically verified atomic micro-programs via DeepSeek API.

Each micro-program is a minimal, self-contained, runnable 5-15 line .cftl or
.cfta program demonstrating a single language idiom or operation (e.g., power
expansion without `^`/`**`, `select` clamping, `cyclic` neighbor wrapping,
`copysign` register copy, `augadd`/`augerr` TwoSum, `stx`/`ldx` post-step,
`iand`/`ior` IEEE-754 sign-bit ops). Every candidate is verified mechanically
against pinned `cft-fp256` and checked against `heldout_hashes.json`.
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

from ..authority import DEFAULT_WORK_DIR, load_authority
from ..benchmark import load_heldout_hashes
from ..prompts import system_prompt_for
from ..verify import extract_program, run_cfta, run_cftl, verify_cfta, verify_cftl


CFTL_MICRO_IDIOMS: tuple[tuple[str, str], ...] = (
    ("power_expand", "computing integer powers (e.g. x^2, x^3, x^4, or x^5) strictly via `let` bindings and explicit multiplication / `fma` (never `^` or `**`)"),
    ("fma_poly", "using nested `fma(a, b, c)` for fused polynomial evaluation inside a 1D or 2D `step map` or `rk4` equation"),
    ("exact_rationals", "declaring exact rational `param` constants (like `7/3`, `-5/8`, `1/12`) and using every declared parameter in a clean ODE"),
    ("select_piecewise", "writing a branchless piecewise right-hand side using `select(cond, a, b)` with `<`, `<=`, `>`, or `>=`"),
    ("minmax_clamp", "clamping a state expression to a symmetric or asymmetric interval using `min` and `max` and `abs`"),
    ("let_cse", "factoring shared nonlinear subexpressions (`let r2 = ...`, `let inv = ...`) cleanly before `d/dt` equations"),
    ("step_map_1d", "writing a minimal bounded 1D discrete map using `next x = ...` and `step map` (with no `h`)"),
    ("step_map_2d", "writing a minimal bounded 2D discrete map (`next x`, `next y`, `step map`) using `fma` and trig/rational terms"),
    ("stormer_verlet", "declaring a minimal 1D or 2D separable Hamiltonian system using `step stormer-verlet, h = ..., q = (...), p = (...)`"),
    ("cyclic_ring", "declaring a small periodic array `state u[N] cyclic` (N in 4..8) and writing a single `d/dt u[i] = ...` rule referencing `u[i-1]`, `u[i]`, and `u[i+1]`"),
    ("tangent_var", "declaring a minimal 2D or 3D smooth ODE with a variational tangent vector `tangent v` integrated by `rk4`"),
    ("transcendentals", "using `sin`, `cos`, `atan`, `exp`, `log1p`, or `expm1` safely inside a globally bounded ODE"),
    ("sqrt_div_safe", "using `sqrt` and `/` safely with strictly positive denominators (like `1 + x*x` or `sqrt(fma(x, x, 1))`)"),
    ("directed_round", "specifying directed rounding (`round rdn`, `round rup`, or `round rtz`) on a minimal nonlinear `fp64` flow"),
    ("high_prec_fmt", "using `format fp128` or `format fp256` with exact rational parameters and `rk4` or `stormer-verlet`"),
    ("fp32_compact", "using `format fp32` with `round rne` or `round rtz` on a minimal bounded oscillator or discrete map"),
)

CFTA_MICRO_IDIOMS: tuple[tuple[str, str], ...] = (
    ("reg_copy", "copying an input stream register into a working register using `copysign dst, src, src` (since CFTA has no `mov`) and applying one arithmetic op"),
    ("reg_zero", "zeroing a working register or scratch index with `sub r, r, r` before using it in a short computation"),
    ("fma_chain", "evaluating a tiny 2- or 3-term affine / quadratic expression using `.const` literals and `fma rd, ra, rb, rc`"),
    ("branchless_select", "computing a branchless conditional result using `cmplt` or `cmple` followed by `select rd, a, b, pred`"),
    ("abs_min_max", "computing a branchless saturation, deadzone, or symmetric clamp using `abs`, `min`, `max`, and `copysign`"),
    ("augadd_twosum", "performing an exact error-free TwoSum (`augadd s, r0, r1` + `augerr e, r0, r1`) and emitting both `(s, e)` with `.deposits 2`"),
    ("recip_newton", "computing a reciprocal or quotient using `recip_seed` followed by a small `repeat 3` or `repeat 4` Newton refinement loop"),
    ("rsqrt_newton", "computing an inverse square root or `sqrt` using `rsqrt_seed` followed by a small `repeat 3` or `repeat 4` Newton refinement loop"),
    ("repeat_accum", "running a short `repeat N ... endrep` loop (N in 3..8) to iterate a simple recurrence on `r0, r1`"),
    ("scratch_stx_ldx", "storing 3-5 values into per-lane scratch memory with post-increment `stx reg, idx, +1`, resetting `idx`, and reloading with `ldx reg, idx, +1`"),
    ("bitops_sign", "manipulating the IEEE-754 fp64 sign bit using hex `.const 0x8000000000000000` / `0x7fffffffffffffff` with `iand`, `ior`, or `ixor`"),
    ("bitops_shift", "using integer bit opcodes (`iand`, `ishr`, `iadd`, `ior`) on fp64 bit patterns together with a float op"),
    ("multi_deposit2", "computing two related outputs (e.g., `(sum, diff)`, `(min, max)`, or 2D linear transform) and depositing both with `.deposits 2`"),
    ("multi_deposit3", "computing three related outputs (e.g., sorted/scaled triple or 3-component vector transform) and depositing all three with `.deposits 3`"),
    ("fp32_micro", "writing a minimal `fp32` kernel (`.format fp32`) using `.reg` aliases, `.const`, `fma`, and `halt`"),
    ("fp128_micro", "writing a minimal high-precision `fp128` kernel (`.format fp128`) using `.reg` aliases, `.const`, `fma`, and `halt`"),
)

_CFTL_ANGLES = (
    "Choose fresh distinct rational constants and variable names.",
    "Keep it minimal (6-12 lines) and clean, using exact rationals.",
    "Make the dynamics clearly non-trivial and globally bounded on [-2, 2].",
    "Include at least one `let` binding and keep the program concise.",
    "Use a distinct constant scale and step size so the example is self-contained.",
)

_CFTA_ANGLES = (
    "Choose fresh constants and descriptive `.reg` alias names; keep it 6-14 instructions.",
    "Make it a clean minimal kernel (no `.bank external`, all constants inline via `.const`).",
    "Combine the idiom with a simple affine or stream combination on `r0, r1, r2`.",
    "Optimize for instruction compactness and zero IEEE exceptions on positive/moderate inputs.",
    "Use clean register allocation starting from `r3` while leaving inputs in `r0..r2` intact.",
)


def _make_prompt(language: str, idiom_desc: str, angle: str, rng: random.Random) -> str:
    tag = f"{rng.randint(2, 19)}/{rng.choice((2, 4, 8))}"
    if language == "cftl":
        return (
            f"Write a minimal, self-contained CFTL (.cftl) micro-program demonstrating {idiom_desc}. "
            f"{angle} (For parameter variety, you may incorporate a rational near {tag} if natural.) "
            f"Output the complete runnable program inside a single ```cftl ... ``` block."
        )
    return (
        f"Write a minimal, self-contained CFTA (.cfta) micro-program demonstrating {idiom_desc}. "
        f"{angle} (For constant variety, you may incorporate a dyadic constant near {tag} if natural.) "
        f"Output the complete runnable program inside a single ```cfta ... ``` block."
    )


def _verify_micro(
    auth,
    language: str,
    raw_content: str,
    heldout: frozenset[str],
    seen: set[str],
) -> tuple[bool, str | None, str | None, str | None, dict[str, Any]]:
    ext = extract_program(raw_content, expected_lang=language)
    if not ext.ok:
        return False, ext.refusal_code, None, None, {}

    if language == "cftl":
        chk, graph = verify_cftl(auth, ext.source, compile_steps=3, do_compile=True)
        if not (chk.parse_ok and chk.canonical_roundtrip_ok and graph is not None):
            return False, chk.refusal_code or "parse-error", None, None, {}
        if not chk.compile_ok:
            return False, chk.refusal_code or "compile-error", chk.graph_sha256, None, {}
        assert chk.graph_sha256 is not None
        if chk.graph_sha256 in heldout:
            return False, "heldout-leak", chk.graph_sha256, None, {}
        if chk.graph_sha256 in seen:
            return False, "duplicate", chk.graph_sha256, None, {}

        n_s = graph.n_state
        probe_states = [
            [Fraction(3 + ((i * 5 + k * 7) % 11), 16) for i in range(n_s)]
            for k in range(2)
        ]
        probe_tan = (
            [
                [[Fraction(1 if j == t % n_s else 0) for j in range(n_s)] for t in range(len(graph.tangent))]
                for _ in probe_states
            ]
            if graph.tangent
            else None
        )
        run = run_cftl(auth, graph, probe_states, steps=16, tangents_exact=probe_tan)
        if not (run.ok and run.all_finite):
            return False, run.error_code or "non-finite", chk.graph_sha256, None, {}
        return True, None, chk.graph_sha256, None, {
            "fmt": chk.fmt,
            "rounding": chk.rounding,
            "integrator": chk.integrator,
            "n_state": chk.n_state,
            "n_tangents": chk.n_tangents,
            "insn_count": chk.insn_count,
        }

    chk, prog = verify_cfta(auth, ext.source)
    if not (chk.assemble_ok and chk.disasm_roundtrip_ok and chk.loader_ok and prog is not None):
        return False, chk.refusal_code or "asm-error", None, None, {}
    assert chk.image_sha256 is not None and chk.structure_sha256 is not None
    if chk.image_sha256 in heldout or chk.structure_sha256 in heldout:
        return False, "heldout-leak", chk.image_sha256, chk.structure_sha256, {}
    if chk.image_sha256 in seen:
        return False, "duplicate", chk.image_sha256, chk.structure_sha256, {}

    a_in = [Fraction(1, 2), Fraction(3, 2), Fraction(5, 4), Fraction(2)]
    b_in = [Fraction(1, 4), Fraction(1), Fraction(3, 4), Fraction(3, 2)]
    c_in = [Fraction(1, 8), Fraction(1, 2), Fraction(1), Fraction(5, 4)]
    run = run_cfta(auth, prog, a_in, b_in, c_in)
    if not (run.ok and run.all_deposits_finite):
        return False, run.error_code or "run-error", chk.image_sha256, chk.structure_sha256, {}
    for fl in ("invalid", "divzero", "overflow"):
        if fl in run.flag_names:
            return False, f"flag-{fl}", chk.image_sha256, chk.structure_sha256, {}

    return True, None, chk.image_sha256, chk.structure_sha256, {
        "fmt": chk.fmt,
        "insn_count": chk.insn_count,
        "const_count": chk.const_count,
        "max_deposits": chk.max_deposits,
        "features": list(chk.features),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate verified atomic micro-programs via DeepSeek.")
    parser.add_argument("--language", choices=("cftl", "cfta"), required=True)
    parser.add_argument("--count", type=int, default=300)
    parser.add_argument("--model", default="deepseek-reasoner")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--seed", type=int, default=7001)
    parser.add_argument("--max-tokens", type=int, default=8192)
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
    idioms = CFTL_MICRO_IDIOMS if args.language == "cftl" else CFTA_MICRO_IDIOMS
    angles = _CFTL_ANGLES if args.language == "cftl" else _CFTA_ANGLES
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

    jobs = []
    for i in range(args.count):
        idiom_key, idiom_desc = idioms[i % len(idioms)]
        angle = angles[(i // len(idioms)) % len(angles)]
        prompt = _make_prompt(args.language, idiom_desc, angle, rng)
        jobs.append((i, idiom_key, prompt))

    def _call_one(job: tuple[int, str, str]) -> dict[str, Any]:
        idx, idiom_key, prompt = job
        t0 = time.time()
        try:
            resp = client.chat.completions.create(
                model=args.model,
                messages=[
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": prompt},
                ],
                max_tokens=args.max_tokens,
            )
            msg = resp.choices[0].message
            return {
                "idx": idx,
                "idiom": idiom_key,
                "prompt": prompt,
                "content": msg.content or "",
                "reasoning": getattr(msg, "reasoning_content", None) or "",
                "usage": resp.usage.model_dump() if resp.usage else {},
                "seconds": round(time.time() - t0, 2),
                "error": None,
            }
        except Exception as exc:
            return {
                "idx": idx,
                "idiom": idiom_key,
                "prompt": prompt,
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
            u = res["usage"]
            total_in += int(u.get("prompt_tokens", 0))
            total_cached += int(u.get("prompt_cache_hit_tokens", 0))
            total_out += int(u.get("completion_tokens", 0))

            if res["error"]:
                reject_counts["api-error"] += 1
                frej.write(json.dumps({"reason": "api-error", **res}) + "\n")
                frej.flush()
            else:
                ok, fail_code, c_hash, s_hash, metrics = _verify_micro(
                    auth, args.language, res["content"], heldout, seen
                )
                if not ok:
                    code = fail_code or "verify-failed"
                    reject_counts[code] += 1
                    frej.write(json.dumps({"reason": code, "canonical_hash": c_hash, **res}) + "\n")
                    frej.flush()
                else:
                    assert c_hash is not None
                    seen.add(c_hash)
                    ext = extract_program(res["content"], expected_lang=args.language)
                    assistant_text = (
                        f"<think>\n{res['reasoning'].strip()}\n</think>\n\n```{args.language}\n{ext.source.rstrip()}\n```"
                        if res["reasoning"].strip()
                        else f"```{args.language}\n{ext.source.rstrip()}\n```"
                    )
                    rec = {
                        "id": f"ds_micro_{args.language}_{int(time.time())}_{res['idx']:05d}",
                        "source": f"deepseek-micro:{args.model}",
                        "template": f"micro_{res['idiom']}",
                        "family": "micro",
                        "language": args.language,
                        "canonical_hash": c_hash,
                        "structure_hash": s_hash,
                        "prompt": res["prompt"],
                        "code": ext.source,
                        "messages": [
                            {"role": "system", "content": sys_prompt},
                            {"role": "user", "content": res["prompt"]},
                            {"role": "assistant", "content": assistant_text},
                        ],
                        "metrics": metrics,
                        "usage": u,
                    }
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
        f"== DeepSeek micro {args.language} complete: accepted={accepted}/{len(jobs)}, "
        f"rejections={dict(reject_counts)}, out={out_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
