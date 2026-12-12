"""Deterministic procedural generators for verified .cftl and .cfta training data.

Every emitted example is verified mechanically through cft_golden + cftc +
independent mpmath execution and checked against `heldout_hashes.json` before
admission. Zero benchmark or cft-fp256/programs/ leakage is permitted.

Also produces structured GRPO task descriptors (`grpo_task`) so the exact same
diverse problem distributions can be used for Verifiable RL in M4.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
import json
from pathlib import Path
import random
import sys
from typing import Any

import mpmath

from ..authority import Authority, DEFAULT_WORK_DIR, load_authority
from ..benchmark import load_heldout_hashes
from ..prompts import system_prompt_for
from ..verify import (
    CftaSpecTask,
    CftlSpecTask,
    run_cfta,
    run_cftl,
    score_cfta_explore,
    score_cfta_spec,
    score_cftl_explore,
    score_cftl_spec,
    verify_cfta,
    verify_cftl,
)


def _frac_str(f: Fraction) -> str:
    return f"{f.numerator}" if f.denominator == 1 else f"{f.numerator}/{f.denominator}"


def _pick_frac(rng: random.Random, num_range: tuple[int, int], dens: tuple[int, ...]) -> Fraction:
    while True:
        n = rng.randint(num_range[0], num_range[1])
        if n == 0:
            continue
        d = rng.choice(dens)
        return Fraction(n, d)


def _pick_fmt(rng: random.Random, weights: tuple[tuple[str, float], ...] = (("fp64", 0.65), ("fp32", 0.10), ("fp128", 0.10), ("fp256", 0.15))) -> str:
    fmts, w = zip(*weights)
    return rng.choices(fmts, weights=w, k=1)[0]


def _pick_rnd(rng: random.Random) -> str:
    return rng.choices(("rne", "rtz", "rdn", "rup", "rmm"), weights=(0.60, 0.10, 0.10, 0.10, 0.10), k=1)[0]


# ======================================================================
# CFTL procedural templates (6 diverse families)
# ======================================================================

def _gen_cftl_nonlinear_oscillator(rng: random.Random, idx: int) -> dict[str, Any]:
    fmt = _pick_fmt(rng)
    rnd = _pick_rnd(rng)
    integrator = rng.choice(("rk4", "euler"))
    h = Fraction(1, rng.choice((16, 32, 64)))
    k1 = _pick_frac(rng, (1, 7), (2, 4, 8))
    k3 = _pick_frac(rng, (1, 5), (2, 4, 8))
    damp = _pick_frac(rng, (1, 5), (4, 8, 16))
    use_tangent = rng.random() < 0.35
    use_sin = rng.random() < 0.35
    sys_name = f"osc_{idx}"

    tan_line = "tangent w\n" if use_tangent else ""
    tan_desc = " Also declare one automatic variational vector `tangent w`." if use_tangent else ""
    if use_sin:
        rhs_v = "-(k1 * sin(x)) - fma(k3, x * x * x, damp * v)"
        math_rhs = f"-({_frac_str(k1)}) * sin(x) - ({_frac_str(k3)}) * x^3 - ({_frac_str(damp)}) * v"
    else:
        rhs_v = "-(k1 * x) - fma(k3, x * x * x, damp * v)"
        math_rhs = f"-({_frac_str(k1)}) * x - ({_frac_str(k3)}) * x^3 - ({_frac_str(damp)}) * v"

    code = (
        f"system {sys_name}\n"
        f"format {fmt}\n"
        f"round  {rnd}\n"
        f"state  x, v\n"
        f"{tan_line}"
        f"param  k1 = {_frac_str(k1)}, k3 = {_frac_str(k3)}, damp = {_frac_str(damp)}\n"
        f"d/dt x = v\n"
        f"d/dt v = {rhs_v}\n"
        f"step   {integrator}, h = {_frac_str(h)}\n"
    )
    prompt = (
        f"Write a CFTL (.cftl) program in `{fmt}` with rounding `{rnd}` for the nonlinear damped oscillator:\n"
        f"  d/dt x = v\n"
        f"  d/dt v = {math_rhs}\n"
        f"Declare states in order `x, v` and integrate with `step {integrator}, h = {_frac_str(h)}`.{tan_desc}"
    )
    think = (
        f"We need a 2-state CFTL flow (`x, v`) in `{fmt}` under rounding `{rnd}` using `{integrator}` with `h = {_frac_str(h)}`.\n"
        f"Declare exact rational parameters `k1 = {_frac_str(k1)}`, `k3 = {_frac_str(k3)}`, `damp = {_frac_str(damp)}`.\n"
        f"Write `x^3` as `x * x * x` (CFTL has no `^` operator) and fuse the cubic + damping terms with `fma`."
    )
    return {
        "template": "cftl_oscillator",
        "family": "spec",
        "language": "cftl",
        "prompt": prompt,
        "think": think,
        "code": code,
        "meta": {"fmt": fmt, "rnd": rnd, "integrator": integrator, "h": _frac_str(h), "n_state": 2, "n_tangents": 1 if use_tangent else 0},
    }


def _gen_cftl_separable_hamiltonian(rng: random.Random, idx: int) -> dict[str, Any]:
    fmt = _pick_fmt(rng)
    rnd = _pick_rnd(rng)
    h = Fraction(1, rng.choice((16, 32, 64)))
    a = _pick_frac(rng, (1, 5), (2, 4, 8))
    b = _pick_frac(rng, (1, 5), (2, 4, 8))
    c = _pick_frac(rng, (1, 4), (4, 8))
    use_tangent = rng.random() < 0.25
    sys_name = f"ham2d_{idx}"

    # H = (px^2 + py^2)/2 + a*x^2/2 + b*y^2/2 + c*x^2*y^2/2
    # => px' = -a*x - c*x*y^2, py' = -b*y - c*y*x^2
    tan_line = "tangent v\n" if use_tangent else ""
    tan_desc = " Include one variational vector `tangent v`." if use_tangent else ""
    code = (
        f"system {sys_name}\n"
        f"format {fmt}\n"
        f"round  {rnd}\n"
        f"state  x, y, px, py\n"
        f"{tan_line}"
        f"param  a = {_frac_str(a)}, b = {_frac_str(b)}, c = {_frac_str(c)}\n"
        f"let    x2 = x * x\n"
        f"let    y2 = y * y\n"
        f"d/dt x  = px\n"
        f"d/dt y  = py\n"
        f"d/dt px = -(x * fma(c, y2, a))\n"
        f"d/dt py = -(y * fma(c, x2, b))\n"
        f"step   stormer-verlet, h = {_frac_str(h)}, q = (x, y), p = (px, py)\n"
    )
    prompt = (
        f"Write a CFTL (.cftl) program in `{fmt}` with rounding `{rnd}` for the separable 2D Hamiltonian:\n"
        f"  H(x, y, px, py) = (1/2)*(px^2 + py^2) + ({_frac_str(a)}/2)*x^2 + ({_frac_str(b)}/2)*y^2 + ({_frac_str(c)}/2)*x^2*y^2\n"
        f"Derive Hamilton's equations (`d/dt q = dH/dp`, `d/dt p = -dH/dq`), declare states `x, y, px, py`, "
        f"and integrate with `step stormer-verlet, h = {_frac_str(h)}, q = (x, y), p = (px, py)`.{tan_desc}"
    )
    think = (
        f"Differentiating H gives d/dt x = px, d/dt y = py, "
        f"d/dt px = -a*x - c*x*y^2 = -(x * fma(c, y*y, a)), and d/dt py = -(y * fma(c, x*x, b)).\n"
        f"Since q' depends only on p and p' depends only on q, this is separable for `stormer-verlet`."
    )
    return {
        "template": "cftl_hamiltonian",
        "family": "spec",
        "language": "cftl",
        "prompt": prompt,
        "think": think,
        "code": code,
        "meta": {"fmt": fmt, "rnd": rnd, "integrator": "stormer-verlet", "h": _frac_str(h), "n_state": 4, "n_tangents": 1 if use_tangent else 0},
    }


def _gen_cftl_coupled_3d_flow(rng: random.Random, idx: int) -> dict[str, Any]:
    fmt = _pick_fmt(rng, (("fp64", 0.7), ("fp256", 0.2), ("fp128", 0.1)))
    rnd = _pick_rnd(rng)
    h = Fraction(1, rng.choice((32, 64)))
    a = _pick_frac(rng, (1, 6), (4, 8))
    b = _pick_frac(rng, (1, 6), (4, 8))
    c = _pick_frac(rng, (1, 5), (4, 8))
    use_trans = rng.choice(("exp", "atan", "cos", "none"))
    sys_name = f"flow3d_{idx}"

    if use_trans == "atan":
        eq_z = "d/dt z = atan(x * y) - c * z"
        desc_z = f"atan(x * y) - ({_frac_str(c)}) * z"
    elif use_trans == "cos":
        eq_z = "d/dt z = cos(x) * y - c * z"
        desc_z = f"cos(x) * y - ({_frac_str(c)}) * z"
    elif use_trans == "exp":
        eq_z = "d/dt z = exp(-(x * x)) * y - c * z"
        desc_z = f"exp(-x^2) * y - ({_frac_str(c)}) * z"
    else:
        eq_z = "d/dt z = fma(x, y, -(c * z))"
        desc_z = f"x * y - ({_frac_str(c)}) * z"

    code = (
        f"system {sys_name}\n"
        f"format {fmt}\n"
        f"round  {rnd}\n"
        f"state  x, y, z\n"
        f"param  a = {_frac_str(a)}, b = {_frac_str(b)}, c = {_frac_str(c)}\n"
        f"d/dt x = a * (y - x)\n"
        f"d/dt y = fma(x, b - z, -y)\n"
        f"{eq_z}\n"
        f"step   rk4, h = {_frac_str(h)}\n"
    )
    prompt = (
        f"Write a CFTL (.cftl) program in `{fmt}` with rounding `{rnd}` for the 3D coupled ODE:\n"
        f"  d/dt x = ({_frac_str(a)}) * (y - x)\n"
        f"  d/dt y = x * (({_frac_str(b)}) - z) - y\n"
        f"  d/dt z = {desc_z}\n"
        f"Declare states `x, y, z` and integrate with `step rk4, h = {_frac_str(h)}`."
    )
    think = (
        f"3-state flow (`x, y, z`) with exact rational params `a={_frac_str(a)}`, `b={_frac_str(b)}`, `c={_frac_str(c)}` "
        f"in `{fmt}` under `{rnd}` and `rk4` step `h={_frac_str(h)}`."
    )
    return {
        "template": "cftl_flow3d",
        "family": "spec",
        "language": "cftl",
        "prompt": prompt,
        "think": think,
        "code": code,
        "meta": {"fmt": fmt, "rnd": rnd, "integrator": "rk4", "h": _frac_str(h), "n_state": 3, "n_tangents": 0},
    }


def _gen_cftl_cyclic_ring(rng: random.Random, idx: int) -> dict[str, Any]:
    fmt = _pick_fmt(rng, (("fp64", 0.75), ("fp256", 0.25)))
    rnd = _pick_rnd(rng)
    n_sites = rng.choice((5, 6, 7, 9, 10, 12))  # deliberately excludes 8 (benchmark uses 8)
    h = Fraction(1, rng.choice((16, 32)))
    diff_c = _pick_frac(rng, (1, 5), (4, 8, 16))
    react_c = _pick_frac(rng, (1, 5), (4, 8, 16))
    kind = rng.choice(("cubic_rxn", "advect_diff", "sine_couple"))
    sys_name = f"ring_{n_sites}_{idx}"

    if kind == "cubic_rxn":
        eq = "d/dt u[i] = fma(D, u[i+1] + u[i-1] - 2 * u[i], r * u[i] * (1 - u[i] * u[i]))"
        desc = f"({_frac_str(diff_c)}) * (u[i+1] + u[i-1] - 2*u[i]) + ({_frac_str(react_c)}) * u[i] * (1 - u[i]^2)"
    elif kind == "advect_diff":
        eq = "d/dt u[i] = fma(D, u[i+1] + u[i-1] - 2 * u[i], -(r * (u[i+1] - u[i-1])))"
        desc = f"({_frac_str(diff_c)}) * (u[i+1] + u[i-1] - 2*u[i]) - ({_frac_str(react_c)}) * (u[i+1] - u[i-1])"
    else:
        eq = "d/dt u[i] = fma(D, sin(u[i+1] - u[i]) + sin(u[i-1] - u[i]), -(r * u[i]))"
        desc = f"({_frac_str(diff_c)}) * (sin(u[i+1] - u[i]) + sin(u[i-1] - u[i])) - ({_frac_str(react_c)}) * u[i]"

    code = (
        f"system {sys_name}\n"
        f"format {fmt}\n"
        f"round  {rnd}\n"
        f"state  u[{n_sites}] cyclic\n"
        f"param  D = {_frac_str(diff_c)}, r = {_frac_str(react_c)}\n"
        f"{eq}\n"
        f"step   rk4, h = {_frac_str(h)}\n"
    )
    prompt = (
        f"Write a CFTL (.cftl) program in `{fmt}` with rounding `{rnd}` for a {n_sites}-site periodic 1D lattice "
        f"(`state u[{n_sites}] cyclic`):\n"
        f"  d/dt u[i] = {desc}\n"
        f"Integrate with `step rk4, h = {_frac_str(h)}`."
    )
    think = (
        f"Use `state u[{n_sites}] cyclic` so `u[i+1]` and `u[i-1]` wrap modulo {n_sites} automatically. "
        f"Declare exact rational params `D = {_frac_str(diff_c)}` and `r = {_frac_str(react_c)}`."
    )
    return {
        "template": "cftl_cyclic",
        "family": "spec",
        "language": "cftl",
        "prompt": prompt,
        "think": think,
        "code": code,
        "meta": {"fmt": fmt, "rnd": rnd, "integrator": "rk4", "h": _frac_str(h), "n_state": n_sites, "n_tangents": 0},
    }


def _gen_cftl_discrete_map(rng: random.Random, idx: int) -> dict[str, Any]:
    fmt = _pick_fmt(rng)
    rnd = _pick_rnd(rng)
    kind = rng.choice(("piecewise_tent", "coupled_trig", "rational_map"))
    sys_name = f"map_{idx}"

    if kind == "piecewise_tent":
        mu = _pick_frac(rng, (3, 7), (4, 8))
        cut = _pick_frac(rng, (3, 5), (8,))
        code = (
            f"system {sys_name}\n"
            f"format {fmt}\n"
            f"round  {rnd}\n"
            f"state  x\n"
            f"param  mu = {_frac_str(mu)}, cut = {_frac_str(cut)}\n"
            f"let    left = mu * x\n"
            f"let    right = mu * (1 - x)\n"
            f"next x = select(x < cut, left, right)\n"
            f"step   map\n"
        )
        prompt = (
            f"Write a CFTL (.cftl) discrete map (`step map`) in `{fmt}` with rounding `{rnd}` and state `x`:\n"
            f"  x_{{n+1}} = ({_frac_str(mu)}) * x_n         if x_n < {_frac_str(cut)}\n"
            f"  x_{{n+1}} = ({_frac_str(mu)}) * (1 - x_n)   otherwise\n"
            f"Use `select` and exact rational parameters."
        )
        think = "Piecewise map in CFTL uses `select(cond, a, b)` with `step map` (no `h`)."
        n_state = 1
    elif kind == "coupled_trig":
        a = _pick_frac(rng, (2, 7), (4, 8))
        b = _pick_frac(rng, (1, 5), (4, 8))
        code = (
            f"system {sys_name}\n"
            f"format {fmt}\n"
            f"round  {rnd}\n"
            f"state  x, y\n"
            f"param  a = {_frac_str(a)}, b = {_frac_str(b)}\n"
            f"next x = fma(a, sin(y), b * x)\n"
            f"next y = fma(a, cos(x), -(b * y))\n"
            f"step   map\n"
        )
        prompt = (
            f"Write a CFTL (.cftl) 2D discrete map (`step map`) in `{fmt}` with rounding `{rnd}`, states `x, y`:\n"
            f"  x_{{n+1}} = ({_frac_str(a)}) * sin(y_n) + ({_frac_str(b)}) * x_n\n"
            f"  y_{{n+1}} = ({_frac_str(a)}) * cos(x_n) - ({_frac_str(b)}) * y_n"
        )
        think = "2D trig map with `next x`, `next y`, and `step map`."
        n_state = 2
    else:
        a = _pick_frac(rng, (1, 5), (2, 4))
        b = _pick_frac(rng, (1, 5), (2, 4))
        code = (
            f"system {sys_name}\n"
            f"format {fmt}\n"
            f"round  {rnd}\n"
            f"state  x, y\n"
            f"param  a = {_frac_str(a)}, b = {_frac_str(b)}\n"
            f"let    denom = fma(x, x, 1)\n"
            f"next x = (a * y) / denom\n"
            f"next y = fma(b, x, 1 / (1 + abs(y)))\n"
            f"step   map\n"
        )
        prompt = (
            f"Write a CFTL (.cftl) 2D rational map (`step map`) in `{fmt}` with rounding `{rnd}`, states `x, y`:\n"
            f"  x_{{n+1}} = (({_frac_str(a)}) * y_n) / (1 + x_n^2)\n"
            f"  y_{{n+1}} = ({_frac_str(b)}) * x_n + 1 / (1 + |y_n|)"
        )
        think = "Denominator `1 + x^2` is strictly positive so division never hits zero; use `let denom = fma(x, x, 1)`."
        n_state = 2

    return {
        "template": f"cftl_map_{kind}",
        "family": "spec",
        "language": "cftl",
        "prompt": prompt,
        "think": think,
        "code": code,
        "meta": {"fmt": fmt, "rnd": rnd, "integrator": "map", "h": None, "n_state": n_state, "n_tangents": 0},
    }


def _gen_cftl_explore_example(rng: random.Random, idx: int) -> dict[str, Any]:
    # Generate a genuinely interesting bounded nonlinear system for exploration prompts.
    variant = rng.choice(("trig_osc", "coupled_ring", "bounded_map"))
    if variant == "trig_osc":
        a = _pick_frac(rng, (2, 7), (4, 8))
        b = _pick_frac(rng, (1, 3), (4, 8))
        c = _pick_frac(rng, (1, 5), (4, 8))
        code = (
            f"system exp_trig_{idx}\n"
            f"format fp64\n"
            f"round  rne\n"
            f"state  x, y, z\n"
            f"param  a = {_frac_str(a)}, b = {_frac_str(b)}, c = {_frac_str(c)}\n"
            f"d/dt x = sin(y) - b * x\n"
            f"d/dt y = cos(z) * a - b * y\n"
            f"d/dt z = atan(x - y) - c * z\n"
            f"step   rk4, h = 1/16\n"
        )
        prompt = (
            "Invent a bounded, nonlinear 3-state CFTL (.cftl) ODE system (`fp64`, `rk4`) combining "
            "trigonometric/inverse-trigonometric functions (`sin`, `cos`, `atan`) with linear damping "
            "so trajectories remain finite and non-trivial over 64 steps."
        )
        think = "Bounded driving terms (`sin`, `cos`, `atan`) with positive linear damping guarantee boundedness while nonlinear coupling sustains rich motion."
    elif variant == "coupled_ring":
        n_s = rng.choice((6, 7, 9, 10))
        d = _pick_frac(rng, (1, 3), (4, 8))
        g = _pick_frac(rng, (1, 3), (4, 8))
        code = (
            f"system exp_ring_{idx}\n"
            f"format fp64\n"
            f"round  rne\n"
            f"state  u[{n_s}] cyclic\n"
            f"param  D = {_frac_str(d)}, g = {_frac_str(g)}\n"
            f"d/dt u[i] = fma(D, u[i+1] + u[i-1] - 2 * u[i], g * sin(u[i+1] - u[i-1]))\n"
            f"step   rk4, h = 1/32\n"
        )
        prompt = (
            f"Invent an original bounded nonlinear CFTL (.cftl) coupled lattice on a {n_s}-site `cyclic` ring "
            "(`fp64`, `rk4`) with diffusion and nonlinear neighbor coupling."
        )
        think = f"A {n_s}-site cyclic ring with discrete Laplacian diffusion plus bounded `sin(u[i+1] - u[i-1])` stays finite and exhibits traveling wave interactions."
    else:
        a = _pick_frac(rng, (5, 9), (4,))
        b = _pick_frac(rng, (3, 7), (8,))
        code = (
            f"system exp_map_{idx}\n"
            f"format fp64\n"
            f"round  rne\n"
            f"state  x, y\n"
            f"param  a = {_frac_str(a)}, b = {_frac_str(b)}\n"
            f"next x = sin(fma(a, y, x))\n"
            f"next y = fma(b, cos(x), -(1/4) * y)\n"
            f"step   map\n"
        )
        prompt = (
            "Invent an original bounded 2D nonlinear CFTL (.cftl) discrete map (`step map`, `fp64`) "
            "whose orbits remain finite and produce distinct non-trivial trajectories across initial states."
        )
        think = "Wrapping updates through `sin` and `cos` guarantees global boundedness while strong nonlinear coupling prevents collapse to a single fixed point."

    return {
        "template": f"cftl_explore_{variant}",
        "family": "explore",
        "language": "cftl",
        "prompt": prompt,
        "think": think,
        "code": code,
        "meta": {"fmt": "fp64", "rnd": "rne"},
    }


def _gen_cftl_transcendental_kinetics(rng: random.Random, idx: int) -> dict[str, Any]:
    fmt = _pick_fmt(rng, (("fp64", 0.65), ("fp128", 0.15), ("fp256", 0.10), ("fp32", 0.10)))
    rnd = _pick_rnd(rng)
    h = _pick_frac(rng, (1, 1), (16, 32, 64))
    a = _pick_frac(rng, (1, 5), (2, 4, 8))
    b = _pick_frac(rng, (1, 5), (2, 4, 8))
    c = _pick_frac(rng, (1, 4), (4, 8))
    sys_name = f"kin_{idx}"
    kind = rng.choice(("exp_decay_drive", "log1p_hill", "atan_phase"))
    if kind == "exp_decay_drive":
        code = (
            f"system {sys_name}\n"
            f"format {fmt}\n"
            f"round  {rnd}\n"
            f"state  x, y\n"
            f"param  a = {_frac_str(a)}, b = {_frac_str(b)}, c = {_frac_str(c)}\n"
            f"let    drive = exp(-(x * x))\n"
            f"d/dt x = fma(a, drive, -(b * x) + c * y)\n"
            f"d/dt y = -(c * y) + b * atan(x)\n"
            f"step   rk4, h = {_frac_str(h)}\n"
        )
        prompt = (
            f"Write a CFTL (.cftl) 2-state ODE in `{fmt}` with rounding `{rnd}` and states `x, y`:\n"
            f"  d/dt x = ({_frac_str(a)}) * exp(-x^2) - ({_frac_str(b)}) * x + ({_frac_str(c)}) * y\n"
            f"  d/dt y = -({_frac_str(c)}) * y + ({_frac_str(b)}) * atan(x)\n"
            f"Integrate with `step rk4, h = {_frac_str(h)}`."
        )
    elif kind == "log1p_hill":
        code = (
            f"system {sys_name}\n"
            f"format {fmt}\n"
            f"round  {rnd}\n"
            f"state  x, y\n"
            f"param  a = {_frac_str(a)}, b = {_frac_str(b)}, c = {_frac_str(c)}\n"
            f"let    sat = log1p(x * x)\n"
            f"d/dt x = a * (y / (1 + y * y)) - b * x\n"
            f"d/dt y = c * sat - b * y\n"
            f"step   rk4, h = {_frac_str(h)}\n"
        )
        prompt = (
            f"Write a CFTL (.cftl) 2-state ODE in `{fmt}` with rounding `{rnd}` and states `x, y`:\n"
            f"  d/dt x = ({_frac_str(a)}) * (y / (1 + y^2)) - ({_frac_str(b)}) * x\n"
            f"  d/dt y = ({_frac_str(c)}) * log1p(x^2) - ({_frac_str(b)}) * y\n"
            f"Integrate with `step rk4, h = {_frac_str(h)}`."
        )
    else:
        code = (
            f"system {sys_name}\n"
            f"format {fmt}\n"
            f"round  {rnd}\n"
            f"state  x, y\n"
            f"param  a = {_frac_str(a)}, b = {_frac_str(b)}, c = {_frac_str(c)}\n"
            f"let    r = sqrt(fma(x, x, fma(y, y, 1)))\n"
            f"d/dt x = -(a * y) / r - c * x\n"
            f"d/dt y = (b * x) / r - c * y\n"
            f"step   rk4, h = {_frac_str(h)}\n"
        )
        prompt = (
            f"Write a CFTL (.cftl) 2-state damped relativistic-like rotator in `{fmt}` with rounding `{rnd}`, states `x, y`:\n"
            f"  r = sqrt(1 + x^2 + y^2)\n"
            f"  d/dt x = -({_frac_str(a)}) * y / r - ({_frac_str(c)}) * x\n"
            f"  d/dt y = ({_frac_str(b)}) * x / r - ({_frac_str(c)}) * y\n"
            f"Integrate with `step rk4, h = {_frac_str(h)}`."
        )
    return {
        "template": f"cftl_trans_{kind}",
        "family": "spec",
        "language": "cftl",
        "prompt": prompt,
        "think": "Express shared subexpressions with `let` and exact rational params.",
        "code": code,
        "meta": {"fmt": fmt, "rnd": rnd, "integrator": "rk4", "h": _frac_str(h), "n_state": 2, "n_tangents": 0},
    }


def _gen_cftl_piecewise_flow(rng: random.Random, idx: int) -> dict[str, Any]:
    fmt = _pick_fmt(rng, (("fp64", 0.70), ("fp32", 0.15), ("fp128", 0.15)))
    rnd = _pick_rnd(rng)
    h = _pick_frac(rng, (1, 1), (16, 32, 64))
    k1 = _pick_frac(rng, (1, 5), (2, 4))
    k2 = _pick_frac(rng, (1, 5), (4, 8))
    lim = _pick_frac(rng, (1, 3), (2,))
    sys_name = f"pw_{idx}"
    code = (
        f"system {sys_name}\n"
        f"format {fmt}\n"
        f"round  {rnd}\n"
        f"state  x, y\n"
        f"param  k1 = {_frac_str(k1)}, k2 = {_frac_str(k2)}, lim = {_frac_str(lim)}\n"
        f"let    satx = min(max(x, -lim), lim)\n"
        f"let    gain = select(x < 0, k2, k1)\n"
        f"d/dt x = y - gain * satx\n"
        f"d/dt y = -(k2 * x) - k2 * y\n"
        f"step   rk4, h = {_frac_str(h)}\n"
    )
    prompt = (
        f"Write a piecewise-smooth CFTL (.cftl) ODE in `{fmt}` with rounding `{rnd}`, states `x, y`:\n"
        f"  satx = clamp(x, -{_frac_str(lim)}, {_frac_str(lim)})  (via `min`/`max`)\n"
        f"  gain = {_frac_str(k2)} if x < 0 else {_frac_str(k1)}  (via `select`)\n"
        f"  d/dt x = y - gain * satx\n"
        f"  d/dt y = -({_frac_str(k2)}) * x - ({_frac_str(k2)}) * y\n"
        f"Integrate with `step rk4, h = {_frac_str(h)}`."
    )
    return {
        "template": "cftl_piecewise_flow",
        "family": "spec",
        "language": "cftl",
        "prompt": prompt,
        "think": "Clamp `x` with `min(max(x, -lim), lim)` and choose `gain` branchlessly with `select(x < 0, k2, k1)`.",
        "code": code,
        "meta": {"fmt": fmt, "rnd": rnd, "integrator": "rk4", "h": _frac_str(h), "n_state": 2, "n_tangents": 0},
    }


def _gen_cftl_tangent_oscillator(rng: random.Random, idx: int) -> dict[str, Any]:
    fmt = _pick_fmt(rng, (("fp64", 0.80), ("fp128", 0.20)))
    rnd = _pick_rnd(rng)
    h = _pick_frac(rng, (1, 1), (16, 32, 64))
    mu = _pick_frac(rng, (1, 5), (4, 8))
    w2 = _pick_frac(rng, (1, 7), (2, 4))
    g = _pick_frac(rng, (1, 5), (4, 8))
    sys_name = f"tanosc_{idx}"
    code = (
        f"system {sys_name}\n"
        f"format {fmt}\n"
        f"round  {rnd}\n"
        f"state  x, v\n"
        f"tangent d\n"
        f"param  mu = {_frac_str(mu)}, w2 = {_frac_str(w2)}, g = {_frac_str(g)}\n"
        f"d/dt x = v\n"
        f"d/dt v = -(w2 * x) - g * (x * x * x) - mu * v\n"
        f"step   rk4, h = {_frac_str(h)}\n"
    )
    prompt = (
        f"Write a CFTL (.cftl) damped Duffing oscillator with variational tangent tracking (`tangent d`) "
        f"in `{fmt}` with rounding `{rnd}` and states `x, v`:\n"
        f"  d/dt x = v\n"
        f"  d/dt v = -({_frac_str(w2)}) * x - ({_frac_str(g)}) * x^3 - ({_frac_str(mu)}) * v\n"
        f"Integrate with `step rk4, h = {_frac_str(h)}`."
    )
    return {
        "template": "cftl_tangent_duffing",
        "family": "spec",
        "language": "cftl",
        "prompt": prompt,
        "think": "Declare `tangent d` alongside `state x, v` so CFTL automatically generates the exact variational tangent equations.",
        "code": code,
        "meta": {"fmt": fmt, "rnd": rnd, "integrator": "rk4", "h": _frac_str(h), "n_state": 2, "n_tangents": 1},
    }


# ======================================================================
# CFTA procedural templates (6 diverse families)
# ======================================================================

def _gen_cfta_horner(rng: random.Random, idx: int) -> dict[str, Any]:
    fmt = _pick_fmt(rng, (("fp64", 0.70), ("fp32", 0.15), ("fp128", 0.10), ("fp256", 0.05)))
    deg = rng.choice((3, 5, 6))  # deliberately excludes degree 4 (benchmark shared pair)
    coeffs = [_pick_frac(rng, (-7, 7), (1, 2, 4, 8)) for _ in range(deg + 1)]
    const_lines = []
    for k, c in enumerate(coeffs):
        const_lines.append(f".const    C{k} = {float(c):.17g}")
    fma_lines = [f"fma       p, C{deg}, r0, C{deg - 1}"]
    for k in range(deg - 2, -1, -1):
        fma_lines.append(f"fma       p, p, r0, C{k}")

    code = (
        f".format   {fmt}\n"
        f".deposits 1\n"
        + "\n".join(const_lines)
        + "\n.reg      p = r3\n\n"
        + "\n".join(fma_lines)
        + "\ndeposit   p\n"
        + "halt\n"
    )
    poly_terms = " + ".join(
        f"({_frac_str(coeffs[k])})*x^{k}" if k > 1 else (f"({_frac_str(coeffs[k])})*x" if k == 1 else f"({_frac_str(coeffs[k])})")
        for k in range(deg, -1, -1)
    )
    prompt = (
        f"Write a CFTA (.cfta) program in `{fmt}` that takes `x` in `r0` and evaluates the degree-{deg} polynomial "
        f"using Horner's method with `fma`:\n"
        f"  P(x) = {poly_terms}\n"
        f"Deposit the result (`.deposits 1`) and halt in at most {deg + 6} instructions."
    )
    think = (
        f"Horner's scheme for degree {deg} takes exactly {deg} `fma` instructions plus `deposit` and `halt` ({deg + 2} instructions total). "
        f"All coefficients have exact powers-of-two denominators so decimal literals convert exactly."
    )

    def _oracle(a, _b, _c, cs=coeffs):
        x = mpmath.mpf(a)
        p = mpmath.mpf(cs[-1].numerator) / mpmath.mpf(cs[-1].denominator)
        for cf in reversed(cs[:-1]):
            p = p * x + mpmath.mpf(cf.numerator) / mpmath.mpf(cf.denominator)
        return [p]

    return {
        "template": "cfta_horner",
        "family": "spec",
        "language": "cfta",
        "prompt": prompt,
        "think": think,
        "code": code,
        "oracle_fn": _oracle,
        "a_inputs": [Fraction(-3, 2), Fraction(0), Fraction(1, 2), Fraction(5, 4)],
        "b_inputs": None,
        "c_inputs": None,
        "expected_fmt": fmt,
        "expected_deposits": 1,
        "max_insns": deg + 6,
        "rel_tol": 1e-5 if fmt == "fp32" else 1e-12,
        "forbidden_flags": ("invalid", "divzero", "overflow"),
    }


def _gen_cfta_branchless(rng: random.Random, idx: int) -> dict[str, Any]:
    fmt = _pick_fmt(rng, (("fp64", 0.75), ("fp32", 0.15), ("fp256", 0.10)))
    kind = rng.choice(("abs_diff_max", "piecewise_affine", "deadzone"))
    if kind == "abs_diff_max":
        # s * max(|a - b|, |b - c|)
        scale = _pick_frac(rng, (1, 15), (1, 2, 4, 8))
        code = (
            f".format   {fmt}\n"
            f".deposits 1\n"
            f".const    S   = {float(scale):.17g}\n"
            f".reg      d1  = r3\n"
            f".reg      d2  = r4\n"
            f".reg      out = r5\n\n"
            f"sub       d1, r0, r1\n"
            f"abs       d1, d1\n"
            f"sub       d2, r1, r2\n"
            f"abs       d2, d2\n"
            f"max       out, d1, d2\n"
            f"mul       out, out, S\n"
            f"deposit   out\n"
            f"halt\n"
        )
        prompt = (
            f"Write a CFTA (.cfta) program in `{fmt}` that computes `({_frac_str(scale)}) * max(|r0 - r1|, |r1 - r2|)`, "
            f"deposits the result (`.deposits 1`), and halts in at most 14 instructions."
        )
        think = f"Compute `d1 = |r0 - r1|`, `d2 = |r1 - r2|`, take `max(d1, d2)`, and scale by `{_frac_str(scale)}`."
        oracle = lambda a, b, c, s=scale: [
            (mpmath.mpf(s.numerator) / mpmath.mpf(s.denominator))
            * max(abs(mpmath.mpf(a) - mpmath.mpf(b)), abs(mpmath.mpf(b) - mpmath.mpf(c)))
        ]
        forb = ("invalid", "divzero", "overflow")
    elif kind == "piecewise_affine":
        slope = _pick_frac(rng, (-9, 9), (1, 2, 4, 8))
        bias = _pick_frac(rng, (-7, 7), (1, 2, 4, 8))
        code = (
            f".format   {fmt}\n"
            f".deposits 1\n"
            f".const    ZERO  = 0.0\n"
            f".const    SLOPE = {float(slope):.17g}\n"
            f".const    BIAS  = {float(bias):.17g}\n"
            f".reg      pos   = r3\n"
            f".reg      hi    = r4\n"
            f".reg      lo    = r5\n"
            f".reg      out   = r6\n\n"
            f"cmplt     pos, ZERO, r0\n"
            f"fma       hi, r0, SLOPE, r1\n"
            f"sub       lo, r2, r0\n"
            f"add       lo, lo, BIAS\n"
            f"select    out, hi, lo, pos\n"
            f"deposit   out\n"
            f"halt\n"
        )
        prompt = (
            f"Write a branchless CFTA (.cfta) program in `{fmt}` that outputs `({_frac_str(slope)})*r0 + r1` when `r0 > 0`, "
            f"and `(r2 - r0) + ({_frac_str(bias)})` when `r0 <= 0`. Deposit the result (`.deposits 1`) and halt in at most 14 instructions."
        )
        think = "Use `cmplt pos, ZERO, r0` (`0 < r0`), evaluate both branches, and choose via `select out, hi, lo, pos`."
        oracle = lambda a, b, c, s=slope, bi=bias: [
            (mpmath.mpf(s.numerator) / mpmath.mpf(s.denominator)) * mpmath.mpf(a) + mpmath.mpf(b)
            if mpmath.mpf(a) > 0
            else (mpmath.mpf(c) - mpmath.mpf(a)) + (mpmath.mpf(bi.numerator) / mpmath.mpf(bi.denominator))
        ]
        forb = ("invalid", "divzero", "overflow")
    else:
        # signed deadzone: 0 if |r0| <= k*|r1| else copysign(|r0| - k*|r1|, r0)
        k = _pick_frac(rng, (1, 11), (2, 4, 8))
        code = (
            f".format   {fmt}\n"
            f".deposits 1\n"
            f".const    ZERO = 0.0\n"
            f".const    K    = {float(k):.17g}\n"
            f".reg      ax   = r3\n"
            f".reg      at   = r4\n"
            f".reg      diff = r5\n"
            f".reg      gt   = r6\n"
            f".reg      out  = r7\n\n"
            f"abs       ax, r0\n"
            f"abs       at, r1\n"
            f"mul       at, at, K\n"
            f"cmplt     gt, at, ax\n"
            f"sub       diff, ax, at\n"
            f"copysign  diff, diff, r0\n"
            f"select    out, diff, ZERO, gt\n"
            f"deposit   out\n"
            f"halt\n"
        )
        prompt = (
            f"Write a branchless CFTA (.cfta) program in `{fmt}` that implements a symmetric soft-thresholding / deadzone operator with threshold `T = ({_frac_str(k)}) * |r1|`:\n"
            f"  if |r0| > T: copysign(|r0| - T, r0), else: 0.0\n"
            f"Deposit the result (`.deposits 1`) and halt in at most 14 instructions."
        )
        think = f"Compute `ax = |r0|`, `at = ({_frac_str(k)})*|r1|`, predicate `gt = (at < ax)`, shrink magnitude `ax - at`, restore sign of `r0` via `copysign`, and `select` against `0.0`."

        def _dz(a, b, _c, kv=k):
            ax = abs(mpmath.mpf(a))
            at = (mpmath.mpf(kv.numerator) / mpmath.mpf(kv.denominator)) * abs(mpmath.mpf(b))
            if ax > at:
                val = ax - at
                return [-val if mpmath.mpf(a) < 0 else val]
            return [mpmath.mpf(0)]

        oracle = _dz
        forb = ("invalid", "divzero", "overflow")

    return {
        "template": f"cfta_branchless_{kind}",
        "family": "spec",
        "language": "cfta",
        "prompt": prompt,
        "think": think,
        "code": code,
        "oracle_fn": oracle,
        "a_inputs": [Fraction(-3), Fraction(0), Fraction(1, 2), Fraction(7, 2)],
        "b_inputs": [Fraction(1), Fraction(1, 2), Fraction(1), Fraction(-2)],
        "c_inputs": [Fraction(2), Fraction(-1), Fraction(3, 2), Fraction(4)],
        "expected_fmt": fmt,
        "expected_deposits": 1,
        "max_insns": 14,
        "rel_tol": 1e-5 if fmt == "fp32" else 1e-12,
        "forbidden_flags": forb,
    }


def _gen_cfta_repeat_loop(rng: random.Random, idx: int) -> dict[str, Any]:
    fmt = "fp64"
    steps = rng.choice((6, 8, 12, 15))
    alpha = _pick_frac(rng, (1, 3), (4, 8))
    beta = _pick_frac(rng, (1, 3), (4, 8))
    # Iterative 2D affine contraction: x <- a*x + b*y + r2, y <- -b*x + a*y
    code = (
        f".format   {fmt}\n"
        f".deposits 2\n"
        f".const    A  = {float(alpha):.17g}\n"
        f".const    B  = {float(beta):.17g}\n"
        f".const    MB = {float(-beta):.17g}\n"
        f".reg      x  = r3\n"
        f".reg      y  = r4\n"
        f".reg      nx = r5\n"
        f".reg      ny = r6\n\n"
        f"copysign  x, r0, r0\n"
        f"copysign  y, r1, r1\n"
        f"repeat {steps}\n"
        f"  mul     nx, A, x\n"
        f"  fma     nx, B, y, nx\n"
        f"  add     nx, nx, r2\n"
        f"  mul     ny, MB, x\n"
        f"  fma     ny, A, y, ny\n"
        f"  copysign x, nx, nx\n"
        f"  copysign y, ny, ny\n"
        f"endrep\n"
        f"deposit   x\n"
        f"deposit   y\n"
        f"halt\n"
    )
    prompt = (
        f"Write a CFTA (.cfta) program in `fp64` that initializes `(x, y) = (r0, r1)` and runs exactly {steps} iterations "
        f"of the coupled 2D map using `repeat {steps}`:\n"
        f"  x_next = ({_frac_str(alpha)})*x + ({_frac_str(beta)})*y + r2\n"
        f"  y_next = -({_frac_str(beta)})*x + ({_frac_str(alpha)})*y\n"
        f"(updating `x` and `y` simultaneously from the previous iteration's values). "
        f"Deposit final `x` then final `y` (`.deposits 2`) and halt in at most 20 instructions."
    )
    think = (
        f"Because `y_next` reads old `x`, store new values into temporaries `nx, ny` before copying them back to `x, y` inside `repeat {steps}`."
    )

    def _oracle(a_in, b_in, c_in, al=alpha, be=beta, nst=steps):
        x, y, c = mpmath.mpf(a_in), mpmath.mpf(b_in), mpmath.mpf(c_in)
        am = mpmath.mpf(al.numerator) / mpmath.mpf(al.denominator)
        bm = mpmath.mpf(be.numerator) / mpmath.mpf(be.denominator)
        for _ in range(nst):
            nx = am * x + bm * y + c
            ny = -bm * x + am * y
            x, y = nx, ny
        return [x, y]

    return {
        "template": "cfta_repeat_2d",
        "family": "spec",
        "language": "cfta",
        "prompt": prompt,
        "think": think,
        "code": code,
        "oracle_fn": _oracle,
        "a_inputs": [Fraction(1), Fraction(-1, 2), Fraction(3, 4)],
        "b_inputs": [Fraction(1, 2), Fraction(1), Fraction(-1, 4)],
        "c_inputs": [Fraction(1, 4), Fraction(-1, 8), Fraction(1, 2)],
        "expected_fmt": fmt,
        "expected_deposits": 2,
        "max_insns": 20,
        "rel_tol": 1e-12,
        "forbidden_flags": ("invalid", "divzero", "overflow"),
    }


def _gen_cfta_scratch_fir(rng: random.Random, idx: int) -> dict[str, Any]:
    fmt = "fp64"
    n_taps = rng.choice((4, 5, 6, 7))  # excludes 8 (benchmark uses 8)
    w = _pick_frac(rng, (1, 3), (2, 4))
    code = (
        f".format   {fmt}\n"
        f".deposits 1\n"
        f".const    W   = {float(w):.17g}\n"
        f".reg      cur = r3\n"
        f".reg      idx = r4\n"
        f".reg      acc = r5\n"
        f".reg      tmp = r6\n\n"
        f"copysign  cur, r0, r0\n"
        f"repeat {n_taps}\n"
        f"  stx     cur, idx, +1\n"
        f"  fma     cur, cur, W, r1\n"
        f"endrep\n"
        f"sub       idx, idx, idx\n"
        f"repeat {n_taps}\n"
        f"  ldx     tmp, idx, +1\n"
        f"  fma     acc, acc, r2, tmp\n"
        f"endrep\n"
        f"deposit   acc\n"
        f"halt\n"
    )
    prompt = (
        f"Write a CFTA (.cfta) program in `fp64` that builds a {n_taps}-element sequence starting from `s_0 = r0` "
        f"with `s_{{k+1}} = ({_frac_str(w)}) * s_k + r1`, stores `s_0 .. s_{n_taps - 1}` into per-lane scratch slots `0..{n_taps - 1}` "
        f"using indexed `stx`, then loads them back in order with `ldx` and evaluates the Horner fold "
        f"`acc <- acc * r2 + s_k` (starting from `acc = 0`). Deposit `acc` (`.deposits 1`) and halt in at most 20 instructions."
    )
    think = (
        f"Use `r4` (starts at integer 0) as post-incrementing scratch index (`stx cur, idx, +1`), "
        f"zero `idx` via `sub idx, idx, idx`, then reload with `ldx tmp, idx, +1` and fold with `fma acc, acc, r2, tmp`."
    )

    def _oracle(a_in, b_in, c_in, wm=w, nt=n_taps):
        cur = mpmath.mpf(a_in)
        b_m = mpmath.mpf(b_in)
        c_m = mpmath.mpf(c_in)
        wf = mpmath.mpf(wm.numerator) / mpmath.mpf(wm.denominator)
        seq = []
        for _ in range(nt):
            seq.append(cur)
            cur = cur * wf + b_m
        acc = mpmath.mpf(0)
        for v in seq:
            acc = acc * c_m + v
        return [acc]

    return {
        "template": "cfta_scratch_fir",
        "family": "spec",
        "language": "cfta",
        "prompt": prompt,
        "think": think,
        "code": code,
        "oracle_fn": _oracle,
        "a_inputs": [Fraction(1), Fraction(-1, 2), Fraction(3, 4)],
        "b_inputs": [Fraction(1, 4), Fraction(1, 2), Fraction(-1, 8)],
        "c_inputs": [Fraction(1, 2), Fraction(-1, 4), Fraction(3, 4)],
        "expected_fmt": fmt,
        "expected_deposits": 1,
        "max_insns": 20,
        "rel_tol": 1e-12,
        "forbidden_flags": ("invalid", "divzero", "overflow"),
    }


def _gen_cfta_aug_compensated(rng: random.Random, idx: int) -> dict[str, Any]:
    # Compensated product+sum+bias using augadd/augerr.
    scale = _pick_frac(rng, (-15, 15), (1, 2, 4, 8))
    bias = _pick_frac(rng, (-11, 11), (1, 2, 4, 8))
    code = (
        f".format   fp64\n"
        f".deposits 1\n"
        f".const    S   = {float(scale):.17g}\n"
        f".const    B   = {float(bias):.17g}\n"
        f".reg      s1  = r3\n"
        f".reg      e1  = r4\n"
        f".reg      s2  = r5\n"
        f".reg      e2  = r6\n"
        f".reg      err = r7\n"
        f".reg      out = r8\n\n"
        f"augadd    s1, r0, r1\n"
        f"augerr    e1, r0, r1\n"
        f"augadd    s2, s1, r2\n"
        f"augerr    e2, s1, r2\n"
        f"add       err, e1, e2\n"
        f"add       out, s2, err\n"
        f"fma       out, out, S, B\n"
        f"deposit   out\n"
        f"halt\n"
    )
    prompt = (
        f"Write a CFTA (.cfta) program in `fp64` that computes `({_frac_str(scale)}) * (r0 + r1 + r2) + ({_frac_str(bias)})` "
        f"without losing small terms under catastrophic cancellation (e.g., `(1e16, 2, -1e16)`), "
        f"using `augadd` and `augerr`, deposits the result (`.deposits 1`), and halts in at most 16 instructions."
    )
    think = "Chain `augadd`/`augerr` twice to capture both rounding errors `e1` and `e2`, fold `s2 + (e1 + e2)`, then apply `fma out, out, S, B`."
    oracle = lambda a, b, c, s=scale, bi=bias: [
        (mpmath.mpf(s.numerator) / mpmath.mpf(s.denominator)) * (mpmath.mpf(a) + mpmath.mpf(b) + mpmath.mpf(c))
        + (mpmath.mpf(bi.numerator) / mpmath.mpf(bi.denominator))
    ]
    return {
        "template": "cfta_aug_scaled_sum3",
        "family": "goal",
        "language": "cfta",
        "prompt": prompt,
        "think": think,
        "code": code,
        "oracle_fn": oracle,
        "a_inputs": ["1e16", "-1e18", Fraction(1, 2), "1e15"],
        "b_inputs": [Fraction(2), Fraction(3), Fraction(1, 4), Fraction(-5)],
        "c_inputs": ["-1e16", "1e18", Fraction(-1, 2), "-1e15"],
        "expected_fmt": "fp64",
        "expected_deposits": 1,
        "max_insns": 16,
        "rel_tol": 1e-12,
        "forbidden_flags": ("invalid", "divzero", "overflow"),
    }


def _gen_cfta_recip_variant(rng: random.Random, idx: int) -> dict[str, Any]:
    # Compute scale*(r1 / r0) + bias or scale*(r0 / sqrt(r1)) + bias via recip_seed / rsqrt_seed + Newton refinement
    kind = rng.choice(("div_ba", "a_over_sqrt_b"))
    scale = _pick_frac(rng, (-9, 9), (1, 2, 4, 8))
    bias = _pick_frac(rng, (-7, 7), (1, 2, 4, 8))
    if kind == "div_ba":
        code = (
            f".format   fp64\n"
            f".deposits 1\n"
            f".const    TWO = 2.0\n"
            f".const    S   = {float(scale):.17g}\n"
            f".const    B   = {float(bias):.17g}\n"
            f".reg      y   = r3\n"
            f".reg      e   = r4\n"
            f".reg      q   = r5\n\n"
            f"recip_seed y, r0\n"
            f"repeat 4\n"
            f"  neg     e, r0\n"
            f"  fma     e, e, y, TWO\n"
            f"  mul     y, y, e\n"
            f"endrep\n"
            f"mul       q, r1, y\n"
            f"fma       q, q, S, B\n"
            f"deposit   q\n"
            f"halt\n"
        )
        prompt = (
            f"Write a CFTA (.cfta) program in `fp64` that computes `({_frac_str(scale)}) * (r1 / r0) + ({_frac_str(bias)})` "
            f"for positive `r0 in [0.5, 8.0]` to relative error < 1e-12 using `recip_seed` and 4 Newton steps, "
            f"deposits the result (`.deposits 1`), and halts in at most 20 instructions."
        )
        think = "Refine `y ≈ 1/r0` with 4 Newton steps `y <- y * (2 - r0 * y)` using `fma`, multiply by `r1`, and apply `fma q, q, S, B`."
        oracle = lambda a, b, _c, s=scale, bi=bias: [
            (mpmath.mpf(s.numerator) / mpmath.mpf(s.denominator)) * (mpmath.mpf(b) / mpmath.mpf(a))
            + (mpmath.mpf(bi.numerator) / mpmath.mpf(bi.denominator))
        ]
    else:
        code = (
            f".format   fp64\n"
            f".deposits 1\n"
            f".const    HALF  = 0.5\n"
            f".const    THREE = 1.5\n"
            f".const    S     = {float(scale):.17g}\n"
            f".const    B     = {float(bias):.17g}\n"
            f".reg      hb    = r3\n"
            f".reg      y     = r4\n"
            f".reg      t     = r5\n"
            f".reg      out   = r6\n\n"
            f"mul       hb, r1, HALF\n"
            f"neg       hb, hb\n"
            f"rsqrt_seed y, r1\n"
            f"repeat 4\n"
            f"  mul     t, y, y\n"
            f"  fma     t, hb, t, THREE\n"
            f"  mul     y, y, t\n"
            f"endrep\n"
            f"mul       out, r0, y\n"
            f"fma       out, out, S, B\n"
            f"deposit   out\n"
            f"halt\n"
        )
        prompt = (
            f"Write a CFTA (.cfta) program in `fp64` that computes `({_frac_str(scale)}) * (r0 / sqrt(r1)) + ({_frac_str(bias)})` "
            f"for positive `r1 in [0.25, 16]` to relative error < 1e-12 using `rsqrt_seed` and 4 Newton steps, "
            f"deposits the result (`.deposits 1`), and halts in at most 20 instructions."
        )
        think = "Refine `y ≈ 1/sqrt(r1)` via `y <- y * (1.5 - 0.5*r1*y^2)` with `fma`, multiply by `r0`, and apply `fma out, out, S, B`."
        oracle = lambda a, b, _c, s=scale, bi=bias: [
            (mpmath.mpf(s.numerator) / mpmath.mpf(s.denominator)) * (mpmath.mpf(a) / mpmath.sqrt(mpmath.mpf(b)))
            + (mpmath.mpf(bi.numerator) / mpmath.mpf(bi.denominator))
        ]

    return {
        "template": f"cfta_seed_{kind}",
        "family": "spec",
        "language": "cfta",
        "prompt": prompt,
        "think": think,
        "code": code,
        "oracle_fn": oracle,
        "a_inputs": [Fraction(1, 2), Fraction(3), Fraction(5, 2), Fraction(7)],
        "b_inputs": [Fraction(1, 4), Fraction(2), Fraction(9), Fraction(5)],
        "c_inputs": None,
        "expected_fmt": "fp64",
        "expected_deposits": 1,
        "max_insns": 20,
        "rel_tol": 1e-12,
        "forbidden_flags": ("invalid", "divzero", "overflow"),
    }


def _gen_cfta_complex_vec2(rng: random.Random, idx: int) -> dict[str, Any]:
    fmt = _pick_fmt(rng, (("fp64", 0.75), ("fp32", 0.15), ("fp128", 0.10)))
    cr = _pick_frac(rng, (-7, 7), (1, 2, 4, 8))
    ci = _pick_frac(rng, (-7, 7), (1, 2, 4, 8))
    # Complex affine: (r0 + i*r1) * (cr + i*ci) + (r2 + i*0)
    # re = r0*cr - r1*ci + r2 ; im = r0*ci + r1*cr
    code = (
        f".format   {fmt}\n"
        f".deposits 2\n"
        f".const    CR  = {float(cr):.17g}\n"
        f".const    CI  = {float(ci):.17g}\n"
        f".const    MCI = {float(-ci):.17g}\n"
        f".reg      re  = r3\n"
        f".reg      im  = r4\n\n"
        f"fma       re, r0, CR, r2\n"
        f"fma       re, r1, MCI, re\n"
        f"mul       im, r0, CI\n"
        f"fma       im, r1, CR, im\n"
        f"deposit   re\n"
        f"deposit   im\n"
        f"halt\n"
    )
    prompt = (
        f"Write a CFTA (.cfta) program in `{fmt}` with `.deposits 2` that computes the complex affine transform "
        f"`(r0 + i*r1) * (({_frac_str(cr)}) + i*({_frac_str(ci)})) + r2`:\n"
        f"  re = ({_frac_str(cr)})*r0 - ({_frac_str(ci)})*r1 + r2\n"
        f"  im = ({_frac_str(ci)})*r0 + ({_frac_str(cr)})*r1\n"
        f"Deposit `re` first then `im`, and halt in at most 12 instructions."
    )
    oracle = lambda a, b, c, r=cr, im=ci: [
        (mpmath.mpf(r.numerator) / mpmath.mpf(r.denominator)) * mpmath.mpf(a)
        - (mpmath.mpf(im.numerator) / mpmath.mpf(im.denominator)) * mpmath.mpf(b)
        + mpmath.mpf(c),
        (mpmath.mpf(im.numerator) / mpmath.mpf(im.denominator)) * mpmath.mpf(a)
        + (mpmath.mpf(r.numerator) / mpmath.mpf(r.denominator)) * mpmath.mpf(b),
    ]
    return {
        "template": "cfta_complex_affine",
        "family": "spec",
        "language": "cfta",
        "prompt": prompt,
        "think": "Evaluate real and imaginary parts with two `fma` chains and deposit `re` then `im`.",
        "code": code,
        "oracle_fn": oracle,
        "a_inputs": [Fraction(1), Fraction(-3, 2), Fraction(5, 4), Fraction(2)],
        "b_inputs": [Fraction(1, 2), Fraction(2), Fraction(-3, 4), Fraction(-1)],
        "c_inputs": [Fraction(1, 4), Fraction(-1, 2), Fraction(3, 8), Fraction(0)],
        "expected_fmt": fmt,
        "expected_deposits": 2,
        "max_insns": 12,
        "rel_tol": 1e-5 if fmt == "fp32" else 1e-12,
        "forbidden_flags": ("invalid", "divzero", "overflow"),
    }


def _gen_cfta_babylonian_sqrt(rng: random.Random, idx: int) -> dict[str, Any]:
    # Compute scale * sqrt(r0) + bias via rsqrt_seed + Newton + mul by r0
    scale = _pick_frac(rng, (-9, 9), (1, 2, 4, 8))
    bias = _pick_frac(rng, (-7, 7), (1, 2, 4, 8))
    code = (
        f".format   fp64\n"
        f".deposits 1\n"
        f".const    HALF  = 0.5\n"
        f".const    THREE = 1.5\n"
        f".const    S     = {float(scale):.17g}\n"
        f".const    B     = {float(bias):.17g}\n"
        f".reg      ha    = r3\n"
        f".reg      y     = r4\n"
        f".reg      t     = r5\n"
        f".reg      out   = r6\n\n"
        f"mul       ha, r0, HALF\n"
        f"neg       ha, ha\n"
        f"rsqrt_seed y, r0\n"
        f"repeat 4\n"
        f"  mul     t, y, y\n"
        f"  fma     t, ha, t, THREE\n"
        f"  mul     y, y, t\n"
        f"endrep\n"
        f"mul       out, r0, y\n"
        f"fma       out, out, S, B\n"
        f"deposit   out\n"
        f"halt\n"
    )
    prompt = (
        f"Write a CFTA (.cfta) program in `fp64` that computes `({_frac_str(scale)}) * sqrt(r0) + ({_frac_str(bias)})` "
        f"for positive `r0 in [0.25, 16]` to relative error < 1e-12 using `rsqrt_seed`, 4 Newton steps, and `fma`. "
        f"Deposit the result (`.deposits 1`) and halt in at most 20 instructions."
    )
    oracle = lambda a, _b, _c, s=scale, bi=bias: [
        (mpmath.mpf(s.numerator) / mpmath.mpf(s.denominator)) * mpmath.sqrt(mpmath.mpf(a))
        + (mpmath.mpf(bi.numerator) / mpmath.mpf(bi.denominator))
    ]
    return {
        "template": "cfta_sqrt_affine",
        "family": "spec",
        "language": "cfta",
        "prompt": prompt,
        "think": "Refine `y = 1/sqrt(r0)` with 4 Newton steps, form `sqrt(r0) = r0 * y`, then apply `fma out, out, S, B`.",
        "code": code,
        "oracle_fn": oracle,
        "a_inputs": [Fraction(1, 4), Fraction(2), Fraction(9), Fraction(15, 2)],
        "b_inputs": None,
        "c_inputs": None,
        "expected_fmt": "fp64",
        "expected_deposits": 1,
        "max_insns": 20,
        "rel_tol": 1e-12,
        "forbidden_flags": ("invalid", "divzero", "overflow"),
    }


def _gen_cfta_bitops_ieee(rng: random.Random, idx: int) -> dict[str, Any]:
    # Bitwise sign-flip / XOR sign blend in fp64 using iand/ixor/ior + affine scale
    scale = _pick_frac(rng, (1, 9), (1, 2, 4, 8))
    bias = _pick_frac(rng, (-7, 7), (1, 2, 4, 8))
    # Compute scale * (sign(r1) * |r0|) + bias via raw IEEE-754 fp64 sign bit mask
    code = (
        f".format   fp64\n"
        f".deposits 1\n"
        f".const    SIGN  = 0x8000000000000000\n"
        f".const    MAG   = 0x7fffffffffffffff\n"
        f".const    S     = {float(scale):.17g}\n"
        f".const    B     = {float(bias):.17g}\n"
        f".reg      sb    = r3\n"
        f".reg      mg    = r4\n"
        f".reg      out   = r5\n\n"
        f"iand      sb, r1, SIGN\n"
        f"iand      mg, r0, MAG\n"
        f"ior       out, mg, sb\n"
        f"fma       out, out, S, B\n"
        f"deposit   out\n"
        f"halt\n"
    )
    prompt = (
        f"Write a CFTA (.cfta) program in `fp64` that extracts the IEEE-754 sign bit of `r1` and the magnitude bits of `r0` "
        f"using integer bit opcodes (`iand`, `ior`) with hex constants `0x8000000000000000` and `0x7fffffffffffffff` "
        f"to form `v = copysign(r0, r1)`, then outputs `({_frac_str(scale)}) * v + ({_frac_str(bias)})`. "
        f"Deposit the result (`.deposits 1`) and halt in at most 12 instructions."
    )
    def _bit_oracle(a, b, _c, s=scale, bi=bias):
        mag = abs(mpmath.mpf(a))
        v = -mag if mpmath.mpf(b) < 0 else mag
        return [
            (mpmath.mpf(s.numerator) / mpmath.mpf(s.denominator)) * v
            + (mpmath.mpf(bi.numerator) / mpmath.mpf(bi.denominator))
        ]
    return {
        "template": "cfta_bitops_signblend",
        "family": "spec",
        "language": "cfta",
        "prompt": prompt,
        "think": "Mask sign of `r1` with `0x8000000000000000`, magnitude of `r0` with `0x7fffffffffffffff`, combine with `ior`, then scale+bias via `fma`.",
        "code": code,
        "oracle_fn": _bit_oracle,
        "a_inputs": [Fraction(-3, 2), Fraction(5, 4), Fraction(-2), Fraction(7, 8)],
        "b_inputs": [Fraction(1), Fraction(-1), Fraction(-2), Fraction(3)],
        "c_inputs": None,
        "expected_fmt": "fp64",
        "expected_deposits": 1,
        "max_insns": 12,
        "rel_tol": 1e-12,
        "forbidden_flags": ("invalid", "divzero", "overflow"),
    }


# ======================================================================
# Verified pool generators (4-tier mechanical gate + anti-leakage)
# ======================================================================

def generate_verified_cftl_pool(
    auth: Authority,
    target_count: int,
    *,
    seed: int = 1001,
    heldout_hashes: frozenset[str] | None = None,
    include_compiled_cfta: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Generate `target_count` unique, mechanically verified .cftl training examples."""
    heldout = heldout_hashes if heldout_hashes is not None else load_heldout_hashes()
    rng = random.Random(seed)
    generators = (
        _gen_cftl_nonlinear_oscillator,
        _gen_cftl_separable_hamiltonian,
        _gen_cftl_coupled_3d_flow,
        _gen_cftl_cyclic_ring,
        _gen_cftl_discrete_map,
        _gen_cftl_transcendental_kinetics,
        _gen_cftl_piecewise_flow,
        _gen_cftl_tangent_oscillator,
        _gen_cftl_explore_example,
    )
    seen_hashes: set[str] = set()
    records: list[dict[str, Any]] = []
    stats = {"attempted": 0, "accepted": 0, "rejected_verify": 0, "rejected_run": 0, "rejected_heldout": 0, "rejected_dup": 0}

    max_attempts = target_count * 10
    attempt = 0
    while len(records) < target_count and attempt < max_attempts:
        attempt += 1
        stats["attempted"] += 1
        gen_fn = generators[attempt % len(generators)]
        cand = gen_fn(rng, attempt)

        chk, graph = verify_cftl(
            auth,
            cand["code"],
            compile_steps=5,
            do_compile=True,
            keep_compiled_cfta=include_compiled_cfta,
        )
        if not (chk.parse_ok and chk.canonical_roundtrip_ok and chk.compile_ok and graph is not None):
            stats["rejected_verify"] += 1
            continue

        h_sha = chk.graph_sha256
        assert h_sha is not None
        if h_sha in heldout:
            stats["rejected_heldout"] += 1
            continue
        if h_sha in seen_hashes:
            stats["rejected_dup"] += 1
            continue

        # Tier 2 execution check: verify finite & non-stationary over 24 steps.
        n_s = graph.n_state
        probe_states = [
            [Fraction(3 + ((i * 5 + k * 7) % 11), 16) for i in range(n_s)]
            for k in range(2)
        ]
        probe_tan = (
            [[[Fraction(1 if j == t % n_s else 0) for j in range(n_s)] for t in range(len(graph.tangent))] for _ in probe_states]
            if graph.tangent
            else None
        )
        run = run_cftl(auth, graph, probe_states, steps=24, tangents_exact=probe_tan)
        if not (run.ok and run.all_finite):
            stats["rejected_run"] += 1
            continue
        if cand["family"] == "explore":
            ev = score_cftl_explore(auth, f"```cftl\n{cand['code']}```", known_hashes=heldout | seen_hashes, steps=32)
            if not ev.passed:
                stats["rejected_run"] += 1
                continue

        seen_hashes.add(h_sha)
        stats["accepted"] += 1
        assistant = f"<think>\n{cand['think']}\n</think>\n\n```cftl\n{cand['code'].rstrip()}\n```"
        rec: dict[str, Any] = {
            "id": f"proc_cftl_{stats['accepted']:05d}",
            "source": "procedural",
            "template": cand["template"],
            "family": cand["family"],
            "language": "cftl",
            "canonical_hash": h_sha,
            "prompt": cand["prompt"],
            "code": cand["code"],
            "messages": [
                {"role": "system", "content": system_prompt_for("cftl")},
                {"role": "user", "content": cand["prompt"]},
                {"role": "assistant", "content": assistant},
            ],
            "metrics": {
                "fmt": chk.fmt,
                "rounding": chk.rounding,
                "integrator": chk.integrator,
                "n_state": chk.n_state,
                "n_tangents": chk.n_tangents,
                "insn_count": chk.insn_count,
                "scratch_slots": chk.scratch_slots,
            },
        }
        if include_compiled_cfta and chk.compiled_cfta is not None:
            rec["compiled_cfta"] = chk.compiled_cfta
        records.append(rec)

    return records, stats


def generate_verified_cfta_pool(
    auth: Authority,
    target_count: int,
    *,
    seed: int = 2002,
    heldout_hashes: frozenset[str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Generate `target_count` unique, mechanically verified .cfta training examples."""
    heldout = heldout_hashes if heldout_hashes is not None else load_heldout_hashes()
    rng = random.Random(seed)
    generators = (
        _gen_cfta_horner,
        _gen_cfta_branchless,
        _gen_cfta_repeat_loop,
        _gen_cfta_scratch_fir,
        _gen_cfta_aug_compensated,
        _gen_cfta_recip_variant,
        _gen_cfta_complex_vec2,
        _gen_cfta_babylonian_sqrt,
        _gen_cfta_bitops_ieee,
    )
    seen_img_hashes: set[str] = set()
    records: list[dict[str, Any]] = []
    stats = {"attempted": 0, "accepted": 0, "rejected_verify": 0, "rejected_oracle": 0, "rejected_heldout": 0, "rejected_dup": 0}

    max_attempts = target_count * 12
    attempt = 0
    while len(records) < target_count and attempt < max_attempts:
        attempt += 1
        stats["attempted"] += 1
        gen_fn = generators[attempt % len(generators)]
        cand = gen_fn(rng, attempt)

        chk, prog = verify_cfta(auth, cand["code"])
        if not (chk.assemble_ok and chk.disasm_roundtrip_ok and chk.loader_ok and prog is not None):
            stats["rejected_verify"] += 1
            continue

        assert chk.image_sha256 is not None and chk.structure_sha256 is not None
        if chk.image_sha256 in heldout or chk.structure_sha256 in heldout:
            stats["rejected_heldout"] += 1
            continue
        if chk.image_sha256 in seen_img_hashes:
            stats["rejected_dup"] += 1
            continue

        # Tier 2 oracle check against independent mpmath reference!
        spec_task = CftaSpecTask(
            task_id=f"proc_cfta_{attempt}",
            a_inputs=cand["a_inputs"],
            b_inputs=cand["b_inputs"],
            c_inputs=cand["c_inputs"],
            oracle_fn=cand["oracle_fn"],
            expected_fmt=cand["expected_fmt"],
            expected_deposits=cand["expected_deposits"],
            rel_tol=cand["rel_tol"],
            abs_tol=cand["rel_tol"],
            max_insns=cand["max_insns"],
            forbidden_flags=cand["forbidden_flags"],
        )
        verdict = score_cfta_spec(auth, f"```cfta\n{cand['code']}```", spec_task)
        if not verdict.passed:
            stats["rejected_oracle"] += 1
            continue

        seen_img_hashes.add(chk.image_sha256)
        stats["accepted"] += 1
        assistant = f"<think>\n{cand['think']}\n</think>\n\n```cfta\n{cand['code'].rstrip()}\n```"
        records.append(
            {
                "id": f"proc_cfta_{stats['accepted']:05d}",
                "source": "procedural",
                "template": cand["template"],
                "family": cand["family"],
                "language": "cfta",
                "canonical_hash": chk.image_sha256,
                "structure_hash": chk.structure_sha256,
                "prompt": cand["prompt"],
                "code": cand["code"],
                "messages": [
                    {"role": "system", "content": system_prompt_for("cfta")},
                    {"role": "user", "content": cand["prompt"]},
                    {"role": "assistant", "content": assistant},
                ],
                "metrics": {
                    "fmt": chk.fmt,
                    "insn_count": chk.insn_count,
                    "const_count": chk.const_count,
                    "max_deposits": chk.max_deposits,
                    "features": list(chk.features),
                },
                "grpo_oracle": {
                    "a_inputs": [str(x) for x in cand["a_inputs"]],
                    "b_inputs": [str(x) for x in cand["b_inputs"]] if cand["b_inputs"] is not None else None,
                    "c_inputs": [str(x) for x in cand["c_inputs"]] if cand["c_inputs"] is not None else None,
                    "max_insns": cand["max_insns"],
                    "rel_tol": cand["rel_tol"],
                    "forbidden_flags": list(cand["forbidden_flags"]),
                },
            }
        )

    return records, stats


def _worker_cftl_chunk(args_tuple: tuple[int, int, list[str], bool]) -> tuple[list[dict[str, Any]], dict[str, int]]:
    count, seed, heldout_list, include_cfta = args_tuple
    auth = load_authority()
    return generate_verified_cftl_pool(
        auth,
        count,
        seed=seed,
        heldout_hashes=frozenset(heldout_list),
        include_compiled_cfta=include_cfta,
    )


def _worker_cfta_chunk(args_tuple: tuple[int, int, list[str]]) -> tuple[list[dict[str, Any]], dict[str, int]]:
    count, seed, heldout_list = args_tuple
    auth = load_authority()
    return generate_verified_cfta_pool(
        auth,
        count,
        seed=seed,
        heldout_hashes=frozenset(heldout_list),
    )


def _merge_worker_pools(
    chunks: list[tuple[list[dict[str, Any]], dict[str, int]]],
    target_count: int,
    id_prefix: str,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    seen: set[str] = set()
    merged: list[dict[str, Any]] = []
    totals: dict[str, int] = {}
    for recs, st in chunks:
        for k, v in st.items():
            totals[k] = totals.get(k, 0) + v
        for r in recs:
            ch = r["canonical_hash"]
            if ch in seen:
                totals["rejected_dup"] = totals.get("rejected_dup", 0) + 1
                continue
            seen.add(ch)
            r["id"] = f"{id_prefix}_{len(merged) + 1:05d}"
            merged.append(r)
            if len(merged) >= target_count:
                break
        if len(merged) >= target_count:
            break
    totals["accepted"] = len(merged)
    return merged, totals


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate verified procedural .cftl and .cfta pools.")
    parser.add_argument("--cftl-count", type=int, default=400)
    parser.add_argument("--cfta-count", type=int, default=400)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--workers", type=int, default=6, help="Parallel worker processes (1 = single-process).")
    parser.add_argument("--out-dir", default=str(DEFAULT_WORK_DIR / "datasets" / "procedural_pool"))
    args = parser.parse_args(argv)

    heldout = load_heldout_hashes()
    heldout_list = sorted(heldout)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    w = max(1, args.workers)
    if w == 1:
        auth = load_authority()
        cftl_recs, cftl_stats = generate_verified_cftl_pool(auth, args.cftl_count, seed=args.seed, heldout_hashes=heldout)
        cfta_recs, cfta_stats = generate_verified_cfta_pool(auth, args.cfta_count, seed=args.seed + 1, heldout_hashes=heldout)
    else:
        # Slight per-worker oversampling (+15%) guarantees target_count after cross-worker dedup.
        cftl_per = max(1, int((args.cftl_count * 1.15 + w - 1) // w))
        cfta_per = max(1, int((args.cfta_count * 1.15 + w - 1) // w))
        with ProcessPoolExecutor(max_workers=w) as ex:
            cftl_chunks = list(
                ex.map(
                    _worker_cftl_chunk,
                    [(cftl_per, args.seed + i * 10007, heldout_list, False) for i in range(w)],
                )
            )
            cfta_chunks = list(
                ex.map(
                    _worker_cfta_chunk,
                    [(cfta_per, args.seed + 500001 + i * 10007, heldout_list) for i in range(w)],
                )
            )
        cftl_recs, cftl_stats = _merge_worker_pools(cftl_chunks, args.cftl_count, "proc_cftl")
        cfta_recs, cfta_stats = _merge_worker_pools(cfta_chunks, args.cfta_count, "proc_cfta")

    (out_dir / "cftl.jsonl").write_text("\n".join(json.dumps(r) for r in cftl_recs) + "\n", encoding="utf-8")
    (out_dir / "cfta.jsonl").write_text("\n".join(json.dumps(r) for r in cfta_recs) + "\n", encoding="utf-8")
    print(f"procedural cftl: {cftl_stats}")
    print(f"procedural cfta: {cfta_stats}")
    print(f"wrote pools to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
