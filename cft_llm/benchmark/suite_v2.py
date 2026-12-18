"""Expanded 90-task frozen benchmark suite (`benchmark_v2`) for cft-llm.

Exact 3x scaling of every cell in `benchmark_v1` (30 tasks):
  - Original 30 frozen `benchmark_v1` tasks (exact nested `v1` subset)
  - 60 brand-new held-out tasks (`v2_new`):
      * 12 shared spec tasks (6 .cftl + 6 .cfta pairs)
      * 10 cftl-native spec tasks + 10 cfta-native spec tasks
      * 8 cftl-native goal tasks + 8 cfta-native goal tasks
      * 6 cftl-native explore tasks + 6 cfta-native explore tasks

Total = 90 tasks (45 .cftl + 45 .cfta; 48 spec + 24 goal + 18 explore;
18 shared + 36 cftl-native + 36 cfta-native).
Every task has an independent `mpmath` or mechanical `cft-fp256` verifier
and a passing reference solution audited for 0% leakage against all 4,689
packaged training traces and `cft-fp256/programs/`.
"""

from __future__ import annotations

from decimal import Decimal
from fractions import Fraction
import json
from pathlib import Path
from typing import Any

import mpmath

from ..verify import (
    CftaSpecTask,
    CftlSpecTask,
    score_cfta_explore,
    score_cfta_spec,
    score_cftl_explore,
    score_cftl_goal_positive_lyapunov,
    score_cftl_goal_precision_divergence,
    score_cftl_goal_rounding_divergence,
    score_cftl_spec,
)
from .suite import BenchmarkTask, _rk4_generic, _sv_generic, build_benchmark, load_heldout_hashes


# ======================================================================
# Independent mathematical oracles for the 60 new v2 tasks
# ======================================================================

def _oracle_cubic_map(init_state: list[mpmath.mpf], steps: int) -> list[mpmath.mpf]:
    with mpmath.workdps(70):
        x = mpmath.mpf(init_state[0])
        a = mpmath.mpf(3) / mpmath.mpf(2)
        b = mpmath.mpf(1) / mpmath.mpf(2)
        for _ in range(steps):
            x = a * x - b * x * x * x
        return [x]


def _oracle_cubic_map_cfta(a, _b, _c):
    return _oracle_cubic_map([a], 12)


def _oracle_sho_euler(init_state: list[mpmath.mpf], steps: int) -> list[mpmath.mpf]:
    with mpmath.workdps(70):
        x = mpmath.mpf(init_state[0])
        v = mpmath.mpf(init_state[1])
        h = mpmath.mpf(1) / mpmath.mpf(16)
        w2 = mpmath.mpf(9) / mpmath.mpf(4)
        for _ in range(steps):
            nx = x + h * v
            nv = v - h * w2 * x
            x, v = nx, nv
        return [x, v]


def _oracle_sho_euler_cfta(a, b, _c):
    return _oracle_sho_euler([a, b], 8)


def _oracle_horner5_odd(init_state: list[mpmath.mpf], steps: int) -> list[mpmath.mpf]:
    with mpmath.workdps(70):
        x = mpmath.mpf(init_state[0])
        for _ in range(steps):
            x2 = x * x
            p = (mpmath.mpf(1) / 7) * x2 - (mpmath.mpf(1) / 5)
            p = p * x2 + (mpmath.mpf(3) / 4)
            x = p * x - mpmath.mpf(1) / 8
        return [x]


def _oracle_horner5_odd_cfta(a, _b, _c):
    return _oracle_horner5_odd([a], 1)


def _oracle_coupled_rot(init_state: list[mpmath.mpf], steps: int) -> list[mpmath.mpf]:
    with mpmath.workdps(70):
        x = mpmath.mpf(init_state[0])
        y = mpmath.mpf(init_state[1])
        c = mpmath.mpf(7) / mpmath.mpf(8)
        s = mpmath.mpf(1) / mpmath.mpf(4)
        for _ in range(steps):
            nx = c * x - s * y
            ny = s * x + c * y
            x, y = nx, ny
        return [x, y]


def _oracle_coupled_rot_cfta(a, b, _c):
    return _oracle_coupled_rot([a, b], 10)


def _oracle_quad_rec(init_state: list[mpmath.mpf], steps: int) -> list[mpmath.mpf]:
    with mpmath.workdps(70):
        x = mpmath.mpf(init_state[0])
        for _ in range(steps):
            x = x * x - (mpmath.mpf(3) / 4) * x + mpmath.mpf(1) / 8
        return [x]


def _oracle_quad_rec_cfta(a, _b, _c):
    return _oracle_quad_rec([a], 8)


def _oracle_biquad_step(init_state: list[mpmath.mpf], steps: int) -> list[mpmath.mpf]:
    with mpmath.workdps(70):
        x = mpmath.mpf(init_state[0])
        y = mpmath.mpf(init_state[1])
        for _ in range(steps):
            nx = (mpmath.mpf(3) / 4) * x - (mpmath.mpf(1) / 8) * y + mpmath.mpf(1) / 4
            ny = x
            x, y = nx, ny
        return [x, y]


def _oracle_biquad_step_cfta(a, b, _c):
    return _oracle_biquad_step([a, b], 8)


def _oracle_rossler(init_state: list[mpmath.mpf], steps: int) -> list[mpmath.mpf]:
    with mpmath.workdps(70):
        a = mpmath.mpf(1) / 5
        b = mpmath.mpf(1) / 5
        c = mpmath.mpf(57) / 10
        h = mpmath.mpf(1) / 32
        return _rk4_generic(
            lambda s: [-s[1] - s[2], s[0] + a * s[1], b + s[2] * (s[0] - c)],
            init_state,
            h,
            steps,
        )


def _oracle_vanderpol(init_state: list[mpmath.mpf], steps: int) -> list[mpmath.mpf]:
    with mpmath.workdps(70):
        mu = mpmath.mpf(3) / 2
        h = mpmath.mpf(1) / 32
        return _rk4_generic(
            lambda s: [s[1], mu * (1 - s[0] * s[0]) * s[1] - s[0]],
            init_state,
            h,
            steps,
        )


def _oracle_lotka_volterra(init_state: list[mpmath.mpf], steps: int) -> list[mpmath.mpf]:
    with mpmath.workdps(70):
        alpha = mpmath.mpf(3) / 2
        beta = mpmath.mpf(1)
        gamma = mpmath.mpf(3) / 4
        delta = mpmath.mpf(1) / 2
        h = mpmath.mpf(1) / 32
        return _rk4_generic(
            lambda s: [alpha * s[0] - beta * s[0] * s[1], delta * s[0] * s[1] - gamma * s[1]],
            init_state,
            h,
            steps,
        )


def _oracle_duffing_sv(init_state: list[mpmath.mpf], steps: int) -> list[mpmath.mpf]:
    with mpmath.workdps(90):
        h = mpmath.mpf(1) / 32
        return _sv_generic(lambda q: [q[0] - q[0] * q[0] * q[0]], init_state, h, steps)


def _oracle_toda3_sv(init_state: list[mpmath.mpf], steps: int) -> list[mpmath.mpf]:
    with mpmath.workdps(70):
        h = mpmath.mpf(1) / 32
        def acc(q):
            out = []
            for i in range(3):
                qm = q[(i - 1) % 3]
                qp = q[(i + 1) % 3]
                out.append(mpmath.exp(qm - q[i]) - mpmath.exp(q[i] - qp))
            return out
        return _sv_generic(acc, init_state, h, steps)


def _oracle_chen_fp32(init_state: list[mpmath.mpf], steps: int) -> list[mpmath.mpf]:
    with mpmath.workdps(70):
        a, b, c = mpmath.mpf(35), mpmath.mpf(3), mpmath.mpf(28)
        h = mpmath.mpf(1) / 128
        return _rk4_generic(
            lambda s: [a * (s[1] - s[0]), (c - a) * s[0] - s[0] * s[2] + c * s[1], s[0] * s[1] - b * s[2]],
            init_state,
            h,
            steps,
        )


def _oracle_brusselator(init_state: list[mpmath.mpf], steps: int) -> list[mpmath.mpf]:
    with mpmath.workdps(70):
        a, b = mpmath.mpf(1), mpmath.mpf(3)
        h = mpmath.mpf(1) / 32
        return _rk4_generic(
            lambda s: [a - (b + 1) * s[0] + s[0] * s[0] * s[1], b * s[0] - s[0] * s[0] * s[1]],
            init_state,
            h,
            steps,
        )


def _oracle_thomas(init_state: list[mpmath.mpf], steps: int) -> list[mpmath.mpf]:
    with mpmath.workdps(70):
        b = mpmath.mpf(1) / 5
        h = mpmath.mpf(1) / 16
        return _rk4_generic(
            lambda s: [mpmath.sin(s[1]) - b * s[0], mpmath.sin(s[2]) - b * s[1], mpmath.sin(s[0]) - b * s[2]],
            init_state,
            h,
            steps,
        )


def _oracle_fpu_ring6(init_state: list[mpmath.mpf], steps: int) -> list[mpmath.mpf]:
    with mpmath.workdps(70):
        h = mpmath.mpf(1) / 32
        alpha = mpmath.mpf(1) / 4
        def acc(q):
            out = []
            for i in range(6):
                dr = q[(i + 1) % 6] - q[i]
                dl = q[i] - q[(i - 1) % 6]
                out.append((dr - dl) + alpha * (dr * dr - dl * dl))
            return out
        return _sv_generic(acc, init_state, h, steps)


def _oracle_duffing_damped_rup(init_state: list[mpmath.mpf], steps: int) -> list[mpmath.mpf]:
    with mpmath.workdps(70):
        h = mpmath.mpf(1) / 32
        return _rk4_generic(
            lambda s: [s[1], -s[0] - (mpmath.mpf(1) / 2) * s[0] * s[0] * s[0] - (mpmath.mpf(1) / 8) * s[1]],
            init_state,
            h,
            steps,
        )


# --- CFTA v2 spec & goal oracles ---

def _oracle_cbrt(a, _b, _c):
    with mpmath.workdps(80):
        return [mpmath.cbrt(mpmath.mpf(a))]


def _oracle_quad_larger_root(a, b, c):
    with mpmath.workdps(80):
        a, b, c = mpmath.mpf(a), mpmath.mpf(b), mpmath.mpf(c)
        return [(-b + mpmath.sqrt(b * b - 4 * a * c)) / (2 * a)]


def _oracle_complex_mul(a, b, c):
    with mpmath.workdps(80):
        a, b, c = mpmath.mpf(a), mpmath.mpf(b), mpmath.mpf(c)
        d = a - b
        return [a * c - b * d, a * d + b * c]


def _oracle_smoothstep(a, b, c):
    with mpmath.workdps(80):
        a, b, c = mpmath.mpf(a), mpmath.mpf(b), mpmath.mpf(c)
        t = (a - b) / (c - b)
        if t < 0:
            t = mpmath.mpf(0)
        elif t > 1:
            t = mpmath.mpf(1)
        return [t * t * (3 - 2 * t)]


def _oracle_twosum3(a, b, c):
    # Exact IEEE-754 fp64 compensated 3-term sum + residual:
    # hi = fl(a + b + c), lo = (a + b + c) - hi exact
    with mpmath.workdps(100):
        exact = mpmath.mpf(float(a)) + mpmath.mpf(float(b)) + mpmath.mpf(float(c))
        hi = float(exact)
        lo = exact - mpmath.mpf(hi)
        return [mpmath.mpf(hi), lo]


def _oracle_agm6(a, b, _c):
    with mpmath.workdps(80):
        x, y = mpmath.mpf(a), mpmath.mpf(b)
        for _ in range(6):
            nx = (x + y) / 2
            ny = mpmath.sqrt(x * y)
            x, y = nx, ny
        return [x]


def _oracle_cheb_t5(a, _b, _c):
    with mpmath.workdps(80):
        x = mpmath.mpf(a)
        return [16 * x**5 - 20 * x**3 + 5 * x]


def _oracle_l2_norm3(a, b, c):
    with mpmath.workdps(80):
        a, b, c = mpmath.mpf(a), mpmath.mpf(b), mpmath.mpf(c)
        return [mpmath.sqrt(a * a + b * b + c * c)]


def _oracle_scratch_dot4(a, b, c):
    with mpmath.workdps(80):
        a, b, c = mpmath.mpf(a), mpmath.mpf(b), mpmath.mpf(c)
        return [1 * a + 2 * b + 3 * c + 4 * (a + b)]


def _oracle_recip_fp128(a, _b, _c):
    with mpmath.workdps(100):
        return [mpmath.mpf(1) / mpmath.mpf(a)]


def _oracle_cos(a, _b, _c):
    with mpmath.workdps(80):
        return [mpmath.cos(mpmath.mpf(a))]


def _oracle_atan(a, _b, _c):
    with mpmath.workdps(80):
        return [mpmath.atan(mpmath.mpf(a))]


def _oracle_log1p(a, _b, _c):
    with mpmath.workdps(80):
        return [mpmath.log1p(mpmath.mpf(a))]


def _oracle_tanh(a, _b, _c):
    with mpmath.workdps(80):
        return [mpmath.tanh(mpmath.mpf(a))]


def _as_exact_fraction(val) -> Fraction:
    if isinstance(val, (Fraction, int, float)):
        return Fraction(val)
    return Fraction(Decimal(str(val).strip()))


def _oracle_comp_lin3(a, b, c):
    """Exact Fraction oracle for 2*(a+b+c)-b (zero precision loss at any finite fp64 magnitude, F-10)."""
    fa, fb, fc = _as_exact_fraction(a), _as_exact_fraction(b), _as_exact_fraction(c)
    exact = 2 * (fa + fb + fc) - fb
    with mpmath.workdps(100):
        return [mpmath.mpf(exact.numerator) / mpmath.mpf(exact.denominator)]


def _oracle_sqrt(a, _b, _c):
    with mpmath.workdps(80):
        return [mpmath.sqrt(mpmath.mpf(a))]


def _oracle_absdiff_scale(a, b, c):
    with mpmath.workdps(80):
        a, b, c = mpmath.mpf(a), mpmath.mpf(b), mpmath.mpf(c)
        num = min(abs(a - b), abs(b - c))
        den = 1 + max(abs(a), abs(c))
        return [num / den]


def build_benchmark_v2_new() -> tuple[BenchmarkTask, ...]:
    """Build the 60 brand-new held-out tasks added in benchmark_v2."""
    tasks: list[BenchmarkTask] = []

    # ==================================================================
    # 1. NEW SHARED SPEC PAIRS (6 pairs = 12 tasks: 6 .cftl + 6 .cfta)
    # ==================================================================

    # Pair V2-A: Cubic map x' = (3/2)*x - (1/2)*x^3 for 12 steps
    cubic_spec_cftl = CftlSpecTask(
        task_id="v2_shared_spec_cubic_map_cftl",
        expected_fmt="fp64",
        expected_rounding="rne",
        expected_integrator="map",
        expected_n_state=1,
        steps=12,
        initial_states=[[Fraction(1, 4)], [Fraction(3, 4)], [Fraction(-1, 2)]],
        oracle_fn=_oracle_cubic_map,
        rel_tol=1e-11,
        abs_tol=1e-12,
    )
    tasks.append(
        BenchmarkTask(
            task_id=cubic_spec_cftl.task_id,
            family="spec",
            language="cftl",
            slice_name="shared",
            shared_pair_id="v2_pair_cubic_map",
            prompt=(
                "Write a CFTL (.cftl) program implementing the 1D cubic discrete map "
                "`x_{n+1} = (3/2) * x_n - (1/2) * x_n^3` in `fp64` with `round rne` and `step map`. "
                "Output the complete program inside a single ```cftl ... ``` code block."
            ),
            score_fn=lambda auth, raw, _kh, t=cubic_spec_cftl: score_cftl_spec(auth, raw, t),
        )
    )
    cubic_spec_cfta = CftaSpecTask(
        task_id="v2_shared_spec_cubic_map_cfta",
        expected_fmt="fp64",
        expected_deposits=1,
        a_inputs=[Fraction(1, 4), Fraction(3, 4), Fraction(-1, 2)],
        oracle_fn=_oracle_cubic_map_cfta,
        rel_tol=1e-11,
        abs_tol=1e-12,
    )
    tasks.append(
        BenchmarkTask(
            task_id=cubic_spec_cfta.task_id,
            family="spec",
            language="cfta",
            slice_name="shared",
            shared_pair_id="v2_pair_cubic_map",
            prompt=(
                "Write a CFTA (.cfta) program in `fp64` that takes initial state `x = r0`, "
                "iterates the cubic map `x <- (3/2) * x - (1/2) * x^3` exactly 12 times using `repeat 12`, "
                "deposits the final `x` (`.deposits 1`), and halts. Output inside a single ```cfta ... ``` block."
            ),
            score_fn=lambda auth, raw, _kh, t=cubic_spec_cfta: score_cfta_spec(auth, raw, t),
        )
    )

    # Pair V2-B: Undamped harmonic oscillator explicit Euler (h=1/16, w^2=9/4, 8 steps)
    sho_cftl = CftlSpecTask(
        task_id="v2_shared_spec_sho_euler_cftl",
        expected_fmt="fp64",
        expected_rounding="rne",
        expected_integrator="euler",
        expected_n_state=2,
        steps=8,
        initial_states=[[Fraction(1), Fraction(0)], [Fraction(1, 2), Fraction(-1, 2)]],
        oracle_fn=_oracle_sho_euler,
        rel_tol=1e-11,
        abs_tol=1e-12,
    )
    tasks.append(
        BenchmarkTask(
            task_id=sho_cftl.task_id,
            family="spec",
            language="cftl",
            slice_name="shared",
            shared_pair_id="v2_pair_sho_euler",
            prompt=(
                "Write a CFTL (.cftl) program for the harmonic oscillator `d/dt x = v`, "
                "`d/dt v = -(9/4) * x` in `fp64` with `round rne` and `step euler, h = 1/16`. "
                "Declare `state x, v` in that order. Output inside a single ```cftl ... ``` block."
            ),
            score_fn=lambda auth, raw, _kh, t=sho_cftl: score_cftl_spec(auth, raw, t),
        )
    )
    sho_cfta = CftaSpecTask(
        task_id="v2_shared_spec_sho_euler_cfta",
        expected_fmt="fp64",
        expected_deposits=2,
        a_inputs=[Fraction(1), Fraction(1, 2)],
        b_inputs=[Fraction(0), Fraction(-1, 2)],
        oracle_fn=_oracle_sho_euler_cfta,
        rel_tol=1e-11,
        abs_tol=1e-12,
    )
    tasks.append(
        BenchmarkTask(
            task_id=sho_cfta.task_id,
            family="spec",
            language="cfta",
            slice_name="shared",
            shared_pair_id="v2_pair_sho_euler",
            prompt=(
                "Write a CFTA (.cfta) program in `fp64` that takes initial `(x, v) = (r0, r1)`, "
                "performs exactly 8 explicit Euler steps with `h = 1/16` for `dx/dt = v`, `dv/dt = -(9/4)*x` "
                "(computing both updates from the step's `(x, v)` before overwriting!), "
                "deposits final `x` then final `v` (`.deposits 2`), and halts. Output inside a single ```cfta ... ``` block."
            ),
            score_fn=lambda auth, raw, _kh, t=sho_cfta: score_cfta_spec(auth, raw, t),
        )
    )

    # Pair V2-C: Odd degree-5 polynomial P(x) = (1/7)x^5 - (1/5)x^3 + (3/4)x - 1/8
    h5_cftl = CftlSpecTask(
        task_id="v2_shared_spec_horner5_odd_cftl",
        expected_fmt="fp64",
        expected_rounding="rne",
        expected_integrator="map",
        expected_n_state=1,
        steps=1,
        initial_states=[[Fraction(-3, 2)], [Fraction(0)], [Fraction(1, 2)], [Fraction(2)]],
        oracle_fn=_oracle_horner5_odd,
        rel_tol=1e-11,
        abs_tol=1e-12,
    )
    tasks.append(
        BenchmarkTask(
            task_id=h5_cftl.task_id,
            family="spec",
            language="cftl",
            slice_name="shared",
            shared_pair_id="v2_pair_horner5_odd",
            prompt=(
                "Write a CFTL (.cftl) discrete map (`step map`, `fp64`, `round rne`, `state x`) "
                "evaluating `next x = (1/7)*x^5 - (1/5)*x^3 + (3/4)*x - 1/8` using Horner form or `let x2 = x * x` "
                "(remember `^` is not an operator in CFTL). Output inside a single ```cftl ... ``` block."
            ),
            score_fn=lambda auth, raw, _kh, t=h5_cftl: score_cftl_spec(auth, raw, t),
        )
    )
    h5_cfta = CftaSpecTask(
        task_id="v2_shared_spec_horner5_odd_cfta",
        expected_fmt="fp64",
        expected_deposits=1,
        a_inputs=[Fraction(-3, 2), Fraction(0), Fraction(1, 2), Fraction(2)],
        oracle_fn=_oracle_horner5_odd_cfta,
        rel_tol=1e-11,
        abs_tol=1e-12,
    )
    tasks.append(
        BenchmarkTask(
            task_id=h5_cfta.task_id,
            family="spec",
            language="cfta",
            slice_name="shared",
            shared_pair_id="v2_pair_horner5_odd",
            prompt=(
                "Write a CFTA (.cfta) program in `fp64` that evaluates `P(x) = (1/7)*x^5 - (1/5)*x^3 + (3/4)*x - 1/8` "
                "on `x = r0` using `fma`, deposits `P(x)` (`.deposits 1`), and halts. Output inside a single ```cfta ... ``` block."
            ),
            score_fn=lambda auth, raw, _kh, t=h5_cfta: score_cfta_spec(auth, raw, t),
        )
    )

    # Pair V2-D: 2D damped rotation map (10 steps)
    rot_cftl = CftlSpecTask(
        task_id="v2_shared_spec_coupled_rot_cftl",
        expected_fmt="fp64",
        expected_rounding="rne",
        expected_integrator="map",
        expected_n_state=2,
        steps=10,
        initial_states=[[Fraction(1), Fraction(0)], [Fraction(3, 4), Fraction(-1, 2)]],
        oracle_fn=_oracle_coupled_rot,
        rel_tol=1e-11,
        abs_tol=1e-12,
    )
    tasks.append(
        BenchmarkTask(
            task_id=rot_cftl.task_id,
            family="spec",
            language="cftl",
            slice_name="shared",
            shared_pair_id="v2_pair_coupled_rot",
            prompt=(
                "Write a CFTL (.cftl) 2D discrete map (`step map`, `fp64`, `round rne`, `state x, y`) "
                "implementing `next x = (7/8)*x - (1/4)*y` and `next y = (1/4)*x + (7/8)*y`. "
                "Output inside a single ```cftl ... ``` block."
            ),
            score_fn=lambda auth, raw, _kh, t=rot_cftl: score_cftl_spec(auth, raw, t),
        )
    )
    rot_cfta = CftaSpecTask(
        task_id="v2_shared_spec_coupled_rot_cfta",
        expected_fmt="fp64",
        expected_deposits=2,
        a_inputs=[Fraction(1), Fraction(3, 4)],
        b_inputs=[Fraction(0), Fraction(-1, 2)],
        oracle_fn=_oracle_coupled_rot_cfta,
        rel_tol=1e-11,
        abs_tol=1e-12,
    )
    tasks.append(
        BenchmarkTask(
            task_id=rot_cfta.task_id,
            family="spec",
            language="cfta",
            slice_name="shared",
            shared_pair_id="v2_pair_coupled_rot",
            prompt=(
                "Write a CFTA (.cfta) program in `fp64` that starts with `(x, y) = (r0, r1)`, "
                "applies `x' = (7/8)*x - (1/4)*y`, `y' = (1/4)*x + (7/8)*y` synchronously 10 times (`repeat 10`), "
                "deposits final `x` then final `y` (`.deposits 2`), and halts. Output inside a single ```cfta ... ``` block."
            ),
            score_fn=lambda auth, raw, _kh, t=rot_cfta: score_cfta_spec(auth, raw, t),
        )
    )

    # Pair V2-E: Real quadratic recurrence x' = x^2 - (3/4)*x + 1/8 (8 steps)
    qrec_cftl = CftlSpecTask(
        task_id="v2_shared_spec_quad_rec_cftl",
        expected_fmt="fp64",
        expected_rounding="rne",
        expected_integrator="map",
        expected_n_state=1,
        steps=8,
        initial_states=[[Fraction(0)], [Fraction(1, 2)], [Fraction(-1, 4)]],
        oracle_fn=_oracle_quad_rec,
        rel_tol=1e-11,
        abs_tol=1e-12,
    )
    tasks.append(
        BenchmarkTask(
            task_id=qrec_cftl.task_id,
            family="spec",
            language="cftl",
            slice_name="shared",
            shared_pair_id="v2_pair_quad_rec",
            prompt=(
                "Write a CFTL (.cftl) 1D discrete map (`step map`, `fp64`, `round rne`, `state x`) "
                "implementing `next x = x * x - (3/4) * x + 1/8`. Output inside a single ```cftl ... ``` block."
            ),
            score_fn=lambda auth, raw, _kh, t=qrec_cftl: score_cftl_spec(auth, raw, t),
        )
    )
    qrec_cfta = CftaSpecTask(
        task_id="v2_shared_spec_quad_rec_cfta",
        expected_fmt="fp64",
        expected_deposits=1,
        a_inputs=[Fraction(0), Fraction(1, 2), Fraction(-1, 4)],
        oracle_fn=_oracle_quad_rec_cfta,
        rel_tol=1e-11,
        abs_tol=1e-12,
    )
    tasks.append(
        BenchmarkTask(
            task_id=qrec_cfta.task_id,
            family="spec",
            language="cfta",
            slice_name="shared",
            shared_pair_id="v2_pair_quad_rec",
            prompt=(
                "Write a CFTA (.cfta) program in `fp64` that takes `x = r0`, iterates `x <- x*x - (3/4)*x + 1/8` "
                "8 times using `repeat 8`, deposits final `x` (`.deposits 1`), and halts. "
                "Output inside a single ```cfta ... ``` block."
            ),
            score_fn=lambda auth, raw, _kh, t=qrec_cfta: score_cfta_spec(auth, raw, t),
        )
    )

    # Pair V2-F: 2-state linear recurrence x' = (3/4)*x - (1/8)*y + 1/4, y' = x (8 steps)
    biq_cftl = CftlSpecTask(
        task_id="v2_shared_spec_biquad_step_cftl",
        expected_fmt="fp64",
        expected_rounding="rne",
        expected_integrator="map",
        expected_n_state=2,
        steps=8,
        initial_states=[[Fraction(1, 2), Fraction(0)], [Fraction(-1), Fraction(1, 2)]],
        oracle_fn=_oracle_biquad_step,
        rel_tol=1e-11,
        abs_tol=1e-12,
    )
    tasks.append(
        BenchmarkTask(
            task_id=biq_cftl.task_id,
            family="spec",
            language="cftl",
            slice_name="shared",
            shared_pair_id="v2_pair_biquad_step",
            prompt=(
                "Write a CFTL (.cftl) 2-state discrete map (`step map`, `fp64`, `round rne`, `state x, y`) "
                "implementing `next x = (3/4)*x - (1/8)*y + 1/4` and `next y = x`. "
                "Output inside a single ```cftl ... ``` block."
            ),
            score_fn=lambda auth, raw, _kh, t=biq_cftl: score_cftl_spec(auth, raw, t),
        )
    )
    biq_cfta = CftaSpecTask(
        task_id="v2_shared_spec_biquad_step_cfta",
        expected_fmt="fp64",
        expected_deposits=2,
        a_inputs=[Fraction(1, 2), Fraction(-1)],
        b_inputs=[Fraction(0), Fraction(1, 2)],
        oracle_fn=_oracle_biquad_step_cfta,
        rel_tol=1e-11,
        abs_tol=1e-12,
    )
    tasks.append(
        BenchmarkTask(
            task_id=biq_cfta.task_id,
            family="spec",
            language="cfta",
            slice_name="shared",
            shared_pair_id="v2_pair_biquad_step",
            prompt=(
                "Write a CFTA (.cfta) program in `fp64` that takes `(x, y) = (r0, r1)`, "
                "applies `x' = (3/4)*x - (1/8)*y + 1/4`, `y' = x` synchronously 8 times (`repeat 8`), "
                "deposits final `x` then final `y` (`.deposits 2`), and halts. Output inside a single ```cfta ... ``` block."
            ),
            score_fn=lambda auth, raw, _kh, t=biq_cfta: score_cfta_spec(auth, raw, t),
        )
    )

    # ==================================================================
    # 2. NEW CFTL-NATIVE SPEC TASKS (10 tasks)
    # ==================================================================

    cftl_specs: list[tuple[CftlSpecTask, str]] = [
        (
            CftlSpecTask(
                task_id="v2_cftl_spec_rossler_rk4",
                        expected_fmt="fp64",
                expected_rounding="rne",
                expected_integrator="rk4",
                expected_n_state=3,
                steps=32,
                initial_states=[[Fraction(1), Fraction(1), Fraction(1)], [Fraction(-1, 2), Fraction(3, 2), Fraction(1, 4)]],
                oracle_fn=_oracle_rossler,
                rel_tol=1e-10,
                abs_tol=1e-11,
            ),
            "Write a CFTL (.cftl) program for the Rössler attractor (`state x, y, z`, `fp64`, `round rne`, `step rk4, h = 1/32`) "
            "with parameters `a = 1/5`, `b = 1/5`, `c = 57/10`: `d/dt x = -y - z`, `d/dt y = x + a*y`, `d/dt z = b + z*(x - c)`. "
            "Output inside a single ```cftl ... ``` block.",
        ),
        (
            CftlSpecTask(
                task_id="v2_cftl_spec_vanderpol_rk4",
                        expected_fmt="fp64",
                expected_rounding="rne",
                expected_integrator="rk4",
                expected_n_state=2,
                steps=40,
                initial_states=[[Fraction(1), Fraction(0)], [Fraction(1, 2), Fraction(-1)]],
                oracle_fn=_oracle_vanderpol,
                rel_tol=1e-10,
                abs_tol=1e-11,
            ),
            "Write a CFTL (.cftl) program for the Van der Pol oscillator (`state x, v`, `fp64`, `round rne`, `step rk4, h = 1/32`) "
            "with `param mu = 3/2`: `d/dt x = v`, `d/dt v = mu * (1 - x*x) * v - x`. "
            "Output inside a single ```cftl ... ``` block.",
        ),
        (
            CftlSpecTask(
                task_id="v2_cftl_spec_lotka_volterra_rk4",
                        expected_fmt="fp64",
                expected_rounding="rne",
                expected_integrator="rk4",
                expected_n_state=2,
                steps=32,
                initial_states=[[Fraction(2), Fraction(1)], [Fraction(1), Fraction(3, 2)]],
                oracle_fn=_oracle_lotka_volterra,
                rel_tol=1e-10,
                abs_tol=1e-11,
            ),
            "Write a CFTL (.cftl) program for the Lotka-Volterra predator-prey ODE (`state x, y`, `fp64`, `round rne`, `step rk4, h = 1/32`) "
            "with `alpha = 3/2`, `beta = 1`, `gamma = 3/4`, `delta = 1/2`: `d/dt x = alpha*x - beta*x*y`, `d/dt y = delta*x*y - gamma*y`. "
            "Output inside a single ```cftl ... ``` block.",
        ),
        (
            CftlSpecTask(
                task_id="v2_cftl_spec_duffing_sv_fp128",
                        expected_fmt="fp128",
                expected_rounding="rne",
                expected_integrator="stormer-verlet",
                expected_n_state=2,
                steps=40,
                initial_states=[[Fraction(1, 2), Fraction(1, 4)], [Fraction(-1, 2), Fraction(3, 4)]],
                oracle_fn=_oracle_duffing_sv,
                rel_tol=1e-24,
                abs_tol=1e-26,
                dps=100,
            ),
            "Write a CFTL (.cftl) quad-precision (`format fp128`, `round rne`, `step stormer-verlet, h = 1/32`) program "
            "for the undamped quartic Duffing Hamiltonian (`state q, p`): `d/dt q = p`, `d/dt p = q - q*q*q`. "
            "Output inside a single ```cftl ... ``` block.",
        ),
        (
            CftlSpecTask(
                task_id="v2_cftl_spec_toda3_sv",
                        expected_fmt="fp64",
                expected_rounding="rne",
                expected_integrator="stormer-verlet",
                expected_n_state=6,
                steps=24,
                initial_states=[[Fraction(1, 4), Fraction(-1, 4), Fraction(0), Fraction(1, 2), Fraction(-1, 4), Fraction(-1, 4)]],
                oracle_fn=_oracle_toda3_sv,
                rel_tol=1e-10,
                abs_tol=1e-11,
            ),
            "Write a CFTL (.cftl) program for the 3-particle periodic Toda lattice (`format fp64`, `round rne`, `step stormer-verlet, h = 1/32`) "
            "using cyclic arrays `state q[3] cyclic, p[3] cyclic` (positions first, then momenta): "
            "`d/dt q[i] = p[i]`, `d/dt p[i] = exp(q[i-1] - q[i]) - exp(q[i] - q[i+1])`. "
            "Output inside a single ```cftl ... ``` block.",
        ),
        (
            CftlSpecTask(
                task_id="v2_cftl_spec_chen_rk4_fp32",
                        expected_fmt="fp32",
                expected_rounding="rtz",
                expected_integrator="rk4",
                expected_n_state=3,
                steps=32,
                initial_states=[[Fraction(1), Fraction(2), Fraction(5)], [Fraction(-2), Fraction(-3), Fraction(10)]],
                oracle_fn=_oracle_chen_fp32,
                rel_tol=1e-4,
                abs_tol=1e-5,
            ),
            "Write a CFTL (.cftl) single-precision (`format fp32`, `round rtz`, `step rk4, h = 1/128`) program "
            "for the Chen-Ueta chaotic system (`state x, y, z`) with `a = 35`, `b = 3`, `c = 28`: "
            "`d/dt x = a*(y - x)`, `d/dt y = (c - a)*x - x*z + c*y`, `d/dt z = x*y - b*z`. "
            "Output inside a single ```cftl ... ``` block.",
        ),
        (
            CftlSpecTask(
                task_id="v2_cftl_spec_brusselator_rk4",
                        expected_fmt="fp64",
                expected_rounding="rne",
                expected_integrator="rk4",
                expected_n_state=2,
                steps=32,
                initial_states=[[Fraction(1), Fraction(1)], [Fraction(3, 2), Fraction(1, 2)]],
                oracle_fn=_oracle_brusselator,
                rel_tol=1e-10,
                abs_tol=1e-11,
            ),
            "Write a CFTL (.cftl) program for the Brusselator chemical oscillator (`state x, y`, `fp64`, `round rne`, `step rk4, h = 1/32`) "
            "with `a = 1`, `b = 3`: `d/dt x = a - (b + 1)*x + x*x*y`, `d/dt y = b*x - x*x*y`. "
            "Output inside a single ```cftl ... ``` block.",
        ),
        (
            CftlSpecTask(
                task_id="v2_cftl_spec_thomas_rk4",
                        expected_fmt="fp64",
                expected_rounding="rne",
                expected_integrator="rk4",
                expected_n_state=3,
                steps=32,
                initial_states=[[Fraction(1, 2), Fraction(1, 4), Fraction(-1, 2)], [Fraction(1), Fraction(-1), Fraction(1, 2)]],
                oracle_fn=_oracle_thomas,
                rel_tol=1e-10,
                abs_tol=1e-11,
            ),
            "Write a CFTL (.cftl) program for Thomas's cyclically symmetric attractor (`state x, y, z`, `fp64`, `round rne`, `step rk4, h = 1/16`) "
            "with `param b = 1/5`: `d/dt x = sin(y) - b*x`, `d/dt y = sin(z) - b*y`, `d/dt z = sin(x) - b*z`. "
            "Output inside a single ```cftl ... ``` block.",
        ),
        (
            CftlSpecTask(
                task_id="v2_cftl_spec_fpu_ring6_sv",
                        expected_fmt="fp64",
                expected_rounding="rne",
                expected_integrator="stormer-verlet",
                expected_n_state=12,
                steps=24,
                initial_states=[[Fraction(1, 2), Fraction(0), Fraction(-1, 2), Fraction(0), Fraction(1, 4), Fraction(-1, 4),
                                 Fraction(0), Fraction(1, 4), Fraction(0), Fraction(-1, 4), Fraction(0), Fraction(0)]],
                oracle_fn=_oracle_fpu_ring6,
                rel_tol=1e-10,
                abs_tol=1e-11,
            ),
            "Write a CFTL (.cftl) program for a 6-site periodic Fermi-Pasta-Ulam-Tsingou (FPUT) anharmonic ring "
            "(`format fp64`, `round rne`, `step stormer-verlet, h = 1/32`) with `state q[6] cyclic, p[6] cyclic` and `param alpha = 1/4`: "
            "`d/dt q[i] = p[i]`, `d/dt p[i] = (q[i+1] - q[i]) - (q[i] - q[i-1]) + alpha * ((q[i+1] - q[i])^2 - (q[i] - q[i-1])^2)` "
            "(expand squares with `*`, no `^`). Output inside a single ```cftl ... ``` block.",
        ),
        (
            CftlSpecTask(
                task_id="v2_cftl_spec_duffing_tangent_rup",
                        expected_fmt="fp64",
                expected_rounding="rup",
                expected_integrator="rk4",
                expected_n_state=2,
                expected_n_tangents=1,
                steps=24,
                initial_states=[[Fraction(1), Fraction(0)], [Fraction(1, 2), Fraction(1, 2)]],
                initial_tangents=[[[Fraction(1), Fraction(0)]], [[Fraction(0), Fraction(1)]]],
                oracle_fn=_oracle_duffing_damped_rup,
                rel_tol=1e-10,
                abs_tol=1e-11,
            ),
            "Write a CFTL (.cftl) program with a variational tangent vector (`tangent v`) for the damped Duffing oscillator "
            "`d/dt x = y`, `d/dt y = -x - (1/2)*x^3 - (1/8)*y` in `fp64` with `round rup` and `step rk4, h = 1/32` (`state x, y`). "
            "Output inside a single ```cftl ... ``` block.",
        ),
    ]
    for spec_t, prompt_txt in cftl_specs:
        tasks.append(
            BenchmarkTask(
                task_id=spec_t.task_id,
                family="spec",
                language="cftl",
                slice_name="cftl-native",
                prompt=prompt_txt,
                score_fn=lambda auth, raw, _kh, t=spec_t: score_cftl_spec(auth, raw, t),
            )
        )

    # ==================================================================
    # 3. NEW CFTA-NATIVE SPEC TASKS (10 tasks)
    # ==================================================================

    cfta_specs: list[tuple[CftaSpecTask, str]] = [
        (
            CftaSpecTask(
                task_id="v2_cfta_spec_cbrt_fp64",
                        expected_fmt="fp64",
                expected_deposits=1,
                a_inputs=[Fraction(1, 8), Fraction(1), Fraction(2), Fraction(8), Fraction(27)],
                oracle_fn=_oracle_cbrt,
                rel_tol=1e-11,
                abs_tol=1e-12,
            ),
            "Write a CFTA (.cfta) program in `fp64` that computes the cube root `r0^(1/3)` for positive inputs `r0 in [0.125, 27]` "
            "accurate to relative error `1e-11` using Newton or Halley refinement inside `repeat` (with `recip_seed` for division). "
            "Deposit the result (`.deposits 1`) and halt. Output inside a single ```cfta ... ``` block.",
        ),
        (
            CftaSpecTask(
                task_id="v2_cfta_spec_quadratic_root_fp64",
                        expected_fmt="fp64",
                expected_deposits=1,
                a_inputs=[Fraction(1), Fraction(2), Fraction(1, 2)],
                b_inputs=[Fraction(-5), Fraction(-7), Fraction(-3)],
                c_inputs=[Fraction(6), Fraction(3), Fraction(1)],
                oracle_fn=_oracle_quad_larger_root,
                rel_tol=1e-11,
                abs_tol=1e-12,
            ),
            "Write a CFTA (.cfta) program in `fp64` that computes the larger real root "
            "`(-r1 + sqrt(r1^2 - 4*r0*r2)) / (2*r0)` of `r0*t^2 + r1*t + r2 = 0` (given `r0 > 0`, `r1 < 0`, `r1^2 > 4*r0*r2`) "
            "accurate to `1e-11` using `rsqrt_seed` and `recip_seed` with Newton refinement. "
            "Deposit the root (`.deposits 1`) and halt. Output inside a single ```cfta ... ``` block.",
        ),
        (
            CftaSpecTask(
                task_id="v2_cfta_spec_complex_mul_fp64",
                        expected_fmt="fp64",
                expected_deposits=2,
                a_inputs=[Fraction(1), Fraction(3, 2), Fraction(-2)],
                b_inputs=[Fraction(2), Fraction(-1, 2), Fraction(1, 4)],
                c_inputs=[Fraction(3), Fraction(1, 4), Fraction(-3, 2)],
                oracle_fn=_oracle_complex_mul,
                rel_tol=1e-12,
                abs_tol=1e-13,
            ),
            "Write a CFTA (.cfta) program in `fp64` that forms two complex numbers `z1 = r0 + i*r1` and `z2 = r2 + i*(r0 - r1)`, "
            "computes `z1 * z2`, and deposits the real part first then the imaginary part (`.deposits 2`), then halts. "
            "Output inside a single ```cfta ... ``` block.",
        ),
        (
            CftaSpecTask(
                task_id="v2_cfta_spec_smoothstep_fp64",
                        expected_fmt="fp64",
                expected_deposits=1,
                a_inputs=[Fraction(-1), Fraction(1, 2), Fraction(3, 2), Fraction(5)],
                b_inputs=[Fraction(0), Fraction(0), Fraction(1), Fraction(1)],
                c_inputs=[Fraction(2), Fraction(2), Fraction(3), Fraction(4)],
                oracle_fn=_oracle_smoothstep,
                rel_tol=1e-11,
                abs_tol=1e-12,
            ),
            "Write a CFTA (.cfta) program in `fp64` that computes the branchless cubic smoothstep: "
            "given `x = r0`, `edge0 = r1`, `edge1 = r2` (with `edge1 > edge0`), let `t = clamp((x - edge0) / (edge1 - edge0), 0, 1)` "
            "and compute `t * t * (3 - 2 * t)` accurate to `1e-11` using `recip_seed` + Newton refinement, `min`, `max`, and `fma`. "
            "Deposit the result (`.deposits 1`) and halt. Output inside a single ```cfta ... ``` block.",
        ),
        (
            CftaSpecTask(
                task_id="v2_cfta_spec_twosum3_fp64",
                expected_fmt="fp64",
                expected_deposits=2,
                a_inputs=[Fraction(10**16), Fraction(1), Fraction(2**53)],
                b_inputs=[Fraction(1), Fraction(1, 2**53), Fraction(3)],
                c_inputs=[Fraction(1, 2), Fraction(1, 2**54), Fraction(-1, 4)],
                oracle_fn=_oracle_twosum3,
                rel_tol=1e-14,
                abs_tol=1e-30,
            ),
            "Write a CFTA (.cfta) program in `fp64` using `augadd` and `augerr` to compute the renormalized 3-term compensated sum `(hi, lo)` "
            "of `(r0, r1, r2)` where `hi = fl(r0 + r1 + r2)` (correctly rounded `fp64` sum) and `lo = (r0 + r1 + r2) - hi` (exact residual). "
            "Chain two TwoSums (`augadd`/`augerr`) and renormalize `(s2, e1 + e2)` with a final `augadd`/`augerr`. "
            "Deposit `hi` first then `lo` (`.deposits 2`), and halt. Output inside a single ```cfta ... ``` block.",
        ),
        (
            CftaSpecTask(
                task_id="v2_cfta_spec_agm6_fp64",
                        expected_fmt="fp64",
                expected_deposits=1,
                a_inputs=[Fraction(1), Fraction(1), Fraction(2)],
                b_inputs=[Fraction(2), Fraction(4), Fraction(9)],
                oracle_fn=_oracle_agm6,
                rel_tol=1e-11,
                abs_tol=1e-12,
            ),
            "Write a CFTA (.cfta) program in `fp64` that runs 6 iterations of the Gauss Arithmetic-Geometric Mean (AGM) "
            "starting from positive `(a, b) = (r0, r1)`: `a' = 0.5*(a + b)`, `b' = sqrt(a*b)` (using `rsqrt_seed` + Newton refinement). "
            "Deposit final `a` (`.deposits 1`) and halt. Output inside a single ```cfta ... ``` block.",
        ),
        (
            CftaSpecTask(
                task_id="v2_cfta_spec_chebyshev_t5_fp64",
                        expected_fmt="fp64",
                expected_deposits=1,
                a_inputs=[Fraction(-1), Fraction(-1, 2), Fraction(0), Fraction(1, 2), Fraction(1)],
                oracle_fn=_oracle_cheb_t5,
                rel_tol=1e-12,
                abs_tol=1e-13,
            ),
            "Write a CFTA (.cfta) program in `fp64` that evaluates the 5th Chebyshev polynomial "
            "`T_5(x) = 16*x^5 - 20*x^3 + 5*x` on `x = r0` using `fma`. "
            "Deposit `T_5(x)` (`.deposits 1`) and halt. Output inside a single ```cfta ... ``` block.",
        ),
        (
            CftaSpecTask(
                task_id="v2_cfta_spec_l2_norm3_fp64",
                        expected_fmt="fp64",
                expected_deposits=1,
                a_inputs=[Fraction(1), Fraction(3), Fraction(1, 2)],
                b_inputs=[Fraction(2), Fraction(4), Fraction(3, 4)],
                c_inputs=[Fraction(2), Fraction(12), Fraction(1)],
                oracle_fn=_oracle_l2_norm3,
                rel_tol=1e-11,
                abs_tol=1e-12,
            ),
            "Write a CFTA (.cfta) program in `fp64` that computes the 3D Euclidean norm `sqrt(r0^2 + r1^2 + r2^2)` "
            "on moderate positive inputs (`[0.5, 12]`) accurate to `1e-11` using `fma`, `rsqrt_seed`, and Newton refinement. "
            "Deposit the norm (`.deposits 1`) and halt. Output inside a single ```cfta ... ``` block.",
        ),
        (
            CftaSpecTask(
                task_id="v2_cfta_spec_scratch_dot4_fp64",
                        expected_fmt="fp64",
                expected_deposits=1,
                a_inputs=[Fraction(1), Fraction(-1, 2), Fraction(3, 4)],
                b_inputs=[Fraction(2), Fraction(3, 2), Fraction(-1, 4)],
                c_inputs=[Fraction(3), Fraction(1), Fraction(2)],
                oracle_fn=_oracle_scratch_dot4,
                rel_tol=1e-12,
                abs_tol=1e-13,
            ),
            "Write a CFTA (.cfta) program in `fp64` that stores the 4 values `v[0]=r0`, `v[1]=r1`, `v[2]=r2`, `v[3]=r0+r1` "
            "into per-lane scratch slots `0..3` using `stx` (or `stl`), then reads them back in a `repeat 4` loop using `ldx` "
            "to accumulate `sum_{k=0}^3 (k+1) * v[k] = 1*r0 + 2*r1 + 3*r2 + 4*(r0+r1)`. "
            "Deposit the sum (`.deposits 1`) and halt. Output inside a single ```cfta ... ``` block.",
        ),
        (
            CftaSpecTask(
                task_id="v2_cfta_spec_fp128_recip_newton",
                        expected_fmt="fp128",
                expected_deposits=1,
                a_inputs=[Fraction(3), Fraction(7, 2), Fraction(1, 5), Fraction(11)],
                oracle_fn=_oracle_recip_fp128,
                rel_tol=1e-26,
                abs_tol=1e-28,
                dps=100,
            ),
            "Write a quad-precision CFTA (.cfta) program (`.format fp128`, `.deposits 1`) that computes `1 / r0` "
            "for positive `r0` accurate to relative error `1e-26` by seeding with `recip_seed` and running Newton-Raphson "
            "refinement (`y <- y * (2 - r0 * y)` via `fma`) inside a `repeat` loop (at least 5 iterations). "
            "Deposit `1 / r0` and halt. Output inside a single ```cfta ... ``` block.",
        ),
    ]
    for spec_t, prompt_txt in cfta_specs:
        tasks.append(
            BenchmarkTask(
                task_id=spec_t.task_id,
                family="spec",
                language="cfta",
                slice_name="cfta-native",
                prompt=prompt_txt,
                score_fn=lambda auth, raw, _kh, t=spec_t: score_cfta_spec(auth, raw, t),
            )
        )

    # ==================================================================
    # 4. NEW CFTL-NATIVE GOAL TASKS (8 tasks)
    # ==================================================================

    tasks.extend(
        [
            BenchmarkTask(
                task_id="v2_cftl_goal_prec_div_map_2d",
                family="goal",
                language="cftl",
                slice_name="cftl-native",
                prompt=(
                    "Design a bounded 2-state CFTL (.cftl) discrete map (`step map`, `format fp64`, `round rne`, `state x, y`) "
                    "whose `fp64` and `fp256` orbits both stay bounded (`|state| <= 10`) over 60 steps yet diverge by at least `0.05`. "
                    "Output inside a single ```cftl ... ``` block."
                ),
                score_fn=lambda auth, raw, _kh: score_cftl_goal_precision_divergence(
                    auth, raw, steps=60, min_divergence=5e-2, max_bound=10.0, allowed_integrators=("map",)
                ),
            ),
            BenchmarkTask(
                task_id="v2_cftl_goal_prec_div_flow_sv",
                family="goal",
                language="cftl",
                slice_name="cftl-native",
                prompt=(
                    "Design a bounded separable Hamiltonian CFTL (.cftl) flow (`step stormer-verlet`, `format fp64`, `round rne`) "
                    "whose `fp64` and `fp256` trajectories both stay bounded (`|state| <= 200`) over 600 steps yet diverge by at least `1e-5`. "
                    "Output inside a single ```cftl ... ``` block."
                ),
                score_fn=lambda auth, raw, _kh: score_cftl_goal_precision_divergence(
                    auth, raw, steps=600, min_divergence=1e-5, max_bound=200.0, allowed_integrators=("stormer-verlet",)
                ),
            ),
            BenchmarkTask(
                task_id="v2_cftl_goal_prec_div_flow_rk4",
                family="goal",
                language="cftl",
                slice_name="cftl-native",
                prompt=(
                    "Design a bounded autonomous chaotic CFTL (.cftl) ODE flow (`step rk4`, `format fp64`, `round rne`) "
                    "whose `fp64` and `fp256` trajectories both remain bounded (`|state| <= 200`) over 500 steps yet diverge by at least `1e-4`. "
                    "Output inside a single ```cftl ... ``` block."
                ),
                score_fn=lambda auth, raw, _kh: score_cftl_goal_precision_divergence(
                    auth, raw, steps=500, min_divergence=1e-4, max_bound=200.0, allowed_integrators=("rk4",)
                ),
            ),
            BenchmarkTask(
                task_id="v2_cftl_goal_rounding_div_flow",
                family="goal",
                language="cftl",
                slice_name="cftl-native",
                prompt=(
                    "Design a bounded autonomous CFTL (.cftl) ODE flow (`step rk4`, `format fp64`) "
                    "whose `round rne` and `round rdn` trajectories both remain bounded (`|state| <= 200`) over 400 steps "
                    "yet diverge by at least `1e-4`. Output inside a single ```cftl ... ``` block."
                ),
                score_fn=lambda auth, raw, _kh: score_cftl_goal_rounding_divergence(
                    auth, raw, steps=400, min_divergence=1e-4, max_bound=200.0
                ),
            ),
            BenchmarkTask(
                task_id="v2_cftl_goal_rounding_div_map_tight",
                family="goal",
                language="cftl",
                slice_name="cftl-native",
                prompt=(
                    "Design a bounded CFTL (.cftl) discrete map (`step map`, `format fp64`) "
                    "whose `round rne` and `round rdn` trajectories both remain bounded (`|state| <= 10`) over 80 steps "
                    "yet diverge by at least `0.01`. Output inside a single ```cftl ... ``` block."
                ),
                score_fn=lambda auth, raw, _kh: score_cftl_goal_rounding_divergence(
                    auth, raw, steps=80, min_divergence=1e-2, max_bound=10.0
                ),
            ),
            BenchmarkTask(
                task_id="v2_cftl_goal_pos_lyap_strong",
                family="goal",
                language="cftl",
                slice_name="cftl-native",
                prompt=(
                    "Design a bounded autonomous chaotic CFTL (.cftl) ODE flow (`format fp64`, `round rne`, `step rk4`) "
                    "declaring `tangent v` whose trajectories remain bounded (`|state| <= 200`) over 400 steps "
                    "and achieve a verified positive finite-time Lyapunov exponent (FTLE >= 0.25). "
                    "Output inside a single ```cftl ... ``` block."
                ),
                score_fn=lambda auth, raw, _kh: score_cftl_goal_positive_lyapunov(
                    auth, raw, steps=400, min_lyapunov=0.25, max_bound=200.0
                ),
            ),
            BenchmarkTask(
                task_id="v2_cftl_goal_pos_lyap_map",
                family="goal",
                language="cftl",
                slice_name="cftl-native",
                prompt=(
                    "Design a bounded chaotic CFTL (.cftl) discrete map (`format fp64`, `round rne`, `step map`) "
                    "declaring `tangent v` whose orbits remain bounded (`|state| <= 20`) over 60 steps "
                    "and achieve a verified positive finite-time Lyapunov exponent (FTLE >= 0.20). "
                    "Output inside a single ```cftl ... ``` block."
                ),
                score_fn=lambda auth, raw, _kh: score_cftl_goal_positive_lyapunov(
                    auth, raw, steps=60, min_lyapunov=0.20, max_bound=20.0
                ),
            ),
            BenchmarkTask(
                task_id="v2_cftl_goal_pos_lyap_4d",
                family="goal",
                language="cftl",
                slice_name="cftl-native",
                prompt=(
                    "Design a bounded 4-state autonomous chaotic or hyperchaotic CFTL (.cftl) ODE flow "
                    "(`format fp64`, `round rne`, `step rk4`) declaring `tangent v` whose trajectories stay bounded (`|state| <= 200`) "
                    "over 400 steps and achieve a verified positive FTLE >= 0.12. Output inside a single ```cftl ... ``` block."
                ),
                score_fn=lambda auth, raw, _kh: score_cftl_goal_positive_lyapunov(
                    auth, raw, steps=400, min_lyapunov=0.12, max_bound=200.0
                ),
            ),
        ]
    )

    # ==================================================================
    # 5. NEW CFTA-NATIVE GOAL TASKS (8 tasks)
    # ==================================================================

    cfta_goals: list[tuple[CftaSpecTask, str]] = [
        (
            CftaSpecTask(
                task_id="v2_cfta_goal_cos_poly_budget",
                        expected_fmt="fp64",
                expected_deposits=1,
                a_inputs=[Fraction(-1), Fraction(-1, 2), Fraction(0), Fraction(1, 2), Fraction(1)],
                oracle_fn=_oracle_cos,
                rel_tol=1e-5,
                abs_tol=1e-5,
                max_insns=12,
                forbidden_flags=("invalid", "divzero", "overflow"),
            ),
            "Write a compact CFTA (.cfta) program in `fp64` that approximates `cos(r0)` on `r0 in [-1, 1]` "
            "to error `<= 1e-5` using a polynomial in `x^2` evaluated via `fma`, depositing the result (`.deposits 1`) "
            "and halting in **at most 12 instructions**. Output inside a single ```cfta ... ``` block.",
        ),
        (
            CftaSpecTask(
                task_id="v2_cfta_goal_atan_poly_budget",
                        expected_fmt="fp64",
                expected_deposits=1,
                a_inputs=[Fraction(-1, 2), Fraction(-1, 4), Fraction(0), Fraction(1, 4), Fraction(1, 2)],
                oracle_fn=_oracle_atan,
                rel_tol=1e-4,
                abs_tol=1e-4,
                max_insns=14,
                forbidden_flags=("invalid", "divzero", "overflow"),
            ),
            "Write a compact CFTA (.cfta) program in `fp64` that approximates `atan(r0)` on `r0 in [-0.5, 0.5]` "
            "to error `<= 1e-4` using an odd polynomial evaluated via `fma`, depositing the result (`.deposits 1`) "
            "and halting in **at most 14 instructions**. Output inside a single ```cfta ... ``` block.",
        ),
        (
            CftaSpecTask(
                task_id="v2_cfta_goal_log1p_poly_budget",
                        expected_fmt="fp64",
                expected_deposits=1,
                a_inputs=[Fraction(-1, 4), Fraction(-1, 8), Fraction(0), Fraction(1, 8), Fraction(1, 4)],
                oracle_fn=_oracle_log1p,
                rel_tol=1e-5,
                abs_tol=1e-5,
                max_insns=14,
                forbidden_flags=("invalid", "divzero", "overflow"),
            ),
            "Write a compact CFTA (.cfta) program in `fp64` that approximates `ln(1 + r0)` on `r0 in [-0.25, 0.25]` "
            "to error `<= 1e-5` using a Horner polynomial via `fma`, depositing the result (`.deposits 1`) "
            "and halting in **at most 14 instructions**. Output inside a single ```cfta ... ``` block.",
        ),
        (
            CftaSpecTask(
                task_id="v2_cfta_goal_tanh_budget",
                        expected_fmt="fp64",
                expected_deposits=1,
                a_inputs=[Fraction(-1), Fraction(-1, 2), Fraction(0), Fraction(1, 2), Fraction(1)],
                oracle_fn=_oracle_tanh,
                rel_tol=2e-3,
                abs_tol=2e-3,
                max_insns=16,
                forbidden_flags=("invalid", "divzero", "overflow"),
            ),
            "Write a compact CFTA (.cfta) program in `fp64` that approximates `tanh(r0)` on `r0 in [-1, 1]` "
            "to error `<= 2e-3` (e.g., via a Padé rational or odd polynomial approximation), depositing the result (`.deposits 1`) "
            "and halting in **at most 16 instructions**. Output inside a single ```cfta ... ``` block.",
        ),
        (
            CftaSpecTask(
                task_id="v2_cfta_goal_hypot3_no_overflow",
                        expected_fmt="fp64",
                expected_deposits=1,
                a_inputs=["1e200", "3e-200", Fraction(3), Fraction(1)],
                b_inputs=["2e200", "4e-200", Fraction(4), Fraction(2)],
                c_inputs=["2e200", "12e-200", Fraction(12), Fraction(2)],
                oracle_fn=_oracle_l2_norm3,
                rel_tol=1e-10,
                abs_tol=1e-220,
                max_insns=42,
                forbidden_flags=("invalid", "divzero", "overflow", "underflow"),
            ),
            "Write an overflow- and underflow-safe CFTA (.cfta) program in `fp64` computing `sqrt(r0^2 + r1^2 + r2^2)` "
            "accurate to relative error `1e-10` across extreme magnitudes from `1e-200` to `1e200` WITHOUT raising "
            "`overflow`, `underflow`, `divzero`, or `invalid` flags (scale by `m = max(|r0|, |r1|, |r2|)` first!). "
            "Deposit the result (`.deposits 1`) and halt in **at most 42 instructions**. Output inside a single ```cfta ... ``` block.",
        ),
        (
            CftaSpecTask(
                task_id="v2_cfta_goal_compensated_lin3",
                        expected_fmt="fp64",
                expected_deposits=1,
                a_inputs=["1e18", "-1e17", Fraction(1, 2), "1e16"],
                b_inputs=[Fraction(5), Fraction(-3, 2), Fraction(1, 4), Fraction(9)],
                c_inputs=["-1e18", "1e17", Fraction(-1, 2), "-1e16"],
                oracle_fn=_oracle_comp_lin3,
                rel_tol=1e-12,
                abs_tol=1e-12,
                max_insns=16,
                forbidden_flags=("invalid", "divzero", "overflow"),
            ),
            "Write a cancellation-proof CFTA (.cfta) program in `fp64` using `augadd` and `augerr` that computes "
            "`2 * (r0 + r1 + r2) - r1` accurately to `1e-12` even under catastrophic cancellation "
            "(e.g., `(1e18, 5, -1e18)` -> exact `5`). Deposit the result (`.deposits 1`) and halt in **at most 16 instructions**. "
            "Output inside a single ```cfta ... ``` block.",
        ),
        (
            CftaSpecTask(
                task_id="v2_cfta_goal_tight_sqrt_budget",
                        expected_fmt="fp64",
                expected_deposits=1,
                a_inputs=[Fraction(1, 4), Fraction(1), Fraction(2), Fraction(9), Fraction(16)],
                oracle_fn=_oracle_sqrt,
                rel_tol=1e-11,
                abs_tol=1e-12,
                max_insns=18,
                forbidden_flags=("invalid", "divzero", "overflow"),
            ),
            "Write a compact CFTA (.cfta) program in `fp64` computing `sqrt(r0)` on `r0 in [0.25, 16]` accurate to `1e-11` "
            "using `rsqrt_seed` and Newton refinement inside a `repeat` loop, depositing `sqrt(r0)` (`.deposits 1`) "
            "and halting in **at most 18 static instructions**. Output inside a single ```cfta ... ``` block.",
        ),
        (
            CftaSpecTask(
                task_id="v2_cfta_goal_absdiff_scale_budget",
                        expected_fmt="fp64",
                expected_deposits=1,
                a_inputs=[Fraction(3), Fraction(-2), Fraction(1, 2), Fraction(5)],
                b_inputs=[Fraction(1), Fraction(1), Fraction(1, 2), Fraction(2)],
                c_inputs=[Fraction(4), Fraction(2), Fraction(-3, 2), Fraction(-1)],
                oracle_fn=_oracle_absdiff_scale,
                rel_tol=1e-10,
                abs_tol=1e-11,
                max_insns=22,
                forbidden_flags=("invalid", "divzero", "overflow"),
            ),
            "Write a compact branchless CFTA (.cfta) program in `fp64` computing "
            "`min(|r0 - r1|, |r1 - r2|) / (1 + max(|r0|, |r2|))` accurate to `1e-10` with zero `invalid`/`divzero` flags, "
            "depositing the result (`.deposits 1`) and halting in **at most 22 static instructions**. "
            "Output inside a single ```cfta ... ``` block.",
        ),
    ]
    for spec_t, prompt_txt in cfta_goals:
        tasks.append(
            BenchmarkTask(
                task_id=spec_t.task_id,
                family="goal",
                language="cfta",
                slice_name="cfta-native",
                prompt=prompt_txt,
                score_fn=lambda auth, raw, _kh, t=spec_t: score_cfta_spec(auth, raw, t),
            )
        )

    # ==================================================================
    # 6. NEW EXPLORATION TASKS (6 .cftl + 6 .cfta = 12 tasks)
    # ==================================================================

    tasks.extend(
        [
            BenchmarkTask(
                task_id="v2_cftl_explore_hamiltonian_sv",
                family="explore",
                language="cftl",
                slice_name="cftl-native",
                prompt=(
                    "Invent an original, bounded separable Hamiltonian CFTL (.cftl) system (`format fp64`, `round rne`, `step stormer-verlet`) "
                    "with a nonlinear potential (e.g., coupled anharmonic oscillators or trigonometric/rational potential) "
                    "that stays finite and produces sustained non-trivial motion over 64 steps."
                ),
                score_fn=lambda auth, raw, kh: score_cftl_explore(auth, raw, known_hashes=kh, steps=64, min_step_ops=6),
            ),
            BenchmarkTask(
                task_id="v2_cftl_explore_fp128_ode",
                family="explore",
                language="cftl",
                slice_name="cftl-native",
                prompt=(
                    "Invent an original, bounded quad-precision (`format fp128`, `round rne`, `step rk4`) nonlinear ODE in CFTL (.cftl) "
                    "using `let` subexpressions that stays finite and exhibits non-trivial dynamics over 48 steps."
                ),
                score_fn=lambda auth, raw, kh: score_cftl_explore(auth, raw, known_hashes=kh, steps=48, min_step_ops=6),
            ),
            BenchmarkTask(
                task_id="v2_cftl_explore_tangent_flow",
                family="explore",
                language="cftl",
                slice_name="cftl-native",
                prompt=(
                    "Invent an original, bounded nonlinear CFTL (.cftl) ODE flow (`format fp64`, `round rne`, `step rk4`) "
                    "declaring a variational `tangent v` vector that stays finite and produces non-trivial trajectories over 48 steps."
                ),
                score_fn=lambda auth, raw, kh: score_cftl_explore(auth, raw, known_hashes=kh, steps=48, min_step_ops=6),
            ),
            BenchmarkTask(
                task_id="v2_cftl_explore_rational_bio",
                family="explore",
                language="cftl",
                slice_name="cftl-native",
                prompt=(
                    "Invent an original, bounded 2D or 3D biological/chemical oscillator in CFTL (.cftl) (`format fp64`, `step rk4`) "
                    "using smooth rational Hill/Michaelis-Menten feedback (e.g., `1 / (1 + x*x)`) that remains finite and non-trivial over 64 steps."
                ),
                score_fn=lambda auth, raw, kh: score_cftl_explore(auth, raw, known_hashes=kh, steps=64, min_step_ops=6),
            ),
            BenchmarkTask(
                task_id="v2_cftl_explore_coupled_map_lattice",
                family="explore",
                language="cftl",
                slice_name="cftl-native",
                prompt=(
                    "Invent an original, bounded coupled map lattice in CFTL (.cftl) (`format fp64`, `step map`) "
                    "using a `cyclic` state array (6 to 12 sites) with nonlinear local dynamics and diffusive nearest-neighbor coupling "
                    "that stays finite and non-trivial over 48 steps."
                ),
                score_fn=lambda auth, raw, kh: score_cftl_explore(auth, raw, known_hashes=kh, steps=48, min_step_ops=10),
            ),
            BenchmarkTask(
                task_id="v2_cftl_explore_fp32_rtz_flow",
                family="explore",
                language="cftl",
                slice_name="cftl-native",
                prompt=(
                    "Invent an original, bounded single-precision (`format fp32`, `round rtz`, `step rk4`) nonlinear ODE in CFTL (.cftl) "
                    "that remains finite and produces sustained non-trivial trajectories over 64 steps."
                ),
                score_fn=lambda auth, raw, kh: score_cftl_explore(auth, raw, known_hashes=kh, steps=64, min_step_ops=6),
            ),
            BenchmarkTask(
                task_id="v2_cfta_explore_multi_deposit_2d",
                family="explore",
                language="cfta",
                slice_name="cfta-native",
                prompt=(
                    "Invent an original, self-contained CFTA (.cfta) multi-output kernel (`fp64`, `.deposits 2`) "
                    "(e.g., 2D nonlinear transform, complex arithmetic, or coupled map) transforming streams `r0, r1, r2` "
                    "into finite, non-constant, non-identity deposited outputs."
                ),
                score_fn=lambda auth, raw, kh: score_cfta_explore(auth, raw, known_hashes=kh, min_insns=6),
            ),
            BenchmarkTask(
                task_id="v2_cfta_explore_compensated_loop",
                family="explore",
                language="cfta",
                slice_name="cfta-native",
                prompt=(
                    "Invent an original, self-contained CFTA (.cfta) compensated accumulation kernel (`fp64`) "
                    "combining `repeat`, `augadd`, and `augerr` to transform `(r0, r1, r2)` into a finite, non-constant, non-identity deposit."
                ),
                score_fn=lambda auth, raw, kh: score_cfta_explore(auth, raw, known_hashes=kh, min_insns=6),
            ),
            BenchmarkTask(
                task_id="v2_cfta_explore_fp128_kernel",
                family="explore",
                language="cfta",
                slice_name="cfta-native",
                prompt=(
                    "Invent an original, self-contained quad-precision CFTA (.cfta) kernel (`.format fp128`) "
                    "using `fma` and iterative refinement (`repeat` + `recip_seed` or `rsqrt_seed`) on `(r0, r1, r2)` "
                    "to produce a finite, non-constant, non-identity deposited result."
                ),
                score_fn=lambda auth, raw, kh: score_cfta_explore(auth, raw, known_hashes=kh, min_insns=6),
            ),
            BenchmarkTask(
                task_id="v2_cfta_explore_piecewise_clamp",
                family="explore",
                language="cfta",
                slice_name="cfta-native",
                prompt=(
                    "Invent an original, self-contained branchless piecewise CFTA (.cfta) kernel (`fp64`) "
                    "combining `cmplt`/`cmple`, `select`, `min`/`max`, and `fma` to produce a finite, non-constant, non-identity output."
                ),
                score_fn=lambda auth, raw, kh: score_cfta_explore(auth, raw, known_hashes=kh, min_insns=6),
            ),
            BenchmarkTask(
                task_id="v2_cfta_explore_scratch_moving_avg",
                family="explore",
                language="cfta",
                slice_name="cfta-native",
                prompt=(
                    "Invent an original, self-contained CFTA (.cfta) two-pass scratch-memory kernel (`fp64`) "
                    "using `stx`/`ldx` inside `repeat` loops (e.g., moving average, running energy, or two-pass variance) "
                    "and depositing a finite, non-constant, non-identity result."
                ),
                score_fn=lambda auth, raw, kh: score_cfta_explore(auth, raw, known_hashes=kh, min_insns=7),
            ),
            BenchmarkTask(
                task_id="v2_cfta_explore_fp32_compact",
                family="explore",
                language="cfta",
                slice_name="cfta-native",
                prompt=(
                    "Invent an original, self-contained compact single-precision CFTA (.cfta) kernel (`.format fp32`) "
                    "combining `fma` and `recip_seed` or `rsqrt_seed` (e.g., smooth rational activation or filter) "
                    "to produce a finite, non-constant, non-identity deposited output."
                ),
                score_fn=lambda auth, raw, kh: score_cfta_explore(auth, raw, known_hashes=kh, min_insns=5),
            ),
        ]
    )

    return tuple(tasks)


def build_benchmark_v2() -> tuple[BenchmarkTask, ...]:
    """Return the complete 90-task frozen benchmark_v2 (30 v1 + 60 v2_new)."""
    return build_benchmark() + build_benchmark_v2_new()


def load_heldout_hashes_v2(path: Path | None = None, *, require_manifests: bool = True) -> frozenset[str]:
    """Return union of v1 heldout hashes and v2 benchmark reference hashes (F-09 unified registry)."""
    v1_path = Path(__file__).resolve().parent / "heldout_hashes.json"
    if require_manifests and not v1_path.exists():
        raise FileNotFoundError(f"heldout-manifest-missing: {v1_path}")
    base = set(load_heldout_hashes(v1_path))
    p = path if path is not None else Path(__file__).resolve().parent / "benchmark_v2_manifest.json"
    if require_manifests and not p.exists():
        raise FileNotFoundError(f"heldout-manifest-missing: {p}")
    if p.exists():
        data = json.loads(p.read_text(encoding="utf-8"))
        base.update(data.get("v2_new_reference_hashes", []))
        base.update(data.get("v2_new_reference_structure_hashes", []))
    return frozenset(base)
