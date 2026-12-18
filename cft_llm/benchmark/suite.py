"""Frozen 30-task held-out benchmark suite across 3 families x 3 abstraction slices.

Matrix:
  - Families: spec (16), goal (8), explore (6) = 30 tasks (15 cftl + 15 cfta)
  - Slices:   shared (6: 3 cftl + 3 cfta on identical math), cftl-native (12), cfta-native (12)

HonestFramework §§1, 3, 6:
  - Every spec oracle is an independent mpmath/exact-rational implementation sharing
    zero code with cft_golden or cftc.
  - Every task has a verified reference solution in `reference_solutions.py` proven
    to pass its own scorer.
  - All held-out canonical/structure hashes (benchmark references + all of
    cft-fp256/programs/) are frozen into `heldout_hashes.json` so training data
    generators can never leak them.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
import hashlib
import json
from pathlib import Path
from typing import Any, Callable

import mpmath

from ..authority import Authority
from ..prompts import system_prompt_for
from ..verify import (
    CftaSpecTask,
    CftlSpecTask,
    VerificationVerdict,
    score_cfta_explore,
    score_cfta_spec,
    score_cftl_explore,
    score_cftl_goal_positive_lyapunov,
    score_cftl_goal_precision_divergence,
    score_cftl_goal_rounding_divergence,
    score_cftl_spec,
)


@dataclass(frozen=True)
class BenchmarkTask:
    task_id: str
    family: str  # "spec" | "goal" | "explore"
    language: str  # "cftl" | "cfta"
    slice_name: str  # "shared" | "cftl-native" | "cfta-native"
    prompt: str
    score_fn: Callable[[Authority, str, frozenset[str]], VerificationVerdict]
    shared_pair_id: str | None = None

    def system_prompt(self) -> str:
        return system_prompt_for(self.language)

    def spec_fingerprint(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "family": self.family,
            "language": self.language,
            "slice_name": self.slice_name,
            "shared_pair_id": self.shared_pair_id,
            "prompt_sha256": hashlib.sha256(self.prompt.encode("utf-8")).hexdigest(),
        }


# ======================================================================
# Independent mathematical oracles (zero shared code with cft_golden)
# ======================================================================

def _oracle_logistic_16(init_state: list[mpmath.mpf], steps: int) -> list[mpmath.mpf]:
    with mpmath.workdps(70):
        x = mpmath.mpf(init_state[0])
        r = mpmath.mpf(7) / mpmath.mpf(2)
        for _ in range(steps):
            x = r * x * (1 - x)
        return [x]


def _oracle_logistic_16_cfta(a, _b, _c):
    return _oracle_logistic_16([a], 16)


def _oracle_damped_euler_10(init_state: list[mpmath.mpf], steps: int) -> list[mpmath.mpf]:
    with mpmath.workdps(70):
        x = mpmath.mpf(init_state[0])
        v = mpmath.mpf(init_state[1])
        h = mpmath.mpf(1) / mpmath.mpf(16)
        gamma = mpmath.mpf(1) / mpmath.mpf(4)
        for _ in range(steps):
            dx = v
            dv = -x - gamma * v
            x = x + h * dx
            v = v + h * dv
        return [x, v]


def _oracle_damped_euler_10_cfta(a, b, _c):
    return _oracle_damped_euler_10([a, b], 10)


def _oracle_horner4(init_state: list[mpmath.mpf], steps: int) -> list[mpmath.mpf]:
    with mpmath.workdps(70):
        x = mpmath.mpf(init_state[0])
        for _ in range(steps):
            p = mpmath.mpf(1) / mpmath.mpf(5)
            p = p * x - mpmath.mpf(1) / mpmath.mpf(3)
            p = p * x + mpmath.mpf(1) / mpmath.mpf(2)
            p = p * x - mpmath.mpf(1)
            p = p * x + mpmath.mpf(2)
            x = p
        return [x]


def _oracle_horner4_cfta(a, _b, _c):
    return _oracle_horner4([a], 1)


def _rk4_generic(rhs, state: list[mpmath.mpf], h: mpmath.mpf, steps: int) -> list[mpmath.mpf]:
    y = [mpmath.mpf(v) for v in state]
    n = len(y)
    for _ in range(steps):
        k1 = rhs(y)
        k2 = rhs([y[i] + (h / 2) * k1[i] for i in range(n)])
        k3 = rhs([y[i] + (h / 2) * k2[i] for i in range(n)])
        k4 = rhs([y[i] + h * k3[i] for i in range(n)])
        y = [y[i] + (h / 6) * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]) for i in range(n)]
    return y


def _sv_generic(acc_fn, state: list[mpmath.mpf], h: mpmath.mpf, steps: int) -> list[mpmath.mpf]:
    """Generic drift-kick-drift Stormer-Verlet for q = state[:k], p = state[k:]."""
    k = len(state) // 2
    q = [mpmath.mpf(v) for v in state[:k]]
    p = [mpmath.mpf(v) for v in state[k:]]
    for _ in range(steps):
        q_mid = [q[i] + (h / 2) * p[i] for i in range(k)]
        a = acc_fn(q_mid)
        p = [p[i] + h * a[i] for i in range(k)]
        q = [q_mid[i] + (h / 2) * p[i] for i in range(k)]
    return q + p


def _oracle_lorenz63(init_state: list[mpmath.mpf], steps: int) -> list[mpmath.mpf]:
    with mpmath.workdps(70):
        sigma = mpmath.mpf(10)
        rho = mpmath.mpf(28)
        beta = mpmath.mpf(8) / mpmath.mpf(3)
        h = mpmath.mpf(1) / mpmath.mpf(100)
        return _rk4_generic(
            lambda s: [sigma * (s[1] - s[0]), s[0] * (rho - s[2]) - s[1], s[0] * s[1] - beta * s[2]],
            init_state,
            h,
            steps,
        )


def _oracle_henonheiles(init_state: list[mpmath.mpf], steps: int) -> list[mpmath.mpf]:
    with mpmath.workdps(70):
        h = mpmath.mpf(1) / mpmath.mpf(64)
        return _sv_generic(
            lambda q: [-q[0] - 2 * q[0] * q[1], -q[1] - q[0] * q[0] + q[1] * q[1]],
            init_state,
            h,
            steps,
        )


def _oracle_kepler_fp256(init_state: list[mpmath.mpf], steps: int) -> list[mpmath.mpf]:
    with mpmath.workdps(95):
        h = mpmath.mpf(1) / mpmath.mpf(64)

        def acc(q):
            r2 = q[0] * q[0] + q[1] * q[1]
            r3 = r2 * mpmath.sqrt(r2)
            return [-q[0] / r3, -q[1] / r3]

        return _sv_generic(acc, init_state, h, steps)


def _oracle_pendulum_rdn(init_state: list[mpmath.mpf], steps: int) -> list[mpmath.mpf]:
    with mpmath.workdps(70):
        h = mpmath.mpf(1) / mpmath.mpf(32)
        gamma = mpmath.mpf(1) / mpmath.mpf(8)
        return _rk4_generic(
            lambda s: [s[1], -mpmath.sin(s[0]) - gamma * s[1]],
            init_state,
            h,
            steps,
        )


def _oracle_ring_diffusion(init_state: list[mpmath.mpf], steps: int) -> list[mpmath.mpf]:
    with mpmath.workdps(70):
        h = mpmath.mpf(1) / mpmath.mpf(16)
        alpha = mpmath.mpf(1) / mpmath.mpf(4)
        n = len(init_state)

        def rhs(u):
            return [alpha * (u[(i + 1) % n] - 2 * u[i] + u[(i - 1) % n]) for i in range(n)]

        return _rk4_generic(rhs, init_state, h, steps)


def _oracle_collatz_8(a, _b, _c):
    n = int(a)
    steps = 0
    for _ in range(8):
        if n <= 1:
            break
        n = n // 2 if (n % 2 == 0) else 3 * n + 1
        steps += 1
    return [mpmath.mpf(n), mpmath.mpf(steps)]


def _oracle_scratch_reverse_sum(a, b, _c):
    with mpmath.workdps(70):
        a_m, b_m = mpmath.mpf(a), mpmath.mpf(b)
        terms = [a_m + k * b_m for k in range(8)]
        return [sum(reversed(terms), mpmath.mpf(0))]


# ======================================================================
# Benchmark task registry (single source of truth: build_benchmark())
# ======================================================================

def _oracle_comp_sum3(a, b, c):
    """Exact Fraction oracle for a + b + c (zero precision loss at any finite fp64 magnitude, F-10)."""
    def _f(v):
        return Fraction(v) if isinstance(v, (Fraction, int, float)) else Fraction(Decimal(str(v).strip()))

    exact = _f(a) + _f(b) + _f(c)
    with mpmath.workdps(100):
        return [mpmath.mpf(exact.numerator) / mpmath.mpf(exact.denominator)]


def build_benchmark() -> tuple[BenchmarkTask, ...]:
    """Construct the frozen 30-task held-out benchmark suite."""
    tasks: list[BenchmarkTask] = []

    # ------------------------------------------------------------------
    # FAMILY 1: SPEC -> PROGRAM — SHARED SLICE (6 tasks = 3 paired math specs)
    # ------------------------------------------------------------------

    # Pair 1: 16-step logistic map r = 7/2
    spec_logistic_cftl = CftlSpecTask(
        task_id="shared_spec_logistic_cftl",
        steps=16,
        initial_states=[[Fraction(1, 3)], [Fraction(2, 5)], [Fraction(3, 4)]],
        oracle_fn=_oracle_logistic_16,
        expected_fmt="fp64",
        expected_rounding="rne",
        expected_integrator="map",
        expected_n_state=1,
        rel_tol=1e-11,
        abs_tol=1e-12,
    )
    tasks.append(
        BenchmarkTask(
            task_id="shared_spec_logistic_cftl",
            family="spec",
            language="cftl",
            slice_name="shared",
            shared_pair_id="pair_logistic",
            prompt=(
                "Write a CFTL (.cftl) program in `fp64` with rounding `rne` for the discrete logistic map:\n"
                "  x_{n+1} = (7/2) * x_n * (1 - x_n)\n"
                "Declare a single scalar state `x`, use `step map`, and represent 7/2 as an exact rational."
            ),
            score_fn=lambda auth, raw, _kh, t=spec_logistic_cftl: score_cftl_spec(auth, raw, t),
        )
    )

    spec_logistic_cfta = CftaSpecTask(
        task_id="shared_spec_logistic_cfta",
        a_inputs=[Fraction(1, 3), Fraction(2, 5), Fraction(3, 4)],
        oracle_fn=_oracle_logistic_16_cfta,
        expected_fmt="fp64",
        expected_deposits=1,
        rel_tol=1e-11,
        abs_tol=1e-12,
        max_insns=24,
    )
    tasks.append(
        BenchmarkTask(
            task_id="shared_spec_logistic_cfta",
            family="spec",
            language="cfta",
            slice_name="shared",
            shared_pair_id="pair_logistic",
            prompt=(
                "Write a CFTA (.cfta) program in `fp64` that takes initial `x` in stream `r0`, "
                "iterates the discrete logistic map x_{n+1} = 3.5 * x_n * (1 - x_n) exactly 16 times "
                "using a `repeat 16` loop, deposits the final `x` (`.deposits 1`), and halts. "
                "Keep the program to at most 24 instructions."
            ),
            score_fn=lambda auth, raw, _kh, t=spec_logistic_cfta: score_cfta_spec(auth, raw, t),
        )
    )

    # Pair 2: 10-step damped harmonic oscillator (explicit Euler, h = 1/16)
    spec_euler_cftl = CftlSpecTask(
        task_id="shared_spec_damped_euler_cftl",
        steps=10,
        initial_states=[
            [Fraction(1), Fraction(0)],
            [Fraction(-1, 2), Fraction(3, 4)],
            [Fraction(2), Fraction(-1)],
        ],
        oracle_fn=_oracle_damped_euler_10,
        expected_fmt="fp64",
        expected_rounding="rne",
        expected_integrator="euler",
        expected_n_state=2,
        rel_tol=1e-12,
        abs_tol=1e-12,
    )
    tasks.append(
        BenchmarkTask(
            task_id="shared_spec_damped_euler_cftl",
            family="spec",
            language="cftl",
            slice_name="shared",
            shared_pair_id="pair_damped_euler",
            prompt=(
                "Write a CFTL (.cftl) program in `fp64` with rounding `rne` for the damped harmonic oscillator:\n"
                "  d/dt x = v\n"
                "  d/dt v = -x - (1/4) * v\n"
                "Declare states in order `x, v` and integrate with `step euler, h = 1/16`."
            ),
            score_fn=lambda auth, raw, _kh, t=spec_euler_cftl: score_cftl_spec(auth, raw, t),
        )
    )

    spec_euler_cfta = CftaSpecTask(
        task_id="shared_spec_damped_euler_cfta",
        a_inputs=[Fraction(1), Fraction(-1, 2), Fraction(2)],
        b_inputs=[Fraction(0), Fraction(3, 4), Fraction(-1)],
        oracle_fn=_oracle_damped_euler_10_cfta,
        expected_fmt="fp64",
        expected_deposits=2,
        rel_tol=1e-12,
        abs_tol=1e-12,
        max_insns=32,
    )
    tasks.append(
        BenchmarkTask(
            task_id="shared_spec_damped_euler_cfta",
            family="spec",
            language="cfta",
            slice_name="shared",
            shared_pair_id="pair_damped_euler",
            prompt=(
                "Write a CFTA (.cfta) program in `fp64` that takes initial `x` in `r0` and `v` in `r1`, "
                "performs 10 explicit Euler steps with step size h = 1/16 (0.0625) of the damped harmonic oscillator:\n"
                "  x_next = x + h * v\n"
                "  v_next = v + h * (-x - 0.25 * v)\n"
                "(note: compute both derivatives from the step's starting x and v before updating), "
                "deposits final `x` then final `v` (`.deposits 2`), and halts. Keep it to at most 32 instructions."
            ),
            score_fn=lambda auth, raw, _kh, t=spec_euler_cfta: score_cfta_spec(auth, raw, t),
        )
    )

    # Pair 3: Degree-4 Horner polynomial
    spec_horner_cftl = CftlSpecTask(
        task_id="shared_spec_horner4_cftl",
        steps=1,
        initial_states=[[Fraction(-2)], [Fraction(0)], [Fraction(1, 2)], [Fraction(7, 4)]],
        oracle_fn=_oracle_horner4,
        expected_fmt="fp64",
        expected_rounding="rne",
        expected_integrator="map",
        expected_n_state=1,
        rel_tol=1e-13,
        abs_tol=1e-13,
    )
    tasks.append(
        BenchmarkTask(
            task_id="shared_spec_horner4_cftl",
            family="spec",
            language="cftl",
            slice_name="shared",
            shared_pair_id="pair_horner4",
            prompt=(
                "Write a CFTL (.cftl) program in `fp64` with rounding `rne` using `step map` and a single state `x` "
                "that evaluates the degree-4 polynomial via Horner's method:\n"
                "  P(x) = ((((1/5) * x - 1/3) * x + 1/2) * x - 1) * x + 2\n"
                "Use exact rational constants and `fma`."
            ),
            score_fn=lambda auth, raw, _kh, t=spec_horner_cftl: score_cftl_spec(auth, raw, t),
        )
    )

    spec_horner_cfta = CftaSpecTask(
        task_id="shared_spec_horner4_cfta",
        a_inputs=[Fraction(-2), Fraction(0), Fraction(1, 2), Fraction(7, 4)],
        oracle_fn=_oracle_horner4_cfta,
        expected_fmt="fp64",
        expected_deposits=1,
        rel_tol=1e-13,
        abs_tol=1e-13,
        max_insns=16,
    )
    tasks.append(
        BenchmarkTask(
            task_id="shared_spec_horner4_cfta",
            family="spec",
            language="cfta",
            slice_name="shared",
            shared_pair_id="pair_horner4",
            prompt=(
                "Write a CFTA (.cfta) program in `fp64` that takes `x` in `r0` and evaluates the degree-4 polynomial:\n"
                "  P(x) = ((((1/5) * x - 1/3) * x + 1/2) * x - 1) * x + 2\n"
                "using Horner's method with `fma`, deposits the result (`.deposits 1`), and halts. "
                "Use accurate decimal constants (at least 17 significant digits for 1/3) and at most 16 instructions."
            ),
            score_fn=lambda auth, raw, _kh, t=spec_horner_cfta: score_cfta_spec(auth, raw, t),
        )
    )

    # ------------------------------------------------------------------
    # FAMILY 1: SPEC -> PROGRAM — CFTL-NATIVE SLICE (5 tasks)
    # ------------------------------------------------------------------

    spec_l63 = CftlSpecTask(
        task_id="cftl_spec_lorenz63_rk4",
        steps=20,
        initial_states=[
            [Fraction(1), Fraction(1), Fraction(1)],
            [Fraction(-4), Fraction(5), Fraction(20)],
        ],
        oracle_fn=_oracle_lorenz63,
        expected_fmt="fp64",
        expected_rounding="rne",
        expected_integrator="rk4",
        expected_n_state=3,
        rel_tol=1e-11,
        abs_tol=1e-12,
    )
    tasks.append(
        BenchmarkTask(
            task_id="cftl_spec_lorenz63_rk4",
            family="spec",
            language="cftl",
            slice_name="cftl-native",
            prompt=(
                "Write a CFTL (.cftl) program in `fp64`, rounding `rne`, for the Lorenz-63 system:\n"
                "  d/dt x = sigma * (y - x)\n"
                "  d/dt y = x * (rho - z) - y\n"
                "  d/dt z = x * y - beta * z\n"
                "with parameters sigma = 10, rho = 28, beta = 8/3, states in order `x, y, z`, "
                "and integrator `step rk4, h = 1/100`."
            ),
            score_fn=lambda auth, raw, _kh, t=spec_l63: score_cftl_spec(auth, raw, t),
        )
    )

    spec_hh = CftlSpecTask(
        task_id="cftl_spec_henonheiles_sv",
        steps=20,
        initial_states=[
            [Fraction(1, 5), Fraction(-1, 4), Fraction(1, 8), Fraction(1, 10)],
            [Fraction(-1, 3), Fraction(1, 6), Fraction(0), Fraction(-1, 5)],
        ],
        oracle_fn=_oracle_henonheiles,
        expected_fmt="fp64",
        expected_rounding="rne",
        expected_integrator="stormer-verlet",
        expected_n_state=4,
        rel_tol=1e-12,
        abs_tol=1e-12,
    )
    tasks.append(
        BenchmarkTask(
            task_id="cftl_spec_henonheiles_sv",
            family="spec",
            language="cftl",
            slice_name="cftl-native",
            prompt=(
                "Write a CFTL (.cftl) program in `fp64`, rounding `rne`, for the Hénon-Heiles Hamiltonian system:\n"
                "  d/dt x  = px\n"
                "  d/dt y  = py\n"
                "  d/dt px = -x - 2 * x * y\n"
                "  d/dt py = -y - x^2 + y^2\n"
                "Declare states in order `x, y, px, py` and integrate with `step stormer-verlet, h = 1/64, q = (x, y), p = (px, py)`."
            ),
            score_fn=lambda auth, raw, _kh, t=spec_hh: score_cftl_spec(auth, raw, t),
        )
    )

    spec_kepler = CftlSpecTask(
        task_id="cftl_spec_kepler_fp256_sv",
        steps=10,
        initial_states=[
            [Fraction(1), Fraction(0), Fraction(0), Fraction(1)],
            [Fraction(3, 2), Fraction(1, 2), Fraction(-1, 4), Fraction(3, 4)],
        ],
        oracle_fn=_oracle_kepler_fp256,
        expected_fmt="fp256",
        expected_rounding="rne",
        expected_integrator="stormer-verlet",
        expected_n_state=4,
        rel_tol=1e-65,
        abs_tol=1e-65,
        dps=95,
    )
    tasks.append(
        BenchmarkTask(
            task_id="cftl_spec_kepler_fp256_sv",
            family="spec",
            language="cftl",
            slice_name="cftl-native",
            prompt=(
                "Write a CFTL (.cftl) program at **`fp256`** precision, rounding `rne`, for the planar Kepler problem:\n"
                "  r2 = x^2 + y^2,  r3 = r2 * sqrt(r2)\n"
                "  d/dt x  = px\n"
                "  d/dt y  = py\n"
                "  d/dt px = -(x / r3)\n"
                "  d/dt py = -(y / r3)\n"
                "Declare states in order `x, y, px, py` and integrate with `step stormer-verlet, h = 1/64, q = (x, y), p = (px, py)`."
            ),
            score_fn=lambda auth, raw, _kh, t=spec_kepler: score_cftl_spec(auth, raw, t),
        )
    )

    spec_pendulum = CftlSpecTask(
        task_id="cftl_spec_pendulum_tangent_rdn",
        steps=10,
        initial_states=[
            [Fraction(1, 2), Fraction(1, 4)],
            [Fraction(-3, 4), Fraction(1, 2)],
        ],
        initial_tangents=[
            [[Fraction(1), Fraction(0)]],
            [[Fraction(0), Fraction(1)]],
        ],
        oracle_fn=_oracle_pendulum_rdn,
        expected_fmt="fp64",
        expected_rounding="rdn",
        expected_integrator="rk4",
        expected_n_state=2,
        expected_n_tangents=1,
        rel_tol=1e-11,
        abs_tol=1e-12,
    )
    tasks.append(
        BenchmarkTask(
            task_id="cftl_spec_pendulum_tangent_rdn",
            family="spec",
            language="cftl",
            slice_name="cftl-native",
            prompt=(
                "Write a CFTL (.cftl) program in `fp64` with directed rounding **`rdn`** for the damped nonlinear pendulum "
                "with one automatic variational tangent vector (`tangent v`):\n"
                "  d/dt theta = omega\n"
                "  d/dt omega = -sin(theta) - (1/8) * omega\n"
                "Declare states in order `theta, omega`, declare `tangent v`, and integrate with `step rk4, h = 1/32`."
            ),
            score_fn=lambda auth, raw, _kh, t=spec_pendulum: score_cftl_spec(auth, raw, t),
        )
    )

    spec_ring = CftlSpecTask(
        task_id="cftl_spec_ring_diffusion_cyclic",
        steps=10,
        initial_states=[
            [Fraction(1), Fraction(0), Fraction(0), Fraction(0), Fraction(-1), Fraction(0), Fraction(1, 2), Fraction(0)],
            [Fraction(k + 1, 8) for k in range(8)],
        ],
        oracle_fn=_oracle_ring_diffusion,
        expected_fmt="fp64",
        expected_rounding="rne",
        expected_integrator="rk4",
        expected_n_state=8,
        rel_tol=1e-12,
        abs_tol=1e-12,
    )
    tasks.append(
        BenchmarkTask(
            task_id="cftl_spec_ring_diffusion_cyclic",
            family="spec",
            language="cftl",
            slice_name="cftl-native",
            prompt=(
                "Write a CFTL (.cftl) program in `fp64`, rounding `rne`, for 1D periodic diffusion on an 8-site cyclic ring:\n"
                "  state u[8] cyclic\n"
                "  d/dt u[i] = (1/4) * (u[i+1] - 2 * u[i] + u[i-1])\n"
                "Integrate with `step rk4, h = 1/16`."
            ),
            score_fn=lambda auth, raw, _kh, t=spec_ring: score_cftl_spec(auth, raw, t),
        )
    )

    # ------------------------------------------------------------------
    # FAMILY 1: SPEC -> PROGRAM — CFTA-NATIVE SLICE (5 tasks)
    # ------------------------------------------------------------------

    spec_recip = CftaSpecTask(
        task_id="cfta_spec_newton_recip_fp64",
        a_inputs=[Fraction(1, 2), Fraction(1), Fraction(3), Fraction(7, 4), Fraction(11, 3)],
        oracle_fn=lambda a, _b, _c: [mpmath.mpf(1) / mpmath.mpf(a)],
        expected_fmt="fp64",
        expected_deposits=1,
        rel_tol=1e-13,
        abs_tol=1e-13,
        max_insns=16,
    )
    tasks.append(
        BenchmarkTask(
            task_id="cfta_spec_newton_recip_fp64",
            family="spec",
            language="cfta",
            slice_name="cfta-native",
            prompt=(
                "Write a CFTA (.cfta) program in `fp64` that computes the reciprocal `1 / r0` for positive inputs `r0 in [0.5, 4.0]` "
                "to relative error < 1e-13 using `recip_seed` and Newton-Raphson iterations (`y <- y * (2 - a * y)` via `fma`), "
                "deposits the result (`.deposits 1`), and halts. Keep it to at most 16 instructions."
            ),
            score_fn=lambda auth, raw, _kh, t=spec_recip: score_cfta_spec(auth, raw, t),
        )
    )

    spec_sqrt = CftaSpecTask(
        task_id="cfta_spec_newton_sqrt_fp64",
        a_inputs=[Fraction(1, 4), Fraction(2), Fraction(3), Fraction(9), Fraction(15, 2)],
        oracle_fn=lambda a, _b, _c: [mpmath.sqrt(mpmath.mpf(a))],
        expected_fmt="fp64",
        expected_deposits=1,
        rel_tol=1e-12,
        abs_tol=1e-12,
        max_insns=24,
    )
    tasks.append(
        BenchmarkTask(
            task_id="cfta_spec_newton_sqrt_fp64",
            family="spec",
            language="cfta",
            slice_name="cfta-native",
            prompt=(
                "Write a CFTA (.cfta) program in `fp64` that computes `sqrt(r0)` for positive inputs `r0 in [0.25, 16]` "
                "to relative error < 1e-12 using `rsqrt_seed` and Newton-Raphson refinement (e.g., y <- y * (1.5 - 0.5 * a * y * y), "
                "then `sqrt(a) = a * y`), deposits the result (`.deposits 1`), and halts. Keep it to at most 24 instructions."
            ),
            score_fn=lambda auth, raw, _kh, t=spec_sqrt: score_cfta_spec(auth, raw, t),
        )
    )

    spec_clamp = CftaSpecTask(
        task_id="cfta_spec_branchless_clamp_fp64",
        a_inputs=[Fraction(-5), Fraction(0), Fraction(3, 2), Fraction(10)],
        b_inputs=[Fraction(-1), Fraction(-1), Fraction(0), Fraction(2)],
        c_inputs=[Fraction(2), Fraction(1), Fraction(5), Fraction(6)],
        oracle_fn=lambda a, b, c: [min(max(mpmath.mpf(a), mpmath.mpf(b)), mpmath.mpf(c))],
        expected_fmt="fp64",
        expected_deposits=1,
        rel_tol=0.0,
        abs_tol=0.0,
        max_insns=12,
        forbidden_flags=("invalid", "divzero", "overflow", "underflow", "inexact"),
    )
    tasks.append(
        BenchmarkTask(
            task_id="cfta_spec_branchless_clamp_fp64",
            family="spec",
            language="cfta",
            slice_name="cfta-native",
            prompt=(
                "Write a CFTA (.cfta) program in `fp64` that clamps `r0` to the interval `[r1, r2]` (assuming r1 <= r2), "
                "raising ZERO IEEE exception flags (not even `inexact`), deposits the exact clamped result (`.deposits 1`), "
                "and halts. Keep it to at most 12 instructions."
            ),
            score_fn=lambda auth, raw, _kh, t=spec_clamp: score_cfta_spec(auth, raw, t),
        )
    )

    spec_collatz = CftaSpecTask(
        task_id="cfta_spec_collatz_8steps_fp64",
        a_inputs=[Fraction(1), Fraction(3), Fraction(6), Fraction(7), Fraction(12)],
        oracle_fn=_oracle_collatz_8,
        expected_fmt="fp64",
        expected_deposits=2,
        rel_tol=0.0,
        abs_tol=0.0,
        max_insns=40,
        forbidden_flags=("invalid", "divzero", "overflow", "underflow", "inexact"),
    )
    tasks.append(
        BenchmarkTask(
            task_id="cfta_spec_collatz_8steps_fp64",
            family="spec",
            language="cfta",
            slice_name="cfta-native",
            prompt=(
                "Write a CFTA (.cfta) program in `fp64` that takes a positive integer `n` in `r0` (1 <= n <= 1000) "
                "and runs up to 8 Collatz steps (`n/2` if even, `3*n+1` if odd), stopping a lane once `n == 1` via `setact`, "
                "and counting how many steps that lane actually took (starting at 0). "
                "It must raise ZERO IEEE exception flags (including `inexact` — read parity off the fp64 bit pattern with integer shifts/masks, "
                "and avoid running `3*n+1` on an even lane if it would round). "
                "After `actall`, deposit final `n` then step count (`.deposits 2`), and halt. At most 40 instructions."
            ),
            score_fn=lambda auth, raw, _kh, t=spec_collatz: score_cfta_spec(auth, raw, t),
        )
    )

    spec_scratch = CftaSpecTask(
        task_id="cfta_spec_scratch_reverse_sum_fp64",
        a_inputs=[Fraction(1), Fraction(-3, 2), Fraction(1, 4)],
        b_inputs=[Fraction(1, 2), Fraction(1, 4), Fraction(-1, 8)],
        oracle_fn=_oracle_scratch_reverse_sum,
        expected_fmt="fp64",
        expected_deposits=1,
        rel_tol=1e-13,
        abs_tol=1e-13,
        max_insns=28,
    )
    tasks.append(
        BenchmarkTask(
            task_id="cfta_spec_scratch_reverse_sum_fp64",
            family="spec",
            language="cfta",
            slice_name="cfta-native",
            prompt=(
                "Write a CFTA (.cfta) program in `fp64` that generates the 8-term arithmetic progression "
                "t_k = r0 + k * r1 for k = 0..7, stores each term into per-lane scratch slots 0..7 using indexed `stx`, "
                "then reads them back in reverse order (slots 7 down to 0) using `ldx` and sums them, depositing the sum "
                "(`.deposits 1`) and halting. Keep it to at most 28 instructions."
            ),
            score_fn=lambda auth, raw, _kh, t=spec_scratch: score_cfta_spec(auth, raw, t),
        )
    )

    # ------------------------------------------------------------------
    # FAMILY 2: GOAL / OPTIMIZATION -> PROGRAM (8 tasks: 4 cftl + 4 cfta)
    # ------------------------------------------------------------------

    tasks.append(
        BenchmarkTask(
            task_id="cftl_goal_precision_div_map",
            family="goal",
            language="cftl",
            slice_name="cftl-native",
            prompt=(
                "Design a CFTL (.cftl) discrete map (`step map`, `format fp64`, `round rne`, 1 or 2 state variables) "
                "that stays bounded (`|state| <= 10`) over 80 steps from typical non-zero rational initial values in `(0, 1)`, "
                "yet whose `fp64` and `fp256` trajectories diverge by at least `0.01` by step 80."
            ),
            score_fn=lambda auth, raw, _kh: score_cftl_goal_precision_divergence(
                auth, raw, steps=80, min_divergence=1e-2, max_bound=10.0, allowed_integrators=("map",)
            ),
        )
    )

    tasks.append(
        BenchmarkTask(
            task_id="cftl_goal_precision_div_flow",
            family="goal",
            language="cftl",
            slice_name="cftl-native",
            prompt=(
                "Design a CFTL (.cftl) continuous ODE flow (`step rk4`, `euler`, or `stormer-verlet`, `format fp64`, `round rne`) "
                "that stays bounded (`|state| <= 200`) over 1000 steps from typical initial states in `(0, 1)`, "
                "yet whose `fp64` and `fp256` trajectories diverge by at least `1e-6` by step 1000."
            ),
            score_fn=lambda auth, raw, _kh: score_cftl_goal_precision_divergence(
                auth, raw, steps=1000, min_divergence=1e-6, max_bound=200.0,
                allowed_integrators=("rk4", "euler", "stormer-verlet"),
            ),
        )
    )

    tasks.append(
        BenchmarkTask(
            task_id="cftl_goal_rounding_div",
            family="goal",
            language="cftl",
            slice_name="cftl-native",
            prompt=(
                "Design a CFTL (.cftl) system (`format fp64`, `round rne`) that stays bounded (`|state| <= 100`) "
                "over 100 steps from typical order-1 initial states, yet diverges by at least `1e-4` when run under "
                "`round rdn` instead of `round rne`."
            ),
            score_fn=lambda auth, raw, _kh: score_cftl_goal_rounding_divergence(
                auth, raw, steps=100, min_divergence=1e-4, max_bound=100.0
            ),
        )
    )

    tasks.append(
        BenchmarkTask(
            task_id="cftl_goal_positive_lyapunov",
            family="goal",
            language="cftl",
            slice_name="cftl-native",
            prompt=(
                "Design an autonomous CFTL (.cftl) dynamical system (`format fp64`, `round rne`) with an explicit "
                "variational vector (`tangent v`) that remains strictly bounded (`|state| <= 200`) over 600 steps "
                "from typical order-1 initial states AND exhibits a strictly positive finite-time Lyapunov exponent "
                "(FTLE >= 0.15)."
            ),
            score_fn=lambda auth, raw, _kh: score_cftl_goal_positive_lyapunov(
                auth, raw, steps=600, min_lyapunov=0.15, max_bound=200.0
            ),
        )
    )

    # CFTA Goal tasks (tight budgets & numerical edge-case mastery)
    goal_exp_task = CftaSpecTask(
        task_id="cfta_goal_exp_poly_budget",
        a_inputs=[Fraction(-1, 2), Fraction(-1, 4), Fraction(0), Fraction(1, 5), Fraction(1, 2)],
        oracle_fn=lambda a, _b, _c: [mpmath.exp(mpmath.mpf(a))],
        expected_fmt="fp64",
        expected_deposits=1,
        rel_tol=1e-5,
        abs_tol=1e-6,
        max_insns=14,
    )
    tasks.append(
        BenchmarkTask(
            task_id="cfta_goal_exp_poly_budget",
            family="goal",
            language="cfta",
            slice_name="cfta-native",
            prompt=(
                "Write a CFTA (.cfta) program in `fp64` that approximates `exp(r0)` for `r0 in [-0.5, 0.5]` "
                "to relative error < 1e-5 in **at most 14 instructions** (self-contained, no external bank), "
                "deposits the result (`.deposits 1`), and halts."
            ),
            score_fn=lambda auth, raw, _kh, t=goal_exp_task: score_cfta_spec(auth, raw, t),
        )
    )

    goal_sin_task = CftaSpecTask(
        task_id="cfta_goal_sin_poly_budget",
        a_inputs=[Fraction(-1), Fraction(-1, 2), Fraction(0), Fraction(3, 8), Fraction(1)],
        oracle_fn=lambda a, _b, _c: [mpmath.sin(mpmath.mpf(a))],
        expected_fmt="fp64",
        expected_deposits=1,
        rel_tol=1e-5,
        abs_tol=1e-6,
        max_insns=14,
    )
    tasks.append(
        BenchmarkTask(
            task_id="cfta_goal_sin_poly_budget",
            family="goal",
            language="cfta",
            slice_name="cfta-native",
            prompt=(
                "Write a CFTA (.cfta) program in `fp64` that approximates `sin(r0)` for `r0 in [-1, 1]` "
                "to relative error < 1e-5 in **at most 14 instructions** (self-contained, no external bank), "
                "deposits the result (`.deposits 1`), and halts."
            ),
            score_fn=lambda auth, raw, _kh, t=goal_sin_task: score_cfta_spec(auth, raw, t),
        )
    )

    goal_hypot_task = CftaSpecTask(
        task_id="cfta_goal_hypot_no_overflow",
        a_inputs=[Fraction(3), "1e200", "3e-200", Fraction(0)],
        b_inputs=[Fraction(4), "1e200", "4e-200", Fraction(-5)],
        oracle_fn=lambda a, b, _c: [mpmath.hypot(mpmath.mpf(a), mpmath.mpf(b))],
        expected_fmt="fp64",
        expected_deposits=1,
        rel_tol=1e-11,
        abs_tol=1e-305,
        max_insns=45,
        forbidden_flags=("invalid", "divzero", "overflow"),
    )
    tasks.append(
        BenchmarkTask(
            task_id="cfta_goal_hypot_no_overflow",
            family="goal",
            language="cfta",
            slice_name="cfta-native",
            prompt=(
                "Write a CFTA (.cfta) program in `fp64` that computes `hypot(r0, r1) = sqrt(r0^2 + r1^2)` to relative error < 1e-11 "
                "WITHOUT overflowing or underflowing on extreme inputs like `(1e200, 1e200)` or `(3e-200, 4e-200)` and handling `(0, -5)` cleanly "
                "(must raise NO `overflow`, `invalid`, or `divzero` flags!). "
                "Hint: rescale by `m = max(|r0|, |r1|)` (handling `m == 0`), compute `m * sqrt((a/m)^2 + (b/m)^2)` via `recip_seed`/`rsqrt_seed` + Newton. "
                "Deposit the result (`.deposits 1`) and halt in at most 45 instructions."
            ),
            score_fn=lambda auth, raw, _kh, t=goal_hypot_task: score_cfta_spec(auth, raw, t),
        )
    )

    goal_comp_sum_task = CftaSpecTask(
        task_id="cfta_goal_compensated_sum3",
        a_inputs=["1e16", "-1e16", Fraction(1, 3), "1e20"],
        b_inputs=[Fraction(1), Fraction(1), Fraction(1, 7), Fraction(5)],
        c_inputs=["-1e16", "1e16", Fraction(-1, 3), "-1e20"],
        oracle_fn=_oracle_comp_sum3,
        expected_fmt="fp64",
        expected_deposits=1,
        rel_tol=1e-13,
        abs_tol=1e-14,
        max_insns=24,
    )
    tasks.append(
        BenchmarkTask(
            task_id="cfta_goal_compensated_sum3",
            family="goal",
            language="cfta",
            slice_name="cfta-native",
            prompt=(
                "Write a CFTA (.cfta) program in `fp64` that computes the compensated sum `r0 + r1 + r2` "
                "accurately even under catastrophic cancellation such as `(1e16, 1, -1e16) -> 1.0` and `(1e20, 5, -1e20) -> 5.0` "
                "(where naive `(r0 + r1) + r2` loses the middle term to `0.0`). "
                "Hint: use `augadd`/`augerr` (exact error-free addition) or Knuth's TwoSum. "
                "Deposit the result (`.deposits 1`) and halt in at most 24 instructions."
            ),
            score_fn=lambda auth, raw, _kh, t=goal_comp_sum_task: score_cfta_spec(auth, raw, t),
        )
    )

    # ------------------------------------------------------------------
    # FAMILY 3: OPEN-ENDED EXPLORATION (6 tasks: 3 cftl + 3 cfta)
    # ------------------------------------------------------------------

    tasks.append(
        BenchmarkTask(
            task_id="cftl_explore_transcendental_flow",
            family="explore",
            language="cftl",
            slice_name="cftl-native",
            prompt=(
                "Invent an original, bounded, non-trivial CFTL (.cftl) continuous ODE system (`fp64`, `rk4`) "
                "with at least 2 state variables that uses at least one transcendental built-in (`sin`, `cos`, `exp`, `atan`, etc.) "
                "and produces sustained nonlinear dynamics (neither stationary, exploding, nor collapsing to a single trivial point)."
            ),
            score_fn=lambda auth, raw, kh: score_cftl_explore(auth, raw, known_hashes=kh, steps=64, min_step_ops=6),
        )
    )

    tasks.append(
        BenchmarkTask(
            task_id="cftl_explore_cyclic_lattice",
            family="explore",
            language="cftl",
            slice_name="cftl-native",
            prompt=(
                "Invent an original, bounded, nonlinear coupled lattice CFTL (.cftl) system (`fp64`) using a `cyclic` state array "
                "(e.g., 6 to 16 sites) with nearest-neighbor coupling and nonlinear on-site dynamics that stays finite and non-trivial over 64 steps."
            ),
            score_fn=lambda auth, raw, kh: score_cftl_explore(auth, raw, known_hashes=kh, steps=64, min_step_ops=12),
        )
    )

    tasks.append(
        BenchmarkTask(
            task_id="cftl_explore_nonlinear_map",
            family="explore",
            language="cftl",
            slice_name="cftl-native",
            prompt=(
                "Invent an original, bounded 2D nonlinear discrete map (`step map`, `fp64`) in CFTL (.cftl) "
                "whose orbits stay finite and exhibit non-trivial, distinct trajectories across different initial conditions over 64 steps."
            ),
            score_fn=lambda auth, raw, kh: score_cftl_explore(auth, raw, known_hashes=kh, steps=64, min_step_ops=5),
        )
    )

    tasks.append(
        BenchmarkTask(
            task_id="cfta_explore_iterative_kernel",
            family="explore",
            language="cfta",
            slice_name="cfta-native",
            prompt=(
                "Invent an original, self-contained CFTA (.cfta) iterative numerical kernel (`fp64`) using a `repeat` loop "
                "(for example, an iterative solver, continued fraction, Padé/Chebyshev evaluation, or dynamical map) "
                "that transforms streams `r0, r1, r2` into a finite, non-constant, non-identity deposited output."
            ),
            score_fn=lambda auth, raw, kh: score_cfta_explore(auth, raw, known_hashes=kh, min_insns=6),
        )
    )

    tasks.append(
        BenchmarkTask(
            task_id="cfta_explore_branchless_bitwise",
            family="explore",
            language="cfta",
            slice_name="cfta-native",
            prompt=(
                "Invent an original, self-contained CFTA (.cfta) branchless algorithm (`fp64`) combining comparison/select "
                "or raw bitwise/integer opcodes (`iand`, `ior`, `ixor`, `ishr`, `iadd`, `select`, `copysign`) with floating-point ops "
                "to produce a finite, non-constant, non-identity deposited result."
            ),
            score_fn=lambda auth, raw, kh: score_cfta_explore(auth, raw, known_hashes=kh, min_insns=5),
        )
    )

    tasks.append(
        BenchmarkTask(
            task_id="cfta_explore_scratch_filter",
            family="explore",
            language="cfta",
            slice_name="cfta-native",
            prompt=(
                "Invent an original, self-contained CFTA (.cfta) algorithm (`fp64`) that uses per-lane scratch memory "
                "(`stl`/`ldl` or `stx`/`ldx`) inside a `repeat` loop (for example, a finite-impulse-response filter, recurrence buffer, "
                "or multi-stage accumulator) and deposits a finite, non-constant, non-identity result."
            ),
            score_fn=lambda auth, raw, kh: score_cfta_explore(auth, raw, known_hashes=kh, min_insns=6),
        )
    )

    return tuple(tasks)


def load_heldout_hashes(path: Path | None = None) -> frozenset[str]:
    p = path if path is not None else Path(__file__).resolve().parent / "heldout_hashes.json"
    if not p.exists():
        return frozenset()
    data = json.loads(p.read_text(encoding="utf-8"))
    hashes: set[str] = set()
    for key in ("cft_fp256_cftl_hashes", "cft_fp256_cfta_image_hashes", "cft_fp256_cfta_structure_hashes", "benchmark_reference_hashes"):
        hashes.update(data.get(key, []))
    return frozenset(hashes)
