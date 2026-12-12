"""Positive checks and planted-fault negative controls for cft_llm.verify.

HonestFramework §3: a gate you have not watched fail is not a gate.
Every verifier tier (extraction, encoding, parse/refusal, compile, spec oracle,
goal predicates, exploration novelty/non-degeneracy) has permanent negative
controls that must be refused by name.
"""

from __future__ import annotations

from fractions import Fraction
import mpmath
import pytest

from cft_llm.authority import load_authority
from cft_llm.verify import (
    CftaSpecTask,
    CftlSpecTask,
    decode_to_fraction,
    decode_to_mpf,
    encode_exact,
    extract_program,
    score_cfta_explore,
    score_cfta_spec,
    score_cftl_explore,
    score_cftl_goal_positive_lyapunov,
    score_cftl_goal_precision_divergence,
    score_cftl_goal_rounding_divergence,
    score_cftl_spec,
    verify_cfta,
    verify_cftl,
)


@pytest.fixture(scope="module")
def auth():
    return load_authority()


# ---- Independent textbook RK4 oracle for Lorenz-63 (shares zero code with cft_golden) ----

def _textbook_lorenz63_rk4(init_state: list[mpmath.mpf], steps: int) -> list[mpmath.mpf]:
    with mpmath.workdps(60):
        sigma = mpmath.mpf(10)
        rho = mpmath.mpf(28)
        beta = mpmath.mpf(8) / mpmath.mpf(3)
        h = mpmath.mpf(1) / mpmath.mpf(100)

        def rhs(x, y, z):
            return (sigma * (y - x), x * (rho - z) - y, x * y - beta * z)

        x, y, z = mpmath.mpf(init_state[0]), mpmath.mpf(init_state[1]), mpmath.mpf(init_state[2])
        for _ in range(steps):
            k1x, k1y, k1z = rhs(x, y, z)
            k2x, k2y, k2z = rhs(x + h * k1x / 2, y + h * k1y / 2, z + h * k1z / 2)
            k3x, k3y, k3z = rhs(x + h * k2x / 2, y + h * k2y / 2, z + h * k2z / 2)
            k4x, k4y, k4z = rhs(x + h * k3x, y + h * k3y, z + h * k3z)
            x = x + (h / 6) * (k1x + 2 * k2x + 2 * k3x + k4x)
            y = y + (h / 6) * (k1y + 2 * k2y + 2 * k3y + k4y)
            z = z + (h / 6) * (k1z + 2 * k2z + 2 * k3z + k4z)
        return [x, y, z]


LORENZ63_GOOD = """\
system lorenz63
format fp64
round  rne
state  x, y, z
param  sigma = 10, rho = 28, beta = 8/3
d/dt x = sigma * (y - x)
d/dt y = fma(x, rho - z, -y)
d/dt z = fma(x, y, -(beta * z))
step   rk4, h = 1/100
"""

LORENZ63_TANGENT_GOOD = """\
system lorenz63_tan
format fp64
round  rne
state  x, y, z
tangent v
param  sigma = 10, rho = 28, beta = 8/3
d/dt x = sigma * (y - x)
d/dt y = fma(x, rho - z, -y)
d/dt z = fma(x, y, -(beta * z))
step   rk4, h = 1/100
"""

# Subtle planted fault: compiles cleanly and stays finite for short runs,
# but flips the sign on beta * z.
LORENZ63_SIGN_FLIP = LORENZ63_GOOD.replace("-(beta * z)", "+(beta * z)").replace("+(", "(")

NEWTON_RECIP_GOOD = """\
.format   fp64
.deposits 1
.const    TWO = 2.0
.reg      y = r3
.reg      e = r4

recip_seed y, r0
repeat 4
  neg   e, r0
  fma   e, e, y, TWO
  mul   y, y, e
endrep
deposit y
halt
"""


# ======================================================================
# 1. Extraction & exact encoding controls
# ======================================================================

def test_extract_strips_think_and_prefers_matching_fence() -> None:
    raw = (
        "<think>Let us derive the Lorenz system carefully.</think>\n"
        "Here is the program:\n"
        "```cftl\n" + LORENZ63_GOOD + "```\n"
    )
    ext = extract_program(raw, expected_lang="cftl")
    assert ext.ok
    assert ext.had_think_block
    assert ext.fence_lang == "cftl"
    assert "system lorenz63" in ext.source


def test_extract_negative_controls_refuse_unclosed_think_and_empty() -> None:
    unclosed = extract_program("<think>still thinking without closing", expected_lang="cftl")
    assert not unclosed.ok
    assert unclosed.refusal_code == "unclosed-think"

    empty = extract_program("```cftl\n   \n```", expected_lang="cftl")
    assert not empty.ok
    assert empty.refusal_code == "empty-output"


def test_encoding_preserves_fp256_precision_and_refuses_bare_float(auth) -> None:
    bits256 = encode_exact(auth, "fp256", Fraction(8, 3))
    val256 = decode_to_mpf(auth, "fp256", bits256, dps=90)
    with mpmath.workdps(90):
        err = abs(val256 - mpmath.mpf(8) / mpmath.mpf(3))
    assert err < mpmath.mpf("1e-70")

    bits64 = encode_exact(auth, "fp64", "3/8")
    assert decode_to_fraction(auth, "fp64", bits64) == Fraction(3, 8)

    with pytest.raises(TypeError):
        encode_exact(auth, "fp256", 0.1)  # type: ignore[arg-type]


# ======================================================================
# 2. Tier 0/1 .cftl & .cfta verification + cross-layer seam check
# ======================================================================

def test_cftl_compiles_and_emitted_cfta_passes_cfta_verifier(auth) -> None:
    chk, graph = verify_cftl(auth, LORENZ63_TANGENT_GOOD, compile_steps=5, keep_compiled_cfta=True)
    assert chk.parse_ok
    assert chk.canonical_roundtrip_ok
    assert chk.compile_ok
    assert chk.n_state == 3
    assert chk.n_tangents == 1
    assert chk.graph_sha256 is not None
    assert chk.compiled_cfta is not None
    # Cross-layer seam check: cftc's emitted .cfta must pass our .cfta verifier cleanly.
    cfta_chk, prog = verify_cfta(auth, chk.compiled_cfta)
    assert cfta_chk.assemble_ok
    assert cfta_chk.disasm_roundtrip_ok
    assert cfta_chk.loader_ok
    assert prog is not None


@pytest.mark.parametrize(
    ("bad_source", "expected_code"),
    [
        (
            "system s\nformat fp64\nstate x\nparam unused_p = 3\nd/dt x = -x\nstep euler, h = 1/8\n",
            "unused",
        ),
        (
            "system s\nformat fp64\nstate x\nlet a = b\nlet b = a\nd/dt x = a\nstep euler, h = 1/8\n",
            "cycle",
        ),
        (
            "system s\nformat fp64\nstate x, y\nd/dt x = y\nnext y = x\nstep euler, h = 1/8\n",
            "mixed-equations",
        ),
        (
            "system s\nformat fp64\nstate h\nd/dt h = -h\nstep euler, h = 1/8\n",
            "reserved-name",
        ),
        (
            "system s\nformat fp64\nstate q, p\nd/dt q = q + p\nd/dt p = -q\nstep stormer-verlet, h = 1/8, q = (q), p = (p)\n",
            "verlet-not-separable",
        ),
    ],
)
def test_cftl_refusal_negative_controls(auth, bad_source: str, expected_code: str) -> None:
    chk, graph = verify_cftl(auth, bad_source)
    assert not chk.parse_ok
    assert graph is None
    assert chk.refusal_code == expected_code


# ======================================================================
# 3. Family 1 (Spec -> Program) positive + planted-fault negative controls
# ======================================================================

def test_cftl_spec_positive_and_planted_faults(auth) -> None:
    task = CftlSpecTask(
        task_id="lorenz63-test",
        steps=10,
        initial_states=[
            [Fraction(1), Fraction(1), Fraction(1)],
            [Fraction(2), Fraction(-3, 2), Fraction(5)],
        ],
        oracle_fn=_textbook_lorenz63_rk4,
        expected_fmt="fp64",
        expected_rounding="rne",
        expected_integrator="rk4",
        expected_n_state=3,
        rel_tol=1e-11,
        abs_tol=1e-12,
    )

    good = score_cftl_spec(auth, f"```cftl\n{LORENZ63_GOOD}```", task)
    assert good.passed, good
    assert good.reward == 1.0
    assert good.metrics["max_rel_err"] < 1e-11

    # Planted Fault A: sign flip compiles cleanly and runs finitely, MUST fail oracle.
    bad_sign = score_cftl_spec(auth, LORENZ63_SIGN_FLIP, task)
    assert not bad_sign.passed
    assert bad_sign.failure_code == "oracle-mismatch"
    assert 0.0 < bad_sign.reward < 1.0

    # Planted Fault B: wrong integrator refused by contract check.
    bad_int = score_cftl_spec(auth, LORENZ63_GOOD.replace("rk4", "euler"), task)
    assert not bad_int.passed
    assert bad_int.failure_code == "contract-mismatch"

    # Planted Fault B2: even without contract integrator lock, euler fails RK4 oracle.
    task_no_int_lock = CftlSpecTask(
        task_id="lorenz63-no-lock",
        steps=10,
        initial_states=task.initial_states,
        oracle_fn=_textbook_lorenz63_rk4,
        rel_tol=1e-9,
    )
    bad_int_oracle = score_cftl_spec(auth, LORENZ63_GOOD.replace("rk4", "euler"), task_no_int_lock)
    assert not bad_int_oracle.passed
    assert bad_int_oracle.failure_code == "oracle-mismatch"

    # Planted Fault C: wrong rounding refused by contract check.
    bad_rnd = score_cftl_spec(auth, LORENZ63_GOOD.replace("round  rne", "round  rdn"), task)
    assert not bad_rnd.passed
    assert bad_rnd.failure_code == "contract-mismatch"

    # Planted Fault D: empty test set refused loudly.
    empty_task = CftlSpecTask(task_id="empty", steps=1, initial_states=[], oracle_fn=_textbook_lorenz63_rk4)
    with pytest.raises(ValueError):
        score_cftl_spec(auth, LORENZ63_GOOD, empty_task)


def test_cfta_spec_positive_and_planted_faults(auth) -> None:
    def recip_oracle(a, _b, _c):
        with mpmath.workdps(60):
            return [mpmath.mpf(1) / mpmath.mpf(a)]

    task = CftaSpecTask(
        task_id="recip-fp64",
        a_inputs=[Fraction(1), Fraction(2), Fraction(3), Fraction(7, 4)],
        oracle_fn=recip_oracle,
        expected_fmt="fp64",
        expected_deposits=1,
        rel_tol=1e-13,
        max_insns=16,
    )
    good = score_cfta_spec(auth, f"<think>Newton 1/x</think>\n```cfta\n{NEWTON_RECIP_GOOD}```", task)
    assert good.passed, good
    assert good.reward == 1.0

    # Planted Fault A: wrong constant (TWO = 3.0) assembles cleanly, MUST fail oracle.
    bad_const = score_cfta_spec(auth, NEWTON_RECIP_GOOD.replace("2.0", "3.0"), task)
    assert not bad_const.passed
    assert bad_const.failure_code == "oracle-mismatch"

    # Planted Fault B: exceeds static instruction cap.
    tight_task = CftaSpecTask(
        task_id="recip-tight",
        a_inputs=task.a_inputs,
        oracle_fn=recip_oracle,
        max_insns=3,
    )
    bad_budget = score_cfta_spec(auth, NEWTON_RECIP_GOOD, tight_task)
    assert not bad_budget.passed
    assert bad_budget.failure_code == "insn-budget-static"

    # Planted Fault C: spurious invalid flag (0 * inf -> NaN + invalid) refused.
    spurious_flag_src = """\
.format fp64
.deposits 1
.const ZERO = 0.0
.const INF = inf
.const ONE = 1.0
mul r3, ZERO, INF
add r4, r0, ONE
deposit r4
halt
"""
    flag_task = CftaSpecTask(
        task_id="add1-no-invalid",
        a_inputs=[Fraction(1), Fraction(2)],
        oracle_fn=lambda a, _b, _c: [mpmath.mpf(a) + 1],
        forbidden_flags=("invalid",),
    )
    bad_flag = score_cfta_spec(auth, spurious_flag_src, flag_task)
    assert not bad_flag.passed
    assert bad_flag.failure_code == "forbidden-flags"

    # Planted Fault D: runaway loop caught by insn_budget without hanging.
    runaway_src = """\
.format fp64
.deposits 1
.const ONE = 1.0
repeat 100000
  add r0, r0, ONE
endrep
deposit r0
halt
"""
    runaway_task = CftaSpecTask(
        task_id="runaway",
        a_inputs=[Fraction(1)],
        oracle_fn=lambda a, _b, _c: [mpmath.mpf(a)],
        insn_budget=500,
    )
    bad_loop = score_cfta_spec(auth, runaway_src, runaway_task)
    assert not bad_loop.passed
    assert bad_loop.failure_code == "insn-budget-exceeded"


# ======================================================================
# 4. Family 2 (Goal -> Program) positive + planted-fault negative controls
# ======================================================================

def test_goal_positive_lyapunov_controls(auth) -> None:
    good = score_cftl_goal_positive_lyapunov(
        auth,
        LORENZ63_TANGENT_GOOD,
        steps=600,
        min_lyapunov=0.2,
        max_bound=1e3,
        initial_states=[[Fraction(1), Fraction(1), Fraction(20)]],
    )
    assert good.passed, good
    assert good.reward == 1.0
    assert good.metrics["ftle"] >= 0.2

    # Planted Fault A: linear exponential blowup MUST fail boundedness!
    blowup = """\
system blowup
format fp64
round rne
state x
tangent v
d/dt x = 5 * x
step rk4, h = 1/10
"""
    bad_blowup = score_cftl_goal_positive_lyapunov(auth, blowup, steps=100, min_lyapunov=0.2, max_bound=1e3)
    assert not bad_blowup.passed
    assert bad_blowup.failure_code in ("unbounded", "non-finite")

    # Planted Fault B: contracting linear decay MUST fail positive FTLE!
    decay = """\
system decay
format fp64
round rne
state x
tangent v
d/dt x = -x
step rk4, h = 1/10
"""
    bad_decay = score_cftl_goal_positive_lyapunov(auth, decay, steps=50, min_lyapunov=0.05)
    assert not bad_decay.passed
    assert bad_decay.failure_code == "non-positive-lyapunov"

    # Planted Fault C: missing tangent declaration refused by name.
    bad_no_tan = score_cftl_goal_positive_lyapunov(auth, LORENZ63_GOOD, steps=50)
    assert not bad_no_tan.passed
    assert bad_no_tan.failure_code == "missing-tangent"


def test_goal_precision_and_rounding_divergence_controls(auth) -> None:
    logistic = """\
system logistic
format fp64
round rne
state x
next x = 4 * x * (1 - x)
step map
"""
    exact_half = """\
system half
format fp64
round rne
state x
next x = x * (1/2)
step map
"""
    good_prec = score_cftl_goal_precision_divergence(
        auth, logistic, steps=80, min_divergence=1e-2, max_bound=2.0, initial_states=[[Fraction(1, 3)]]
    )
    assert good_prec.passed, good_prec
    assert good_prec.reward == 1.0

    bad_prec = score_cftl_goal_precision_divergence(
        auth, exact_half, steps=40, min_divergence=1e-6, max_bound=2.0, initial_states=[[Fraction(1, 2)]]
    )
    assert not bad_prec.passed
    assert bad_prec.failure_code == "insufficient-divergence"

    good_rnd = score_cftl_goal_rounding_divergence(
        auth, logistic, steps=80, min_divergence=1e-2, max_bound=2.0, initial_states=[[Fraction(1, 3)]]
    )
    assert good_rnd.passed, good_rnd

    bad_rnd = score_cftl_goal_rounding_divergence(
        auth, exact_half, steps=40, min_divergence=1e-6, max_bound=2.0, initial_states=[[Fraction(1, 2)]]
    )
    assert not bad_rnd.passed
    assert bad_rnd.failure_code == "insufficient-divergence"


# ======================================================================
# 5. Family 3 (Explore) positive + planted-fault negative controls
# ======================================================================

def test_explore_cftl_positive_and_planted_faults(auth) -> None:
    duffing = """\
system duffing_probe
format fp64
round rne
state x, v
param gamma = 1/10
d/dt x = v
d/dt v = x - x * x * x - gamma * v
step rk4, h = 1/32
"""
    good = score_cftl_explore(auth, duffing, steps=64)
    assert good.passed, good
    assert good.reward >= 0.75
    assert good.canonical_hash is not None

    # Planted Fault A: duplicate canonical graph (even with extra comments/whitespace) rejected!
    dup = score_cftl_explore(
        auth,
        "; copied with different comment\n" + duffing,
        known_hashes={good.canonical_hash},
        steps=64,
    )
    assert not dup.passed
    assert dup.failure_code == "duplicate-canonical-graph"

    # Planted Fault B: stationary trivial d/dt x = 0 rejected!
    stationary = """\
system zero_rhs
format fp64
round rne
state x
d/dt x = x * 0
step rk4, h = 1/16
"""
    bad_stat = score_cftl_explore(auth, stationary, steps=32)
    assert not bad_stat.passed
    assert bad_stat.failure_code == "stationary-trivial"

    # Planted Fault C: instant blowup rejected!
    blowup = """\
system explode
format fp64
round rne
state x
next x = x * x * 1e200
step map
"""
    bad_blow = score_cftl_explore(auth, blowup, steps=16)
    assert not bad_blow.passed
    assert bad_blow.failure_code in ("non-finite", "unbounded", "trivial-structure")


def test_explore_cfta_positive_and_planted_faults(auth) -> None:
    good = score_cfta_explore(auth, NEWTON_RECIP_GOOD)
    assert good.passed, good
    assert good.reward >= 0.75
    assert good.canonical_hash is not None

    # Planted Fault A: duplicate structure (aliases renamed, comments changed) rejected!
    renamed = NEWTON_RECIP_GOOD.replace(".reg      y = r3", ".reg      ans = r3").replace(" y", " ans")
    dup = score_cfta_explore(auth, renamed, known_hashes={good.canonical_hash})
    assert not dup.passed
    assert dup.failure_code == "duplicate-structure"

    # Planted Fault B: trivial identity (even padded to >= 4 insns) rejected!
    identity_padded = """\
.format fp64
.deposits 1
.const ZERO = 0.0
add r3, r0, ZERO
add r3, r3, ZERO
deposit r3
halt
"""
    bad_id = score_cfta_explore(auth, identity_padded)
    assert not bad_id.passed
    assert bad_id.failure_code == "identity-output"

    # Planted Fault C: constant output across distinct inputs rejected!
    const_padded = """\
.format fp64
.deposits 1
.const ONE = 1.0
.const TWO = 2.0
add r3, ONE, TWO
mul r3, r3, TWO
deposit r3
halt
"""
    bad_const = score_cfta_explore(auth, const_padded)
    assert not bad_const.passed
    assert bad_const.failure_code == "constant-output"
