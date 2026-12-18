"""Hardened audited benchmark suite v2.1 addressing Round 1 audit findings F-01 and F-02.

HonestFramework discipline:
- Frozen `benchmark_v1` (30 tasks) and `benchmark_v2` (90 tasks) remain untouched so
  all 17,940 archived completions replay byte-for-byte under the historical protocol.
- `benchmark_v2_1` layers two mechanical hardenings on top of the exact same 90 prompts:
    1. F-01 repair: diverse asymmetric & non-cancelling exact inputs on both
       compensated arithmetic tasks (`cfta_goal_compensated_sum3` and
       `v2_cfta_goal_compensated_lin3`), plus a repaired reference solution for
       `v2_cfta_goal_compensated_lin3` passing all 374+ stress triples.
    2. F-02 repair: authority-backed enforcement of explicit prompt requirements
       (precision, rounding, integrator, state count, tangent, cyclic array, `let`,
       `.deposits`, and live backward-slice opcode/loop/scratch requirements).
"""

from __future__ import annotations

from dataclasses import replace
from fractions import Fraction
from typing import Any

from ..authority import Authority
from ..verify import (
    VerificationVerdict,
    extract_program,
    score_cfta_spec,
    score_cftl_spec,
    verify_cfta,
    verify_cftl,
)
from ..verify.requirements import (
    CftaRequirements,
    CftlRequirements,
    TRANSCENDENTAL_CFTL_OPS,
    check_cfta_requirements,
    check_cftl_requirements,
)
from .reference_solutions import REFERENCE_SOLUTIONS
from .reference_solutions_v2 import REFERENCE_SOLUTIONS_V2
from .suite import BenchmarkTask
from .suite_v2 import build_benchmark_v2

# Repaired reference solution for v2_cfta_goal_compensated_lin3 (F-01):
# Computes 2*(a + b + c) - b = 2*a + b + 2*c using exact power-of-two scaling
# (exact in binary64 without rounding) plus retained error-free augadd/augerr
# residuals before final summation. 10 instructions (budget: 16).
REPAIRED_COMPENSATED_LIN3_REF = """```cfta
.format fp64
.deposits 1
.const TWO = 2.0
.reg a2 = r3
.reg c2 = r4
.reg s1 = r5
.reg e1 = r6
.reg s2 = r7
.reg e2 = r8
.reg out = r9

mul a2, r0, TWO
mul c2, r2, TWO
augadd s1, a2, c2
augerr e1, a2, c2
augadd s2, s1, r1
augerr e2, s1, r1
add out, e1, e2
add out, s2, out
deposit out
halt
```"""

REFERENCE_SOLUTIONS_V2_1: dict[str, str] = {
    **REFERENCE_SOLUTIONS,
    **REFERENCE_SOLUTIONS_V2,
    "v2_cfta_goal_compensated_lin3": REPAIRED_COMPENSATED_LIN3_REF,
}


# Explicit requirement map across all tasks whose prompts mandate concrete
# language features, precision, deposits, or live instructions (F-02).
CFTL_REQUIREMENTS_V2_1: dict[str, CftlRequirements] = {
    # Explore tasks (all 9 .cftl explore prompts)
    "cftl_explore_transcendental_flow": CftlRequirements(
        expected_fmt="fp64",
        allowed_integrators=("rk4",),
        min_states=2,
        required_any_ops=(TRANSCENDENTAL_CFTL_OPS,),
    ),
    "cftl_explore_cyclic_lattice": CftlRequirements(
        expected_fmt="fp64",
        min_states=4,
        require_cyclic_array=True,
    ),
    "cftl_explore_nonlinear_map": CftlRequirements(
        expected_fmt="fp64",
        allowed_integrators=("map",),
        min_states=2,
        max_states=2,
    ),
    "v2_cftl_explore_hamiltonian_sv": CftlRequirements(
        expected_fmt="fp64",
        expected_rounding="rne",
        allowed_integrators=("stormer-verlet",),
        min_states=2,
    ),
    "v2_cftl_explore_fp128_ode": CftlRequirements(
        expected_fmt="fp128",
        expected_rounding="rne",
        allowed_integrators=("rk4",),
        require_let=True,
    ),
    "v2_cftl_explore_tangent_flow": CftlRequirements(
        expected_fmt="fp64",
        expected_rounding="rne",
        allowed_integrators=("rk4",),
        require_tangent=True,
    ),
    "v2_cftl_explore_rational_bio": CftlRequirements(
        expected_fmt="fp64",
        allowed_integrators=("rk4",),
        min_states=2,
        max_states=3,
        required_any_ops=(frozenset({"div"}),),
    ),
    "v2_cftl_explore_coupled_map_lattice": CftlRequirements(
        expected_fmt="fp64",
        allowed_integrators=("map",),
        min_states=4,
        require_cyclic_array=True,
    ),
    "v2_cftl_explore_fp32_rtz_flow": CftlRequirements(
        expected_fmt="fp32",
        expected_rounding="rtz",
        allowed_integrators=("rk4",),
    ),
    # Goal tasks with explicit structural constraints beyond trajectory metrics
    "cftl_goal_precision_div_map": CftlRequirements(
        expected_fmt="fp64",
        expected_rounding="rne",
        allowed_integrators=("map",),
        min_states=1,
        max_states=2,
    ),
    "cftl_goal_precision_div_flow": CftlRequirements(
        expected_fmt="fp64",
        expected_rounding="rne",
        allowed_integrators=("rk4", "euler", "stormer-verlet"),
    ),
    "cftl_goal_rounding_div": CftlRequirements(
        expected_fmt="fp64",
        expected_rounding="rne",
    ),
    "cftl_goal_positive_lyapunov": CftlRequirements(
        expected_fmt="fp64",
        expected_rounding="rne",
        require_tangent=True,
    ),
    "v2_cftl_goal_prec_div_map_2d": CftlRequirements(
        expected_fmt="fp64",
        expected_rounding="rne",
        allowed_integrators=("map",),
        min_states=2,
        max_states=2,
    ),
    "v2_cftl_goal_prec_div_flow_sv": CftlRequirements(
        expected_fmt="fp64",
        expected_rounding="rne",
        allowed_integrators=("stormer-verlet",),
    ),
    "v2_cftl_goal_prec_div_flow_rk4": CftlRequirements(
        expected_fmt="fp64",
        expected_rounding="rne",
        allowed_integrators=("rk4",),
    ),
    "v2_cftl_goal_rounding_div_flow": CftlRequirements(
        expected_fmt="fp64",
        allowed_integrators=("rk4",),
    ),
    "v2_cftl_goal_rounding_div_map_tight": CftlRequirements(
        expected_fmt="fp64",
        allowed_integrators=("map",),
    ),
    "v2_cftl_goal_pos_lyap_strong": CftlRequirements(
        expected_fmt="fp64",
        expected_rounding="rne",
        allowed_integrators=("rk4",),
        require_tangent=True,
    ),
    "v2_cftl_goal_pos_lyap_map": CftlRequirements(
        expected_fmt="fp64",
        expected_rounding="rne",
        allowed_integrators=("map",),
        require_tangent=True,
    ),
    "v2_cftl_goal_pos_lyap_4d": CftlRequirements(
        expected_fmt="fp64",
        expected_rounding="rne",
        allowed_integrators=("rk4",),
        min_states=4,
        max_states=4,
        require_tangent=True,
    ),
}

CFTA_REQUIREMENTS_V2_1: dict[str, CftaRequirements] = {
    # Explore tasks (all 9 .cfta explore prompts)
    "cfta_explore_iterative_kernel": CftaRequirements(
        expected_fmt="fp64",
        required_live_op_groups=(frozenset({"repeat"}),),
    ),
    "cfta_explore_branchless_bitwise": CftaRequirements(
        expected_fmt="fp64",
        required_live_op_groups=(
            frozenset(
                {
                    "cmplt",
                    "cmple",
                    "cmpeq",
                    "select",
                    "copysign",
                    "iand",
                    "ior",
                    "ixor",
                    "ishl",
                    "ishr",
                    "iadd",
                    "isub",
                    "icmplt",
                    "imul",
                }
            ),
        ),
    ),
    "cfta_explore_scratch_filter": CftaRequirements(
        expected_fmt="fp64",
        required_live_op_groups=(
            frozenset({"repeat"}),
            frozenset({"stl", "stx"}),
            frozenset({"ldl", "ldx"}),
        ),
        require_scratch_in_loop=True,
    ),
    "v2_cfta_explore_multi_deposit_2d": CftaRequirements(
        expected_fmt="fp64",
        expected_deposits=2,
    ),
    "v2_cfta_explore_compensated_loop": CftaRequirements(
        expected_fmt="fp64",
        required_live_op_groups=(
            frozenset({"repeat"}),
            frozenset({"augadd"}),
            frozenset({"augerr"}),
        ),
    ),
    "v2_cfta_explore_fp128_kernel": CftaRequirements(
        expected_fmt="fp128",
        required_live_op_groups=(
            frozenset({"fma"}),
            frozenset({"repeat"}),
            frozenset({"recip_seed", "rsqrt_seed"}),
        ),
    ),
    "v2_cfta_explore_piecewise_clamp": CftaRequirements(
        expected_fmt="fp64",
        required_live_op_groups=(
            frozenset({"cmplt", "cmple"}),
            frozenset({"select"}),
            frozenset({"min", "max", "minnum", "maxnum"}),
            frozenset({"fma"}),
        ),
    ),
    "v2_cfta_explore_scratch_moving_avg": CftaRequirements(
        expected_fmt="fp64",
        required_live_op_groups=(
            frozenset({"repeat"}),
            frozenset({"stx"}),
            frozenset({"ldx"}),
        ),
        require_scratch_in_loop=True,
    ),
    "v2_cfta_explore_fp32_compact": CftaRequirements(
        expected_fmt="fp32",
        required_live_op_groups=(
            frozenset({"fma"}),
            frozenset({"recip_seed", "rsqrt_seed"}),
        ),
    ),
    # Spec & Goal .cfta tasks with explicit required instructions/control structures
    "shared_spec_logistic_cfta": CftaRequirements(
        expected_fmt="fp64",
        expected_deposits=1,
        required_live_op_groups=(frozenset({"repeat"}),),
    ),
    "shared_spec_horner4_cfta": CftaRequirements(
        expected_fmt="fp64",
        expected_deposits=1,
        required_live_op_groups=(frozenset({"fma"}),),
    ),
    "cfta_spec_newton_recip_fp64": CftaRequirements(
        expected_fmt="fp64",
        expected_deposits=1,
        required_live_op_groups=(frozenset({"recip_seed"}), frozenset({"fma"})),
    ),
    "cfta_spec_newton_sqrt_fp64": CftaRequirements(
        expected_fmt="fp64",
        expected_deposits=1,
        required_live_op_groups=(frozenset({"rsqrt_seed"}),),
    ),
    "cfta_spec_collatz_8steps_fp64": CftaRequirements(
        expected_fmt="fp64",
        expected_deposits=2,
        required_live_op_groups=(frozenset({"setact"}),),
    ),
    "cfta_spec_scratch_reverse_sum_fp64": CftaRequirements(
        expected_fmt="fp64",
        expected_deposits=1,
        required_live_op_groups=(frozenset({"stx"}), frozenset({"ldx"})),
    ),
    "v2_shared_spec_cubic_map_cfta": CftaRequirements(
        expected_fmt="fp64",
        expected_deposits=1,
        required_live_op_groups=(frozenset({"repeat"}),),
    ),
    "v2_shared_spec_horner5_odd_cfta": CftaRequirements(
        expected_fmt="fp64",
        expected_deposits=1,
        required_live_op_groups=(frozenset({"fma"}),),
    ),
    "v2_shared_spec_coupled_rot_cfta": CftaRequirements(
        expected_fmt="fp64",
        expected_deposits=2,
        required_live_op_groups=(frozenset({"repeat"}),),
    ),
    "v2_shared_spec_quad_rec_cfta": CftaRequirements(
        expected_fmt="fp64",
        expected_deposits=1,
        required_live_op_groups=(frozenset({"repeat"}),),
    ),
    "v2_shared_spec_biquad_step_cfta": CftaRequirements(
        expected_fmt="fp64",
        expected_deposits=2,
        required_live_op_groups=(frozenset({"repeat"}),),
    ),
    "v2_cfta_spec_cbrt_fp64": CftaRequirements(
        expected_fmt="fp64",
        expected_deposits=1,
        required_live_op_groups=(frozenset({"repeat"}), frozenset({"recip_seed"})),
    ),
    "v2_cfta_spec_quadratic_root_fp64": CftaRequirements(
        expected_fmt="fp64",
        expected_deposits=1,
        required_live_op_groups=(frozenset({"rsqrt_seed"}), frozenset({"recip_seed"})),
    ),
    "v2_cfta_spec_smoothstep_fp64": CftaRequirements(
        expected_fmt="fp64",
        expected_deposits=1,
        required_live_op_groups=(
            frozenset({"recip_seed"}),
            frozenset({"min", "minnum"}),
            frozenset({"max", "maxnum"}),
            frozenset({"fma"}),
        ),
    ),
    "v2_cfta_spec_twosum3_fp64": CftaRequirements(
        expected_fmt="fp64",
        expected_deposits=2,
        required_live_op_groups=(frozenset({"augadd"}), frozenset({"augerr"})),
    ),
    "v2_cfta_spec_agm6_fp64": CftaRequirements(
        expected_fmt="fp64",
        expected_deposits=1,
        required_live_op_groups=(frozenset({"rsqrt_seed"}),),
    ),
    "v2_cfta_spec_chebyshev_t5_fp64": CftaRequirements(
        expected_fmt="fp64",
        expected_deposits=1,
        required_live_op_groups=(frozenset({"fma"}),),
    ),
    "v2_cfta_spec_l2_norm3_fp64": CftaRequirements(
        expected_fmt="fp64",
        expected_deposits=1,
        required_live_op_groups=(frozenset({"fma"}), frozenset({"rsqrt_seed"})),
    ),
    "v2_cfta_spec_scratch_dot4_fp64": CftaRequirements(
        expected_fmt="fp64",
        expected_deposits=1,
        required_live_op_groups=(
            frozenset({"stl", "stx"}),
            frozenset({"ldx"}),
            frozenset({"repeat"}),
        ),
    ),
    "v2_cfta_spec_fp128_recip_newton": CftaRequirements(
        expected_fmt="fp128",
        expected_deposits=1,
        required_live_op_groups=(
            frozenset({"recip_seed"}),
            frozenset({"fma"}),
            frozenset({"repeat"}),
        ),
    ),
    "v2_cfta_goal_cos_poly_budget": CftaRequirements(
        expected_fmt="fp64",
        expected_deposits=1,
        required_live_op_groups=(frozenset({"fma"}),),
    ),
    "v2_cfta_goal_atan_poly_budget": CftaRequirements(
        expected_fmt="fp64",
        expected_deposits=1,
        required_live_op_groups=(frozenset({"fma"}),),
    ),
    "v2_cfta_goal_log1p_poly_budget": CftaRequirements(
        expected_fmt="fp64",
        expected_deposits=1,
        required_live_op_groups=(frozenset({"fma"}),),
    ),
    "v2_cfta_goal_compensated_lin3": CftaRequirements(
        expected_fmt="fp64",
        expected_deposits=1,
        required_live_op_groups=(frozenset({"augadd"}), frozenset({"augerr"})),
    ),
    "v2_cfta_goal_tight_sqrt_budget": CftaRequirements(
        expected_fmt="fp64",
        expected_deposits=1,
        required_live_op_groups=(frozenset({"rsqrt_seed"}), frozenset({"repeat"})),
    ),
}


# All 7 tasks whose oracle input vectors are hardened in benchmark_v2.1:
# - Round 1 F-01: 2 compensated arithmetic tasks (`sum3`, `lin3`)
# - Round 3 F-02: 3 degenerate-vector Spec tasks (`chebyshev_t5`, `cubic_map_{cfta,cftl}`)
#   plus 2 minor weak-vector Spec tasks (`branchless_clamp`, `smoothstep`)
HARDENED_ORACLE_TASKS_V2_1: frozenset[str] = frozenset(
    {
        "cfta_goal_compensated_sum3",
        "v2_cfta_goal_compensated_lin3",
        "v2_cfta_spec_chebyshev_t5_fp64",
        "v2_shared_spec_cubic_map_cfta",
        "v2_shared_spec_cubic_map_cftl",
        "cfta_spec_branchless_clamp_fp64",
        "v2_cfta_spec_smoothstep_fp64",
    }
)


def _harden_oracle_spec(task_id: str, base_spec: Any) -> Any:
    """Expand test vectors for Round 1 F-01 and Round 3 F-02 so shortcuts and degenerate maps fail."""
    x16 = 10**16
    if task_id == "cfta_goal_compensated_sum3":
        # Preserve original 4 lanes + add asymmetric permutations & non-cancelling triples.
        return replace(
            base_spec,
            a_inputs=list(base_spec.a_inputs) + [Fraction(1), -x16, Fraction(3), x16, Fraction(-5)],
            b_inputs=list(base_spec.b_inputs) + [x16, x16, Fraction(5), -x16 + 2, Fraction(3)],
            c_inputs=list(base_spec.c_inputs) + [-x16, Fraction(1), Fraction(7), Fraction(1), Fraction(-2)],
        )
    if task_id == "v2_cfta_goal_compensated_lin3":
        # Preserve original 4 lanes + add GPT-6 F-01 counterexamples & non-cancelling triples.
        return replace(
            base_spec,
            a_inputs=list(base_spec.a_inputs) + [x16, Fraction(1), Fraction(3), -x16, Fraction(1)],
            b_inputs=list(base_spec.b_inputs) + [-2 * x16, -2 * x16, Fraction(5), 2 * x16, x16],
            c_inputs=list(base_spec.c_inputs) + [Fraction(1), x16, Fraction(7), Fraction(-3), -(x16 // 2)],
        )
    if task_id == "v2_cfta_spec_chebyshev_t5_fp64":
        # Round 3 F-02: original vector {-1, -1/2, 0, 1/2, 1} consists entirely of fixed points T_5(x) = x.
        return replace(
            base_spec,
            a_inputs=list(base_spec.a_inputs)
            + [
                Fraction(1, 4),
                Fraction(-1, 4),
                Fraction(3, 4),
                Fraction(-3, 4),
                Fraction(1, 8),
                Fraction(7, 8),
            ],
        )
    if task_id == "v2_shared_spec_cubic_map_cfta":
        # Round 3 F-02: original starts {1/4, 3/4, -1/2} already converge to +/-1 by step 12.
        return replace(
            base_spec,
            a_inputs=list(base_spec.a_inputs)
            + [Fraction(1, 1024), Fraction(1, 256), Fraction(1, 64), Fraction(-1, 512)],
        )
    if task_id == "v2_shared_spec_cubic_map_cftl":
        # Round 3 F-02: matching non-converged starting points for the .cftl twin.
        return replace(
            base_spec,
            initial_states=list(base_spec.initial_states)
            + [[Fraction(1, 1024)], [Fraction(1, 256)], [Fraction(1, 64)], [Fraction(-1, 512)]],
        )
    if task_id == "cfta_spec_branchless_clamp_fp64":
        # Round 3 F-02 minor: add exact-fp64 interior/negative/asymmetric clamp lanes.
        return replace(
            base_spec,
            a_inputs=list(base_spec.a_inputs) + [Fraction(-3, 4), Fraction(7), Fraction(-10)],
            b_inputs=list(base_spec.b_inputs) + [Fraction(-2), Fraction(3), Fraction(-4)],
            c_inputs=list(base_spec.c_inputs) + [Fraction(1, 2), Fraction(10), Fraction(-1)],
        )
    if task_id == "v2_cfta_spec_smoothstep_fp64":
        # Round 3 F-02 minor: add asymmetric interior lanes strictly in (0, 1).
        return replace(
            base_spec,
            a_inputs=list(base_spec.a_inputs) + [Fraction(3, 4), Fraction(5, 4)],
            b_inputs=list(base_spec.b_inputs) + [Fraction(-1), Fraction(1, 2)],
            c_inputs=list(base_spec.c_inputs) + [Fraction(3), Fraction(3, 2)],
        )
    return base_spec


def _wrap_task_v2_1(base_task: BenchmarkTask) -> BenchmarkTask:
    tid = base_task.task_id
    cftl_req = CFTL_REQUIREMENTS_V2_1.get(tid)
    cfta_req = CFTA_REQUIREMENTS_V2_1.get(tid)

    # Upgrade Round 1 F-01 & Round 3 F-02 oracle tasks with non-degenerate expanded inputs
    hardened_spec = None
    if tid in HARDENED_ORACLE_TASKS_V2_1:
        orig_spec = base_task.score_fn.__defaults__[0]
        hardened_spec = _harden_oracle_spec(tid, orig_spec)

    def _score_v2_1(
        auth: Authority,
        raw: str,
        kh: frozenset[str],
        *,
        _base: BenchmarkTask = base_task,
        _hspec: Any = hardened_spec,
        _cftl_req: CftlRequirements | None = cftl_req,
        _cfta_req: CftaRequirements | None = cfta_req,
    ) -> VerificationVerdict:
        if _hspec is not None:
            if _base.language == "cftl":
                v = score_cftl_spec(auth, raw, _hspec)
            else:
                v = score_cfta_spec(auth, raw, _hspec)
        else:
            v = _base.score_fn(auth, raw, kh)

        if not v.passed:
            return v

        if _base.language == "cftl" and _cftl_req is not None:
            ext = extract_program(raw, expected_lang="cftl")
            if not ext.ok:
                return v
            chk, _graph = verify_cftl(auth, ext.source, do_compile=False)
            if not chk.parse_ok:
                return v
            ok, fail_code, fail_detail = check_cftl_requirements(ext.source, chk, _cftl_req)
            if not ok:
                return VerificationVerdict(
                    family=v.family,
                    language=v.language,
                    passed=False,
                    reward=round(min(v.reward, 0.50), 4),
                    failure_code=fail_code,
                    failure_detail=fail_detail,
                    canonical_hash=v.canonical_hash,
                    metrics=dict(v.metrics),
                )

        if _base.language == "cfta" and _cfta_req is not None:
            ext = extract_program(raw, expected_lang="cfta")
            if not ext.ok:
                return v
            chk, _prog = verify_cfta(auth, ext.source)
            if not chk.assemble_ok:
                return v
            ok, fail_code, fail_detail = check_cfta_requirements(auth, ext.source, chk, _cfta_req)
            if not ok:
                return VerificationVerdict(
                    family=v.family,
                    language=v.language,
                    passed=False,
                    reward=round(min(v.reward, 0.50), 4),
                    failure_code=fail_code,
                    failure_detail=fail_detail,
                    canonical_hash=v.canonical_hash,
                    metrics=dict(v.metrics),
                )

        return v

    return BenchmarkTask(
        task_id=base_task.task_id,
        family=base_task.family,
        language=base_task.language,
        slice_name=base_task.slice_name,
        prompt=base_task.prompt,
        score_fn=_score_v2_1,
        shared_pair_id=base_task.shared_pair_id,
    )


def build_benchmark_v2_1() -> tuple[BenchmarkTask, ...]:
    """Return the 90-task hardened audited benchmark suite v2.1."""
    return tuple(_wrap_task_v2_1(t) for t in build_benchmark_v2())


# Mathematically equivalent task pairs where one task's reference solution genuinely
# satisfies the other task's mathematical specification (same underlying function):
# - sqrt(r0): cfta_spec_newton_sqrt_fp64 <-> v2_cfta_goal_tight_sqrt_budget
# - hypot3(r0,r1,r2): v2_cfta_goal_hypot3_no_overflow satisfies v2_cfta_spec_l2_norm3_fp64
#   and (at r2=0) cfta_goal_hypot_no_overflow.
EXPECTED_CROSS_REF_PAIRS: frozenset[tuple[str, str]] = frozenset(
    {
        ("cfta_spec_newton_sqrt_fp64", "v2_cfta_goal_tight_sqrt_budget"),
        ("v2_cfta_goal_tight_sqrt_budget", "cfta_spec_newton_sqrt_fp64"),
        ("v2_cfta_spec_l2_norm3_fp64", "v2_cfta_goal_hypot3_no_overflow"),
        ("cfta_goal_hypot_no_overflow", "v2_cfta_goal_hypot3_no_overflow"),
    }
)


def audit_suite_v2_1_non_degeneracy(
    auth: Authority,
) -> dict[str, Any]:
    """Freeze-time guard rejecting trivial-echo or unexpected cross-reference oracle passes (Round 3 F-02).

    Verifies over `benchmark_v2.1`:
      1. Every one of the 90 `REFERENCE_SOLUTIONS_V2_1` passes its own v2.1 scorer
         (evaluated with `heldout=frozenset()`, matching `freeze_v2.py` so Explore refs
         are not self-rejected by their own held-out hashes).
      2. No oracle-checked Spec/Goal task (60 tasks) accepts trivial echo/identity/sign
         shortcuts (`deposit r0/r1/r2`, `fma r3, r0, ONE, ZERO`, `copysign(1, r0)` in
         `repeat 12`, `next x = x`, `next x = x / sqrt(x*x)`).
      3. No oracle-checked Spec/Goal task accepts any other task's reference solution
         except the 4 mathematically identical sqrt/hypot pairs in `EXPECTED_CROSS_REF_PAIRS`.
    """
    kh_empty: frozenset[str] = frozenset()
    tasks = build_benchmark_v2_1()

    ref_failures: list[str] = []
    for t in tasks:
        v = t.score_fn(auth, REFERENCE_SOLUTIONS_V2_1[t.task_id], kh_empty)
        if not v.passed:
            ref_failures.append(f"{t.task_id}: {v.failure_code} ({v.failure_detail})")

    cfta_shortcuts = {
        "echo_r0": "```cfta\n.format fp64\n.deposits 1\ndeposit r0\nhalt\n```",
        "echo_r1": "```cfta\n.format fp64\n.deposits 1\ndeposit r1\nhalt\n```",
        "echo_r2": "```cfta\n.format fp64\n.deposits 1\ndeposit r2\nhalt\n```",
        "fma_id_r0": "```cfta\n.format fp64\n.deposits 1\n.const ONE = 1.0\n.const ZERO = 0.0\nfma r3, r0, ONE, ZERO\ndeposit r3\nhalt\n```",
        "copysign_rep12": "```cfta\n.format fp64\n.deposits 1\n.const ONE = 1.0\nrepeat 12\ncopysign r3, ONE, r0\nendrep\ndeposit r3\nhalt\n```",
    }
    cftl_shortcuts = {
        "id_map": "```cftl\nsystem id_map\nformat fp64\nround rne\nstate x\nstep map\nnext x = x\n```",
        "sgn_map": "```cftl\nsystem sgn_map\nformat fp64\nround rne\nstate x\nstep map\nnext x = x / sqrt(x * x)\n```",
    }

    oracle_tasks = [
        t for t in tasks if t.family == "spec" or (t.family == "goal" and t.language == "cfta")
    ]
    shortcut_hits: list[str] = []
    expected_cross_ref_hits: list[str] = []
    unexpected_cross_ref_hits: list[str] = []

    for t in oracle_tasks:
        probes = cfta_shortcuts if t.language == "cfta" else cftl_shortcuts
        for pname, raw in probes.items():
            if t.score_fn(auth, raw, kh_empty).passed:
                shortcut_hits.append(f"{t.task_id} accepted shortcut {pname}")

    for t in oracle_tasks:
        same_lang_others = [o for o in oracle_tasks if o.language == t.language and o.task_id != t.task_id]
        for other in same_lang_others:
            if t.score_fn(auth, REFERENCE_SOLUTIONS_V2_1[other.task_id], kh_empty).passed:
                label = f"{t.task_id} <- {other.task_id}"
                if (t.task_id, other.task_id) in EXPECTED_CROSS_REF_PAIRS:
                    expected_cross_ref_hits.append(label)
                else:
                    unexpected_cross_ref_hits.append(label)

    return {
        "n_tasks_checked": len(tasks),
        "n_oracle_tasks_checked": len(oracle_tasks),
        "ref_failures": ref_failures,
        "shortcut_hits": shortcut_hits,
        "expected_cross_ref_hits": expected_cross_ref_hits,
        "unexpected_cross_ref_hits": unexpected_cross_ref_hits,
        "ok": not ref_failures and not shortcut_hits and not unexpected_cross_ref_hits,
    }


def main(argv: list[str] | None = None) -> int:
    import argparse
    import json
    from ..authority import load_authority

    parser = argparse.ArgumentParser(description="Verify benchmark_v2.1 references and non-degeneracy guard.")
    parser.add_argument("--check", action="store_true", help="Run full v2.1 reference & non-degeneracy audit.")
    args = parser.parse_args(argv)
    if args.check:
        auth = load_authority()
        report = audit_suite_v2_1_non_degeneracy(auth)
        print(json.dumps(report, indent=2))
        return 0 if report["ok"] else 1
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
