"""Three-family mechanical scorers (spec, goal, explore) and graded GRPO rewards.

HonestFramework §§1-3, §9:
- Every verdict is computed mechanically from pinned cft_golden + cftc + independent
  mathematical oracles. Zero LLM-as-judge.
- Every refusal or failure names a concrete failure code so run logs break down
  *why* completions failed rather than reporting opaque accuracy alone.
- Empty test sets are refused loudly (zero failures out of zero cases is never a pass).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
import math
import re
from typing import Any, Callable

import mpmath

from ..authority import Authority
from .cfta import CftaCheckResult, CftaRunResult, deposits_to_mpf, run_cfta, verify_cfta
from .cftl import CftlCheckResult, CftlRunResult, run_cftl, states_to_mpf, verify_cftl
from .encoding import decode_to_mpf, flags_from_names
from .extract import extract_program


@dataclass(frozen=True)
class VerificationVerdict:
    """Unified benchmark & GRPO reward verdict for one candidate completion."""

    family: str  # "spec" | "goal" | "explore"
    language: str  # "cftl" | "cfta"
    passed: bool
    reward: float  # graded [0.0, 1.0] for GRPO
    failure_code: str | None = None
    failure_detail: str | None = None
    canonical_hash: str | None = None
    metrics: dict[str, Any] = field(default_factory=dict)


# ======================================================================
# Family 1: Spec -> Program (independent mathematical oracle comparison)
# ======================================================================


@dataclass(frozen=True)
class CftlSpecTask:
    task_id: str
    steps: int
    initial_states: list[list[int | Fraction | str]]
    # Independent oracle: (initial_state_mpf, steps) -> final_state_mpf
    oracle_fn: Callable[[list[Any], int], list[Any]]
    expected_fmt: str | None = None
    expected_rounding: str | None = None
    expected_integrator: str | None = None
    expected_n_state: int | None = None
    expected_n_tangents: int | None = None
    lane_params: list[list[int | Fraction | str]] | None = None
    initial_tangents: list[list[list[int | Fraction | str]]] | None = None
    rel_tol: float = 1e-9
    abs_tol: float = 1e-12
    forbidden_flags: tuple[str, ...] = ("invalid", "divzero", "overflow")
    require_compile: bool = True
    compile_target: str = "sw"
    dps: int = 85


@dataclass(frozen=True)
class CftaSpecTask:
    task_id: str
    a_inputs: list[int | Fraction | str]
    # Independent oracle: (a_mpf_or_int, b_mpf_or_int, c_mpf_or_int) -> list[mpf | int]
    oracle_fn: Callable[[Any, Any, Any], list[Any]]
    b_inputs: list[int | Fraction | str] | None = None
    c_inputs: list[int | Fraction | str] | None = None
    expected_fmt: str | None = None
    expected_deposits: int = 1
    raw_inputs: bool = False
    raw_outputs: bool = False
    rel_tol: float = 1e-9
    abs_tol: float = 1e-12
    max_insns: int | None = None
    forbidden_flags: tuple[str, ...] = ("invalid", "divzero", "overflow")
    insn_budget: int = 200_000
    dps: int = 85


def _exact_to_mpf(val: Any) -> mpmath.mpf:
    """Convert an exact int, Fraction, str, or mpf to mpmath.mpf under current workdps."""
    if isinstance(val, mpmath.mpf):
        return val
    if isinstance(val, Fraction):
        return mpmath.mpf(val.numerator) / mpmath.mpf(val.denominator)
    if isinstance(val, int) and not isinstance(val, bool):
        return mpmath.mpf(val)
    if isinstance(val, str):
        text = val.strip()
        if "/" in text:
            f = Fraction(text)
            return mpmath.mpf(f.numerator) / mpmath.mpf(f.denominator)
        return mpmath.mpf(text)
    raise TypeError(f"cannot convert {type(val).__name__} ({val!r}) to exact mpf")


def _compare_values_mpf(
    got_vals: list[Any],
    ref_vals: list[Any],
    rel_tol: float,
    abs_tol: float,
    dps: int = 85,
) -> tuple[bool, float]:
    if len(got_vals) != len(ref_vals):
        return False, float("inf")
    max_err = 0.0
    with mpmath.workdps(dps):
        for g, r in zip(got_vals, ref_vals):
            g_m = mpmath.mpf(g)
            r_m = mpmath.mpf(r)
            if mpmath.isnan(g_m) or mpmath.isinf(g_m):
                return False, float("inf")
            diff = abs(g_m - r_m)
            scale = max(abs(r_m), mpmath.mpf(1))
            # Allowed error: abs_tol + rel_tol * |ref|
            thresh = mpmath.mpf(abs_tol) + mpmath.mpf(rel_tol) * abs(r_m)
            norm_err = float(diff / scale)
            if norm_err > max_err:
                max_err = norm_err
            if diff > thresh:
                return False, max_err
    return True, max_err


def score_cftl_spec(
    auth: Authority,
    raw_completion: str,
    task: CftlSpecTask,
) -> VerificationVerdict:
    if not task.initial_states:
        raise ValueError(f"{task.task_id}: initial_states must be non-empty")

    ext = extract_program(raw_completion, expected_lang="cftl")
    if not ext.ok:
        return VerificationVerdict(
            family="spec",
            language="cftl",
            passed=False,
            reward=0.0,
            failure_code=ext.refusal_code,
            failure_detail=ext.refusal_message,
        )

    chk, graph = verify_cftl(
        auth,
        ext.source,
        compile_steps=max(1, task.steps),
        target=task.compile_target,
        do_compile=task.require_compile,
    )
    if not chk.parse_ok or not chk.canonical_roundtrip_ok or graph is None:
        return VerificationVerdict(
            family="spec",
            language="cftl",
            passed=False,
            reward=0.0,
            failure_code=chk.refusal_code or "parse-failed",
            failure_detail=chk.refusal_message,
            canonical_hash=chk.graph_sha256,
        )

    reward = 0.15  # Tier 0: authority parse + canonical round-trip
    if task.require_compile:
        if not chk.compile_ok:
            return VerificationVerdict(
                family="spec",
                language="cftl",
                passed=False,
                reward=reward,
                failure_code=chk.refusal_code or "compile-failed",
                failure_detail=chk.refusal_message,
                canonical_hash=chk.graph_sha256,
            )
        reward += 0.15  # Tier 1: cftc compile + hardware checks

    # Contract checks (format, rounding, integrator, state shape, tangents)
    contract_errors: list[str] = []
    if task.expected_fmt is not None and chk.fmt != task.expected_fmt:
        contract_errors.append(f"format {chk.fmt} != {task.expected_fmt}")
    if task.expected_rounding is not None and chk.rounding != task.expected_rounding:
        contract_errors.append(f"round {chk.rounding} != {task.expected_rounding}")
    if task.expected_integrator is not None and chk.integrator != task.expected_integrator:
        contract_errors.append(f"integrator {chk.integrator} != {task.expected_integrator}")
    if task.expected_n_state is not None and chk.n_state != task.expected_n_state:
        contract_errors.append(f"n_state {chk.n_state} != {task.expected_n_state}")
    if task.expected_n_tangents is not None and chk.n_tangents != task.expected_n_tangents:
        contract_errors.append(f"n_tangents {chk.n_tangents} != {task.expected_n_tangents}")
    if contract_errors:
        return VerificationVerdict(
            family="spec",
            language="cftl",
            passed=False,
            reward=reward,
            failure_code="contract-mismatch",
            failure_detail="; ".join(contract_errors),
            canonical_hash=chk.graph_sha256,
            metrics={"insn_count": chk.insn_count, "scratch_slots": chk.scratch_slots},
        )
    reward += 0.10

    run = run_cftl(
        auth,
        graph,
        task.initial_states,
        task.steps,
        lane_params_exact=task.lane_params,
        tangents_exact=task.initial_tangents,
    )
    if not run.ok:
        return VerificationVerdict(
            family="spec",
            language="cftl",
            passed=False,
            reward=reward,
            failure_code=run.error_code or "run-failed",
            failure_detail=run.error_message,
            canonical_hash=chk.graph_sha256,
        )
    if not run.all_finite:
        return VerificationVerdict(
            family="spec",
            language="cftl",
            passed=False,
            reward=reward,
            failure_code="non-finite",
            failure_detail=f"non-finite state after {task.steps} steps (flags={run.flag_names})",
            canonical_hash=chk.graph_sha256,
            metrics={"flags": list(run.flag_names)},
        )
    reward += 0.10

    forb_mask = flags_from_names(auth, task.forbidden_flags)
    if run.flags & forb_mask:
        return VerificationVerdict(
            family="spec",
            language="cftl",
            passed=False,
            reward=reward,
            failure_code="forbidden-flags",
            failure_detail=f"raised flags {run.flag_names}, forbidden {task.forbidden_flags}",
            canonical_hash=chk.graph_sha256,
            metrics={"flags": list(run.flag_names)},
        )

    got_mpf = states_to_mpf(auth, run.fmt, run.states_bits, dps=task.dps)
    max_err = 0.0
    lanes_passed = 0
    for lane_idx, (init_exact, got_lane) in enumerate(zip(task.initial_states, got_mpf)):
        with mpmath.workdps(task.dps):
            init_mpf = [_exact_to_mpf(v) for v in init_exact]
            ref_lane = task.oracle_fn(init_mpf, task.steps)
        ok_lane, err_lane = _compare_values_mpf(
            got_lane, ref_lane, task.rel_tol, task.abs_tol, dps=task.dps
        )
        max_err = max(max_err, err_lane)
        if ok_lane:
            lanes_passed += 1

    lane_frac = lanes_passed / len(task.initial_states)
    if lanes_passed == len(task.initial_states):
        return VerificationVerdict(
            family="spec",
            language="cftl",
            passed=True,
            reward=1.0,
            canonical_hash=chk.graph_sha256,
            metrics={
                "max_rel_err": max_err,
                "lanes_passed": lanes_passed,
                "lanes_total": len(task.initial_states),
                "insn_count": chk.insn_count,
                "scratch_slots": chk.scratch_slots,
                "accepted_by": list(chk.accepted_by),
                "flags": list(run.flag_names),
            },
        )

    # Partial credit scaled by fraction of matching lanes (never reaches 1.0).
    return VerificationVerdict(
        family="spec",
        language="cftl",
        passed=False,
        reward=round(reward + 0.40 * lane_frac, 4),
        failure_code="oracle-mismatch",
        failure_detail=f"{lanes_passed}/{len(task.initial_states)} lanes within tol; max_err={max_err:.3e}",
        canonical_hash=chk.graph_sha256,
        metrics={
            "max_rel_err": max_err,
            "lanes_passed": lanes_passed,
            "lanes_total": len(task.initial_states),
            "insn_count": chk.insn_count,
            "flags": list(run.flag_names),
        },
    )


def score_cfta_spec(
    auth: Authority,
    raw_completion: str,
    task: CftaSpecTask,
) -> VerificationVerdict:
    if not task.a_inputs:
        raise ValueError(f"{task.task_id}: a_inputs must be non-empty")

    ext = extract_program(raw_completion, expected_lang="cfta")
    if not ext.ok:
        return VerificationVerdict(
            family="spec",
            language="cfta",
            passed=False,
            reward=0.0,
            failure_code=ext.refusal_code,
            failure_detail=ext.refusal_message,
        )

    chk, prog = verify_cfta(auth, ext.source)
    if not chk.assemble_ok or not chk.disasm_roundtrip_ok:
        return VerificationVerdict(
            family="spec",
            language="cfta",
            passed=False,
            reward=0.0,
            failure_code=chk.refusal_code or "asm-error",
            failure_detail=chk.refusal_message,
            canonical_hash=chk.image_sha256,
        )
    reward = 0.15

    if not chk.loader_ok or prog is None:
        return VerificationVerdict(
            family="spec",
            language="cfta",
            passed=False,
            reward=reward,
            failure_code=chk.refusal_code or "loader-failed",
            failure_detail=chk.refusal_message,
            canonical_hash=chk.image_sha256,
        )
    reward += 0.15

    if task.expected_fmt is not None and chk.fmt != task.expected_fmt:
        return VerificationVerdict(
            family="spec",
            language="cfta",
            passed=False,
            reward=reward,
            failure_code="contract-mismatch",
            failure_detail=f"format {chk.fmt} != {task.expected_fmt}",
            canonical_hash=chk.image_sha256,
        )
    if task.max_insns is not None and (chk.insn_count or 0) > task.max_insns:
        return VerificationVerdict(
            family="spec",
            language="cfta",
            passed=False,
            reward=reward,
            failure_code="insn-budget-static",
            failure_detail=f"insn_count {chk.insn_count} > max_insns {task.max_insns}",
            canonical_hash=chk.image_sha256,
            metrics={"insn_count": chk.insn_count},
        )
    reward += 0.10

    run = run_cfta(
        auth,
        prog,
        task.a_inputs,
        task.b_inputs,
        task.c_inputs,
        raw_inputs=task.raw_inputs,
        scratch_depth=chk.scratch_depth,
        insn_budget=task.insn_budget,
    )
    if not run.ok:
        return VerificationVerdict(
            family="spec",
            language="cfta",
            passed=False,
            reward=reward,
            failure_code=run.error_code or "run-failed",
            failure_detail=run.error_message,
            canonical_hash=chk.image_sha256,
        )
    if run.status != 0:
        return VerificationVerdict(
            family="spec",
            language="cfta",
            passed=False,
            reward=reward,
            failure_code="nonzero-status",
            failure_detail=f"sequencer status=0x{run.status:x}",
            canonical_hash=chk.image_sha256,
            metrics={"status": run.status},
        )
    if any(c != task.expected_deposits for c in run.deposit_counts):
        return VerificationVerdict(
            family="spec",
            language="cfta",
            passed=False,
            reward=reward,
            failure_code="deposit-count-mismatch",
            failure_detail=f"counts {run.deposit_counts} != expected {task.expected_deposits}",
            canonical_hash=chk.image_sha256,
        )
    if not task.raw_outputs and not run.all_deposits_finite:
        return VerificationVerdict(
            family="spec",
            language="cfta",
            passed=False,
            reward=reward,
            failure_code="non-finite",
            failure_detail=f"non-finite deposit (flags={run.flag_names})",
            canonical_hash=chk.image_sha256,
            metrics={"flags": list(run.flag_names)},
        )
    reward += 0.10

    forb_mask = flags_from_names(auth, task.forbidden_flags)
    if run.flags & forb_mask:
        return VerificationVerdict(
            family="spec",
            language="cfta",
            passed=False,
            reward=reward,
            failure_code="forbidden-flags",
            failure_detail=f"raised flags {run.flag_names}, forbidden {task.forbidden_flags}",
            canonical_hash=chk.image_sha256,
            metrics={"flags": list(run.flag_names)},
        )

    n = len(task.a_inputs)
    b_in = task.b_inputs if task.b_inputs is not None else [0] * n
    c_in = task.c_inputs if task.c_inputs is not None else [0] * n
    got_mpf = None if task.raw_outputs else deposits_to_mpf(auth, run.fmt, run.deposits_bits, dps=task.dps)

    lanes_passed = 0
    max_err = 0.0
    for i in range(n):
        if task.raw_inputs:
            a_val, b_val, c_val = int(task.a_inputs[i]), int(b_in[i]), int(c_in[i])
            with mpmath.workdps(task.dps):
                ref_lane = task.oracle_fn(a_val, b_val, c_val)
        else:
            with mpmath.workdps(task.dps):
                a_val = _exact_to_mpf(task.a_inputs[i])
                b_val = _exact_to_mpf(b_in[i])
                c_val = _exact_to_mpf(c_in[i])
                ref_lane = task.oracle_fn(a_val, b_val, c_val)
        if task.raw_outputs:
            got_lane_bits = list(run.deposits_bits[i])
            ok_lane = got_lane_bits == [int(v) for v in ref_lane]
            err_lane = 0.0 if ok_lane else 1.0
        else:
            assert got_mpf is not None
            ok_lane, err_lane = _compare_values_mpf(
                got_mpf[i], ref_lane, task.rel_tol, task.abs_tol, dps=task.dps
            )
        max_err = max(max_err, err_lane)
        if ok_lane:
            lanes_passed += 1

    if lanes_passed == n:
        return VerificationVerdict(
            family="spec",
            language="cfta",
            passed=True,
            reward=1.0,
            canonical_hash=chk.image_sha256,
            metrics={
                "max_rel_err": max_err,
                "lanes_passed": lanes_passed,
                "lanes_total": n,
                "insn_count": chk.insn_count,
                "executed_insns": run.executed_insns,
                "flags": list(run.flag_names),
            },
        )

    return VerificationVerdict(
        family="spec",
        language="cfta",
        passed=False,
        reward=round(reward + 0.40 * (lanes_passed / n), 4),
        failure_code="oracle-mismatch",
        failure_detail=f"{lanes_passed}/{n} lanes within tol; max_err={max_err:.3e}",
        canonical_hash=chk.image_sha256,
        metrics={
            "max_rel_err": max_err,
            "lanes_passed": lanes_passed,
            "lanes_total": n,
            "insn_count": chk.insn_count,
            "flags": list(run.flag_names),
        },
    )


# ======================================================================
# Family 2: Goal / Optimization -> Program (execution-scored properties)
# ======================================================================


def _default_probe_states(n_state: int, n_lanes: int = 3) -> list[list[Fraction]]:
    """Deterministic, non-zero, asymmetric rational probe states in (0, 1) (avoids zero/boundary traps)."""
    lanes: list[list[Fraction]] = []
    for k in range(n_lanes):
        row = [Fraction(3 + ((i * 5 + k * 7) % 11), 16) for i in range(n_state)]
        lanes.append(row)
    return lanes


def _rewrite_cftl_round(source: str, new_round: str) -> str:
    """Replace the top-level `round <mode>` statement, or insert one after `format`."""
    line_re = re.compile(r"^(\s*round\s+)[a-zA-Z]+(\s*(?:;.*)?)$", re.MULTILINE)
    if line_re.search(source):
        return line_re.sub(rf"\g<1>{new_round}\g<2>", source, count=1)
    fmt_re = re.compile(r"^(\s*format\s+[a-zA-Z0-9]+[^\n]*\n)", re.MULTILINE)
    if fmt_re.search(source):
        return fmt_re.sub(rf"\g<1>round {new_round}\n", source, count=1)
    return f"round {new_round}\n" + source


def score_cftl_goal_precision_divergence(
    auth: Authority,
    raw_completion: str,
    *,
    steps: int = 200,
    min_divergence: float = 1e-3,
    max_bound: float = 1e6,
    initial_states: list[list[int | Fraction | str]] | None = None,
    allowed_integrators: tuple[str, ...] | None = None,
    require_compile: bool = True,
) -> VerificationVerdict:
    """Goal: produce a bounded .cftl system whose fp64 and fp256 trajectories diverge by >= min_divergence."""
    ext = extract_program(raw_completion, expected_lang="cftl")
    if not ext.ok:
        return VerificationVerdict("goal", "cftl", False, 0.0, ext.refusal_code, ext.refusal_message)

    chk64, g64 = verify_cftl(auth, ext.source, compile_steps=min(steps, 10), do_compile=require_compile, fmt_override="fp64")
    if not chk64.parse_ok or g64 is None:
        return VerificationVerdict("goal", "cftl", False, 0.0, chk64.refusal_code, chk64.refusal_message)
    if require_compile and not chk64.compile_ok:
        return VerificationVerdict("goal", "cftl", False, 0.15, chk64.refusal_code, chk64.refusal_message, chk64.graph_sha256)
    if allowed_integrators is not None and chk64.integrator not in allowed_integrators:
        return VerificationVerdict(
            "goal", "cftl", False, 0.20, "contract-mismatch",
            f"integrator {chk64.integrator!r} not in allowed {allowed_integrators}",
            chk64.graph_sha256,
        )

    chk256, g256 = verify_cftl(auth, ext.source, compile_steps=min(steps, 10), do_compile=False, fmt_override="fp256")
    if not chk256.parse_ok or g256 is None:
        return VerificationVerdict("goal", "cftl", False, 0.25, chk256.refusal_code, chk256.refusal_message, chk64.graph_sha256)

    states = initial_states if initial_states is not None else _default_probe_states(g64.n_state, n_lanes=2)
    tangents = (
        [[[Fraction(1 if j == t % g64.n_state else 0) for j in range(g64.n_state)] for t in range(len(g64.tangent))] for _ in states]
        if g64.tangent
        else None
    )

    r64 = run_cftl(auth, g64, states, steps, tangents_exact=tangents, at=(steps // 2, steps))
    r256 = run_cftl(auth, g256, states, steps, tangents_exact=tangents, at=(steps // 2, steps))
    if not (r64.ok and r256.ok and r64.all_finite and r256.all_finite):
        return VerificationVerdict(
            "goal", "cftl", False, 0.30, "non-finite",
            f"fp64_ok={r64.ok}/{r64.all_finite}, fp256_ok={r256.ok}/{r256.all_finite}",
            chk64.graph_sha256,
        )

    m64 = states_to_mpf(auth, "fp64", r64.states_bits)
    m256 = states_to_mpf(auth, "fp256", r256.states_bits)
    max_mag = max(
        float(abs(v))
        for arr in (m64, m256)
        for lane in arr
        for v in lane
    )
    if max_mag > max_bound:
        return VerificationVerdict(
            "goal", "cftl", False, 0.35, "unbounded",
            f"max |state| = {max_mag:.3e} > bound {max_bound:.3e}",
            chk64.graph_sha256,
            metrics={"max_mag": max_mag},
        )

    max_div = max(
        float(abs(a - b))
        for l64, l256 in zip(m64, m256)
        for a, b in zip(l64, l256)
    )
    if max_div >= min_divergence:
        return VerificationVerdict(
            "goal", "cftl", True, 1.0,
            canonical_hash=chk64.graph_sha256,
            metrics={"max_divergence": max_div, "max_mag": max_mag, "steps": steps},
        )

    # Smooth partial credit in [0.40, 0.85) on log scale if non-zero divergence.
    bonus = 0.0
    if max_div > 0:
        ratio = max(0.0, min(1.0, (math.log10(max_div) + 16.0) / (math.log10(min_divergence) + 16.0)))
        bonus = 0.45 * ratio
    return VerificationVerdict(
        "goal", "cftl", False, round(0.40 + bonus, 4), "insufficient-divergence",
        f"max |fp64 - fp256| = {max_div:.3e} < {min_divergence:.3e}",
        chk64.graph_sha256,
        metrics={"max_divergence": max_div, "max_mag": max_mag, "steps": steps},
    )


def score_cftl_goal_rounding_divergence(
    auth: Authority,
    raw_completion: str,
    *,
    steps: int = 200,
    min_divergence: float = 1e-6,
    max_bound: float = 1e6,
    initial_states: list[list[int | Fraction | str]] | None = None,
    require_compile: bool = True,
) -> VerificationVerdict:
    """Goal: produce a bounded .cftl system whose rne and rdn runs diverge by >= min_divergence."""
    ext = extract_program(raw_completion, expected_lang="cftl")
    if not ext.ok:
        return VerificationVerdict("goal", "cftl", False, 0.0, ext.refusal_code, ext.refusal_message)

    src_rne = _rewrite_cftl_round(ext.source, "rne")
    src_rdn = _rewrite_cftl_round(ext.source, "rdn")
    chk_rne, g_rne = verify_cftl(auth, src_rne, compile_steps=min(steps, 10), do_compile=require_compile)
    if not chk_rne.parse_ok or g_rne is None:
        return VerificationVerdict("goal", "cftl", False, 0.0, chk_rne.refusal_code, chk_rne.refusal_message)
    if require_compile and not chk_rne.compile_ok:
        return VerificationVerdict("goal", "cftl", False, 0.15, chk_rne.refusal_code, chk_rne.refusal_message, chk_rne.graph_sha256)

    chk_rdn, g_rdn = verify_cftl(auth, src_rdn, compile_steps=min(steps, 10), do_compile=False)
    if not chk_rdn.parse_ok or g_rdn is None:
        return VerificationVerdict("goal", "cftl", False, 0.25, chk_rdn.refusal_code, chk_rdn.refusal_message, chk_rne.graph_sha256)

    states = initial_states if initial_states is not None else _default_probe_states(g_rne.n_state, n_lanes=2)
    tangents = (
        [[[Fraction(1 if j == t % g_rne.n_state else 0) for j in range(g_rne.n_state)] for t in range(len(g_rne.tangent))] for _ in states]
        if g_rne.tangent
        else None
    )
    r_rne = run_cftl(auth, g_rne, states, steps, tangents_exact=tangents)
    r_rdn = run_cftl(auth, g_rdn, states, steps, tangents_exact=tangents)
    if not (r_rne.ok and r_rdn.ok and r_rne.all_finite and r_rdn.all_finite):
        return VerificationVerdict("goal", "cftl", False, 0.30, "non-finite", "non-finite trajectory", chk_rne.graph_sha256)

    m_rne = states_to_mpf(auth, r_rne.fmt, r_rne.states_bits)
    m_rdn = states_to_mpf(auth, r_rdn.fmt, r_rdn.states_bits)
    max_mag = max(float(abs(v)) for arr in (m_rne, m_rdn) for lane in arr for v in lane)
    if max_mag > max_bound:
        return VerificationVerdict("goal", "cftl", False, 0.35, "unbounded", f"max_mag={max_mag:.3e}", chk_rne.graph_sha256)

    max_div = max(float(abs(a - b)) for l1, l2 in zip(m_rne, m_rdn) for a, b in zip(l1, l2))
    if max_div >= min_divergence:
        return VerificationVerdict(
            "goal", "cftl", True, 1.0,
            canonical_hash=chk_rne.graph_sha256,
            metrics={"max_divergence": max_div, "max_mag": max_mag, "steps": steps},
        )
    return VerificationVerdict(
        "goal", "cftl", False, 0.40, "insufficient-divergence",
        f"max |rne - rdn| = {max_div:.3e} < {min_divergence:.3e}",
        chk_rne.graph_sha256,
        metrics={"max_divergence": max_div, "max_mag": max_mag, "steps": steps},
    )


def score_cftl_goal_positive_lyapunov(
    auth: Authority,
    raw_completion: str,
    *,
    steps: int = 200,
    min_lyapunov: float = 0.05,
    max_bound: float = 1e4,
    initial_states: list[list[int | Fraction | str]] | None = None,
    require_compile: bool = True,
) -> VerificationVerdict:
    """Goal: bounded .cftl system with `tangent` exhibiting positive finite-time Lyapunov exponent."""
    ext = extract_program(raw_completion, expected_lang="cftl")
    if not ext.ok:
        return VerificationVerdict("goal", "cftl", False, 0.0, ext.refusal_code, ext.refusal_message)

    chk, graph = verify_cftl(auth, ext.source, compile_steps=min(steps, 10), do_compile=require_compile)
    if not chk.parse_ok or graph is None:
        return VerificationVerdict("goal", "cftl", False, 0.0, chk.refusal_code, chk.refusal_message)
    if require_compile and not chk.compile_ok:
        return VerificationVerdict("goal", "cftl", False, 0.15, chk.refusal_code, chk.refusal_message, chk.graph_sha256)
    if chk.n_tangents < 1:
        return VerificationVerdict(
            "goal", "cftl", False, 0.25, "missing-tangent",
            "positive-lyapunov goal requires at least one declared `tangent` vector",
            chk.graph_sha256,
        )

    states = initial_states if initial_states is not None else _default_probe_states(graph.n_state, n_lanes=2)
    n_s = graph.n_state
    # Unit initial tangent vectors along distinct axes.
    tangents = [
        [[Fraction(1 if j == (t % n_s) else 0) for j in range(n_s)] for t in range(len(graph.tangent))]
        for _ in states
    ]
    checkpoints = tuple(sorted({max(1, steps // 4), max(1, steps // 2), steps}))
    run = run_cftl(auth, graph, states, steps, tangents_exact=tangents, at=checkpoints)
    if not run.ok or not run.all_finite or run.tangents_bits is None:
        return VerificationVerdict(
            "goal", "cftl", False, 0.30, run.error_code or "non-finite",
            run.error_message or "state or tangent became non-finite",
            chk.graph_sha256,
        )

    # Check boundedness at every checkpoint AND final state (defeats linear blowup).
    max_mag = 0.0
    for st_bits in (*run.states_at_bits.values(), run.states_bits):
        for lane in states_to_mpf(auth, run.fmt, st_bits):
            for v in lane:
                mag = float(abs(v))
                if mag > max_mag:
                    max_mag = mag
    if max_mag > max_bound:
        return VerificationVerdict(
            "goal", "cftl", False, 0.35, "unbounded",
            f"primal state exceeded bound: max |s| = {max_mag:.3e} > {max_bound:.3e}",
            chk.graph_sha256,
            metrics={"max_mag": max_mag},
        )

    # Total time horizon T = steps * |h| for flows, or steps for maps.
    h_exact = graph.integrator[1]
    horizon = float(abs(h_exact) * steps) if h_exact is not None else float(steps)

    best_ftle = -float("inf")
    for lane_tan in run.tangents_bits:
        for vec_bits in lane_tan:
            vec_mpf = [decode_to_mpf(auth, run.fmt, b) for b in vec_bits]
            norm_sq = sum(v * v for v in vec_mpf)
            if norm_sq <= 0:
                continue
            norm = mpmath.sqrt(norm_sq)
            if mpmath.isnan(norm) or mpmath.isinf(norm):
                continue
            ftle = float(mpmath.log(norm) / mpmath.mpf(horizon))
            if ftle > best_ftle:
                best_ftle = ftle

    if best_ftle >= min_lyapunov:
        return VerificationVerdict(
            "goal", "cftl", True, 1.0,
            canonical_hash=chk.graph_sha256,
            metrics={"ftle": best_ftle, "max_mag": max_mag, "horizon": horizon},
        )
    return VerificationVerdict(
        "goal", "cftl", False, 0.45, "non-positive-lyapunov",
        f"best FTLE = {best_ftle:.4g} < {min_lyapunov:.4g}",
        chk.graph_sha256,
        metrics={"ftle": best_ftle, "max_mag": max_mag, "horizon": horizon},
    )


# ======================================================================
# Family 3: Open-Ended Exploration (100% mechanical richness & novelty)
# ======================================================================

_NONLINEAR_OPS = frozenset(
    {
        "mul", "fma", "div", "sqrt",
        "exp", "expm1", "exp2", "log", "log1p", "log2",
        "sin", "cos", "tan", "atan", "asin", "acos", "atan2",
        "pow", "powr", "pown", "rootn", "compound",
    }
)


def score_cftl_explore(
    auth: Authority,
    raw_completion: str,
    *,
    known_hashes: set[str] | frozenset[str] = frozenset(),
    steps: int = 64,
    max_bound: float = 1e6,
    min_step_ops: int = 4,
    require_compile: bool = True,
) -> VerificationVerdict:
    """Purely mechanical interestingness & novelty scorer for open-ended .cftl generation."""
    ext = extract_program(raw_completion, expected_lang="cftl")
    if not ext.ok:
        return VerificationVerdict("explore", "cftl", False, 0.0, ext.refusal_code, ext.refusal_message)

    chk, graph = verify_cftl(auth, ext.source, compile_steps=min(steps, 10), do_compile=require_compile)
    if not chk.parse_ok or not chk.canonical_roundtrip_ok or graph is None:
        return VerificationVerdict("explore", "cftl", False, 0.0, chk.refusal_code, chk.refusal_message)

    reward = 0.15
    if require_compile and not chk.compile_ok:
        return VerificationVerdict(
            "explore", "cftl", False, reward, chk.refusal_code, chk.refusal_message, chk.graph_sha256
        )
    reward += 0.15

    if chk.graph_sha256 in known_hashes:
        return VerificationVerdict(
            "explore", "cftl", False, 0.20, "duplicate-canonical-graph",
            "canonical step graph matches known/held-out/prior corpus hash",
            chk.graph_sha256,
            metrics={"novel": False},
        )

    total_ops = sum(chk.step_op_counts.values())
    has_nonlinear = any(op in _NONLINEAR_OPS for op in chk.step_op_counts)
    if total_ops < min_step_ops or not has_nonlinear:
        return VerificationVerdict(
            "explore", "cftl", False, reward, "trivial-structure",
            f"total_ops={total_ops} (min {min_step_ops}), nonlinear={has_nonlinear}",
            chk.graph_sha256,
            metrics={"novel": True, "total_ops": total_ops, "has_nonlinear": has_nonlinear},
        )
    reward += 0.15

    # Run 3 non-zero asymmetric initial states to test finiteness, motion, and non-collapse.
    states = _default_probe_states(graph.n_state, n_lanes=3)
    lp = (
        [[Fraction(1, 2) for _ in graph.lane] for _ in states]
        if any(d is None for _nm, d, _b in graph.lane)
        else None
    )
    tangents = (
        [[[Fraction(1 if j == t % graph.n_state else 0) for j in range(graph.n_state)] for t in range(len(graph.tangent))] for _ in states]
        if graph.tangent
        else None
    )
    mid = max(1, steps // 2)
    run = run_cftl(auth, graph, states, steps, lane_params_exact=lp, tangents_exact=tangents, at=(mid, steps))
    if not run.ok or not run.all_finite:
        return VerificationVerdict(
            "explore", "cftl", False, reward, run.error_code or "non-finite",
            run.error_message or "trajectory became non-finite",
            chk.graph_sha256,
            metrics={"novel": True, "total_ops": total_ops},
        )

    m_mid = states_to_mpf(auth, run.fmt, run.states_at_bits[mid])
    m_end = states_to_mpf(auth, run.fmt, run.states_bits)
    with mpmath.workdps(85):
        m_init = [[_exact_to_mpf(v) for v in lane] for lane in states]

    max_mag = max(float(abs(v)) for arr in (m_mid, m_end) for lane in arr for v in lane)
    if max_mag > max_bound:
        return VerificationVerdict(
            "explore", "cftl", False, reward, "unbounded",
            f"max |state| = {max_mag:.3e} > {max_bound:.3e}",
            chk.graph_sha256,
            metrics={"novel": True, "max_mag": max_mag},
        )

    max_disp = max(
        float(abs(e - s))
        for l_init, l_end in zip(m_init, m_end)
        for s, e in zip(l_init, l_end)
    )
    if max_disp <= 1e-6:
        return VerificationVerdict(
            "explore", "cftl", False, reward, "stationary-trivial",
            f"state did not move: max_disp={max_disp:.3e}",
            chk.graph_sha256,
            metrics={"novel": True, "max_disp": max_disp},
        )

    late_var = max(
        float(abs(e - m))
        for l_mid, l_end in zip(m_mid, m_end)
        for m, e in zip(l_mid, l_end)
    )
    lane_spread = max(
        float(abs(m_end[0][j] - m_end[k][j]))
        for k in range(1, len(m_end))
        for j in range(len(m_end[0]))
    )
    if late_var <= 1e-6 and lane_spread <= 1e-6:
        return VerificationVerdict(
            "explore", "cftl", False, reward, "collapsed-trivial",
            f"all lanes collapsed to identical static point (late_var={late_var:.3e}, spread={lane_spread:.3e})",
            chk.graph_sha256,
            metrics={"novel": True, "late_var": late_var, "lane_spread": lane_spread},
        )

    # Richness score in [0.75, 1.0]: rewards op diversity, multi-state coupling, hardware fit, and late activity.
    op_diversity = len(chk.step_op_counts)
    hw_fit = any(t.startswith("u50-") for t in chk.accepted_by)
    bonus = 0.0
    if op_diversity >= 3:
        bonus += 0.08
    if chk.n_state >= 2:
        bonus += 0.07
    if late_var > 1e-4:
        bonus += 0.05
    if hw_fit:
        bonus += 0.05
    return VerificationVerdict(
        "explore", "cftl", True, round(min(1.0, 0.75 + bonus), 4),
        canonical_hash=chk.graph_sha256,
        metrics={
            "novel": True,
            "n_state": chk.n_state,
            "total_ops": total_ops,
            "op_diversity": op_diversity,
            "max_disp": max_disp,
            "late_var": late_var,
            "lane_spread": lane_spread,
            "max_mag": max_mag,
            "hw_fit": hw_fit,
            "insn_count": chk.insn_count,
        },
    )


def score_cfta_explore(
    auth: Authority,
    raw_completion: str,
    *,
    known_hashes: set[str] | frozenset[str] = frozenset(),
    min_insns: int = 4,
    insn_budget: int = 100_000,
) -> VerificationVerdict:
    """Purely mechanical interestingness & novelty scorer for open-ended .cfta generation."""
    ext = extract_program(raw_completion, expected_lang="cfta")
    if not ext.ok:
        return VerificationVerdict("explore", "cfta", False, 0.0, ext.refusal_code, ext.refusal_message)

    chk, prog = verify_cfta(auth, ext.source)
    if not chk.assemble_ok or not chk.disasm_roundtrip_ok or not chk.loader_ok or prog is None:
        return VerificationVerdict(
            "explore", "cfta", False, 0.0, chk.refusal_code or "asm-error", chk.refusal_message, chk.image_sha256
        )
    if chk.bank_external:
        return VerificationVerdict(
            "explore", "cfta", False, 0.15, "external-bank-unsupported",
            "open-ended exploration program must be self-contained (not .bank external)",
            chk.image_sha256,
        )

    if chk.image_sha256 in known_hashes or chk.structure_sha256 in known_hashes:
        return VerificationVerdict(
            "explore", "cfta", False, 0.20, "duplicate-structure",
            "image or normalized instruction stream matches known/held-out/prior corpus hash",
            chk.structure_sha256,
            metrics={"novel": False},
        )

    if (chk.insn_count or 0) < min_insns or (chk.max_deposits or 0) < 1:
        return VerificationVerdict(
            "explore", "cfta", False, 0.25, "trivial-structure",
            f"insn_count={chk.insn_count} (min {min_insns}), max_deposits={chk.max_deposits}",
            chk.structure_sha256,
        )

    a_in = [Fraction(3, 4), Fraction(5, 4), Fraction(9, 4), Fraction(-7, 8)]
    b_in = [Fraction(1, 2), Fraction(3, 2), Fraction(-1, 4), Fraction(5, 8)]
    c_in = [Fraction(1, 8), Fraction(-3, 8), Fraction(7, 8), Fraction(11, 8)]
    sin = [Fraction(1, 2)] * (len(a_in) * chk.scratch_in) if chk.scratch_in else None

    run = run_cfta(
        auth, prog, a_in, b_in, c_in,
        scratch_in_exact=sin,
        scratch_depth=chk.scratch_depth,
        insn_budget=insn_budget,
    )
    if not run.ok or run.status != 0 or not run.all_deposits_finite:
        return VerificationVerdict(
            "explore", "cfta", False, 0.30, run.error_code or "run-invalid",
            run.error_message or f"status=0x{run.status:x}, finite={run.all_deposits_finite}",
            chk.structure_sha256,
        )
    if any(c < 1 for c in run.deposit_counts):
        return VerificationVerdict(
            "explore", "cfta", False, 0.30, "no-deposits",
            f"counts={run.deposit_counts}",
            chk.structure_sha256,
        )

    # Non-constant check: outputs must vary across distinct input lanes.
    distinct_lanes = len(set(run.deposits_bits))
    if distinct_lanes < 2:
        return VerificationVerdict(
            "explore", "cfta", False, 0.35, "constant-output",
            "all input lanes produced identical deposit bit patterns",
            chk.structure_sha256,
            metrics={"novel": True, "distinct_lanes": distinct_lanes},
        )

    # Non-identity check: first deposit must not merely echo r0, r1, or r2 on every lane.
    from .encoding import encode_exact
    a_bits = [encode_exact(auth, run.fmt, v) for v in a_in]
    b_bits = [encode_exact(auth, run.fmt, v) for v in b_in]
    c_bits = [encode_exact(auth, run.fmt, v) for v in c_in]
    first_dep = [lane[0] for lane in run.deposits_bits]
    if first_dep in (a_bits, b_bits, c_bits) and all(c == 1 for c in run.deposit_counts):
        return VerificationVerdict(
            "explore", "cfta", False, 0.35, "identity-output",
            "program trivially deposited an unmodified input register",
            chk.structure_sha256,
            metrics={"novel": True},
        )

    # Richness bonus: distinct executed ops, loops, multi-deposit, clean flags.
    bonus = 0.0
    if run.executed_insns > (chk.insn_count or 0):
        bonus += 0.10  # used a repeat loop
    if (chk.insn_count or 0) >= 8:
        bonus += 0.08
    if (run.flags & flags_from_names(auth, ("invalid", "divzero", "overflow"))) == 0:
        bonus += 0.07
    return VerificationVerdict(
        "explore", "cfta", True, round(min(1.0, 0.75 + bonus), 4),
        canonical_hash=chk.structure_sha256,
        metrics={
            "novel": True,
            "insn_count": chk.insn_count,
            "executed_insns": run.executed_insns,
            "distinct_lanes": distinct_lanes,
            "flags": list(run.flag_names),
        },
    )
