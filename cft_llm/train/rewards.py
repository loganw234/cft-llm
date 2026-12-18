"""Exact mechanical GRPO reward function backed strictly by cft-fp256.

Every training prompt in `grpo.jsonl` carries its verified reference `code`
(plus optional `grpo_oracle` probe inputs). For `spec`/`goal` prompts, this
module executes the reference program once via `cft_golden` / `cftc` and caches
its ground-truth outputs (keyed by full record content fingerprint, never bare
`id`, preventing duplicate-ID collisions), then scores candidate completions on:
  1. Clean `<think>...</think>` termination (unclosed-think => 0.0)
  2. Zero held-out collision (matching v1+v2 held-out manifests => 0.0)
  3. Authority parse / canonical round-trip / compilation / assembly
  4. Metadata & format / deposit-count agreement
  5. Exact behavioral equivalence against the reference execution on all probe
     lanes (or mechanical `explore`/`goal`/`micro` idiom verifier).

Base verification reward is strictly bounded in `[0.0, 1.0]`. When training
with `concise_bonus > 0`, the GRPO optimization reward extends to
`[0.0, 1.0 + concise_bonus]` strictly on exact passes (`base_reward >= 1.0`) to
reward concise verified reasoning; benchmark evaluation always uses `[0.0, 1.0]`.

Never reimplements parsing, assembly, or FP arithmetic; `cft-fp256` is the sole
authority.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import hashlib
import json
import re
from typing import Any, Callable

import mpmath

from ..authority import Authority
from ..benchmark import load_heldout_hashes_v2
from ..verify import (
    extract_program,
    run_cfta,
    run_cftl,
    score_cfta_explore,
    score_cftl_explore,
    score_cftl_goal_positive_lyapunov,
    score_cftl_goal_precision_divergence,
    score_cftl_goal_rounding_divergence,
    verify_cfta,
    verify_cftl,
)
from ..verify.encoding import decode_to_mpf
from ..verify.requirements import (
    TRANSCENDENTAL_CFTL_OPS,
    CftaRequirements,
    CftlRequirements,
    check_cfta_requirements,
    check_cftl_requirements,
)


class DuplicateTaskIdError(ValueError):
    """Raised when a GRPO/STaR dataset contains colliding record IDs (F-03)."""


def record_fingerprint(rec: dict[str, Any]) -> str:
    """Stable SHA-256 content fingerprint of a training/prompt record.

    Prevents cache or lookup collisions when two distinct records accidentally
    share a bare `id` string (audit finding F-03).
    """
    payload = {
        "id": rec.get("id"),
        "language": rec.get("language"),
        "family": rec.get("family"),
        "template": rec.get("template"),
        "canonical_hash": rec.get("canonical_hash"),
        "prompt": rec.get("prompt"),
        "code": rec.get("code"),
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, ensure_ascii=True).encode("utf-8")
    ).hexdigest()


def build_unique_record_map(
    rows: list[dict[str, Any]],
    *,
    allow_disambiguate: bool = False,
) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """Build a collision-free `(records_by_key, row_keys)` mapping for GRPO/STaR.

    - Default (`allow_disambiguate=False`): refuses loudly with
      `DuplicateTaskIdError("duplicate-task-id: ...")` if any two rows share `id`.
    - Historical archive compatibility (`allow_disambiguate=True`): disambiguates
      any colliding `id` deterministically via its content fingerprint so zero
      records are ever overwritten or cross-cached.
    """
    counts: dict[str, int] = {}
    for rec in rows:
        rid = str(rec.get("id") or "")
        counts[rid] = counts.get(rid, 0) + 1

    duplicates = sorted(rid for rid, cnt in counts.items() if cnt > 1)
    if duplicates and not allow_disambiguate:
        raise DuplicateTaskIdError(
            f"duplicate-task-id: found {len(duplicates)} duplicate record id(s) in dataset: {duplicates[:5]}"
        )

    records_by_key: dict[str, dict[str, Any]] = {}
    row_keys: list[str] = []
    for idx, rec in enumerate(rows):
        rid = str(rec.get("id") or f"row_{idx}")
        if counts.get(rid, 0) > 1:
            key = f"{rid}__fp_{record_fingerprint(rec)[:12]}"
            if key in records_by_key:
                key = f"{key}_{idx}"
        else:
            key = rid
        records_by_key[key] = rec
        row_keys.append(key)
    return records_by_key, row_keys


_CFTL_MICRO_REQS: dict[str, CftlRequirements] = {
    "micro_power_expand": CftlRequirements(require_let=True),
    "micro_fma_poly": CftlRequirements(required_any_ops=(frozenset({"fma"}),)),
    "micro_exact_rationals": CftlRequirements(allowed_integrators=("rk4", "euler", "stormer-verlet", "map")),
    "micro_select_piecewise": CftlRequirements(required_any_ops=(frozenset({"select"}),)),
    "micro_minmax_clamp": CftlRequirements(
        required_any_ops=(frozenset({"min", "minnum"}), frozenset({"max", "maxnum"}))
    ),
    "micro_let_cse": CftlRequirements(require_let=True),
    "micro_step_map_1d": CftlRequirements(allowed_integrators=("map",), min_states=1, max_states=1),
    "micro_step_map_2d": CftlRequirements(allowed_integrators=("map",), min_states=2, max_states=2),
    "micro_stormer_verlet": CftlRequirements(allowed_integrators=("stormer-verlet",)),
    "micro_cyclic_ring": CftlRequirements(require_cyclic_array=True, min_states=4),
    "micro_tangent_var": CftlRequirements(require_tangent=True),
    "micro_transcendentals": CftlRequirements(required_any_ops=(TRANSCENDENTAL_CFTL_OPS,)),
    "micro_sqrt_div_safe": CftlRequirements(
        required_any_ops=(frozenset({"sqrt"}), frozenset({"div"}))
    ),
    "micro_directed_round": CftlRequirements(allowed_roundings=("rdn", "rup", "rtz")),
    "micro_high_prec_fmt": CftlRequirements(allowed_fmts=("fp128", "fp256")),
    "micro_fp32_compact": CftlRequirements(expected_fmt="fp32"),
}

_CFTA_MICRO_REQS: dict[str, CftaRequirements] = {
    "micro_reg_copy": CftaRequirements(required_live_op_groups=(frozenset({"copysign"}),)),
    "micro_reg_zero": CftaRequirements(required_live_op_groups=(frozenset({"sub"}),)),
    "micro_fma_chain": CftaRequirements(required_live_op_groups=(frozenset({"fma"}),)),
    "micro_branchless_select": CftaRequirements(
        required_live_op_groups=(frozenset({"cmplt", "cmple", "cmpeq"}), frozenset({"select"}))
    ),
    "micro_abs_min_max": CftaRequirements(
        required_live_op_groups=(frozenset({"abs"}), frozenset({"min", "max", "minnum", "maxnum"}))
    ),
    "micro_augadd_twosum": CftaRequirements(
        expected_deposits=2,
        required_live_op_groups=(frozenset({"augadd"}), frozenset({"augerr"})),
    ),
    "micro_recip_newton": CftaRequirements(
        required_live_op_groups=(frozenset({"recip_seed"}), frozenset({"repeat"}))
    ),
    "micro_rsqrt_newton": CftaRequirements(
        required_live_op_groups=(frozenset({"rsqrt_seed"}), frozenset({"repeat"}))
    ),
    "micro_repeat_accum": CftaRequirements(required_live_op_groups=(frozenset({"repeat"}),)),
    "micro_scratch_stx_ldx": CftaRequirements(
        required_live_op_groups=(frozenset({"stx"}), frozenset({"ldx"}))
    ),
    "micro_bitops_sign": CftaRequirements(
        required_live_op_groups=(frozenset({"iand", "ior", "ixor"}),)
    ),
    "micro_bitops_shift": CftaRequirements(
        required_live_op_groups=(frozenset({"iand", "ishr", "ishl", "iadd", "ior"}),)
    ),
    "micro_multi_deposit2": CftaRequirements(expected_deposits=2),
    "micro_multi_deposit3": CftaRequirements(expected_deposits=3),
    "micro_fp32_micro": CftaRequirements(expected_fmt="fp32", required_live_op_groups=(frozenset({"fma"}),)),
    "micro_fp128_micro": CftaRequirements(expected_fmt="fp128", required_live_op_groups=(frozenset({"fma"}),)),
}


def _to_exact_input(val: Any) -> Fraction | str:
    if isinstance(val, Fraction):
        return val
    s = str(val).strip()
    if "/" in s or ("e" not in s.lower() and "." not in s):
        try:
            return Fraction(s)
        except ValueError:
            return s
    return s


def _close_enough(got: mpmath.mpf, ref: mpmath.mpf, *, rel_tol: float, abs_tol: float) -> bool:
    err = abs(got - ref)
    tol = max(mpmath.mpf(abs_tol), mpmath.mpf(rel_tol) * abs(ref))
    return bool(err <= tol)


@dataclass
class _CftlRefCache:
    fmt: str
    rounding: str
    integrator: str
    n_state: int
    n_tangents: int
    probe_states: list[list[Fraction]]
    probe_tangents: list[list[list[Fraction]]] | None
    steps: int
    ref_finals_bits: tuple[tuple[int, ...], ...]
    rel_tol: float


@dataclass
class _CftaRefCache:
    fmt: str
    max_deposits: int
    a_inputs: list[Fraction | str]
    b_inputs: list[Fraction | str] | None
    c_inputs: list[Fraction | str] | None
    ref_deposits_bits: tuple[tuple[int, ...], ...]
    max_insns: int
    rel_tol: float
    forbidden_flags: tuple[str, ...]


_STEPS_RE = re.compile(r"\b(?:within|over|in)\s+(\d+)\s+steps\b", re.IGNORECASE)


def _extract_prompt_steps(rec: dict[str, Any], default: int) -> int:
    prompt = str(rec.get("prompt") or "")
    if not prompt:
        for m in rec.get("messages", []):
            if m.get("role") == "user":
                prompt = str(m.get("content") or "")
                break
    m = _STEPS_RE.search(prompt)
    if m:
        val = int(m.group(1))
        if 10 <= val <= 2000:
            return val
    return default


def _apply_concise_bonus(
    base_reward: float,
    completion: str,
    *,
    concise_bonus: float,
    target_chars: int = 3500,
    max_chars: int = 16000,
) -> float:
    """Apply an optional conciseness tie-breaker strictly to exact passes (base_reward >= 1.0)."""
    if concise_bonus <= 0.0 or base_reward < 0.999:
        return float(base_reward)
    n = len(completion)
    if n <= target_chars:
        frac = 1.0
    elif n >= max_chars:
        frac = 0.0
    else:
        frac = (max_chars - n) / float(max_chars - target_chars)
    return float(base_reward + concise_bonus * frac)


class GrpoRewardScorer:
    """Stateful verifier-backed GRPO reward scorer with reference-execution caching."""

    def __init__(
        self,
        auth: Authority,
        heldout_hashes: frozenset[str] | None = None,
        *,
        cftl_steps: int = 16,
        concise_bonus: float = 0.0,
    ) -> None:
        self.auth = auth
        self.heldout = heldout_hashes if heldout_hashes is not None else load_heldout_hashes_v2()
        self.cftl_steps = cftl_steps
        self.concise_bonus = float(concise_bonus)
        self._cftl_cache: dict[str, _CftlRefCache] = {}
        self._cfta_cache: dict[str, _CftaRefCache] = {}

    def _get_cftl_ref(self, rec: dict[str, Any]) -> _CftlRefCache:
        key = record_fingerprint(rec)
        if key in self._cftl_cache:
            return self._cftl_cache[key]

        chk, graph = verify_cftl(self.auth, rec["code"], do_compile=False)
        if not (chk.parse_ok and graph is not None):
            raise RuntimeError(
                f"grpo-ref-invalid: reference .cftl {rec.get('id') or key[:12]} failed to parse: {chk.refusal_code}"
            )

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
        run = run_cftl(self.auth, graph, probe_states, steps=self.cftl_steps, tangents_exact=probe_tan)
        if not (run.ok and run.all_finite):
            raise RuntimeError(
                f"grpo-ref-invalid: reference .cftl {rec.get('id') or key[:12]} failed execution: {run.error_code}"
            )

        fmt = chk.fmt or "fp64"
        entry = _CftlRefCache(
            fmt=fmt,
            rounding=chk.rounding or "rne",
            integrator=chk.integrator or "rk4",
            n_state=n_s,
            n_tangents=chk.n_tangents,
            probe_states=probe_states,
            probe_tangents=probe_tan,
            steps=self.cftl_steps,
            ref_finals_bits=run.states_bits,
            rel_tol=1e-4 if fmt == "fp32" else 1e-7,
        )
        self._cftl_cache[key] = entry
        return entry

    def _get_cfta_ref(self, rec: dict[str, Any]) -> _CftaRefCache:
        key = record_fingerprint(rec)
        if key in self._cfta_cache:
            return self._cfta_cache[key]

        chk, prog = verify_cfta(self.auth, rec["code"])
        if not (chk.assemble_ok and chk.loader_ok and prog is not None):
            raise RuntimeError(
                f"grpo-ref-invalid: reference .cfta {rec.get('id') or key[:12]} failed to assemble: {chk.refusal_code}"
            )

        oracle_cfg = rec.get("grpo_oracle") or {}
        if oracle_cfg.get("a_inputs"):
            a_in = [_to_exact_input(x) for x in oracle_cfg["a_inputs"]]
            b_in = [_to_exact_input(x) for x in oracle_cfg["b_inputs"]] if oracle_cfg.get("b_inputs") is not None else None
            c_in = [_to_exact_input(x) for x in oracle_cfg["c_inputs"]] if oracle_cfg.get("c_inputs") is not None else None
            max_insns = int(oracle_cfg.get("max_insns", max(20, (chk.insn_count or 10) + 6)))
            rel_tol = float(oracle_cfg.get("rel_tol", 1e-4 if chk.fmt == "fp32" else 1e-9))
            forb = tuple(oracle_cfg.get("forbidden_flags", ("invalid", "divzero", "overflow")))
        else:
            a_in = [Fraction(1, 2), Fraction(3, 2), Fraction(5, 4), Fraction(2)]
            b_in = [Fraction(1, 4), Fraction(1), Fraction(3, 4), Fraction(3, 2)]
            c_in = [Fraction(1, 8), Fraction(1, 2), Fraction(1), Fraction(5, 4)]
            max_insns = max(24, (chk.insn_count or 12) + 8)
            rel_tol = 1e-4 if chk.fmt == "fp32" else 1e-9
            forb = ("invalid", "divzero", "overflow")

        run = run_cfta(self.auth, prog, a_in, b_in, c_in)
        if not (run.ok and run.all_deposits_finite):
            raise RuntimeError(f"grpo-ref-invalid: reference .cfta {key} failed execution: {run.error_code}")

        entry = _CftaRefCache(
            fmt=chk.fmt or "fp64",
            max_deposits=chk.max_deposits or 1,
            a_inputs=a_in,
            b_inputs=b_in,
            c_inputs=c_in,
            ref_deposits_bits=run.deposits_bits,
            max_insns=max_insns,
            rel_tol=rel_tol,
            forbidden_flags=forb,
        )
        self._cfta_cache[key] = entry
        return entry

    def _score_cftl_goal(self, completion: str, rec: dict[str, Any]) -> tuple[float, str] | None:
        tpl = str(rec.get("template") or "")
        if tpl in ("goal_prec", "goal_prec_map"):
            steps = _extract_prompt_steps(rec, 80)
            v = score_cftl_goal_precision_divergence(
                self.auth,
                completion,
                steps=steps,
                min_divergence=1e-2,
                max_bound=10.0,
                allowed_integrators=("map",),
            )
        elif tpl == "goal_prec_flow":
            steps = _extract_prompt_steps(rec, 600)
            v = score_cftl_goal_precision_divergence(
                self.auth,
                completion,
                steps=steps,
                min_divergence=1e-6,
                max_bound=200.0,
                allowed_integrators=("rk4", "stormer-verlet"),
            )
        elif tpl in ("goal_rnd", "goal_rnd_map"):
            steps = _extract_prompt_steps(rec, 100)
            bound = 20.0 if tpl == "goal_rnd_map" else 100.0
            v = score_cftl_goal_rounding_divergence(
                self.auth,
                completion,
                steps=steps,
                min_divergence=1e-4,
                max_bound=bound,
            )
        elif tpl == "goal_rnd_flow":
            steps = _extract_prompt_steps(rec, 400)
            v = score_cftl_goal_rounding_divergence(
                self.auth,
                completion,
                steps=steps,
                min_divergence=1e-4,
                max_bound=200.0,
            )
        elif tpl in ("goal_lyap", "goal_lyap_3d", "goal_lyap_4d"):
            steps = _extract_prompt_steps(rec, 450 if tpl != "goal_lyap" else 500)
            min_lyap = 0.15 if tpl == "goal_lyap" else (0.12 if tpl == "goal_lyap_3d" else 0.10)
            v = score_cftl_goal_positive_lyapunov(
                self.auth,
                completion,
                steps=steps,
                min_lyapunov=min_lyap,
                max_bound=200.0,
            )
        else:
            return None

        if v.canonical_hash and v.canonical_hash in self.heldout:
            return 0.0, "heldout-collision"
        return float(v.reward), (v.failure_code or "ok")

    def _score_cftl_micro(self, completion: str, rec: dict[str, Any]) -> tuple[float, str]:
        """Mechanical verifier for open-ended .cftl micro idiom prompts (F-13)."""
        ext = extract_program(completion, expected_lang="cftl")
        if not ext.ok:
            if ext.refusal_code in ("empty-output", "unclosed-think"):
                return 0.0, ext.refusal_code
            return 0.05, ext.refusal_code or "no-code-found"

        chk, graph = verify_cftl(self.auth, ext.source, compile_steps=3, do_compile=True)
        if not (chk.parse_ok and chk.canonical_roundtrip_ok and graph is not None):
            return 0.10, chk.refusal_code or "parse-error"
        if chk.graph_sha256 in self.heldout:
            return 0.0, "heldout-collision"
        if not chk.compile_ok:
            return 0.25, chk.refusal_code or "compile-error"

        req = _CFTL_MICRO_REQS.get(str(rec.get("template") or ""))
        if req is not None:
            ok, fcode, _fdetail = check_cftl_requirements(ext.source, chk, req)
            if not ok:
                return 0.45, fcode or "micro-idiom-missing"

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
        run = run_cftl(self.auth, graph, probe_states, steps=self.cftl_steps, tangents_exact=probe_tan)
        if not (run.ok and run.all_finite):
            return 0.50, run.error_code or "non-finite"
        return 1.0, "ok"

    def _score_cfta_micro(self, completion: str, rec: dict[str, Any]) -> tuple[float, str]:
        """Mechanical verifier for open-ended .cfta micro idiom prompts (F-13)."""
        ext = extract_program(completion, expected_lang="cfta")
        if not ext.ok:
            if ext.refusal_code in ("empty-output", "unclosed-think"):
                return 0.0, ext.refusal_code
            return 0.05, ext.refusal_code or "no-code-found"

        chk, prog = verify_cfta(self.auth, ext.source)
        if not (chk.assemble_ok and chk.disasm_roundtrip_ok and chk.loader_ok and prog is not None):
            return 0.10, chk.refusal_code or "assemble-error"
        if chk.image_sha256 in self.heldout or chk.structure_sha256 in self.heldout:
            return 0.0, "heldout-collision"

        req = _CFTA_MICRO_REQS.get(str(rec.get("template") or ""))
        if req is not None:
            ok, fcode, _fdetail = check_cfta_requirements(self.auth, ext.source, chk, req)
            if not ok:
                return 0.45, fcode or "micro-idiom-missing"

        a_in = [Fraction(1, 2), Fraction(3, 2), Fraction(5, 4), Fraction(2)]
        b_in = [Fraction(1, 4), Fraction(1), Fraction(3, 4), Fraction(3, 2)]
        c_in = [Fraction(1, 8), Fraction(1, 2), Fraction(1), Fraction(5, 4)]
        run = run_cfta(self.auth, prog, a_in, b_in, c_in)
        if not (run.ok and run.all_deposits_finite):
            return 0.50, run.error_code or "did-not-halt"
        for fl in ("invalid", "divzero", "overflow"):
            if fl in run.flag_names:
                return 0.55, f"forbidden-flag-{fl}"
        return 1.0, "ok"

    def score_cftl(self, completion: str, rec: dict[str, Any]) -> tuple[float, str]:
        if rec.get("family") == "explore":
            v = score_cftl_explore(self.auth, completion, known_hashes=self.heldout, steps=self.cftl_steps)
            return float(v.reward), (v.failure_code or "ok")
        if rec.get("family") == "micro":
            return self._score_cftl_micro(completion, rec)
        if rec.get("family") == "goal":
            goal_res = self._score_cftl_goal(completion, rec)
            if goal_res is not None:
                return goal_res

        ext = extract_program(completion, expected_lang="cftl")
        if not ext.ok:
            if ext.refusal_code in ("empty-output", "unclosed-think"):
                return 0.0, ext.refusal_code
            return 0.05, ext.refusal_code or "no-code-found"

        chk, graph = verify_cftl(self.auth, ext.source, compile_steps=5, do_compile=True)
        if not (chk.parse_ok and chk.canonical_roundtrip_ok and graph is not None):
            return 0.10, chk.refusal_code or "parse-error"
        if chk.graph_sha256 in self.heldout:
            return 0.0, "heldout-collision"
        if not chk.compile_ok:
            return 0.25, chk.refusal_code or "compile-error"

        ref = self._get_cftl_ref(rec)
        if (
            chk.fmt != ref.fmt
            or chk.rounding != ref.rounding
            or chk.integrator != ref.integrator
            or chk.n_state != ref.n_state
            or chk.n_tangents != ref.n_tangents
        ):
            return 0.40, "metadata-mismatch"

        run = run_cftl(self.auth, graph, ref.probe_states, steps=ref.steps, tangents_exact=ref.probe_tangents)
        if not (run.ok and run.all_finite):
            return 0.50, run.error_code or "non-finite"

        with mpmath.workdps(80):
            for lane_got, lane_ref in zip(run.states_bits, ref.ref_finals_bits):
                if len(lane_got) != len(lane_ref):
                    return 0.60, "state-dim-mismatch"
                for g_bits, r_bits in zip(lane_got, lane_ref):
                    if g_bits == r_bits:
                        continue
                    g = decode_to_mpf(self.auth, ref.fmt, g_bits)
                    r = decode_to_mpf(self.auth, ref.fmt, r_bits)
                    if not _close_enough(g, r, rel_tol=ref.rel_tol, abs_tol=ref.rel_tol):
                        return 0.60, "trajectory-mismatch"

        return 1.0, "ok"

    def score_cfta(self, completion: str, rec: dict[str, Any]) -> tuple[float, str]:
        if rec.get("family") == "explore":
            v = score_cfta_explore(self.auth, completion, known_hashes=self.heldout)
            return float(v.reward), (v.failure_code or "ok")
        if rec.get("family") == "micro":
            return self._score_cfta_micro(completion, rec)

        ext = extract_program(completion, expected_lang="cfta")
        if not ext.ok:
            if ext.refusal_code in ("empty-output", "unclosed-think"):
                return 0.0, ext.refusal_code
            return 0.05, ext.refusal_code or "no-code-found"

        chk, prog = verify_cfta(self.auth, ext.source)
        if not (chk.assemble_ok and chk.disasm_roundtrip_ok and chk.loader_ok and prog is not None):
            return 0.10, chk.refusal_code or "assemble-error"
        if chk.image_sha256 in self.heldout or chk.structure_sha256 in self.heldout:
            return 0.0, "heldout-collision"

        ref = self._get_cfta_ref(rec)
        if chk.fmt != ref.fmt or chk.max_deposits != ref.max_deposits:
            return 0.40, "metadata-mismatch"

        run = run_cfta(self.auth, prog, ref.a_inputs, ref.b_inputs, ref.c_inputs)
        if not (run.ok and run.all_deposits_finite):
            return 0.50, run.error_code or "did-not-halt"
        for fl in ref.forbidden_flags:
            if fl in run.flag_names:
                return 0.55, f"forbidden-flag-{fl}"

        with mpmath.workdps(80):
            for lane_got, lane_ref in zip(run.deposits_bits, ref.ref_deposits_bits):
                if len(lane_got) != len(lane_ref):
                    return 0.65, "deposit-count-mismatch"
                for g_bits, r_bits in zip(lane_got, lane_ref):
                    if g_bits == r_bits:
                        continue
                    g = decode_to_mpf(self.auth, ref.fmt, g_bits)
                    r = decode_to_mpf(self.auth, ref.fmt, r_bits)
                    if not _close_enough(g, r, rel_tol=ref.rel_tol, abs_tol=ref.rel_tol):
                        return 0.65, "deposit-mismatch"

        if chk.insn_count is not None and chk.insn_count > ref.max_insns:
            return 0.90, "insn-budget-exceeded"
        return 1.0, "ok"

    def score(self, completion: str, rec: dict[str, Any]) -> tuple[float, str]:
        lang = rec.get("language")
        if lang == "cftl":
            base_r, code = self.score_cftl(completion, rec)
        elif lang == "cfta":
            base_r, code = self.score_cfta(completion, rec)
        else:
            raise ValueError(f"unsupported language for GRPO reward: {lang!r}")
        return _apply_concise_bonus(base_r, completion, concise_bonus=self.concise_bonus), code


def score_grpo_completion(
    auth: Authority,
    completion: str,
    rec: dict[str, Any],
    heldout_hashes: frozenset[str] | None = None,
    *,
    concise_bonus: float = 0.0,
) -> tuple[float, str]:
    """One-shot helper for unit tests and inspection."""
    return GrpoRewardScorer(auth, heldout_hashes=heldout_hashes, concise_bonus=concise_bonus).score(completion, rec)


def _extract_completion_text(comp: Any) -> str:
    if isinstance(comp, str):
        return comp
    if isinstance(comp, list) and comp:
        last = comp[-1]
        if isinstance(last, dict):
            return str(last.get("content", ""))
    if isinstance(comp, dict):
        return str(comp.get("content", ""))
    return str(comp)


def make_trl_reward_fn(
    auth: Authority,
    records_by_id: dict[str, dict[str, Any]],
    heldout_hashes: frozenset[str] | None = None,
    *,
    concise_bonus: float = 0.0,
) -> Callable[..., list[float]]:
    """Build a TRL `GRPOTrainer`-compatible reward function."""
    scorer = GrpoRewardScorer(auth, heldout_hashes=heldout_hashes, concise_bonus=concise_bonus)

    def cft_verifier_reward(prompts: list[Any], completions: list[Any], **kwargs: Any) -> list[float]:
        task_ids = kwargs.get("task_id")
        if task_ids is None:
            raise RuntimeError("grpo-missing-task-id: dataset must include 'task_id' column for reward lookup")
        rewards: list[float] = []
        for tid, comp in zip(task_ids, completions):
            rec = records_by_id[str(tid)]
            text = _extract_completion_text(comp)
            r, _code = scorer.score(text, rec)
            rewards.append(float(r))
        return rewards

    cft_verifier_reward.__name__ = "cft_verifier_reward"
    return cft_verifier_reward
