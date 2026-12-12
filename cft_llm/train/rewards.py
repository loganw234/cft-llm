"""Exact mechanical GRPO reward function backed strictly by cft-fp256.

Every training prompt in `grpo.jsonl` carries its verified reference `code`
(plus optional `grpo_oracle` probe inputs). For `spec`/`goal` prompts, this
module executes the reference program once via `cft_golden` / `cftc` and caches
its ground-truth outputs, then scores candidate policy completions strictly on:
  1. Clean `<think>...</think>` termination (unclosed-think => 0.0)
  2. Zero held-out collision (matching `heldout_hashes.json` => 0.0)
  3. Authority parse / canonical round-trip / compilation / assembly
  4. Metadata & format / deposit-count agreement
  5. Exact behavioral equivalence against the reference execution on all probe
     lanes (or mechanical `explore` verifier for exploration prompts).

Never reimplements parsing, assembly, or FP arithmetic; `cft-fp256` is the sole
authority.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Callable

import mpmath

from ..authority import Authority
from ..benchmark import load_heldout_hashes
from ..verify import (
    extract_program,
    run_cfta,
    run_cftl,
    score_cfta_explore,
    score_cftl_explore,
    verify_cfta,
    verify_cftl,
)
from ..verify.encoding import decode_to_mpf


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


class GrpoRewardScorer:
    """Stateful verifier-backed GRPO reward scorer with reference-execution caching."""

    def __init__(
        self,
        auth: Authority,
        heldout_hashes: frozenset[str] | None = None,
        *,
        cftl_steps: int = 16,
    ) -> None:
        self.auth = auth
        self.heldout = heldout_hashes if heldout_hashes is not None else load_heldout_hashes()
        self.cftl_steps = cftl_steps
        self._cftl_cache: dict[str, _CftlRefCache] = {}
        self._cfta_cache: dict[str, _CftaRefCache] = {}

    def _get_cftl_ref(self, rec: dict[str, Any]) -> _CftlRefCache:
        key = str(rec.get("id") or rec["canonical_hash"])
        if key in self._cftl_cache:
            return self._cftl_cache[key]

        chk, graph = verify_cftl(self.auth, rec["code"], do_compile=False)
        if not (chk.parse_ok and graph is not None):
            raise RuntimeError(f"grpo-ref-invalid: reference .cftl {key} failed to parse: {chk.refusal_code}")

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
            raise RuntimeError(f"grpo-ref-invalid: reference .cftl {key} failed execution: {run.error_code}")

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
        key = str(rec.get("id") or rec["canonical_hash"])
        if key in self._cfta_cache:
            return self._cfta_cache[key]

        chk, prog = verify_cfta(self.auth, rec["code"])
        if not (chk.assemble_ok and chk.loader_ok and prog is not None):
            raise RuntimeError(f"grpo-ref-invalid: reference .cfta {key} failed to assemble: {chk.refusal_code}")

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

    def score_cftl(self, completion: str, rec: dict[str, Any]) -> tuple[float, str]:
        if rec.get("family") == "explore":
            v = score_cftl_explore(self.auth, completion, known_hashes=self.heldout, steps=self.cftl_steps)
            return float(v.reward), (v.failure_code or "ok")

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
            return self.score_cftl(completion, rec)
        if lang == "cfta":
            return self.score_cfta(completion, rec)
        raise ValueError(f"unsupported language for GRPO reward: {lang!r}")


def score_grpo_completion(
    auth: Authority,
    completion: str,
    rec: dict[str, Any],
    heldout_hashes: frozenset[str] | None = None,
) -> tuple[float, str]:
    """One-shot helper for unit tests and inspection."""
    return GrpoRewardScorer(auth, heldout_hashes=heldout_hashes).score(completion, rec)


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
) -> Callable[..., list[float]]:
    """Build a TRL `GRPOTrainer`-compatible reward function."""
    scorer = GrpoRewardScorer(auth, heldout_hashes=heldout_hashes)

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
