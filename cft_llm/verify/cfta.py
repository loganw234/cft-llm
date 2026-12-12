"""Mechanical verifier for .cfta sequencer assembly backed by cft_golden.asm and seq."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from ..authority import Authority
from .encoding import decode_to_mpf, encode_exact, flag_names, is_finite


@dataclass(frozen=True)
class CftaCheckResult:
    """Structured Tier 0 + Tier 1 verification result for a .cfta source."""

    assemble_ok: bool
    disasm_roundtrip_ok: bool = False
    loader_ok: bool = False
    refusal_stage: str | None = None
    refusal_code: str | None = None
    refusal_message: str | None = None

    fmt: str | None = None
    insn_count: int | None = None
    const_count: int | None = None
    max_deposits: int | None = None
    scratch_depth: int | None = None
    scratch_in: int = 0
    scratch_out: int = 0
    bank_external: bool = False
    features: tuple[str, ...] = ()
    image_sha256: str | None = None
    structure_sha256: str | None = None
    disassembled_text: str | None = None


@dataclass(frozen=True)
class CftaRunResult:
    """Structured Tier 2 execution result for an assembled .cfta program."""

    ok: bool
    fmt: str
    n_lanes: int
    deposits_bits: tuple[tuple[int, ...], ...] = ()
    deposit_counts: tuple[int, ...] = ()
    scratch_out_bits: tuple[tuple[int, ...], ...] = ()
    flags: int = 0
    flag_names: tuple[str, ...] = ()
    status: int = 0
    executed_insns: int = 0
    all_deposits_finite: bool = False
    error_code: str | None = None
    error_message: str | None = None


def _structure_hash(auth: Authority, img: Any) -> str:
    """Hash normalized instruction stream (opcodes, ctrl codes, rounding, register/const pattern).

    Independent of comments, aliases, whitespace, and constant values; used for
    structural deduplication and novelty checks.
    """
    parts: list[str] = [f"fmt={img.fmt.name}", f"dep={img.max_deposits}", f"flags={img.flags}"]
    for word in img.insns:
        d = auth.asm.decode(word)
        if d["ctrl"]:
            parts.append(f"C:{d['op']}:{d['rd']}:{d['ra']}:{d['rb']}:{d['imm']}")
        else:
            srcs = auth.asm.sources(d)
            src_sig = ",".join(f"{'K' if is_k else 'R'}{idx}" for idx, is_k in srcs)
            parts.append(f"A:{d['op']}:{d['rnd']}:R{d['rd']}:{src_sig}")
    return hashlib.sha256("\n".join(parts).encode("ascii")).hexdigest()


def verify_cfta(
    auth: Authority,
    source_text: str | bytes,
    *,
    source_name: str = "<candidate.cfta>",
) -> tuple[CftaCheckResult, Any | None]:
    """Run Tier 0 (assemble + disassemble round-trip) and Tier 1 (seq loader validation).

    Returns (CftaCheckResult, seq.Program | None).
    """
    AsmError = auth.asm.AsmError
    ProgramError = auth.seq.ProgramError

    try:
        img = auth.asm.assemble_image(source_text, source_name)
    except AsmError as exc:
        return (
            CftaCheckResult(
                assemble_ok=False,
                refusal_stage="assemble",
                refusal_code="asm-error",
                refusal_message=str(exc),
            ),
            None,
        )

    img_bytes = img.to_bytes()
    img_sha = hashlib.sha256(img_bytes).hexdigest()
    struct_sha = _structure_hash(auth, img)

    # Disassemble round-trip attestation (HonestFramework §6).
    disasm = auth.asm.disassemble(img)
    re_bytes = auth.asm.assemble(disasm, "<disasm.cfta>")
    if re_bytes != img_bytes:
        return (
            CftaCheckResult(
                assemble_ok=True,
                disasm_roundtrip_ok=False,
                refusal_stage="disasm-roundtrip",
                refusal_code="disasm-roundtrip-mismatch",
                refusal_message="re-assembling disassemble(img) changed image bytes",
                fmt=img.fmt.name,
                insn_count=len(img.insns),
                const_count=img.n_consts,
                max_deposits=img.max_deposits,
                image_sha256=img_sha,
                structure_sha256=struct_sha,
            ),
            None,
        )

    try:
        prog = auth.seq.Program.from_bytes(img_bytes, scratch_depth=img.scratch_depth)
    except ProgramError as exc:
        return (
            CftaCheckResult(
                assemble_ok=True,
                disasm_roundtrip_ok=True,
                loader_ok=False,
                refusal_stage="loader",
                refusal_code="program-error",
                refusal_message=str(exc),
                fmt=img.fmt.name,
                insn_count=len(img.insns),
                const_count=img.n_consts,
                max_deposits=img.max_deposits,
                scratch_depth=img.scratch_depth,
                image_sha256=img_sha,
                structure_sha256=struct_sha,
                disassembled_text=disasm,
            ),
            None,
        )

    return (
        CftaCheckResult(
            assemble_ok=True,
            disasm_roundtrip_ok=True,
            loader_ok=True,
            fmt=img.fmt.name,
            insn_count=len(img.insns),
            const_count=img.n_consts,
            max_deposits=img.max_deposits,
            scratch_depth=img.scratch_depth,
            scratch_in=img.n_scratch_in if img.scratch_io_declared else 0,
            scratch_out=img.n_scratch_out if img.scratch_io_declared else 0,
            bank_external=bool(img.bank_external),
            features=tuple(img.features()),
            image_sha256=img_sha,
            structure_sha256=struct_sha,
            disassembled_text=disasm,
        ),
        prog,
    )


def run_cfta(
    auth: Authority,
    prog: Any,
    a_exact: list[int | Fraction | str],
    b_exact: list[int | Fraction | str] | None = None,
    c_exact: list[int | Fraction | str] | None = None,
    *,
    raw_inputs: bool = False,
    bank_exact: list[int | Fraction | str] | None = None,
    scratch_in_exact: list[int | Fraction | str] | None = None,
    scratch_depth: int | None = None,
    insn_budget: int = 200_000,
) -> CftaRunResult:
    """Execute a validated seq.Program via cft_golden.seq.run with an explicit instruction budget."""
    fmt_name = prog.fmt.name
    n = len(a_exact)

    def _enc(vals: list[Any]) -> list[int]:
        if raw_inputs:
            return [int(v) for v in vals]
        return [encode_exact(auth, fmt_name, v, "rne") for v in vals]

    a_bits = _enc(a_exact)
    b_bits = _enc(b_exact) if b_exact is not None else [0] * n
    c_bits = _enc(c_exact) if c_exact is not None else [0] * n
    bank_bits = _enc(bank_exact) if bank_exact is not None else None
    sin_bits = _enc(scratch_in_exact) if scratch_in_exact is not None else None

    depth = scratch_depth if scratch_depth is not None else auth.seq.SCRATCH_D
    try:
        res = auth.seq.run(
            prog,
            a_bits,
            b_bits,
            c=c_bits,
            bank=bank_bits,
            scratch_in=sin_bits,
            scratch_depth=depth,
            insn_budget=insn_budget,
        )
    except RuntimeError as exc:
        code = "insn-budget-exceeded" if "budget" in str(exc).lower() else "runtime-error"
        return CftaRunResult(
            ok=False,
            fmt=fmt_name,
            n_lanes=n,
            error_code=code,
            error_message=str(exc),
        )
    except Exception as exc:
        return CftaRunResult(
            ok=False,
            fmt=fmt_name,
            n_lanes=n,
            error_code=type(exc).__name__,
            error_message=str(exc),
        )

    max_d = prog.max_deposits
    deposits_per_lane = tuple(
        tuple(res.deposits[i * max_d : i * max_d + res.counts[i]])
        for i in range(n)
    )
    nsout = prog.n_scratch_out if prog.scratch_io else 0
    sout_per_lane = (
        tuple(tuple(res.scratch_out[i * nsout : (i + 1) * nsout]) for i in range(n))
        if nsout
        else ()
    )
    finite = all(
        is_finite(auth, fmt_name, b)
        for lane in deposits_per_lane
        for b in lane
    )

    return CftaRunResult(
        ok=True,
        fmt=fmt_name,
        n_lanes=n,
        deposits_bits=deposits_per_lane,
        deposit_counts=tuple(res.counts),
        scratch_out_bits=sout_per_lane,
        flags=res.flags,
        flag_names=tuple(flag_names(auth, res.flags)),
        status=res.status,
        executed_insns=res.insns_executed,
        all_deposits_finite=finite,
    )


def deposits_to_mpf(
    auth: Authority,
    fmt_name: str,
    deposits_bits: tuple[tuple[int, ...], ...],
    dps: int = 85,
) -> list[list[Any]]:
    return [[decode_to_mpf(auth, fmt_name, b, dps=dps) for b in lane] for lane in deposits_bits]
