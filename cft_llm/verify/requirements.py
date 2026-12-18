"""Authority-backed structural and live-opcode requirement checkers for benchmark_v2.1.

Addresses Round 1 audit finding F-02:
- Enforces explicit prompt requirements (format, rounding, integrator, state count,
  tangent declaration, cyclic array, let declarations, deposit count, and required
  opcodes/control structures) using ONLY pinned cft-fp256 authority AST/graph metadata
  and decoded bytecode.
- Uses a backward data-flow slice on decoded .cfta instructions so dead/unused opcodes
  inserted solely to satisfy a presence check are rejected (`requirement-not-met`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..authority import Authority
from .cfta import CftaCheckResult
from .cftl import CftlCheckResult

TRANSCENDENTAL_CFTL_OPS: frozenset[str] = frozenset(
    {
        "sin",
        "cos",
        "tan",
        "atan",
        "asin",
        "acos",
        "atan2",
        "exp",
        "expm1",
        "exp2",
        "log",
        "log1p",
        "log2",
        "pow",
        "powr",
        "pown",
        "rootn",
        "compound",
    }
)


@dataclass(frozen=True)
class CftlRequirements:
    expected_fmt: str | None = None
    allowed_fmts: tuple[str, ...] | None = None
    expected_rounding: str | None = None
    allowed_roundings: tuple[str, ...] | None = None
    allowed_integrators: tuple[str, ...] | None = None
    min_states: int | None = None
    max_states: int | None = None
    require_tangent: bool = False
    require_cyclic_array: bool = False
    require_let: bool = False
    required_any_ops: tuple[frozenset[str], ...] = ()


@dataclass(frozen=True)
class CftaRequirements:
    expected_fmt: str | None = None
    expected_deposits: int | None = None
    required_live_op_groups: tuple[frozenset[str], ...] = ()
    require_scratch_in_loop: bool = False


def _cftl_has_cyclic_state(source_text: str) -> bool:
    for line in source_text.splitlines():
        code = line.split(";", 1)[0].strip()
        if code.startswith("state ") and "cyclic" in code.split():
            return True
    return False


def _cftl_has_let(source_text: str) -> bool:
    for line in source_text.splitlines():
        code = line.split(";", 1)[0].strip()
        if code.startswith("let "):
            return True
    return False


def check_cftl_requirements(
    source_text: str,
    chk: CftlCheckResult,
    req: CftlRequirements,
) -> tuple[bool, str | None, str | None]:
    """Validate explicit .cftl prompt requirements against authority-verified metadata."""
    if req.expected_fmt is not None and chk.fmt != req.expected_fmt:
        return False, "requirement-format-mismatch", f"got format {chk.fmt}, expected {req.expected_fmt}"
    if req.allowed_fmts is not None and chk.fmt not in req.allowed_fmts:
        return False, "requirement-format-mismatch", f"got format {chk.fmt}, expected one of {req.allowed_fmts}"
    if req.expected_rounding is not None and chk.rounding != req.expected_rounding:
        return False, "requirement-rounding-mismatch", f"got round {chk.rounding}, expected {req.expected_rounding}"
    if req.allowed_roundings is not None and chk.rounding not in req.allowed_roundings:
        return (
            False,
            "requirement-rounding-mismatch",
            f"got round {chk.rounding}, expected one of {req.allowed_roundings}",
        )
    if req.allowed_integrators is not None and chk.integrator not in req.allowed_integrators:
        return (
            False,
            "requirement-integrator-mismatch",
            f"got integrator {chk.integrator}, expected one of {req.allowed_integrators}",
        )
    if req.min_states is not None and chk.n_state < req.min_states:
        return False, "requirement-state-count", f"n_state={chk.n_state} < min_states={req.min_states}"
    if req.max_states is not None and chk.n_state > req.max_states:
        return False, "requirement-state-count", f"n_state={chk.n_state} > max_states={req.max_states}"
    if req.require_tangent and chk.n_tangents < 1:
        return False, "requirement-missing-tangent", "prompt requires an explicit `tangent` declaration"
    if req.require_cyclic_array:
        # CFTL canonical text preserves `cyclic` array declarations in `state` lines;
        # checking both source_text and canonical_text avoids comment/formatting false hits.
        text_to_check = chk.canonical_text or source_text
        if not _cftl_has_cyclic_state(text_to_check) and not _cftl_has_cyclic_state(source_text):
            return False, "requirement-missing-cyclic", "prompt requires a `cyclic` state array declaration"
    if req.require_let and not _cftl_has_let(source_text):
        # CFTL Tier-0 parse refuses any unused `let`, so any `let` in a valid program is live.
        return False, "requirement-missing-let", "prompt requires at least one `let` subexpression"

    present_ops = set(chk.step_op_counts.keys())
    for grp in req.required_any_ops:
        if not (present_ops & grp):
            return (
                False,
                "requirement-missing-op",
                f"step graph uses none of required op group {sorted(grp)} (present: {sorted(present_ops)})",
            )
    return True, None, None


def _decode_cfta_insns(auth: Authority, img: Any) -> list[dict[str, Any]]:
    """Decode every instruction word in an assembled CFTA image via pinned auth.asm."""
    out: list[dict[str, Any]] = []
    for idx, word in enumerate(img.insns):
        d = auth.asm.decode(word)
        if d["ctrl"]:
            mnemonic = auth.asm.CTRL_NAMES[d["op"]]
        else:
            mnemonic = auth.asm.OP_NAMES[d["op"]]
        out.append({"idx": idx, "mnemonic": mnemonic, "d": d})
    return out


def _compute_cfta_loop_ranges(decoded: list[dict[str, Any]]) -> list[tuple[int, int]]:
    """Return list of (repeat_idx, endrep_idx) pairs for all repeat loops."""
    stack: list[int] = []
    ranges: list[tuple[int, int]] = []
    for item in decoded:
        m = item["mnemonic"]
        if m == "repeat":
            stack.append(item["idx"])
        elif m == "endrep" and stack:
            start = stack.pop()
            ranges.append((start, item["idx"]))
    return ranges


def analyze_cfta_live_opcodes(auth: Authority, img: Any) -> tuple[set[str], set[int], list[tuple[int, int]]]:
    """Compute the exact backward dependency slice feeding `deposit` outputs.

    Returns (live_mnemonics, live_insn_indices, loop_ranges).
    Performs a fixed-point backward register + scratch-memory data-flow analysis
    across loop bodies so instructions contributing to any deposited value (and
    enclosing loops / lane predicates / scratch stores read by live loads) are
    marked live, while dead dummy instructions are excluded.
    """
    decoded = _decode_cfta_insns(auth, img)
    loop_ranges = _compute_cfta_loop_ranges(decoded)
    n = len(decoded)

    # Extract written/read registers and scratch interaction for each instruction
    reads_regs: list[set[int]] = []
    writes_regs: list[set[int]] = []
    writes_scratch: list[bool] = []
    reads_scratch: list[bool] = []

    for item in decoded:
        d = item["d"]
        m = item["mnemonic"]
        rset: set[int] = set()
        wset: set[int] = set()
        ws = False
        rs = False
        if not d["ctrl"]:
            wset.add(int(d["rd"]))
            for reg_idx, is_const in auth.asm.sources(d):
                if not is_const:
                    rset.add(int(reg_idx))
        else:
            if m in ("deposit", "setact", "raise"):
                rset.add(int(d["ra"]))
            elif m == "stl":
                rset.add(int(d["ra"]))
                ws = True
            elif m == "ldl":
                wset.add(int(d["rd"]))
                rs = True
            elif m == "stx":
                rset.add(int(d["ra"]))
                rset.add(int(d["rb"]))
                if int(d["imm"]) != 0:
                    wset.add(int(d["rb"]))
                ws = True
            elif m == "ldx":
                wset.add(int(d["rd"]))
                rset.add(int(d["rb"]))
                if int(d["imm"]) != 0:
                    wset.add(int(d["rb"]))
                rs = True
            elif m in ("augadd", "augerr"):
                wset.add(int(d["rd"]))
                if not d["ka"]:
                    rset.add(int(d["ra"]))
                if not d["kb"]:
                    rset.add(int(d["rb"]))
        reads_regs.append(rset)
        writes_regs.append(wset)
        writes_scratch.append(ws)
        reads_scratch.append(rs)

    # Fixed-point backward liveness over straight-line + loop back-edges:
    # A register needed at instruction i can be produced by any earlier instruction j < i,
    # OR by any instruction j inside an enclosing loop containing both i and j.
    in_same_loop_body = [set() for _ in range(n)]
    for lo, hi in loop_ranges:
        body = range(lo + 1, hi)
        for i in body:
            in_same_loop_body[i].update(body)

    live_insns: set[int] = set()
    needed_regs: dict[int, set[int]] = {i: set() for i in range(n)}
    scratch_needed = False

    # Seed liveness with all `deposit` instructions (and `setact` if any deposit follows or shares a loop)
    for item in decoded:
        i = item["idx"]
        if item["mnemonic"] == "deposit":
            live_insns.add(i)
            needed_regs[i].update(reads_regs[i])

    # Forward fixed-point pass computing whether active lane mask can be restricted
    # (predicated by an active `setact` not yet cleared by `actall`, including across
    # repeat loop back-edges when a loop body ends predicated). Fixes Round 2 F-02:
    # `setact r0; actall` no longer suppresses downstream register kills.
    is_predicated = [False] * n
    pred_in = [False] * n
    for _ in range(len(loop_ranges) + 2):
        cur = False
        for k in range(n):
            if pred_in[k]:
                cur = True
            is_predicated[k] = cur
            m = decoded[k]["mnemonic"]
            if m == "setact":
                cur = True
            elif m == "actall":
                cur = False
        for lo, hi in loop_ranges:
            if hi > lo + 1:
                m_last = decoded[hi - 1]["mnemonic"]
                end_pred = (
                    True
                    if m_last == "setact"
                    else (False if m_last == "actall" else is_predicated[hi - 1])
                )
                if end_pred and not pred_in[lo + 1]:
                    pred_in[lo + 1] = True

    changed = True
    while changed:
        changed = False
        # Propagate setact liveness iff it guards at least one live instruction before actall
        # (including loop-wrapped instructions ONLY when no actall precedes the loop end).
        for i in range(n):
            m = decoded[i]["mnemonic"]
            if m == "setact":
                guards_live = False
                cleared_before_end = False
                for j in range(i + 1, n):
                    if decoded[j]["mnemonic"] == "actall":
                        cleared_before_end = True
                        break
                    if j in live_insns:
                        guards_live = True
                        break
                if not guards_live and not cleared_before_end:
                    # Only propagate backward around an enclosing loop if the setact stays active
                    # past the loop's endrep (not cleared by an actall inside the loop).
                    for lo, hi in loop_ranges:
                        if lo < i < hi:
                            if not any(decoded[k]["mnemonic"] == "actall" for k in range(i + 1, hi)):
                                for j in range(lo + 1, i):
                                    if decoded[j]["mnemonic"] == "actall":
                                        break
                                    if j in live_insns:
                                        guards_live = True
                                        break
                            if guards_live:
                                break
                if guards_live and i not in live_insns:
                    live_insns.add(i)
                    needed_regs[i].update(reads_regs[i])
                    changed = True

        # Enclosing repeat/endrep are live iff their body contains at least one live instruction
        for lo, hi in loop_ranges:
            if any(k in live_insns for k in range(lo + 1, hi)):
                if lo not in live_insns:
                    live_insns.add(lo)
                    changed = True
                if hi not in live_insns:
                    live_insns.add(hi)
                    changed = True

        # Check if any live instruction reads scratch
        if not scratch_needed and any(reads_scratch[i] for i in live_insns):
            scratch_needed = True
            changed = True

        # If scratch is read by a live instruction, scratch stores feeding it are live
        if scratch_needed:
            for i in range(n):
                if writes_scratch[i] and i not in live_insns:
                    live_insns.add(i)
                    needed_regs[i].update(reads_regs[i])
                    changed = True

        # Propagate register dependencies backward (straight-line and loop-carried)
        for i in list(live_insns):
            if not needed_regs[i]:
                continue
            # Scan backward for reaching definitions; inside a loop, also allow loop-carried defs
            for reg in list(needed_regs[i]):
                # 1. Straight-line nearest definitions walking backward (stopping at unconditional overwrite outside loops)
                for j in range(i - 1, -1, -1):
                    if reg in writes_regs[j]:
                        if j not in live_insns:
                            live_insns.add(j)
                            needed_regs[j].update(reads_regs[j])
                            changed = True
                        # If j is outside all loops containing i AND not predicated by an active setact,
                        # j unconditionally overwrites `reg` and kills all earlier definitions.
                        if j not in in_same_loop_body[i] and not is_predicated[j]:
                            break
                # 2. Loop-carried definitions inside any shared loop body
                for j in in_same_loop_body[i]:
                    if j >= i and reg in writes_regs[j]:
                        if j not in live_insns:
                            live_insns.add(j)
                            needed_regs[j].update(reads_regs[j])
                            changed = True

    live_mnemonics = {decoded[i]["mnemonic"] for i in live_insns}
    return live_mnemonics, live_insns, loop_ranges


def check_cfta_requirements(
    auth: Authority,
    source_text: str,
    chk: CftaCheckResult,
    req: CftaRequirements,
) -> tuple[bool, str | None, str | None]:
    """Validate explicit .cfta prompt requirements using authority disassembly + live slicing."""
    if req.expected_fmt is not None and chk.fmt != req.expected_fmt:
        return False, "requirement-format-mismatch", f"got .format {chk.fmt}, expected {req.expected_fmt}"
    if req.expected_deposits is not None and chk.max_deposits != req.expected_deposits:
        return (
            False,
            "requirement-deposit-mismatch",
            f"got .deposits {chk.max_deposits}, expected {req.expected_deposits}",
        )

    if not req.required_live_op_groups and not req.require_scratch_in_loop:
        return True, None, None

    img = auth.asm.assemble_image(source_text, "<req_check.cfta>")
    live_ops, live_indices, loop_ranges = analyze_cfta_live_opcodes(auth, img)

    for grp in req.required_live_op_groups:
        if not (live_ops & grp):
            return (
                False,
                "requirement-missing-live-op",
                f"live output slice uses none of required opcode group {sorted(grp)} "
                f"(live ops: {sorted(live_ops)})",
            )

    if req.require_scratch_in_loop:
        decoded = _decode_cfta_insns(auth, img)
        scratch_ops = {"stl", "ldl", "stx", "ldx"}
        found = False
        for lo, hi in loop_ranges:
            for k in range(lo + 1, hi):
                if k in live_indices and decoded[k]["mnemonic"] in scratch_ops:
                    found = True
                    break
            if found:
                break
        if not found:
            return (
                False,
                "requirement-scratch-outside-loop",
                "prompt requires live scratch memory access (`stl`/`ldl`/`stx`/`ldx`) inside a `repeat` loop",
            )

    return True, None, None
