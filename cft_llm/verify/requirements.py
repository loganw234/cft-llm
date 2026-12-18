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

    # Exact CFG over decoded instructions (Round 3 F-05):
    # - `halt` terminates execution (no successors)
    # - `repeat 0` skips body to `endrep + 1`
    # - `repeat 1` enters body once; `endrep` falls through with NO back-edge
    # - `repeat N >= 2` enters body; `endrep` branches to `lo + 1` AND exits to `hi + 1`
    loop_by_lo: dict[int, int] = {lo: hi for lo, hi in loop_ranges}
    loop_by_hi: dict[int, int] = {hi: lo for lo, hi in loop_ranges}

    succs: list[list[int]] = [[] for _ in range(n)]
    for k, item in enumerate(decoded):
        m = item["mnemonic"]
        if m == "halt":
            succs[k] = []
        elif m == "repeat" and k in loop_by_lo:
            hi = loop_by_lo[k]
            trip = int(item["d"]["imm"])
            if trip <= 0:
                if hi + 1 < n:
                    succs[k] = [hi + 1]
            else:
                if k + 1 < n:
                    succs[k] = [k + 1]
        elif m == "endrep" and k in loop_by_hi:
            lo = loop_by_hi[k]
            trip = int(decoded[lo]["d"]["imm"])
            outs: list[int] = []
            if trip >= 2 and lo + 1 < n:
                outs.append(lo + 1)
            if k + 1 < n:
                outs.append(k + 1)
            succs[k] = outs
        else:
            if k + 1 < n:
                succs[k] = [k + 1]

    # Forward reachability from entry PC 0 (unreachable instructions after `halt` or
    # inside `repeat 0` can never contribute to outputs).
    reachable = [False] * n
    if n > 0:
        stack_r = [0]
        reachable[0] = True
        while stack_r:
            cur = stack_r.pop()
            for nxt in succs[cur]:
                if not reachable[nxt]:
                    reachable[nxt] = True
                    stack_r.append(nxt)

    # Forward fixed-point pass computing whether the active lane mask can be restricted
    # at entry to instruction k (predicated by an active `setact` not yet cleared by
    # `actall`, propagated strictly along reachable CFG edges including back-edges).
    # Fixes Round 2 F-02 (`setact r0; actall` no longer suppresses downstream kills).
    is_predicated = [False] * n
    pred_changed = True
    while pred_changed:
        pred_changed = False
        for k in range(n):
            if not reachable[k]:
                continue
            m = decoded[k]["mnemonic"]
            if m == "setact":
                out_pred = True
            elif m == "actall":
                out_pred = False
            else:
                out_pred = is_predicated[k]
            if out_pred:
                for nxt in succs[k]:
                    if not is_predicated[nxt]:
                        is_predicated[nxt] = True
                        pred_changed = True

    # Exact backward live-variable fixed-point over registers + per-slot direct
    # scratch tokens + indirect scratch/mask tokens (Round 3 F-05 & Round 4 F-01):
    # - Register tokens: non-negative integers `0..N`
    # - Indirect scratch token: `SCRATCH_TOK = -1` (used only by live `ldx`)
    # - Active lane mask token: `ACT_TOK = -2`
    # - Direct scratch slot `s` token: `-(100 + s)` (used by live `ldl`, killed by
    #   unpredicated `stl` to the same slot `s`), defeating unread-`stl` and
    #   overwritten-`stl` dead-opcode aliasing without sacrificing soundness when
    #   combined with live indirect `stx`/`ldx`.
    SCRATCH_TOK = -1
    ACT_TOK = -2

    def _slot_tok(idx: int) -> int:
        return -(100 + int(decoded[idx]["d"]["imm"]))

    live_in: list[set[int]] = [set() for _ in range(n)]
    live_out: list[set[int]] = [set() for _ in range(n)]
    live_insns: set[int] = set()

    changed = True
    while changed:
        changed = False
        for k in range(n - 1, -1, -1):
            if not reachable[k]:
                continue
            out_set: set[int] = set()
            for nxt in succs[k]:
                out_set.update(live_in[nxt])
            if out_set != live_out[k]:
                live_out[k] = out_set
                changed = True

            m = decoded[k]["mnemonic"]
            k_is_live = False
            if m == "deposit":
                k_is_live = True
            elif m == "setact":
                k_is_live = ACT_TOK in out_set
            elif m == "stl":
                stok = _slot_tok(k)
                k_is_live = (stok in out_set) or (SCRATCH_TOK in out_set)
            elif m == "stx":
                k_is_live = (
                    (SCRATCH_TOK in out_set)
                    or any(tok <= -100 for tok in out_set)
                    or bool(writes_regs[k] & out_set)
                )
            elif writes_regs[k]:
                k_is_live = bool(writes_regs[k] & out_set)

            if k_is_live and k not in live_insns:
                live_insns.add(k)
                changed = True

            if m == "actall":
                new_in = out_set - {ACT_TOK}
            elif m == "setact":
                if k_is_live:
                    killed = {ACT_TOK} if not is_predicated[k] else set()
                    new_in = (out_set - killed) | reads_regs[k]
                    if is_predicated[k]:
                        new_in.add(ACT_TOK)
                else:
                    new_in = set(out_set)
            elif k_is_live:
                killed = set(writes_regs[k]) if not is_predicated[k] else set()
                if m == "stl" and not is_predicated[k]:
                    killed.add(_slot_tok(k))
                uses = set(reads_regs[k])
                if m == "ldl":
                    uses.add(_slot_tok(k))
                elif m == "ldx":
                    uses.add(SCRATCH_TOK)
                if is_predicated[k] and m not in ("repeat", "endrep", "halt", "quiet", "endquiet"):
                    uses.add(ACT_TOK)
                new_in = (out_set - killed) | uses
            else:
                new_in = set(out_set)

            if new_in != live_in[k]:
                live_in[k] = new_in
                changed = True

    # Enclosing repeat/endrep are live iff reachable, trip count >= 2 (real loop
    # iteration with a CFG back-edge; `repeat 1` is straight-line code), and their
    # body contains at least one live instruction (Round 4 F-01).
    for lo, hi in loop_ranges:
        if reachable[lo] and int(decoded[lo]["d"]["imm"]) >= 2:
            if any(k in live_insns for k in range(lo + 1, hi)):
                live_insns.add(lo)
                live_insns.add(hi)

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
            # Require an actual reachable live loop (`lo in live_indices` implies
            # reachable, trip count >= 2, and a live body; Round 4 F-01).
            if lo not in live_indices:
                continue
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
