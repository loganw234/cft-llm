"""Mechanical verifier for .cftl programs backed by pinned cft_golden.lang and cftc."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

from ..authority import Authority
from .encoding import decode_to_mpf, encode_exact, flag_names, is_finite


@dataclass(frozen=True)
class CftlCheckResult:
    """Structured Tier 0 + Tier 1 verification result for a .cftl source."""

    parse_ok: bool
    canonical_roundtrip_ok: bool = False
    compile_ok: bool = False
    refusal_stage: str | None = None
    refusal_code: str | None = None
    refusal_line: int | None = None
    refusal_message: str | None = None

    # Metadata extracted from StepGraph (populated when parse_ok=True)
    system_name: str | None = None
    fmt: str | None = None
    rounding: str | None = None
    integrator: str | None = None
    h_exact: str | None = None
    n_state: int = 0
    state_layout: tuple[tuple[str, int | None], ...] = ()
    n_params: int = 0
    n_lane_params: int = 0
    n_tangents: int = 0
    step_op_counts: dict[str, int] = field(default_factory=dict)
    graph_sha256: str | None = None
    canonical_text: str | None = None

    # Compilation census (populated when compile_ok=True)
    compile_target: str | None = None
    insn_count: int | None = None
    scratch_slots: int | None = None
    bank_slots: int | None = None
    cycles_one_beat: int | None = None
    accepted_by: tuple[str, ...] = ()
    features: tuple[str, ...] = ()
    compiled_cfta: str | None = None


@dataclass(frozen=True)
class CftlRunResult:
    """Structured Tier 2 execution result for a checked .cftl StepGraph."""

    ok: bool
    steps: int
    fmt: str
    rounding: str
    states_bits: tuple[tuple[int, ...], ...] = ()
    states_at_bits: dict[int, tuple[tuple[int, ...], ...]] = field(default_factory=dict)
    tangents_bits: tuple[tuple[tuple[int, ...], ...], ...] | None = None
    tangents_at_bits: dict[int, tuple[tuple[tuple[int, ...], ...], ...]] = field(default_factory=dict)
    flags: int = 0
    flag_names: tuple[str, ...] = ()
    primal_flags: int = 0
    all_finite: bool = False
    error_code: str | None = None
    error_message: str | None = None


def verify_cftl(
    auth: Authority,
    source_text: str | bytes,
    *,
    compile_steps: int = 1,
    target: str = "sw",
    do_compile: bool = True,
    fmt_override: str | None = None,
    source_name: str = "<candidate.cftl>",
    keep_compiled_cfta: bool = False,
) -> tuple[CftlCheckResult, Any | None]:
    """Run Tier 0 (parse + canonical round-trip) and optional Tier 1 (cftc compile).

    Returns (CftlCheckResult, StepGraph | None). Never swallows unexpected errors
    silently: known language/compiler refusals carry their exact Refusal.name.
    """
    Refusal = auth.lang.Refusal
    try:
        system = auth.lang.compile_text(source_text, source_name, fmt=fmt_override)
    except Refusal as exc:
        return (
            CftlCheckResult(
                parse_ok=False,
                refusal_stage="parse",
                refusal_code=exc.name,
                refusal_line=exc.line,
                refusal_message=exc.sentence,
            ),
            None,
        )

    graph = system.graph
    graph_bytes = graph.to_bytes()
    graph_sha = hashlib.sha256(graph_bytes).hexdigest()

    # Canonical round-trip attestation (HonestFramework §6).
    canonical_text = auth.lang.render_canonical(graph)
    back = auth.lang.compile_text(canonical_text, "<canonical.cftl>")
    roundtrip_ok = back.graph.to_bytes() == graph_bytes
    if not roundtrip_ok:
        return (
            CftlCheckResult(
                parse_ok=True,
                canonical_roundtrip_ok=False,
                refusal_stage="canonical-roundtrip",
                refusal_code="canonical-roundtrip-mismatch",
                refusal_message="re-parsing render_canonical(graph) changed step-graph bytes",
                system_name=graph.system,
                fmt=graph.fmt.name,
                rounding=auth.softfloat.RND_NAMES[graph.rnd],
                graph_sha256=graph_sha,
            ),
            graph,
        )

    op_counts: dict[str, int] = {}
    for op, _args, _lbl in graph.step.nodes:
        op_counts[op] = op_counts.get(op, 0) + 1

    integrator_name = graph.integrator[0]
    h_val = graph.integrator[1]
    h_str = str(h_val) if h_val is not None else None
    state_layout = tuple((nm, ln) for nm, ln in graph.state)

    base_kwargs = dict(
        parse_ok=True,
        canonical_roundtrip_ok=True,
        system_name=graph.system,
        fmt=graph.fmt.name,
        rounding=auth.softfloat.RND_NAMES[graph.rnd],
        integrator=integrator_name,
        h_exact=h_str,
        n_state=graph.n_state,
        state_layout=state_layout,
        n_params=len(graph.param),
        n_lane_params=len(graph.lane),
        n_tangents=len(graph.tangent),
        step_op_counts=op_counts,
        graph_sha256=graph_sha,
        canonical_text=canonical_text,
    )

    if not do_compile:
        return CftlCheckResult(compile_ok=False, **base_kwargs), graph

    raw_bytes = (
        bytes(source_text)
        if isinstance(source_text, (bytes, bytearray))
        else source_text.encode("utf-8")
    )
    try:
        comp = auth.cftc.compile_graph(
            graph,
            steps=compile_steps,
            target=target,
            stem=graph.system,
            source=source_name,
            source_bytes=raw_bytes,
        )
    except Refusal as exc:
        return (
            CftlCheckResult(
                compile_ok=False,
                refusal_stage="compile",
                refusal_code=exc.name,
                refusal_line=exc.line,
                refusal_message=exc.sentence,
                compile_target=target,
                **base_kwargs,
            ),
            graph,
        )

    return (
        CftlCheckResult(
            compile_ok=True,
            compile_target=target,
            insn_count=len(comp.image_obj.insns),
            scratch_slots=comp.program.slots_used,
            bank_slots=comp.image_obj.n_consts,
            cycles_one_beat=comp.cycles_one_beat,
            accepted_by=tuple(comp.accepted_by),
            features=tuple(comp.features),
            compiled_cfta=comp.cfta if keep_compiled_cfta else None,
            **base_kwargs,
        ),
        graph,
    )


def run_cftl(
    auth: Authority,
    graph: Any,
    states_exact: list[list[int | Fraction | str]],
    steps: int,
    *,
    lane_params_exact: list[list[int | Fraction | str]] | None = None,
    tangents_exact: list[list[list[int | Fraction | str]]] | None = None,
    at: tuple[int, ...] = (),
) -> CftlRunResult:
    """Execute a StepGraph bit-exact via cft_golden.lang.run from exact initial values."""
    fmt_name = graph.fmt.name
    rnd_name = auth.softfloat.RND_NAMES[graph.rnd]
    Refusal = auth.lang.Refusal

    states_bits = [
        [encode_exact(auth, fmt_name, v, rnd_name) for v in lane]
        for lane in states_exact
    ]
    lp_bits = None
    if lane_params_exact is not None:
        lp_bits = [
            [encode_exact(auth, fmt_name, v, rnd_name) for v in lane]
            for lane in lane_params_exact
        ]
    tan_bits = None
    if tangents_exact is not None:
        tan_bits = [
            [[encode_exact(auth, fmt_name, v, rnd_name) for v in vec] for vec in lane]
            for lane in tangents_exact
        ]

    try:
        res = auth.lang.run(
            graph,
            states_bits,
            steps,
            lane_params=lp_bits,
            at=at,
            tangents=tan_bits,
        )
    except Refusal as exc:
        return CftlRunResult(
            ok=False,
            steps=steps,
            fmt=fmt_name,
            rounding=rnd_name,
            error_code=exc.name,
            error_message=exc.sentence,
        )
    except Exception as exc:  # e.g. ZivEscalation
        return CftlRunResult(
            ok=False,
            steps=steps,
            fmt=fmt_name,
            rounding=rnd_name,
            error_code=type(exc).__name__,
            error_message=str(exc),
        )

    final_states = tuple(tuple(lane) for lane in res.states)
    at_states = {s: tuple(tuple(lane) for lane in st) for s, (st, _fl) in res.at.items()}
    final_tan = (
        tuple(tuple(tuple(vec) for vec in lane) for lane in res.tangents)
        if res.tangents is not None
        else None
    )
    at_tan = {
        s: tuple(tuple(tuple(vec) for vec in lane) for lane in t)
        for s, t in res.at_tangents.items()
    }

    finite = all(is_finite(auth, fmt_name, b) for lane in final_states for b in lane)
    if finite and final_tan is not None:
        finite = all(
            is_finite(auth, fmt_name, b)
            for lane in final_tan
            for vec in lane
            for b in vec
        )
    if finite:
        for st_lanes in at_states.values():
            if not all(is_finite(auth, fmt_name, b) for lane in st_lanes for b in lane):
                finite = False
                break

    return CftlRunResult(
        ok=True,
        steps=steps,
        fmt=fmt_name,
        rounding=rnd_name,
        states_bits=final_states,
        states_at_bits=at_states,
        tangents_bits=final_tan,
        tangents_at_bits=at_tan,
        flags=res.flags,
        flag_names=tuple(flag_names(auth, res.flags)),
        primal_flags=res.primal_flags,
        all_finite=finite,
    )


def states_to_mpf(
    auth: Authority,
    fmt_name: str,
    states_bits: tuple[tuple[int, ...], ...],
    dps: int = 85,
) -> list[list[Any]]:
    return [[decode_to_mpf(auth, fmt_name, b, dps=dps) for b in lane] for lane in states_bits]
