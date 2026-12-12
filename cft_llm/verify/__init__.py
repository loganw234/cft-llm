"""Mechanical verification and GRPO reward engine for cft-llm."""

from .cfta import CftaCheckResult, CftaRunResult, deposits_to_mpf, run_cfta, verify_cfta
from .cftl import CftlCheckResult, CftlRunResult, run_cftl, states_to_mpf, verify_cftl
from .encoding import (
    classify,
    decode_to_fraction,
    decode_to_mpf,
    encode_exact,
    flag_names,
    flags_from_names,
    is_finite,
)
from .extract import ExtractedSource, extract_program
from .scoring import (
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

__all__ = [
    "CftaCheckResult",
    "CftaRunResult",
    "CftaSpecTask",
    "CftlCheckResult",
    "CftlRunResult",
    "CftlSpecTask",
    "ExtractedSource",
    "VerificationVerdict",
    "classify",
    "decode_to_fraction",
    "decode_to_mpf",
    "deposits_to_mpf",
    "encode_exact",
    "extract_program",
    "flag_names",
    "flags_from_names",
    "is_finite",
    "run_cfta",
    "run_cftl",
    "score_cfta_explore",
    "score_cfta_spec",
    "score_cftl_explore",
    "score_cftl_goal_positive_lyapunov",
    "score_cftl_goal_precision_divergence",
    "score_cftl_goal_rounding_divergence",
    "score_cftl_spec",
    "states_to_mpf",
    "verify_cfta",
    "verify_cftl",
]
