"""Regression tests for length-truncated unclosed-think handling in vLLM scoring."""

from __future__ import annotations

from dataclasses import dataclass

from cft_llm.eval.cloud_helper import score_completion_with_cap
from cft_llm.verify.scoring import VerificationVerdict


@dataclass
class _DummyTask:
    family: str = "spec"
    language: str = "cftl"

    def score_fn(self, auth, raw_completion, heldout_hashes):
        return VerificationVerdict(
            family=self.family,
            language=self.language,
            passed=True,
            reward=1.0,
        )


def test_cap_hit_without_closing_think_is_refused_even_when_tags_stripped() -> None:
    """Reproduces the Qwen4-35B-A3B bug where stripped <think> allowed scraping draft fences."""
    truncated_cot = (
        "Let me draft a candidate:\n```cftl\nsystem demo { precision fp64; }\n```\n"
        "Wait, let me check the residual... E <= 2 r^2 <= 2*("
    )
    verdict = score_completion_with_cap(
        task=_DummyTask(),
        auth=None,
        raw_completion=truncated_cot,
        heldout_hashes=frozenset(),
        gen_tokens=8192,
        max_new_tokens=8192,
        finish_reason="length",
    )
    assert verdict.passed is False
    assert verdict.reward == 0.0
    assert verdict.failure_code == "unclosed-think"


def test_completed_generation_below_cap_scores_normally() -> None:
    completed = "```cftl\nsystem demo { precision fp64; }\n```"
    verdict = score_completion_with_cap(
        task=_DummyTask(),
        auth=None,
        raw_completion=completed,
        heldout_hashes=frozenset(),
        gen_tokens=640,
        max_new_tokens=8192,
        finish_reason="stop",
    )
    assert verdict.passed is True
    assert verdict.reward == 1.0
