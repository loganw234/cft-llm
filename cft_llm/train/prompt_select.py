"""Deterministic, balanced prompt selection for Verifiable GRPO."""

from __future__ import annotations

from collections import Counter, defaultdict
import random
from typing import Any


def ref_assistant_chars(rec: dict[str, Any]) -> int:
    """Return character length of the reference assistant response (0 if absent)."""
    for m in reversed(rec.get("messages", [])):
        if m.get("role") == "assistant":
            return len(str(m.get("content", "")))
    return 0


def select_grpo_prompts(
    rows: list[dict[str, Any]],
    *,
    max_ref_assistant_chars: int = 0,
    stratified_per_family: int = 0,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Filter and optionally stratify GRPO prompts across `(language, family)` buckets.

    When `stratified_per_family > 0`, selects up to `stratified_per_family` shortest
    prompts per family (split evenly across present languages in that family), so
    longer-trace families like `.cftl goal` are never starved out by shorter `spec`
    prompts. Always returns a deterministically shuffled list plus family counts.
    """
    if stratified_per_family <= 0:
        kept = (
            [r for r in rows if ref_assistant_chars(r) <= max_ref_assistant_chars]
            if max_ref_assistant_chars > 0
            else list(rows)
        )
        counts = dict(Counter(str(r.get("family", "?")) for r in kept))
        return kept, counts

    by_fam_lang: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        fam = str(r.get("family", "unknown"))
        lang = str(r.get("language", "unknown"))
        by_fam_lang[fam][lang].append(r)

    selected: list[dict[str, Any]] = []
    for fam in sorted(by_fam_lang):
        langs = sorted(by_fam_lang[fam])
        per_lang_cap = max(1, (stratified_per_family + len(langs) - 1) // len(langs))
        fam_rows: list[dict[str, Any]] = []
        for lang in langs:
            bucket = sorted(by_fam_lang[fam][lang], key=lambda x: (ref_assistant_chars(x), str(x.get("id", ""))))
            if max_ref_assistant_chars > 0:
                under_cap = [r for r in bucket if ref_assistant_chars(r) <= max_ref_assistant_chars]
                # Keep shortest prompts even if a family's traces exceed max_ref_assistant_chars,
                # so no family is silently wiped out.
                pool = under_cap if len(under_cap) >= min(per_lang_cap, 8) else bucket
            else:
                pool = bucket
            fam_rows.extend(pool[:per_lang_cap])
        # Trim to exact stratified_per_family while preserving language balance.
        fam_rows.sort(key=lambda x: (ref_assistant_chars(x), str(x.get("id", ""))))
        selected.extend(fam_rows[:stratified_per_family])

    rng = random.Random(seed)
    rng.shuffle(selected)
    counts = dict(Counter(str(r.get("family", "?")) for r in selected))
    return selected, counts
