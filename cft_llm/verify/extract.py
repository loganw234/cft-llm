"""Deterministic program extraction from raw LLM completions.

Handles Qwen3 `<think>...</think>` blocks and markdown code fences without
guessing or silently repairing syntax. Empty outputs are refused by name.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_FENCE_RE = re.compile(r"```([a-zA-Z0-9_+-]*)\s*\n(.*?)```", re.DOTALL)


@dataclass(frozen=True)
class ExtractedSource:
    ok: bool
    source: str
    refusal_code: str | None = None
    refusal_message: str | None = None
    had_think_block: bool = False
    fence_lang: str | None = None


def extract_program(raw_text: str, expected_lang: str | None = None) -> ExtractedSource:
    """Extract .cftl or .cfta source text from a raw model completion.

    Rules:
    - Strip complete `<think>...</think>` reasoning blocks first.
    - If an unclosed `<think>` appears with no closing `</think>`, refuse
      `unclosed-think` rather than passing half-finished reasoning to the parser.
    - Prefer fenced code blocks tagged with `expected_lang` (e.g. `cftl`/`cfta`);
      otherwise take the last fenced block if any exist; otherwise take the
      remaining trimmed text.
    - Normalize CRLF to LF only if needed? No: keep raw characters intact so
      the authority's own character rule stays load-bearing.
    """
    if not isinstance(raw_text, str):
        return ExtractedSource(False, "", "empty-output", "completion is not a string")

    had_think = bool(_THINK_RE.search(raw_text))
    cleaned = _THINK_RE.sub("", raw_text)
    if "<think>" in cleaned.lower():
        return ExtractedSource(
            False,
            "",
            "unclosed-think",
            "completion opened <think> without closing </think>",
            had_think_block=True,
        )

    matches = list(_FENCE_RE.finditer(cleaned))
    if matches:
        chosen = None
        if expected_lang:
            wanted = expected_lang.lower().lstrip(".")
            for m in reversed(matches):
                if m.group(1).strip().lower().lstrip(".") == wanted:
                    chosen = m
                    break
        if chosen is None:
            chosen = matches[-1]
        body = chosen.group(2).strip("\n")
        if not body.strip():
            return ExtractedSource(
                False,
                "",
                "empty-output",
                "extracted code fence is empty",
                had_think_block=had_think,
                fence_lang=chosen.group(1).strip() or None,
            )
        return ExtractedSource(
            True,
            body + "\n",
            had_think_block=had_think,
            fence_lang=chosen.group(1).strip() or None,
        )

    stripped = cleaned.strip()
    if not stripped:
        return ExtractedSource(
            False,
            "",
            "empty-output",
            "completion contains no program text",
            had_think_block=had_think,
        )
    return ExtractedSource(True, stripped + "\n", had_think_block=had_think)
