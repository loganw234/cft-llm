"""Structural integrity and anti-leakage controls for the frozen 30-task benchmark."""

from __future__ import annotations

import json
from pathlib import Path

from cft_llm.authority import load_authority
from cft_llm.benchmark import REFERENCE_SOLUTIONS, build_benchmark, load_heldout_hashes
from cft_llm.benchmark.freeze import MANIFEST_PATH


def test_benchmark_symmetry_and_frozen_manifest_exists() -> None:
    tasks = build_benchmark()
    assert len(tasks) == 30
    assert sum(1 for t in tasks if t.language == "cftl") == 15
    assert sum(1 for t in tasks if t.language == "cfta") == 15
    assert sum(1 for t in tasks if t.family == "spec") == 16
    assert sum(1 for t in tasks if t.family == "goal") == 8
    assert sum(1 for t in tasks if t.family == "explore") == 6

    # Every shared pair must have exactly one cftl and one cfta task.
    pairs: dict[str, set[str]] = {}
    for t in tasks:
        if t.slice_name == "shared":
            assert t.shared_pair_id is not None
            pairs.setdefault(t.shared_pair_id, set()).add(t.language)
    assert len(pairs) == 3
    for pid, langs in pairs.items():
        assert langs == {"cftl", "cfta"}, f"pair {pid} missing language: {langs}"

    # Frozen manifest must exist and carry non-empty held-out hashes.
    assert MANIFEST_PATH.exists()
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    assert manifest["n_tasks"] == 30
    assert len(manifest["cft_fp256_cftl_hashes"]) >= 40
    assert len(manifest["cft_fp256_cfta_image_hashes"]) >= 50
    assert len(manifest["benchmark_reference_hashes"]) >= 25


def test_negative_control_explore_rejects_heldout_reference_copies() -> None:
    auth = load_authority()
    heldout = load_heldout_hashes()
    assert len(heldout) > 100
    for task in build_benchmark():
        if task.family != "explore":
            continue
        ref = REFERENCE_SOLUTIONS[task.task_id]
        verdict = task.score_fn(auth, ref, heldout)
        assert not verdict.passed, f"{task.task_id} accepted its own held-out reference as novel!"
        assert verdict.failure_code in ("duplicate-canonical-graph", "duplicate-structure")
