"""Tests and planted-fault anti-leakage controls for the M3 verified data pipeline."""

from __future__ import annotations

from pathlib import Path
import pytest

from cft_llm.authority import load_authority
from cft_llm.benchmark import REFERENCE_SOLUTIONS, load_heldout_hashes
from cft_llm.data import DataLeakageError, build_arm_datasets
from cft_llm.data.procedural import generate_verified_cfta_pool, generate_verified_cftl_pool
from cft_llm.verify import extract_program, verify_cftl


def test_procedural_generators_and_matched_arm_build(tmp_path: Path) -> None:
    auth = load_authority()
    heldout = load_heldout_hashes()

    cftl_recs, cftl_stats = generate_verified_cftl_pool(auth, 12, seed=77, heldout_hashes=heldout)
    cfta_recs, cfta_stats = generate_verified_cfta_pool(auth, 12, seed=78, heldout_hashes=heldout)

    assert len(cftl_recs) == 12, cftl_stats
    assert len(cfta_recs) == 12, cfta_stats

    manifest = build_arm_datasets(
        cftl_recs,
        cfta_recs,
        tmp_path / "ds",
        n_sft=8,
        n_grpo=4,
        seed=99,
        heldout_hashes=heldout,
    )
    for arm in ("cftl-only", "cfta-only", "combined"):
        assert manifest["arms"][arm]["sft_count"] == 8
        assert manifest["arms"][arm]["grpo_count"] == 4
    assert manifest["arms"]["combined"]["sft_by_lang"] == {"cftl": 4, "cfta": 4}


def test_negative_control_dataset_builder_refuses_leaked_benchmark_hash(tmp_path: Path) -> None:
    auth = load_authority()
    heldout = load_heldout_hashes()

    cftl_recs, _ = generate_verified_cftl_pool(auth, 6, seed=81, heldout_hashes=heldout)
    cfta_recs, _ = generate_verified_cfta_pool(auth, 6, seed=82, heldout_hashes=heldout)

    # Plant a real held-out benchmark canonical hash inside the cftl training pool!
    leaked_src = extract_program(REFERENCE_SOLUTIONS["cftl_spec_lorenz63_rk4"], "cftl").source
    chk, _ = verify_cftl(auth, leaked_src, do_compile=False)
    assert chk.graph_sha256 in heldout

    poisoned = list(cftl_recs)
    poisoned[0] = {**poisoned[0], "id": "planted_leak", "canonical_hash": chk.graph_sha256}

    with pytest.raises(DataLeakageError) as exc_info:
        build_arm_datasets(
            poisoned,
            cfta_recs,
            tmp_path / "poisoned_ds",
            n_sft=4,
            n_grpo=2,
            heldout_hashes=heldout,
        )
    assert exc_info.value.code == "data-leakage-detected"
