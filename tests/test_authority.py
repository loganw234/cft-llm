"""Tests and planted-fault negative controls for cft_llm.authority."""

from __future__ import annotations

from pathlib import Path
import pytest

from cft_llm.authority import (
    CFT_FP256_COMMIT,
    CFT_LANG_VERSION,
    AuthorityDriftError,
    AuthorityMissingError,
    AuthorityVersionError,
    load_authority,
)


def test_load_authority_succeeds_and_parses_sample_cftl_and_cfta() -> None:
    auth = load_authority()
    assert auth.commit == CFT_FP256_COMMIT
    assert auth.lang_version == CFT_LANG_VERSION

    # Positive check: minimal .cftl parses and produces a step graph.
    cftl_src = (
        "system smoke\n"
        "format fp64\n"
        "round rne\n"
        "state x\n"
        "d/dt x = -x\n"
        "step euler, h = 1/16\n"
    )
    system = auth.lang.compile_text(cftl_src, "smoke.cftl")
    assert system.graph.system == "smoke"

    # Positive check: minimal .cfta assembles cleanly.
    cfta_src = (
        ".format fp64\n"
        ".deposits 1\n"
        "deposit r0\n"
        "halt\n"
    )
    img = auth.asm.assemble(cfta_src)
    assert len(img) > 0


def test_negative_control_refuses_drifted_commit() -> None:
    with pytest.raises(AuthorityDriftError) as exc_info:
        load_authority(expected_commit="0" * 40, require_exact_commit=True)
    assert exc_info.value.code == "authority-commit-drift"


def test_negative_control_refuses_missing_directory(tmp_path: Path) -> None:
    with pytest.raises(AuthorityMissingError) as exc_info:
        load_authority(repo_root=tmp_path / "does_not_exist")
    assert exc_info.value.code == "authority-missing"


def test_negative_control_refuses_wrong_lang_version() -> None:
    with pytest.raises(AuthorityVersionError) as exc_info:
        load_authority(expected_lang_version=(9, 9))
    assert exc_info.value.code == "authority-lang-version-drift"
