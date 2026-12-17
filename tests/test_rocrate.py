"""Unit tests and planted-fault negative controls for cft_llm.rocrate (RO-Crate 1.2 + audits)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import shutil
import subprocess

import zipfile

import pytest

from cft_llm.authority import CFT_FP256_COMMIT
from cft_llm.rocrate.audits import parse_and_validate_audit
from cft_llm.rocrate.builder import (
    REPO_ROOT,
    _write_seal_layer,
    register_audits,
    run_roc_validator,
    validate_crate,
    zip_crate,
)
from cft_llm.rocrate.manifest import (
    build_payload_manifest,
    scan_for_leaks,
    sha256_file,
    verify_manifests,
    write_payload_manifest,
)
from cft_llm.rocrate.schema import (
    AuditEvidenceRefError,
    AuditPayloadDriftError,
    AuditPlaceholderError,
    AuditSchemaError,
    AuditSectionError,
    AuthorMetadata,
    CrateIntegrityError,
    CrateSecretLeakError,
    CrateValidationError,
    MANDATORY_AUDIT_SECTIONS,
    MANDATORY_CLAIM_IDS,
)

HAS_YAML = importlib.util.find_spec("yaml") is not None
HAS_JSONSCHEMA = importlib.util.find_spec("jsonschema") is not None
HAS_ROC_VALIDATOR = importlib.util.find_spec("rocrate_validator") is not None


def _build_fixture_crate(tmp_path: Path, *, include_adapters: bool = False) -> Path:
    """Create a realistic, minimal RO-Crate 1.2 fixture exercising all real builder/seal paths."""
    profile = "full" if include_adapters else "audit"
    crate = tmp_path / f"cft-llm-v1.0.0-{profile}"
    crate.mkdir(parents=True, exist_ok=True)

    # Minimal source/cft-llm/ and source/cft-fp256/ files referenced by metadata
    cft_files = {
        "source/cft-llm/README.md": "# cft-llm\nSynthetic test fixture.\n",
        "source/cft-llm/LICENSE": "MIT License\n",
        "source/cft-llm/pyproject.toml": "[project]\nname = 'cft-llm'\n",
        "source/cft-llm/verify/run.sh": "#!/usr/bin/env bash\necho ok\n",
        "source/cft-llm/cft_llm/authority.py": "# authority loader\n",
        "source/cft-llm/cft_llm/benchmark/heldout_hashes.json": json.dumps({"hashes": []}) + "\n",
        "source/cft-llm/cft_llm/benchmark/benchmark_v2_manifest.json": json.dumps({"n_tasks": 90}) + "\n",
        "source/cft-llm/data/deepseek_verified/cftl.jsonl.gz": b"\x1f\x8b\x08\x00test-cftl",
        "source/cft-llm/data/deepseek_verified/cfta.jsonl.gz": b"\x1f\x8b\x08\x00test-cfta",
        "source/cft-llm/data/deepseek_verified/corpus_manifest.json": json.dumps({"schema_version": 1}) + "\n",
        "source/cft-llm/data/v2_matched/dataset_manifest.json": json.dumps({"seed": 2026}) + "\n",
        "source/cft-llm/docs/cft-llm.pdf": b"%PDF-1.4\n% minimal fixture pdf\n",
        "source/cft-llm/docs/LEDGER.md": "# Ledger\n",
        "source/cft-llm/docs/ROADMAP.md": "# Roadmap\n",
        "source/cft-llm/docs/results.json": json.dumps({"runs": []}) + "\n",
        "source/cft-llm/docs/frontier_results.json": json.dumps({"models": []}) + "\n",
        "source/cft-llm/docs/cloud_v2_results.json": json.dumps({"groups": []}) + "\n",
        "source/cft-llm/docs/frontier_v2_results.json": json.dumps({"models": []}) + "\n",
        "source/cft-llm/docs/training_runs.json": json.dumps({"runs": []}) + "\n",
        "source/cft-fp256/LICENSE": "Apache License 2.0\n",
        "source/cft-fp256/README.md": "# cft-fp256\n",
        "artifacts/evals/cloud-eval-v2-182-runs.tar.gz": b"\x1f\x8b\x08\x00eval-cloud",
        "artifacts/evals/local-and-frontier-evals.tar.gz": b"\x1f\x8b\x08\x00eval-local",
        "artifacts/training_logs/local-training-logs.tar.gz": b"\x1f\x8b\x08\x00train-logs",
        "artifacts/training_logs/cloud-orchestration-logs.tar.gz": b"\x1f\x8b\x08\x00cloud-logs",
        "artifacts/verification/verify-run-receipt/stages.jsonl": '{"stage":"unit","verdict":"ok"}\n',
        "artifacts/models/SHA256SUMS.txt": (
            "ce2c6d0b34ae47f3d49f16fd020936bf144a50bad2e7df03c3840f541dca5d9d  local-lora-adapters-18.tar.gz\n"
            "64e0d84dc46638453d7d368fefbcbed29bec9e790401faba8e79f64a2bb09331  phase3-lora-adapters-4b-12.tar.gz\n"
            "47bfe9aabef7bba6c69a52c8441d8070a40c48256f109273b10a7451c5826969  phase3-lora-adapters-1.7b-12.tar.gz\n"
        ),
        "artifacts/models/base_models.json": json.dumps({"schema_version": 1}) + "\n",
        "environment/requirements-ml-lock.txt": "pytest==9.2.0\n",
        "environment/hardware_and_cuda.json": json.dumps({"python_version": "3.12.3"}) + "\n",
        "REPRODUCE.md": "# Reproduce\nFixture guide.\n",
    }
    if include_adapters:
        cft_files["artifacts/models/local-lora-adapters-18.tar.gz"] = b"\x1f\x8b\x08\x00ad-18"
        cft_files["artifacts/models/phase3-lora-adapters-4b-12.tar.gz"] = b"\x1f\x8b\x08\x00ad-4b"
        cft_files["artifacts/models/phase3-lora-adapters-1.7b-12.tar.gz"] = b"\x1f\x8b\x08\x00ad-1.7b"
    for rel, content in cft_files.items():
        p = crate / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, bytes):
            p.write_bytes(content)
        else:
            p.write_text(content, encoding="utf-8")

    # Copy real audit templates/schema from repo
    audits_dst = crate / "audits"
    (audits_dst / "reports").mkdir(parents=True, exist_ok=True)
    for fname in (
        "README.md",
        "AUDITOR_INSTRUCTIONS.md",
        "AUDIT_TEMPLATE.md",
        "audit_report.schema.json",
    ):
        shutil.copy2(REPO_ROOT / "audits" / fname, audits_dst / fname)
    shutil.copy2(REPO_ROOT / "audits" / "reports" / "README.md", audits_dst / "reports" / "README.md")

    fake_commit = "a" * 40
    pm = build_payload_manifest(
        crate,
        crate_version="1.0.0",
        crate_profile=profile,
        cft_llm_commit=fake_commit,
        cft_fp256_commit=CFT_FP256_COMMIT,
    )
    pm["metadata"] = {
        "date_published": "2026-12-17",
        "author": {
            "name": AuthorMetadata().name,
            "orcid": AuthorMetadata().orcid,
            "emails": list(AuthorMetadata().emails),
            "affiliation": None,
        },
        "doi": None,
        "include_adapters": include_adapters,
        "external_adapter_sizes": {
            "local-lora-adapters-18.tar.gz": 1600000000,
            "phase3-lora-adapters-4b-12.tar.gz": 1400000000,
            "phase3-lora-adapters-1.7b-12.tar.gz": 761000000,
        },
    }
    write_payload_manifest(crate, pm)

    _write_seal_layer(
        crate_dir=crate,
        crate_version="1.0.0",
        crate_profile=profile,
        date_published="2026-12-17",
        author=AuthorMetadata(),
        doi=None,
        payload_manifest=pm,
        include_adapters=include_adapters,
        sha256_sums={
            "local-lora-adapters-18.tar.gz": "ce2c6d0b34ae47f3d49f16fd020936bf144a50bad2e7df03c3840f541dca5d9d",
            "phase3-lora-adapters-4b-12.tar.gz": "64e0d84dc46638453d7d368fefbcbed29bec9e790401faba8e79f64a2bb09331",
            "phase3-lora-adapters-1.7b-12.tar.gz": "47bfe9aabef7bba6c69a52c8441d8070a40c48256f109273b10a7451c5826969",
        },
        external_adapter_sizes=pm["metadata"]["external_adapter_sizes"],
        audits=[],
    )
    return crate


def _make_valid_audit_markdown(
    crate: Path,
    *,
    audit_id: str = "2026-12-18-claude-opus-4-6-01",
    model_name: str = "Claude Opus 4.6",
    model_id: str = "claude-opus-4-6",
    provider: str = "Anthropic",
    overall_verdict: str = "PASS_WITH_CAVEATS",
    had_shell_access: bool = True,
    payload_sha_override: str | None = None,
    core_sha_override: str | None = None,
    extra_finding: dict | None = None,
    evidence_override: str | None = None,
    omit_section: str | None = None,
    inject_placeholder: bool = False,
) -> str:
    import yaml

    pm = json.loads((crate / "payload_manifest.json").read_text(encoding="utf-8"))
    paper_sha = pm["files"]["source/cft-llm/docs/cft-llm.pdf"]["sha256"]

    claims = []
    for cid in MANDATORY_CLAIM_IDS:
        claims.append(
            {
                "claim_id": cid,
                "claim_summary": f"Verification of canonical claim {cid} in cft-llm.",
                "status": "SUPPORTED",
                "verification_method": (
                    "MECHANICAL_RECOMPUTATION" if had_shell_access else "CODE_AND_ARTIFACT_INSPECTION"
                ),
                "evidence_paths": [evidence_override or "source/cft-llm/README.md"],
                "notes": f"Verified {cid} directly against packaged crate manifests and summaries.",
            }
        )

    findings = [
        {
            "finding_id": "F-01",
            "severity": "INFO",
            "category": "documentation",
            "title": "Confirmed two-tier payload manifest sealing",
            "status": "ACKNOWLEDGED_LIMITATION",
            "evidence_paths": ["payload_manifest.json"],
            "description": "Verified payload manifest separates immutable payload hashes from audit reports.",
            "recommended_fix": "None",
        }
    ]
    if extra_finding is not None:
        findings.append(extra_finding)

    fm = {
        "schema_version": "1.0.0",
        "audit_id": audit_id,
        "audit_date": "2026-12-18",
        "auditor": {
            "model_name": model_name,
            "model_id": model_id,
            "provider": provider,
            "reasoning_effort": "high",
            "harness": "Adversarial Audit CLI",
            "operator": None,
            "execution_capabilities": {
                "had_shell_access": had_shell_access,
                "had_gpu_access": False,
                "had_network_access": False,
                "crate_profile_audited": "audit",
            },
        },
        "target": {
            "crate_name": "cft-llm",
            "crate_version": "1.0.0",
            "audited_payload_sha256": payload_sha_override or pm["payload_manifest_sha256"],
            "audited_core_sha256": core_sha_override or pm["core_experiment_sha256"],
            "cft_llm_commit": pm["cft_llm_commit"],
            "cft_fp256_commit": CFT_FP256_COMMIT,
            "paper_sha256": paper_sha,
        },
        "overall_verdict": overall_verdict,
        "reproducibility_verdict": "REPRODUCED_OFFLINE" if had_shell_access else "STATIC_INSPECTION_ONLY",
        "dimension_ratings": {
            "authority_and_verifier_integrity": "PASS",
            "data_hygiene_and_anti_leakage": "PASS",
            "experimental_design_and_statistics": "PASS_WITH_CAVEATS",
            "raw_transcript_to_summary_consistency": "PASS",
            "paper_and_readme_claim_alignment": "PASS",
            "training_and_eval_code_correctness": "PASS",
            "reproducibility_and_packaging": "PASS",
            "honest_framework_compliance": "PASS",
        },
        "mechanical_checks": [
            {
                "check_id": "MC-01-MANIFEST",
                "command": "python -m cft_llm.rocrate validate .",
                "status": "PASS" if had_shell_access else "SKIPPED_NO_SHELL",
                "exit_code": 0 if had_shell_access else None,
                "observed_summary": "All manifest hashes and RO-Crate 1.2 checks passed cleanly.",
            }
        ],
        "claim_verifications": claims,
        "findings": findings,
        "disclosures": {
            "unverified_areas": ["GPU retraining not executed in CPU-only audit environment."],
            "potential_biases_or_conflicts": "None — model family not in evaluated baselines.",
            "confidence": "HIGH",
        },
    }

    body_parts = ["# Adversarial Audit Report\n"]
    for heading in MANDATORY_AUDIT_SECTIONS:
        if heading == omit_section:
            continue
        text = f"Detailed verified audit narrative for {heading}, covering concrete checks and artifacts."
        if inject_placeholder and heading == MANDATORY_AUDIT_SECTIONS[0]:
            text += " <REPLACE_FORGOTTEN_MARKER>"
        body_parts.append(f"{heading}\n\n{text}\n")

    yaml_text = yaml.safe_dump(fm, sort_keys=False)
    return f"---\n{yaml_text}---\n\n" + "\n".join(body_parts)


def test_fixture_crate_manifests_and_roc_validator(tmp_path: Path) -> None:
    crate = _build_fixture_crate(tmp_path)
    res = validate_crate(crate, skip_roc_validator=not HAS_ROC_VALIDATOR)
    assert res["ok"] is True
    assert res["manifests"]["registered_audit_count"] == 0
    if HAS_ROC_VALIDATOR:
        assert res["roc_validator"]["passed_required"] is True
        assert res["roc_validator"]["passed_recommended"] is True

    zpath = zip_crate(crate)
    assert zpath.name == f"{crate.name}.zip"
    assert zpath.is_file() and zpath.stat().st_size > 0


@pytest.mark.skipif(not (HAS_YAML and HAS_JSONSCHEMA), reason="pyyaml/jsonschema not installed")
def test_multi_model_audit_registration_preserves_payload_pin(tmp_path: Path) -> None:
    crate = _build_fixture_crate(tmp_path)
    pm_before = json.loads((crate / "payload_manifest.json").read_text(encoding="utf-8"))

    # Submit Audit #1 (Anthropic)
    a1 = tmp_path / "2026-12-18-claude-opus-4-6.audit.md"
    a1.write_text(_make_valid_audit_markdown(crate), encoding="utf-8")
    r1 = register_audits(crate, add_audits=[a1], skip_roc_validator=not HAS_ROC_VALIDATOR)
    assert r1["registered_audit_count"] == 1
    assert r1["payload_manifest_sha256"] == pm_before["payload_manifest_sha256"]

    # Submit Audit #2 (OpenAI) — Audit #1 MUST remain valid with identical payload pin!
    a2 = tmp_path / "2026-12-18-gpt-5-4.audit.md"
    a2.write_text(
        _make_valid_audit_markdown(
            crate,
            audit_id="2026-12-18-gpt-5-4-01",
            model_name="GPT-5.4",
            model_id="gpt-5.4",
            provider="OpenAI",
            overall_verdict="PASS",
        ),
        encoding="utf-8",
    )
    r2 = register_audits(crate, add_audits=[a2], skip_roc_validator=not HAS_ROC_VALIDATOR)
    assert r2["registered_audit_count"] == 2
    assert r2["payload_manifest_sha256"] == pm_before["payload_manifest_sha256"]

    # Check Review + AssessAction entities exist in ro-crate-metadata.json and preview HTML
    meta = json.loads((crate / "ro-crate-metadata.json").read_text(encoding="utf-8"))
    by_id = {n["@id"]: n for n in meta["@graph"]}
    assert "#review-2026-12-18-claude-opus-4-6-01" in by_id
    assert "#assess-2026-12-18-claude-opus-4-6-01" in by_id
    assert "#review-2026-12-18-gpt-5-4-01" in by_id
    assert "#assess-2026-12-18-gpt-5-4-01" in by_id
    assert len(by_id["./"]["review"]) == 2

    preview = (crate / "ro-crate-preview.html").read_text(encoding="utf-8")
    assert "Claude Opus 4.6" in preview
    assert "GPT-5.4" in preview
    assert "Cross-Model Claim Consensus Matrix" in preview


@pytest.mark.skipif(not (HAS_YAML and HAS_JSONSCHEMA), reason="pyyaml/jsonschema not installed")
def test_planted_fault_audit_payload_drift_refused(tmp_path: Path) -> None:
    crate = _build_fixture_crate(tmp_path)
    bad = crate / "audits" / "reports" / "stale.audit.md"
    bad.write_text(
        _make_valid_audit_markdown(
            crate, payload_sha_override="0" * 64, core_sha_override="0" * 64
        ),
        encoding="utf-8",
    )
    with pytest.raises(AuditPayloadDriftError) as ei:
        parse_and_validate_audit(bad, crate)
    assert ei.value.code == "audit-payload-drift"


@pytest.mark.skipif(not (HAS_YAML and HAS_JSONSCHEMA), reason="pyyaml/jsonschema not installed")
def test_cross_profile_audit_transfers_from_audit_to_full(tmp_path: Path) -> None:
    audit_crate = _build_fixture_crate(tmp_path / "a", include_adapters=False)
    full_crate = _build_fixture_crate(tmp_path / "f", include_adapters=True)

    pm_a = json.loads((audit_crate / "payload_manifest.json").read_text(encoding="utf-8"))
    pm_f = json.loads((full_crate / "payload_manifest.json").read_text(encoding="utf-8"))
    assert pm_a["payload_manifest_sha256"] != pm_f["payload_manifest_sha256"]
    assert pm_a["core_experiment_sha256"] == pm_f["core_experiment_sha256"]

    report_src = tmp_path / "2026-12-18-claude-opus-4-6.audit.md"
    report_src.write_text(_make_valid_audit_markdown(audit_crate), encoding="utf-8")

    # Registering an audit completed on the lightweight audit crate into the full crate succeeds
    res = register_audits(full_crate, add_audits=[report_src], skip_roc_validator=True)
    assert res["registered_audit_count"] == 1
    assert "CORE PIN (audit→full)" in (full_crate / "ro-crate-preview.html").read_text(encoding="utf-8")


def test_zip_crate_preserves_empty_git_directories(tmp_path: Path) -> None:
    crate = _build_fixture_crate(tmp_path)
    empty_git_refs = crate / "source" / "cft-fp256" / ".git" / "refs" / "heads"
    empty_git_refs.mkdir(parents=True)
    zpath = zip_crate(crate)
    out = tmp_path / "unpacked"
    with zipfile.ZipFile(zpath, "r") as zf:
        zf.extractall(out)
    assert (out / "source" / "cft-fp256" / ".git" / "refs" / "heads").is_dir()


@pytest.mark.skipif(not (HAS_YAML and HAS_JSONSCHEMA), reason="pyyaml/jsonschema not installed")
def test_planted_fault_unfilled_placeholder_refused(tmp_path: Path) -> None:
    crate = _build_fixture_crate(tmp_path)
    bad = crate / "audits" / "reports" / "placeholder.audit.md"
    bad.write_text(
        _make_valid_audit_markdown(crate, inject_placeholder=True),
        encoding="utf-8",
    )
    with pytest.raises(AuditPlaceholderError) as ei:
        parse_and_validate_audit(bad, crate)
    assert ei.value.code == "audit-placeholder-unfilled"


@pytest.mark.skipif(not (HAS_YAML and HAS_JSONSCHEMA), reason="pyyaml/jsonschema not installed")
def test_planted_fault_missing_markdown_section_refused(tmp_path: Path) -> None:
    crate = _build_fixture_crate(tmp_path)
    bad = crate / "audits" / "reports" / "missing_sec.audit.md"
    bad.write_text(
        _make_valid_audit_markdown(crate, omit_section=MANDATORY_AUDIT_SECTIONS[3]),
        encoding="utf-8",
    )
    with pytest.raises(AuditSectionError) as ei:
        parse_and_validate_audit(bad, crate)
    assert ei.value.code == "audit-missing-section"


@pytest.mark.skipif(not (HAS_YAML and HAS_JSONSCHEMA), reason="pyyaml/jsonschema not installed")
def test_planted_fault_broken_evidence_ref_refused(tmp_path: Path) -> None:
    crate = _build_fixture_crate(tmp_path)
    bad = crate / "audits" / "reports" / "hallucinated_path.audit.md"
    bad.write_text(
        _make_valid_audit_markdown(
            crate, evidence_override="source/cft-llm/does_not_exist_anywhere.py"
        ),
        encoding="utf-8",
    )
    with pytest.raises(AuditEvidenceRefError) as ei:
        parse_and_validate_audit(bad, crate)
    assert ei.value.code == "audit-broken-evidence-ref"


@pytest.mark.skipif(not (HAS_YAML and HAS_JSONSCHEMA), reason="pyyaml/jsonschema not installed")
def test_planted_fault_verdict_contradicts_open_major_refused(tmp_path: Path) -> None:
    crate = _build_fixture_crate(tmp_path)
    bad = crate / "audits" / "reports" / "inconsistent.audit.md"
    bad.write_text(
        _make_valid_audit_markdown(
            crate,
            overall_verdict="PASS",
            extra_finding={
                "finding_id": "F-02",
                "severity": "MAJOR",
                "category": "statistics",
                "title": "Unresolved major statistical error",
                "status": "OPEN",
                "evidence_paths": ["source/cft-llm/README.md"],
                "description": "Demonstrates an open major finding that contradicts overall_verdict PASS.",
                "recommended_fix": "Fix calculation before publication.",
            },
        ),
        encoding="utf-8",
    )
    with pytest.raises(AuditSchemaError) as ei:
        parse_and_validate_audit(bad, crate)
    assert ei.value.code == "audit-verdict-inconsistent"


def test_planted_fault_tampered_payload_manifest_refused(tmp_path: Path) -> None:
    crate = _build_fixture_crate(tmp_path)
    readme = crate / "source" / "cft-llm" / "README.md"
    readme.write_text(readme.read_text(encoding="utf-8") + "TAMPERED\n", encoding="utf-8")
    with pytest.raises(CrateIntegrityError) as ei:
        verify_manifests(crate)
    assert ei.value.code == "crate-manifest-mismatch"


def test_planted_fault_secret_leak_refused(tmp_path: Path) -> None:
    crate = _build_fixture_crate(tmp_path)
    fake_key = "sk" + "-" + "1234567890abcdefghijklmnop"
    leaked = crate / "source" / "cft-llm" / ".deepseek.env"
    leaked.write_text(f"DEEPSEEK_API_KEY={fake_key}\n", encoding="utf-8")
    with pytest.raises(CrateSecretLeakError) as ei:
        scan_for_leaks(crate)
    assert ei.value.code == "crate-secret-leak"

    # Also prove content-pattern detection triggers even on a normal .txt filename
    leaked.unlink()
    leaked_txt = crate / "source" / "cft-llm" / "accidental_note.txt"
    leaked_txt.write_text(f"token={fake_key}\n", encoding="utf-8")
    with pytest.raises(CrateSecretLeakError) as ei2:
        scan_for_leaks(crate)
    assert ei2.value.code == "crate-secret-leak"


@pytest.mark.skipif(not HAS_ROC_VALIDATOR, reason="roc-validator not installed")
def test_planted_fault_sabotaged_rocrate_metadata_refused(tmp_path: Path) -> None:
    crate = _build_fixture_crate(tmp_path)
    meta_path = crate / "ro-crate-metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    for node in meta["@graph"]:
        if node.get("@id") == "./":
            node.pop("datePublished", None)
            node.pop("license", None)
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    with pytest.raises(CrateValidationError) as ei:
        run_roc_validator(crate, strict_recommended=False)
    assert ei.value.code == "rocrate-validation-failed"
