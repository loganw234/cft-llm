"""Constants, defaults, and named refusal errors for cft-llm RO-Crate 1.2 packaging."""

from __future__ import annotations

from dataclasses import dataclass

RO_CRATE_VERSION = "1.2"
RO_CRATE_SPEC_URI = "https://w3id.org/ro/crate/1.2"
RO_CRATE_CONTEXT = "https://w3id.org/ro/crate/1.2/context"

DEFAULT_CRATE_VERSION = "1.0.0"
DEFAULT_AUTHOR_NAME = "Logan W."
DEFAULT_AUTHOR_ORCID = "https://orcid.org/0009-0004-5019-6491"
DEFAULT_AUTHOR_EMAILS: tuple[str, ...] = (
    "logan@loganw.dev",
    "logan@improperaperture.com",
)
DEFAULT_REPO_URL = "https://github.com/loganw234/cft-llm"
DEFAULT_RELEASE_TAG = "v1.0.0"
DEFAULT_RELEASE_BASE_URL = (
    "https://github.com/loganw234/cft-llm/releases/download/v1.0.0"
)
CFT_FP256_REPO_URL = "https://github.com/loganw234/cft-fp256"
HONEST_FRAMEWORK_URL = "https://github.com/loganw234/HonestFramework"

MIT_LICENSE_URI = "https://spdx.org/licenses/MIT"
APACHE2_LICENSE_URI = "https://spdx.org/licenses/Apache-2.0"

ADAPTER_ARCHIVES: tuple[dict[str, str], ...] = (
    {
        "filename": "local-lora-adapters-18.tar.gz",
        "name": "Local LoRA Adapters (18 checkpoints)",
        "description": (
            "All 18 locally trained LoRA adapters across Qwen3-1.7B and Qwen3-4B "
            "(cftl-only, cfta-only, combined across SFT, GRPO v1, GRPO v2, and STaR) "
            "plus checkpoints.json."
        ),
    },
    {
        "filename": "phase3-lora-adapters-4b-12.tar.gz",
        "name": "Phase 3 Cloud 3-Seed LoRA Adapters (Qwen3-4B, 12 checkpoints)",
        "description": (
            "12 independently trained Qwen3-4B Phase 3 LoRA adapters (seeds 101, 202, 303 "
            "for combined SFT->GRPO-v2 and cftl-only SFT->GRPO-v1) with train.log and summaries."
        ),
    },
    {
        "filename": "phase3-lora-adapters-1.7b-12.tar.gz",
        "name": "Phase 3 Cloud 3-Seed LoRA Adapters (Qwen3-1.7B, 12 checkpoints)",
        "description": (
            "12 independently trained Qwen3-1.7B Phase 3 LoRA adapters (seeds 101, 202, 303 "
            "for combined SFT->GRPO-v2 and cfta-only SFT->GRPO-v1) with train.log and summaries."
        ),
    },
)

MANDATORY_AUDIT_SECTIONS: tuple[str, ...] = (
    "## 1. Executive Summary & Overall Verdict",
    "## 2. Audit Scope, Environment & Methodology",
    "## 3. Mechanical Verification & Independent Recomputation",
    "## 4. Claim-by-Claim Falsification Review",
    "## 5. Detailed Findings",
    "## 6. Reproducibility & Packaging Assessment",
    "## 7. Unverified Areas, Limitations & Conflict Disclosures",
    "## 8. Publication Readiness Recommendation",
)

MANDATORY_CLAIM_IDS: tuple[str, ...] = tuple(f"C-{i:02d}" for i in range(1, 11))

VERDICT_RATING_MAP: dict[str, tuple[int, str]] = {
    "PASS": (4, "All core claims verified; zero open Critical/Major findings."),
    "PASS_WITH_CAVEATS": (
        3,
        "Core claims hold with zero open Critical findings; documented caveats remain.",
    ),
    "NEEDS_REVISION": (
        2,
        "One or more open Major findings require remediation prior to publication.",
    ),
    "FAIL": (
        1,
        "Critical methodological, leakage, or integrity failure invalidates findings.",
    ),
}


@dataclass(frozen=True)
class AuthorMetadata:
    name: str = DEFAULT_AUTHOR_NAME
    orcid: str | None = DEFAULT_AUTHOR_ORCID
    emails: tuple[str, ...] = DEFAULT_AUTHOR_EMAILS
    affiliation: str | None = None

    @property
    def entity_id(self) -> str:
        if self.orcid:
            if self.orcid.startswith("http://") or self.orcid.startswith("https://"):
                return self.orcid
            return f"https://orcid.org/{self.orcid}"
        slug = "".join(ch if ch.isalnum() else "-" for ch in self.name.lower()).strip("-")
        return f"#author-{slug or 'primary'}"


class CrateError(RuntimeError):
    """Base error for RO-Crate packaging, sealing, and verification refusals."""

    code: str = "crate-error"

    def __init__(self, message: str, *, code: str | None = None) -> None:
        super().__init__(message)
        if code is not None:
            self.code = code


class CrateArtifactMissingError(CrateError):
    code: str = "crate-artifact-missing"


class CrateIntegrityError(CrateError):
    code: str = "crate-manifest-mismatch"


class CrateSecretLeakError(CrateError):
    code: str = "crate-secret-leak"


class CrateValidationError(CrateError):
    code: str = "rocrate-validation-failed"


class AuditError(CrateError):
    code: str = "audit-error"


class AuditFrontmatterError(AuditError):
    code: str = "audit-frontmatter-missing"


class AuditSchemaError(AuditError):
    code: str = "audit-schema-invalid"


class AuditPlaceholderError(AuditError):
    code: str = "audit-placeholder-unfilled"


class AuditSectionError(AuditError):
    code: str = "audit-missing-section"


class AuditEvidenceRefError(AuditError):
    code: str = "audit-broken-evidence-ref"


class AuditPayloadDriftError(AuditError):
    code: str = "audit-payload-drift"
