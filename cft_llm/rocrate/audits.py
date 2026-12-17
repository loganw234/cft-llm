"""Frontier-model audit report parser, validator, and RO-Crate 1.2 entity generator.

Validates single-file YAML-frontmatter + Markdown audit reports (`*.audit.md`) against:
  1. `audits/audit_report.schema.json` (JSON Schema Draft 2020-12)
  2. Zero unfilled `<REPLACE...` template placeholders
  3. All 8 mandatory Markdown H2 headings with substantive body text
  4. All 10 canonical claim IDs (`C-01`..`C-10`) present without duplicates
  5. Every cited `evidence_paths` entry resolves to a real file/dir inside the crate
  6. Exact cryptographic binding to `payload_manifest_sha256`, `cft_llm_commit`, and `paper_sha256`
  7. Internal consistency (e.g., no `PASS` with open CRITICAL/MAJOR findings; no mechanical
     check marked `PASS` if `had_shell_access` is false)
"""

from __future__ import annotations

from dataclasses import dataclass
import datetime as dt
import json
from pathlib import Path
import re
from typing import Any

from .manifest import load_payload_manifest, sha256_file
from .schema import (
    AuditEvidenceRefError,
    AuditFrontmatterError,
    AuditPayloadDriftError,
    AuditPlaceholderError,
    AuditSchemaError,
    AuditSectionError,
    DEFAULT_REPO_URL,
    MANDATORY_AUDIT_SECTIONS,
    MANDATORY_CLAIM_IDS,
    VERDICT_RATING_MAP,
)

PROVIDER_URLS: dict[str, str] = {
    "anthropic": "https://www.anthropic.com/",
    "openai": "https://openai.com/",
    "google": "https://deepmind.google/",
    "deepseek": "https://www.deepseek.com/",
    "xai": "https://x.ai/",
    "meta": "https://ai.meta.com/",
    "alibaba": "https://qwenlm.github.io/",
    "mistral": "https://mistral.ai/",
}

PLACEHOLDER_RE = re.compile(r"<REPLACE\b[^>]*>|<REPLACE_[A-Z0-9_]+")
FRONTMATTER_RE = re.compile(r"\A---\r?\n(.*?)\r?\n---\r?\n(.*)\Z", re.DOTALL)


@dataclass(frozen=True)
class ParsedAuditReport:
    path: Path
    rel_posix: str
    sha256: str
    size_bytes: int
    frontmatter: dict[str, Any]
    body_markdown: str
    section_texts: dict[str, str]

    @property
    def audit_id(self) -> str:
        return str(self.frontmatter["audit_id"])

    @property
    def overall_verdict(self) -> str:
        return str(self.frontmatter["overall_verdict"])

    @property
    def severity_counts(self) -> dict[str, int]:
        counts = {"CRITICAL": 0, "MAJOR": 0, "MODERATE": 0, "MINOR": 0, "INFO": 0}
        for f in self.frontmatter.get("findings", []):
            sev = str(f.get("severity", "INFO"))
            counts[sev] = counts.get(sev, 0) + 1
        return counts


def _normalize_yaml_scalars(obj: Any) -> Any:
    """Convert PyYAML-parsed date/datetime scalars back to ISO-8601 strings for JSON Schema."""
    if isinstance(obj, dt.datetime):
        return obj.isoformat()
    if isinstance(obj, dt.date):
        return obj.isoformat()
    if isinstance(obj, dict):
        return {str(k): _normalize_yaml_scalars(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_normalize_yaml_scalars(v) for v in obj]
    return obj


def _find_placeholders(obj: Any, path_prefix: str = "") -> list[str]:
    hits: list[str] = []
    if isinstance(obj, str):
        if PLACEHOLDER_RE.search(obj):
            hits.append(path_prefix or "<body_or_value>")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            nxt = f"{path_prefix}.{k}" if path_prefix else str(k)
            hits.extend(_find_placeholders(v, nxt))
    elif isinstance(obj, list):
        for idx, v in enumerate(obj):
            hits.extend(_find_placeholders(v, f"{path_prefix}[{idx}]"))
    return hits


def _parse_markdown_sections(body: str) -> dict[str, str]:
    """Extract `## ...` headings and their trimmed contents."""
    sections: dict[str, str] = {}
    current_heading: str | None = None
    buf: list[str] = []
    for line in body.splitlines():
        stripped = line.strip()
        if stripped.startswith("## "):
            if current_heading is not None:
                sections[current_heading] = "\n".join(buf).strip()
            current_heading = stripped
            buf = []
        elif current_heading is not None:
            buf.append(line)
    if current_heading is not None:
        sections[current_heading] = "\n".join(buf).strip()
    return sections


def load_audit_schema(crate_dir: Path | None = None) -> dict[str, Any]:
    candidates: list[Path] = []
    if crate_dir is not None:
        candidates.append(crate_dir / "audits" / "audit_report.schema.json")
        candidates.append(
            crate_dir / "source" / "cft-llm" / "audits" / "audit_report.schema.json"
        )
    repo_schema = Path(__file__).resolve().parents[2] / "audits" / "audit_report.schema.json"
    candidates.append(repo_schema)
    for p in candidates:
        if p.is_file():
            return json.loads(p.read_text(encoding="utf-8"))
    raise AuditSchemaError(
        f"audit_report.schema.json not found in any of {[str(c) for c in candidates]}",
        code="audit-schema-missing",
    )


def parse_and_validate_audit(
    audit_path: Path,
    crate_dir: Path,
    *,
    expected_payload_sha256: str | None = None,
    expected_cft_llm_commit: str | None = None,
    expected_paper_sha256: str | None = None,
    allow_stale: bool = False,
) -> ParsedAuditReport:
    """Parse and strictly validate a single `*.audit.md` report against the crate."""
    try:
        import yaml
    except ImportError as exc:
        raise AuditSchemaError(
            "PyYAML is required to parse audit report YAML frontmatter (`pip install pyyaml`).",
            code="audit-dependency-missing",
        ) from exc

    try:
        import jsonschema
    except ImportError as exc:
        raise AuditSchemaError(
            "jsonschema is required to validate audit reports (`pip install jsonschema`).",
            code="audit-dependency-missing",
        ) from exc

    crate_root = crate_dir.resolve()
    report_abs = audit_path.resolve()
    if not report_abs.is_file():
        raise AuditFrontmatterError(
            f"Audit report file not found: {report_abs}",
            code="audit-file-missing",
        )

    raw = report_abs.read_text(encoding="utf-8")
    match = FRONTMATTER_RE.match(raw)
    if not match:
        raise AuditFrontmatterError(
            f"{report_abs.name}: missing YAML frontmatter delimited by leading '---' ... '---'.",
            code="audit-frontmatter-missing",
        )

    fm_raw, body = match.group(1), match.group(2)
    try:
        loaded = yaml.safe_load(fm_raw)
    except Exception as exc:
        raise AuditFrontmatterError(
            f"{report_abs.name}: invalid YAML frontmatter: {exc}",
            code="audit-frontmatter-invalid",
        ) from exc

    if not isinstance(loaded, dict):
        raise AuditFrontmatterError(
            f"{report_abs.name}: YAML frontmatter must be a mapping.",
            code="audit-frontmatter-invalid",
        )

    fm = _normalize_yaml_scalars(loaded)

    # 1. Check for unfilled template placeholders anywhere in frontmatter or body
    fm_placeholders = _find_placeholders(fm)
    if fm_placeholders:
        raise AuditPlaceholderError(
            f"{report_abs.name}: unfilled template placeholder(s) in frontmatter: {fm_placeholders[:5]}",
            code="audit-placeholder-unfilled",
        )
    if PLACEHOLDER_RE.search(body):
        raise AuditPlaceholderError(
            f"{report_abs.name}: unfilled `<REPLACE...>` placeholder remains in Markdown body.",
            code="audit-placeholder-unfilled",
        )

    # 2. Validate frontmatter against JSON Schema Draft 2020-12
    schema = load_audit_schema(crate_root)
    validator = jsonschema.Draft202012Validator(schema)
    errors = sorted(validator.iter_errors(fm), key=lambda e: list(e.path))
    if errors:
        formatted = "; ".join(
            f"{'.'.join(str(x) for x in e.path) or '<root>'}: {e.message}"
            for e in errors[:5]
        )
        raise AuditSchemaError(
            f"{report_abs.name}: schema validation failed ({len(errors)} error(s)): {formatted}",
            code="audit-schema-invalid",
        )

    # 3. Verify all 10 mandatory claim IDs appear without duplicates
    seen_claims: list[str] = [c["claim_id"] for c in fm["claim_verifications"]]
    if len(seen_claims) != len(set(seen_claims)):
        raise AuditSchemaError(
            f"{report_abs.name}: duplicate claim_id in claim_verifications.",
            code="audit-schema-invalid",
        )
    missing_claims = [cid for cid in MANDATORY_CLAIM_IDS if cid not in seen_claims]
    if missing_claims:
        raise AuditSchemaError(
            f"{report_abs.name}: missing mandatory claim verification(s): {missing_claims}",
            code="audit-schema-invalid",
        )

    # 4. Verify all 8 mandatory Markdown sections exist and are non-empty
    sections = _parse_markdown_sections(body)
    for heading in MANDATORY_AUDIT_SECTIONS:
        if heading not in sections:
            raise AuditSectionError(
                f"{report_abs.name}: missing mandatory Markdown section {heading!r}",
                code="audit-missing-section",
            )
        if len(sections[heading].strip()) < 20:
            raise AuditSectionError(
                f"{report_abs.name}: mandatory section {heading!r} is too short (<20 chars).",
                code="audit-missing-section",
            )

    # 5. Verify internal consistency guardrails (anti-rubber-stamping / anti-fabrication)
    verdict = fm["overall_verdict"]
    open_blockers = [
        f["finding_id"]
        for f in fm["findings"]
        if f["status"] == "OPEN" and f["severity"] in ("CRITICAL", "MAJOR")
    ]
    if verdict == "PASS" and open_blockers:
        raise AuditSchemaError(
            f"{report_abs.name}: overall_verdict='PASS' contradicts open CRITICAL/MAJOR findings: {open_blockers}",
            code="audit-verdict-inconsistent",
        )

    open_critical = [
        f["finding_id"]
        for f in fm["findings"]
        if f["status"] == "OPEN" and f["severity"] == "CRITICAL"
    ]
    if verdict == "PASS_WITH_CAVEATS" and open_critical:
        raise AuditSchemaError(
            f"{report_abs.name}: overall_verdict='PASS_WITH_CAVEATS' contradicts open CRITICAL findings: {open_critical}",
            code="audit-verdict-inconsistent",
        )

    had_shell = bool(fm["auditor"]["execution_capabilities"]["had_shell_access"])
    if not had_shell:
        claimed_exec = [
            mc["check_id"]
            for mc in fm["mechanical_checks"]
            if mc["status"] in ("PASS", "FAIL")
        ]
        if claimed_exec:
            raise AuditSchemaError(
                f"{report_abs.name}: mechanical_checks {claimed_exec} marked PASS/FAIL while had_shell_access=false.",
                code="audit-verdict-inconsistent",
            )

    # 6. Verify every cited evidence path exists inside the crate (no hallucinated paths!)
    all_refs: list[tuple[str, str]] = []
    for cv in fm["claim_verifications"]:
        for ep in cv["evidence_paths"]:
            all_refs.append((cv["claim_id"], ep))
    for fd in fm["findings"]:
        for ep in fd["evidence_paths"]:
            all_refs.append((fd["finding_id"], ep))

    for owner_id, ep in all_refs:
        norm = ep.strip().replace("\\", "/")
        if norm.startswith("/") or ".." in Path(norm).parts or not norm:
            raise AuditEvidenceRefError(
                f"{report_abs.name}: {owner_id} cites invalid non-relative evidence path {ep!r}",
                code="audit-broken-evidence-ref",
            )
        resolved = (crate_root / norm).resolve()
        try:
            resolved.relative_to(crate_root)
        except ValueError as exc:
            raise AuditEvidenceRefError(
                f"{report_abs.name}: {owner_id} evidence path escapes crate root: {ep!r}",
                code="audit-broken-evidence-ref",
            ) from exc
        if not resolved.exists():
            raise AuditEvidenceRefError(
                f"{report_abs.name}: {owner_id} cites nonexistent crate path {ep!r}",
                code="audit-broken-evidence-ref",
            )

    # 7. Verify cryptographic binding to payload_manifest.json
    pm = load_payload_manifest(crate_root)
    if expected_payload_sha256 is None:
        expected_payload_sha256 = pm["payload_manifest_sha256"]
    expected_core_sha256 = pm.get("core_experiment_sha256")
    crate_profile = pm.get("crate_profile", "audit")
    if expected_cft_llm_commit is None:
        expected_cft_llm_commit = pm.get("cft_llm_commit")
    if expected_paper_sha256 is None:
        paper_meta = pm.get("files", {}).get("source/cft-llm/docs/cft-llm.pdf")
        if paper_meta:
            expected_paper_sha256 = paper_meta["sha256"]

    target = fm["target"]
    audited_profile = fm["auditor"]["execution_capabilities"]["crate_profile_audited"]
    if not allow_stale:
        direct_payload_match = target["audited_payload_sha256"] == expected_payload_sha256
        core_field = target.get("audited_core_sha256")
        cross_profile_core_match = (
            audited_profile == "audit"
            and crate_profile == "full"
            and expected_core_sha256 is not None
            and core_field == expected_core_sha256
        )
        if not (direct_payload_match or cross_profile_core_match):
            raise AuditPayloadDriftError(
                f"{report_abs.name}: audited_payload_sha256={target['audited_payload_sha256']} "
                f"!= crate payload_manifest_sha256={expected_payload_sha256} "
                f"(and audited_core_sha256={core_field} != core_experiment_sha256={expected_core_sha256})",
                code="audit-payload-drift",
            )
        if core_field is not None and expected_core_sha256 is not None and core_field != expected_core_sha256:
            raise AuditPayloadDriftError(
                f"{report_abs.name}: audited_core_sha256={core_field} "
                f"!= crate core_experiment_sha256={expected_core_sha256}",
                code="audit-payload-drift",
            )
        if expected_cft_llm_commit and target["cft_llm_commit"] != expected_cft_llm_commit:
            raise AuditPayloadDriftError(
                f"{report_abs.name}: cft_llm_commit={target['cft_llm_commit']} "
                f"!= crate cft_llm_commit={expected_cft_llm_commit}",
                code="audit-payload-drift",
            )
        if expected_paper_sha256 and target["paper_sha256"] != expected_paper_sha256:
            raise AuditPayloadDriftError(
                f"{report_abs.name}: paper_sha256={target['paper_sha256']} "
                f"!= crate paper sha256={expected_paper_sha256}",
                code="audit-payload-drift",
            )

    try:
        rel_posix = report_abs.relative_to(crate_root).as_posix()
    except ValueError:
        rel_posix = f"audits/reports/{report_abs.name}"

    return ParsedAuditReport(
        path=report_abs,
        rel_posix=rel_posix,
        sha256=sha256_file(report_abs),
        size_bytes=report_abs.stat().st_size,
        frontmatter=fm,
        body_markdown=body,
        section_texts=sections,
    )


def discover_audit_reports(crate_dir: Path) -> list[Path]:
    reports_dir = crate_dir / "audits" / "reports"
    if not reports_dir.is_dir():
        return []
    return sorted(p for p in reports_dir.glob("*.audit.md") if p.is_file())


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-") or "unknown"


def build_audit_graph_entities(
    audits: list[ParsedAuditReport],
) -> tuple[list[dict[str, Any]], list[dict[str, str]], list[dict[str, str]]]:
    """Create strict RO-Crate 1.2 JSON-LD entities for every validated audit report.

    Returns:
      - entities: list of JSON-LD nodes to append to `@graph`
      - file_refs: list of `{"@id": ...}` to attach to `audits/reports/` `hasPart`
      - review_refs: list of `{"@id": ...}` to attach to root Dataset (`"./"`) `review`
    """
    entities: list[dict[str, Any]] = []
    file_refs: list[dict[str, str]] = []
    review_refs: list[dict[str, str]] = []

    seen_orgs: set[str] = set()
    seen_models: set[str] = set()

    for audit in audits:
        fm = audit.frontmatter
        aud = fm["auditor"]
        provider = str(aud["provider"])
        org_id = f"#org-{_slug(provider)}"
        model_id_slug = _slug(f"{provider}-{aud['model_id']}")
        model_entity_id = f"#auditor-{model_id_slug}"
        review_id = f"#review-{audit.audit_id}"
        rating_id = f"#rating-{audit.audit_id}"
        action_id = f"#assess-{audit.audit_id}"

        if org_id not in seen_orgs:
            seen_orgs.add(org_id)
            provider_url = PROVIDER_URLS.get(provider.lower(), DEFAULT_REPO_URL)
            entities.append(
                {
                    "@id": org_id,
                    "@type": "Organization",
                    "name": provider,
                    "url": provider_url,
                }
            )

        if model_entity_id not in seen_models:
            seen_models.add(model_entity_id)
            provider_url = PROVIDER_URLS.get(provider.lower(), DEFAULT_REPO_URL)
            entities.append(
                {
                    "@id": model_entity_id,
                    "@type": "SoftwareApplication",
                    "name": aud["model_name"],
                    "identifier": aud["model_id"],
                    "version": aud["model_id"],
                    "softwareVersion": aud["model_id"],
                    "url": provider_url,
                    "publisher": {"@id": org_id},
                    "description": (
                        f"Frontier AI auditor model ({aud['model_name']}, harness: {aud['harness']})."
                    ),
                }
            )

        rating_val, rating_expl = VERDICT_RATING_MAP[audit.overall_verdict]
        sev = audit.severity_counts
        exec_summary = audit.section_texts.get(
            MANDATORY_AUDIT_SECTIONS[0],
            f"Audit verdict: {audit.overall_verdict}.",
        )
        short_summary = exec_summary.replace("\n", " ").strip()
        if len(short_summary) > 600:
            short_summary = short_summary[:597].rstrip() + "..."

        file_refs.append({"@id": audit.rel_posix})
        review_refs.append({"@id": review_id})

        entities.append(
            {
                "@id": audit.rel_posix,
                "@type": ["File", "CreativeWork"],
                "name": f"Adversarial Audit Report ({aud['model_name']}, {fm['audit_date']})",
                "description": (
                    f"Structured YAML+Markdown adversarial audit by {aud['model_name']} "
                    f"({aud['model_id']}). Overall verdict: {audit.overall_verdict}; "
                    f"reproducibility: {fm['reproducibility_verdict']}; "
                    f"findings: C={sev['CRITICAL']} M={sev['MAJOR']} Mod={sev['MODERATE']} "
                    f"Min={sev['MINOR']} Info={sev['INFO']}. "
                    f"Pinned to payload SHA-256 {fm['target']['audited_payload_sha256']}."
                ),
                "encodingFormat": "text/markdown",
                "contentSize": str(audit.size_bytes),
                "sha256": audit.sha256,
                "datePublished": fm["audit_date"],
                "mentions": {"@id": model_entity_id},
                "about": {"@id": "./"},
                "conformsTo": {"@id": "audits/audit_report.schema.json"},
            }
        )

        entities.append(
            {
                "@id": rating_id,
                "@type": "Rating",
                "name": f"Audit Rating ({audit.overall_verdict})",
                "bestRating": 4,
                "worstRating": 1,
                "ratingValue": rating_val,
                "ratingExplanation": f"{audit.overall_verdict}: {rating_expl}",
            }
        )

        entities.append(
            {
                "@id": review_id,
                "@type": "Review",
                "name": f"Independent Frontier Audit by {aud['model_name']} ({audit.overall_verdict})",
                "itemReviewed": {"@id": "./"},
                "author": {"@id": model_entity_id},
                "datePublished": fm["audit_date"],
                "reviewRating": {"@id": rating_id},
                "reviewBody": short_summary,
                "isBasedOn": {"@id": audit.rel_posix},
            }
        )

        entities.append(
            {
                "@id": action_id,
                "@type": "AssessAction",
                "name": f"Adversarial RO-Crate Audit ({aud['model_name']}, {audit.audit_id})",
                "description": (
                    f"Read-only adversarial scientific audit executed by {aud['model_name']} "
                    f"using {aud['harness']} against payload digest "
                    f"{fm['target']['audited_payload_sha256'][:16]}..."
                ),
                "actionStatus": "http://schema.org/CompletedActionStatus",
                "endTime": fm["audit_date"],
                "agent": {"@id": model_entity_id},
                "instrument": [
                    {"@id": "audits/AUDIT_TEMPLATE.md"},
                    {"@id": "audits/AUDITOR_INSTRUCTIONS.md"},
                    {"@id": "audits/audit_report.schema.json"},
                ],
                "object": {"@id": "./"},
                "result": [
                    {"@id": audit.rel_posix},
                    {"@id": review_id},
                ],
            }
        )

    return entities, file_refs, review_refs
