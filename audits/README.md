# Multi-Model Adversarial Audits (`cft-llm` RO-Crate)

This directory holds the audit specification, machine-validated template, and collected adversarial audit reports from frontier models retained inside the published `cft-llm` RO-Crate 1.2 object.

## Files

| File | Role |
|---|---|
| [`AUDITOR_INSTRUCTIONS.md`](AUDITOR_INSTRUCTIONS.md) | Read-only adversarial audit protocol, exact mechanical verification commands, and verdict/severity rubric |
| [`AUDIT_TEMPLATE.md`](AUDIT_TEMPLATE.md) | Single-file YAML-frontmatter + Markdown template for each frontier model to fill in one shot |
| [`audit_report.schema.json`](audit_report.schema.json) | JSON Schema (Draft 2020-12) validating every submitted audit report's structured frontmatter |
| [`archive/`](archive/) | Verbatim prior external audit reports & remediation responses (`round1-d333629`, `round2-762aca7`, `round3-26ba9a0`) |
| [`reports/`](reports/) | Drop-in folder for completed `*.audit.md` reports from frontier models |

## Two-Tier Cryptographic Binding (Why Adding Audits Never Breaks Earlier Audits)

The `cft-llm` RO-Crate separates cryptographic integrity into two manifests:

1. **`payload_manifest.json` (`payload_manifest_sha256` & `core_experiment_sha256`):** Covers **all experimental payload files** (`source/`, `artifacts/`, `environment/`, `REPRODUCE.md`, and the audit templates/schema), **excluding** `audits/reports/*.audit.md`, `ro-crate-metadata.json`, `ro-crate-preview.html`, `payload_manifest.json`, and `crate_manifest.json`.
   - Every frontier-model audit report pins both `target.audited_payload_sha256` and `target.audited_core_sha256`.
   - `core_experiment_sha256` hashes all profile-invariant, git-independent experiment files (including `artifacts/models/SHA256SUMS.txt` binding all 42 LoRA adapters), so reports completed against the lightweight 123 MB `audit` crate transfer cryptographically verified into the 3.8 GB `full` publication crate.
   - Adding a second, third, or fourth frontier model's report into `audits/reports/` never invalidates earlier models' cryptographic attestation.
   - Modifying even a single byte of code, data, paper, or evaluation transcripts invalidates both digests and causes `register-audits` / `validate` to refuse stale audits loudly (`audit-payload-drift`).
2. **`crate_manifest.json` (`crate_manifest_sha256`):** Covers **every file** in the sealed crate — payload, all registered `audits/reports/*.audit.md`, `ro-crate-metadata.json`, and `ro-crate-preview.html` — for publication checksum verification (Zenodo / OSF / GitHub Release).

## Workflow

```bash
# 1. Build the candidate RO-Crate (lightweight audit crate + full 4 GB publication crate)
bash scripts/build_rocrate.sh

# 2. Hand the audit crate (or full crate) + audits/AUDITOR_INSTRUCTIONS.md + audits/AUDIT_TEMPLATE.md
#    to each frontier model; save each filled report as:
#      <crate>/audits/reports/<YYYY-MM-DD>-<model-slug>.audit.md
#    (and optionally copy into repo audits/reports/ so git tracks the provenance too).

# 3. Validate a single report mechanically (schema, mandatory sections, evidence paths, payload hash)
python -m cft_llm.rocrate verify-audit <crate_dir> <crate_dir>/audits/reports/<file>.audit.md

# 4. Ingest all reports in <crate_dir>/audits/reports/ into ro-crate-metadata.json (as Schema.org
#    Review + AssessAction entities), regenerate ro-crate-preview.html, reseal crate_manifest.json,
#    validate against RO-Crate 1.2 (`roc-validator`), and rebuild the publication .zip:
python -m cft_llm.rocrate register-audits <crate_dir> --zip
```
