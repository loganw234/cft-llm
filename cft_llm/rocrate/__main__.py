"""CLI entrypoint for building, auditing, sealing, and validating cft-llm RO-Crate 1.2 objects.

Examples:
  python -m cft_llm.rocrate build --out-dir /root/cft-llm-work/ro-crate/cft-llm-v1.0.0-audit --no-adapters --zip
  python -m cft_llm.rocrate build --out-dir /root/cft-llm-work/ro-crate/cft-llm-v1.0.0-full --zip
  python -m cft_llm.rocrate verify-audit <crate_dir> <audit_report.audit.md>
  python -m cft_llm.rocrate register-audits <crate_dir> --zip
  python -m cft_llm.rocrate validate <crate_dir>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from ..authority import DEFAULT_WORK_DIR
from .audits import parse_and_validate_audit
from .builder import REPO_ROOT, build_crate, register_audits, validate_crate
from .schema import (
    AuthorMetadata,
    CrateError,
    DEFAULT_AUTHOR_EMAILS,
    DEFAULT_AUTHOR_NAME,
    DEFAULT_AUTHOR_ORCID,
    DEFAULT_CRATE_VERSION,
)


def _add_author_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--author-name", default=DEFAULT_AUTHOR_NAME)
    p.add_argument("--author-orcid", default=DEFAULT_AUTHOR_ORCID)
    p.add_argument(
        "--author-email",
        action="append",
        dest="author_emails",
        help="Author email (repeatable; defaults to logan@loganw.dev and logan@improperaperture.com).",
    )
    p.add_argument("--affiliation", default=None)
    p.add_argument("--doi", default=None, help="Optional publication DOI URL (e.g. https://doi.org/10.5281/zenodo.XXXX).")
    p.add_argument("--date-published", default=None, help="ISO-8601 publication date (YYYY-MM-DD).")


def _author_from_args(args: argparse.Namespace) -> AuthorMetadata:
    emails = tuple(args.author_emails) if args.author_emails else DEFAULT_AUTHOR_EMAILS
    return AuthorMetadata(
        name=args.author_name,
        orcid=args.author_orcid or None,
        emails=emails,
        affiliation=args.affiliation,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m cft_llm.rocrate",
        description="Build, audit, seal, and validate cft-llm RO-Crate 1.2 research objects.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    # build
    p_build = sub.add_parser("build", help="Assemble a complete or lightweight RO-Crate 1.2 bundle.")
    p_build.add_argument("--out-dir", type=Path, required=True, help="Output RO-Crate directory.")
    p_build.add_argument("--repo-dir", type=Path, default=REPO_ROOT)
    p_build.add_argument("--cft-fp256-dir", type=Path, default=None)
    p_build.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    p_build.add_argument("--release-dir", type=Path, default=None)
    p_build.add_argument(
        "--no-adapters",
        action="store_true",
        help="Build lightweight ~140 MB audit crate linking the 3.76 GB LoRA adapters via external Release v1.0.0 URLs.",
    )
    p_build.add_argument("--zip", action="store_true", dest="make_zip", help="Also write <out-dir>.zip.")
    p_build.add_argument("--crate-version", default=DEFAULT_CRATE_VERSION)
    p_build.add_argument("--allow-dirty", action="store_true", help="Allow building from a repo with uncommitted changes.")
    p_build.add_argument("--add-audit", type=Path, action="append", default=[], help="Copy audit report(s) into audits/reports/ before sealing.")
    p_build.add_argument("--required-only", action="store_true", help="Check RO-Crate 1.2 REQUIRED rules only (skip RECOMMENDED warnings).")
    p_build.add_argument("--skip-roc-validator", action="store_true", help="Skip external roc-validator check.")
    _add_author_args(p_build)

    # verify-audit
    p_va = sub.add_parser("verify-audit", help="Mechanically validate a single frontier-model *.audit.md report against a crate.")
    p_va.add_argument("crate_dir", type=Path)
    p_va.add_argument("audit_file", type=Path)
    p_va.add_argument("--allow-stale", action="store_true", help="Do not fail on audited_payload_sha256 drift (diagnostic only).")

    # register-audits
    p_reg = sub.add_parser("register-audits", help="Ingest and validate audits/reports/*.audit.md into ro-crate-metadata.json and reseal.")
    p_reg.add_argument("crate_dir", type=Path)
    p_reg.add_argument("--add-audit", type=Path, action="append", default=[], help="Copy audit report(s) into <crate>/audits/reports/ before sealing.")
    p_reg.add_argument("--zip", action="store_true", dest="make_zip", help="Rebuild <crate_dir>.zip after resealing.")
    p_reg.add_argument("--allow-stale", action="store_true")
    p_reg.add_argument("--required-only", action="store_true")
    p_reg.add_argument("--skip-roc-validator", action="store_true")
    p_reg.add_argument("--doi", default=None)
    p_reg.add_argument("--date-published", default=None)

    # validate
    p_val = sub.add_parser("validate", help="Run full integrity, manifest, leak-scan, audit, and RO-Crate 1.2 validation.")
    p_val.add_argument("crate_dir", type=Path)
    p_val.add_argument("--allow-stale-audits", action="store_true")
    p_val.add_argument("--required-only", action="store_true")
    p_val.add_argument("--skip-roc-validator", action="store_true")
    p_val.add_argument(
        "--check-remote-urls",
        action="store_true",
        help="Also HTTP-probe external Web Data Entity URLs (enable once GitHub Release / Zenodo is public).",
    )

    args = parser.parse_args(argv)
    try:
        if args.cmd == "build":
            res = build_crate(
                out_dir=args.out_dir,
                repo_dir=args.repo_dir,
                cft_fp256_dir=args.cft_fp256_dir,
                work_dir=args.work_dir,
                release_dir=args.release_dir,
                include_adapters=not args.no_adapters,
                make_zip=args.make_zip,
                crate_version=args.crate_version,
                date_published=args.date_published,
                author=_author_from_args(args),
                doi=args.doi,
                allow_dirty=args.allow_dirty,
                extra_audits=args.add_audit,
                strict_roc_validator=not args.required_only,
                skip_roc_validator=args.skip_roc_validator,
            )
            print(json.dumps(res, indent=2))
            return 0

        if args.cmd == "verify-audit":
            parsed = parse_and_validate_audit(
                args.audit_file,
                args.crate_dir,
                allow_stale=args.allow_stale,
            )
            print(
                json.dumps(
                    {
                        "ok": True,
                        "audit_id": parsed.audit_id,
                        "file": parsed.rel_posix,
                        "model_name": parsed.frontmatter["auditor"]["model_name"],
                        "model_id": parsed.frontmatter["auditor"]["model_id"],
                        "overall_verdict": parsed.overall_verdict,
                        "reproducibility_verdict": parsed.frontmatter["reproducibility_verdict"],
                        "severity_counts": parsed.severity_counts,
                        "audited_payload_sha256": parsed.frontmatter["target"]["audited_payload_sha256"],
                    },
                    indent=2,
                )
            )
            return 0

        if args.cmd == "register-audits":
            res = register_audits(
                args.crate_dir,
                add_audits=args.add_audit,
                make_zip=args.make_zip,
                doi=args.doi,
                date_published_override=args.date_published,
                allow_stale=args.allow_stale,
                strict_roc_validator=not args.required_only,
                skip_roc_validator=args.skip_roc_validator,
            )
            print(json.dumps(res, indent=2))
            return 0

        if args.cmd == "validate":
            res = validate_crate(
                args.crate_dir,
                allow_stale_audits=args.allow_stale_audits,
                strict_recommended=not args.required_only,
                skip_roc_validator=args.skip_roc_validator,
                check_remote_urls=args.check_remote_urls,
            )
            print(json.dumps(res, indent=2))
            return 0

    except CrateError as exc:
        print(f"REFUSED [{exc.code}]: {exc}", file=sys.stderr)
        return 2

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
