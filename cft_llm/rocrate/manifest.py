"""Two-tier cryptographic manifests and secret-leak scanning for cft-llm RO-Crate.

Tier 1 (`payload_manifest.json` -> `payload_manifest_sha256`):
  Hashes every immutable experimental payload file (source, artifacts, environment,
  REPRODUCE.md, audit templates/schema), excluding `audits/reports/`,
  `ro-crate-metadata.json`, `ro-crate-preview.html`, `payload_manifest.json`, and
  `crate_manifest.json`. Frontier-model audit reports pin `audited_payload_sha256`
  to this digest so registering multiple audit reports never invalidates earlier
  audits, while any 1-byte edit to the experiment payload triggers `audit-payload-drift`.

Tier 2 (`crate_manifest.json` -> `crate_manifest_sha256`):
  Hashes every file in the sealed crate (including registered audit reports,
  `ro-crate-metadata.json`, `ro-crate-preview.html`, and `payload_manifest.json`).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
from typing import Any

from .schema import CrateIntegrityError, CrateSecretLeakError

SEAL_LAYER_TOP_FILES: frozenset[str] = frozenset(
    {
        "ro-crate-metadata.json",
        "ro-crate-preview.html",
        "payload_manifest.json",
        "crate_manifest.json",
    }
)

FORBIDDEN_FILENAMES: frozenset[str] = frozenset(
    {
        ".env",
        ".deepseek.env",
        ".runpod.env",
        "id_rsa",
        "id_ed25519",
    }
)

FORBIDDEN_SUFFIXES: tuple[str, ...] = (".env", ".pem", ".key")
FORBIDDEN_DIRS: frozenset[str] = frozenset(
    {"__pycache__", ".pytest_cache", "unsloth_compiled_cache"}
)

SECRET_CONTENT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("openai_or_deepseek_key", re.compile(r"\bsk-[A-Za-z0-9]{20,}\b")),
    ("runpod_key", re.compile(r"\brpa_[A-Za-z0-9]{20,}\b")),
    ("github_pat", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{24,}\b")),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b")),
    ("hf_token", re.compile(r"\bhf_[A-Za-z0-9]{24,}\b")),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("private_key_header", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
)

TEXT_SCAN_SUFFIXES: frozenset[str] = frozenset(
    {
        ".py",
        ".sh",
        ".md",
        ".txt",
        ".json",
        ".jsonl",
        ".yaml",
        ".yml",
        ".toml",
        ".cfg",
        ".ini",
        ".html",
        ".jinja",
        ".cftl",
        ".cfta",
    }
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def canonical_digest(file_hashes: dict[str, str]) -> str:
    payload = json.dumps(file_hashes, sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )
    return hashlib.sha256(payload).hexdigest()


ADAPTER_TAR_PREFIXES: frozenset[str] = frozenset(
    {
        "artifacts/models/local-lora-adapters-18.tar.gz",
        "artifacts/models/phase3-lora-adapters-4b-12.tar.gz",
        "artifacts/models/phase3-lora-adapters-1.7b-12.tar.gz",
    }
)


VOLATILE_GIT_STAT_CACHES: frozenset[str] = frozenset(
    {
        "source/cft-llm/.git/index",
        "source/cft-fp256/.git/index",
    }
)


def is_volatile_git_stat_cache(rel_posix: str) -> bool:
    """Return True ONLY for the two packaged repos' `.git/index` stat caches (Round 2 & 3 F-08).

    Every tracked file in `source/` plus `.git/HEAD`, `.git/objects/`, `.git/refs/`,
    and `.git/config` remains individually hashed in both Tier-1 and Tier-2 manifests;
    strictly limiting the exemption to `source/cft-llm/.git/index` and
    `source/cft-fp256/.git/index` ensures a planted `artifacts/evals/.git/index`
    is caught as `crate-untracked-file`.
    """
    return rel_posix in VOLATILE_GIT_STAT_CACHES


def is_seal_layer_path(rel_posix: str) -> bool:
    if rel_posix in SEAL_LAYER_TOP_FILES:
        return True
    if rel_posix.startswith("audits/reports/") and rel_posix.endswith(".audit.md"):
        return True
    return False


def is_core_experiment_path(rel_posix: str) -> bool:
    """Return True for profile-invariant, git-independent experiment payload files.

    Shared identically across `audit` and `full` crates built from the same commit
    (and includes `artifacts/models/SHA256SUMS.txt`, which binds all 42 LoRA adapters).
    """
    if is_seal_layer_path(rel_posix):
        return False
    if rel_posix in ADAPTER_TAR_PREFIXES:
        return False
    parts = rel_posix.split("/")
    if ".git" in parts:
        return False
    return True


def _iter_crate_files(crate_dir: Path) -> list[tuple[str, Path]]:
    root = crate_dir.resolve()
    items: list[tuple[str, Path]] = []
    for p in root.rglob("*"):
        if p.is_file():
            rel = p.relative_to(root).as_posix()
            items.append((rel, p))
    items.sort(key=lambda pair: pair[0])
    return items


def scan_for_leaks(crate_dir: Path) -> list[str]:
    """Refuse secret files, API key literals, or build caches inside the crate."""
    root = crate_dir.resolve()
    checked = 0
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root).as_posix()
        parts = rel.split("/")
        if p.is_dir():
            if p.name in FORBIDDEN_DIRS:
                raise CrateSecretLeakError(
                    f"Forbidden cache directory found in crate: {rel}",
                    code="crate-cache-leak",
                )
            continue

        # Skip git internal packfiles / objects for text scanning, but still check filenames.
        if p.name in FORBIDDEN_FILENAMES or any(
            p.name.endswith(sfx) for sfx in FORBIDDEN_SUFFIXES
        ):
            raise CrateSecretLeakError(
                f"Forbidden secret/env file found in crate: {rel}",
                code="crate-secret-leak",
            )

        if ".git" in parts:
            continue

        if p.suffix.lower() in TEXT_SCAN_SUFFIXES and p.stat().st_size <= 2 * 1024 * 1024:
            checked += 1
            try:
                text = p.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            for label, pat in SECRET_CONTENT_PATTERNS:
                if pat.search(text):
                    raise CrateSecretLeakError(
                        f"Potential secret ({label}) detected in crate file: {rel}",
                        code="crate-secret-leak",
                    )
    return [f"scanned_text_files={checked}"]


def build_payload_manifest(
    crate_dir: Path,
    *,
    crate_version: str,
    crate_profile: str,
    cft_llm_commit: str,
    cft_fp256_commit: str,
) -> dict[str, Any]:
    """Compute immutable Tier-1 payload manifest covering all non-seal-layer files."""
    files_meta: dict[str, dict[str, Any]] = {}
    digest_map: dict[str, str] = {}
    core_digest_map: dict[str, str] = {}
    total_bytes = 0

    for rel, path in _iter_crate_files(crate_dir):
        if is_seal_layer_path(rel) or is_volatile_git_stat_cache(rel):
            continue
        digest = sha256_file(path)
        size = path.stat().st_size
        files_meta[rel] = {"sha256": digest, "bytes": size}
        digest_map[rel] = digest
        if is_core_experiment_path(rel):
            core_digest_map[rel] = digest
        total_bytes += size

    manifest = {
        "schema_version": 1,
        "manifest_type": "payload",
        "crate_name": "cft-llm",
        "crate_version": crate_version,
        "crate_profile": crate_profile,
        "cft_llm_commit": cft_llm_commit,
        "cft_fp256_commit": cft_fp256_commit,
        "file_count": len(files_meta),
        "core_file_count": len(core_digest_map),
        "total_bytes": total_bytes,
        "payload_manifest_sha256": canonical_digest(digest_map),
        "core_experiment_sha256": canonical_digest(core_digest_map),
        "files": files_meta,
    }
    return manifest


def write_payload_manifest(crate_dir: Path, manifest: dict[str, Any]) -> Path:
    out = crate_dir / "payload_manifest.json"
    out.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return out


def build_crate_manifest(
    crate_dir: Path,
    *,
    payload_manifest: dict[str, Any],
    registered_audits: list[str],
) -> dict[str, Any]:
    """Compute Tier-2 final sealed manifest covering every file except crate_manifest.json."""
    files_meta: dict[str, dict[str, Any]] = {}
    digest_map: dict[str, str] = {}
    total_bytes = 0

    for rel, path in _iter_crate_files(crate_dir):
        if rel == "crate_manifest.json" or is_volatile_git_stat_cache(rel):
            continue
        digest = sha256_file(path)
        size = path.stat().st_size
        files_meta[rel] = {"sha256": digest, "bytes": size}
        digest_map[rel] = digest
        total_bytes += size

    return {
        "schema_version": 1,
        "manifest_type": "crate_seal",
        "crate_name": payload_manifest["crate_name"],
        "crate_version": payload_manifest["crate_version"],
        "crate_profile": payload_manifest["crate_profile"],
        "cft_llm_commit": payload_manifest["cft_llm_commit"],
        "cft_fp256_commit": payload_manifest["cft_fp256_commit"],
        "payload_manifest_sha256": payload_manifest["payload_manifest_sha256"],
        "registered_audit_count": len(registered_audits),
        "registered_audits": list(registered_audits),
        "file_count": len(files_meta),
        "total_bytes": total_bytes,
        "crate_manifest_sha256": canonical_digest(digest_map),
        "files": files_meta,
    }


def write_crate_manifest(crate_dir: Path, manifest: dict[str, Any]) -> Path:
    out = crate_dir / "crate_manifest.json"
    out.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return out


def load_payload_manifest(crate_dir: Path) -> dict[str, Any]:
    path = crate_dir / "payload_manifest.json"
    if not path.is_file():
        raise CrateIntegrityError(
            f"Missing payload_manifest.json in {crate_dir}",
            code="crate-manifest-missing",
        )
    return json.loads(path.read_text(encoding="utf-8"))


def verify_manifests(crate_dir: Path) -> dict[str, Any]:
    """Verify both payload_manifest.json and crate_manifest.json byte-for-byte."""
    root = crate_dir.resolve()
    payload_path = root / "payload_manifest.json"
    crate_path = root / "crate_manifest.json"

    if not payload_path.is_file():
        raise CrateIntegrityError(
            f"Missing payload_manifest.json in {root}",
            code="crate-manifest-missing",
        )
    if not crate_path.is_file():
        raise CrateIntegrityError(
            f"Missing crate_manifest.json in {root}",
            code="crate-manifest-missing",
        )

    payload_m = json.loads(payload_path.read_text(encoding="utf-8"))
    crate_m = json.loads(crate_path.read_text(encoding="utf-8"))

    # 1. Verify Tier-1 payload manifest
    actual_payload_files = {
        rel: p
        for rel, p in _iter_crate_files(root)
        if not is_seal_layer_path(rel) and not is_volatile_git_stat_cache(rel)
    }
    expected_payload = payload_m.get("files", {})
    missing_payload = sorted(set(expected_payload) - set(actual_payload_files))
    extra_payload = sorted(set(actual_payload_files) - set(expected_payload))
    if missing_payload:
        raise CrateIntegrityError(
            f"Missing payload file(s): {missing_payload[:5]}",
            code="crate-missing-file",
        )
    if extra_payload:
        raise CrateIntegrityError(
            f"Untracked payload file(s) not in payload_manifest.json: {extra_payload[:5]}",
            code="crate-untracked-file",
        )

    recomputed_payload_hashes: dict[str, str] = {}
    recomputed_core_hashes: dict[str, str] = {}
    for rel, meta in sorted(expected_payload.items()):
        actual_hash = sha256_file(actual_payload_files[rel])
        if actual_hash != meta["sha256"]:
            raise CrateIntegrityError(
                f"Payload SHA-256 mismatch for {rel}: expected {meta['sha256']}, got {actual_hash}",
                code="crate-manifest-mismatch",
            )
        recomputed_payload_hashes[rel] = actual_hash
        if is_core_experiment_path(rel):
            recomputed_core_hashes[rel] = actual_hash

    recomputed_payload_digest = canonical_digest(recomputed_payload_hashes)
    if recomputed_payload_digest != payload_m.get("payload_manifest_sha256"):
        raise CrateIntegrityError(
            "payload_manifest_sha256 digest does not match files table",
            code="crate-manifest-mismatch",
        )
    recomputed_core_digest = canonical_digest(recomputed_core_hashes)
    if "core_experiment_sha256" in payload_m and recomputed_core_digest != payload_m["core_experiment_sha256"]:
        raise CrateIntegrityError(
            "core_experiment_sha256 digest does not match core files table",
            code="crate-manifest-mismatch",
        )

    # 2. Verify Tier-2 crate seal manifest
    actual_all_files = {
        rel: p
        for rel, p in _iter_crate_files(root)
        if rel != "crate_manifest.json" and not is_volatile_git_stat_cache(rel)
    }
    expected_all = crate_m.get("files", {})
    missing_all = sorted(set(expected_all) - set(actual_all_files))
    extra_all = sorted(set(actual_all_files) - set(expected_all))
    if missing_all:
        raise CrateIntegrityError(
            f"Missing sealed crate file(s): {missing_all[:5]}",
            code="crate-missing-file",
        )
    if extra_all:
        raise CrateIntegrityError(
            f"Untracked file(s) not in crate_manifest.json: {extra_all[:5]}",
            code="crate-untracked-file",
        )

    recomputed_all_hashes: dict[str, str] = {}
    for rel, meta in sorted(expected_all.items()):
        actual_hash = sha256_file(actual_all_files[rel])
        if actual_hash != meta["sha256"]:
            raise CrateIntegrityError(
                f"Crate SHA-256 mismatch for {rel}: expected {meta['sha256']}, got {actual_hash}",
                code="crate-manifest-mismatch",
            )
        recomputed_all_hashes[rel] = actual_hash

    recomputed_crate_digest = canonical_digest(recomputed_all_hashes)
    if recomputed_crate_digest != crate_m.get("crate_manifest_sha256"):
        raise CrateIntegrityError(
            "crate_manifest_sha256 digest does not match files table",
            code="crate-manifest-mismatch",
        )

    if crate_m.get("payload_manifest_sha256") != recomputed_payload_digest:
        raise CrateIntegrityError(
            "crate_manifest.json payload_manifest_sha256 disagrees with payload_manifest.json",
            code="crate-manifest-mismatch",
        )

    return {
        "payload_file_count": len(recomputed_payload_hashes),
        "payload_manifest_sha256": recomputed_payload_digest,
        "core_experiment_sha256": recomputed_core_digest,
        "crate_file_count": len(recomputed_all_hashes),
        "crate_manifest_sha256": recomputed_crate_digest,
        "registered_audit_count": crate_m.get("registered_audit_count", 0),
    }
