"""RO-Crate 1.2 builder, audit registrar, zip packager, and validator for cft-llm.

Builds either:
  - `full` profile (~4.0 GB): completely self-contained archival publication crate
    including source/cft-llm, pinned source/cft-fp256, verified training corpus,
    all 182 cloud + local + frontier eval archives, training & orchestration logs,
    mechanical verification receipt, environment lockfiles, paper PDF + figures,
    all 42 LoRA adapter archives, and the multi-model adversarial audit kit.
  - `audit` profile (`--no-adapters`, ~140 MB): identical reproducible experiment
    payload minus the 3.76 GB LoRA adapter tarballs, which are instead linked as
    external RO-Crate 1.2 Web Data Entities pointing to GitHub Release v1.0.0 URLs
    with exact SHA-256 digests and byte sizes.
"""

from __future__ import annotations

from contextlib import contextmanager
import datetime as dt
import gzip
import importlib.metadata
import json
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from typing import Any
import zipfile

from ..authority import (
    CFT_FP256_COMMIT,
    CFT_LANG_VERSION,
    DEFAULT_WORK_DIR,
    default_cft_fp256_dir,
    load_authority,
    read_git_head,
)
from .audits import (
    ParsedAuditReport,
    build_audit_graph_entities,
    discover_audit_reports,
    parse_and_validate_audit,
)
from .manifest import (
    build_crate_manifest,
    build_payload_manifest,
    load_payload_manifest,
    scan_for_leaks,
    sha256_file,
    verify_manifests,
    write_crate_manifest,
    write_payload_manifest,
)
from .preview import render_preview_html
from .schema import (
    ADAPTER_ARCHIVES,
    APACHE2_LICENSE_URI,
    AuthorMetadata,
    CFT_FP256_REPO_URL,
    CrateArtifactMissingError,
    CrateError,
    CrateValidationError,
    DEFAULT_CRATE_VERSION,
    DEFAULT_RELEASE_BASE_URL,
    DEFAULT_RELEASE_TAG,
    DEFAULT_REPO_URL,
    HONEST_FRAMEWORK_URL,
    MIT_LICENSE_URI,
    RO_CRATE_CONTEXT,
    RO_CRATE_SPEC_URI,
    RO_CRATE_VERSION,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
PRECOMPRESSED_SUFFIXES: frozenset[str] = frozenset(
    {".gz", ".tgz", ".zip", ".xz", ".bz2", ".zst", ".png", ".jpg", ".jpeg", ".pdf", ".safetensors"}
)

PAPER_FIGURES: tuple[tuple[str, str], ...] = (
    ("overview_scoreboard.png", "Benchmark v1 Overview Scoreboard (1.7B & 4B across all arms/stages)"),
    ("abstraction_transfer.png", "Cross-Abstraction Transfer (.cftl vs .cfta vs combined)"),
    ("failure_modes.png", "Mechanical Failure Modes Breakdown"),
    ("frontier_comparison.png", "Local SLMs vs Zero-Shot Frontier & External Models"),
    ("multiseed_v2_scoreboard.png", "Multi-Seed benchmark_v2 Scoreboard (pass@1/5 & 16k lift)"),
    ("scaling_and_quantization.png", "Qwen3 Zero-Shot Scaling Ladder & Qwen4 BF16 vs 4-Bit Parity"),
    ("train_multiseed_replication.png", "Phase 3 4-Arm x 3-Seed Independent Training Replication"),
)


@contextmanager
def _no_bytecode():
    prev = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        yield
    finally:
        sys.dont_write_bytecode = prev


def _git_is_dirty(repo_dir: Path) -> bool:
    proc = subprocess.run(
        ["git", "-C", str(repo_dir), "status", "--porcelain"],
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.returncode != 0 or bool(proc.stdout.strip())


def _shallow_clone_commit(src_repo: Path, dst_dir: Path, expected_commit: str | None = None) -> str:
    """Create a clean, single-commit detached git checkout at dst_dir with no stale origin."""
    src_abs = src_repo.resolve()
    actual_head = read_git_head(src_abs)
    if expected_commit is not None and actual_head != expected_commit:
        raise CrateError(
            f"Git HEAD of {src_abs} is {actual_head}, expected {expected_commit}",
            code="crate-commit-mismatch",
        )

    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)

    file_uri = src_abs.as_uri()
    cmds = [
        ["git", "init", "-q", str(dst_dir)],
        ["git", "-C", str(dst_dir), "fetch", "-q", "--depth", "1", file_uri, "HEAD"],
        ["git", "-C", str(dst_dir), "checkout", "-q", "--detach", "FETCH_HEAD"],
    ]
    for cmd in cmds:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise CrateError(
                f"Git snapshot command failed ({' '.join(cmd)}): {proc.stderr.strip()}",
                code="crate-git-snapshot-failed",
            )

    # Remove FETCH_HEAD / ORIG_HEAD transient refs if present? Keep HEAD cleanly detached.
    cloned_head = read_git_head(dst_dir)
    if cloned_head != actual_head:
        raise CrateError(
            f"Cloned HEAD {cloned_head} != source HEAD {actual_head}",
            code="crate-git-snapshot-failed",
        )
    return cloned_head


def _rewrite_sha256sums_text(
    raw_text: str,
    *,
    sanitized_cloud_sha: str | None = None,
    packaged_pdf_sha: str | None = None,
) -> str:
    """Update superseded cloud tarball & paper PDF digests in SHA256SUMS.txt (Round 1 F-06, Round 3 F-09)."""
    sums_lines: list[str] = []
    for raw_ln in raw_text.splitlines():
        parts = raw_ln.strip().split()
        target_name = parts[1].lstrip("*") if len(parts) >= 2 else ""
        if (
            sanitized_cloud_sha
            and target_name == "cloud-eval-v2-182-runs.tar.gz"
            and parts[0].lower() != sanitized_cloud_sha
        ):
            sums_lines.append(
                f"# Original v1.0.0 cloud-eval-v2-182-runs.tar.gz SHA-256 (pre-F-06 hygiene): {parts[0].lower()}"
            )
            sums_lines.append(f"{sanitized_cloud_sha}  cloud-eval-v2-182-runs.tar.gz")
        elif (
            packaged_pdf_sha
            and target_name.lower().endswith(".pdf")
            and (parts[0].lower() != packaged_pdf_sha or target_name != "source/cft-llm/docs/cft-llm.pdf")
        ):
            sums_lines.append(
                f"# Superseded v1.0.0 {target_name} SHA-256 (fea1609): {parts[0].lower()}"
            )
            sums_lines.append(f"{packaged_pdf_sha}  source/cft-llm/docs/cft-llm.pdf")
        else:
            sums_lines.append(raw_ln)
    return "\n".join(sums_lines) + "\n"


def _parse_sha256sums(path: Path) -> dict[str, str]:
    sums: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) >= 2:
            sums[parts[1].lstrip("*")] = parts[0].lower()
    return sums


def _create_deterministic_tar_gz(out_tar: Path, items: list[tuple[Path, str]]) -> int:
    """Create a bit-for-bit deterministic gzip tarball (mtime=0 header) from sorted items."""
    out_tar.parent.mkdir(parents=True, exist_ok=True)
    sorted_items = sorted(items, key=lambda pair: pair[1])
    with out_tar.open("wb") as raw_fh:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw_fh, mtime=0) as gz_fh:
            with tarfile.open(fileobj=gz_fh, mode="w") as tf:
                for src, arcname in sorted_items:
                    info = tf.gettarinfo(str(src), arcname=arcname)
                    info.uid = 0
                    info.gid = 0
                    info.uname = "root"
                    info.gname = "root"
                    info.mtime = 0
                    with src.open("rb") as fh:
                        tf.addfile(info, fh)
    return len(sorted_items)


def _collect_local_training_logs(work_dir: Path, out_tar: Path) -> int:
    items: list[tuple[Path, str]] = []
    runs_root = work_dir / "runs"
    for stage_dir_name in ("sft", "grpo", "grpo_v2", "star"):
        stage_dir = runs_root / stage_dir_name
        if not stage_dir.is_dir():
            continue
        for run_dir in sorted(stage_dir.iterdir()):
            if not run_dir.is_dir():
                continue
            for p in sorted(run_dir.iterdir()):
                if p.is_file() and (p.suffix in (".log", ".json")):
                    arc = f"local_training_logs/{stage_dir_name}/{run_dir.name}/{p.name}"
                    items.append((p, arc))
    return _create_deterministic_tar_gz(out_tar, items)


def _collect_cloud_orchestration_logs(work_dir: Path, out_tar: Path) -> int:
    items: list[tuple[Path, str]] = []
    logs_dir = work_dir / "cloud_downloads" / "logs"
    if logs_dir.is_dir():
        for p in sorted(logs_dir.rglob("*")):
            if p.is_file():
                rel = p.relative_to(logs_dir).as_posix()
                items.append((p, f"cloud_orchestration_logs/{rel}"))
    return _create_deterministic_tar_gz(out_tar, items)


def _stage_sanitized_cloud_eval_tar(
    src_tar: Path,
    dst_tar: Path,
    canonical_cloud_v2_json: Path,
) -> dict[str, int]:
    """Build a deterministic, archive-hygienic cloud-eval-v2-182-runs.tar.gz (F-06).

    Preserves every raw pre-audit transcript (`*.raw_before_audit.*`) while fixing:
      1. Moves superseded top-level `cloud_runs/cloud_v2_results.json` (which held
         withdrawn Qwen4 scores) to `cloud_runs/historical/cloud_v2_results.raw_before_audit.json`
         and places the canonical audited `docs/cloud_v2_results.json` at `cloud_runs/cloud_v2_results.json`.
      2. Clears obsolete top-level `canonical_hash`/`metrics` on the 77 rescored
         Qwen4 `unclosed-think` refusal rows (full pre-audit rows remain in
         `results.raw_before_audit.jsonl`).
      3. Standardizes reversed `<language>:<family>` `by_cell` keys on rescored
         Qwen4 summaries to canonical `<family>:<language>`.
    """
    n_cleared_rows = 0
    n_norm_summaries = 0
    moved_stale_agg = 0

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        with tarfile.open(src_tar, "r:gz") as tf:
            tf.extractall(tmp)

        runs_root = tmp / "cloud_runs"
        if not runs_root.is_dir():
            # Fallback for synthetic unit-test tarballs without cloud_runs/
            shutil.copy2(src_tar, dst_tar)
            return {"cleared_refusal_rows": 0, "normalized_summaries": 0, "moved_stale_agg": 0}

        stale_agg = runs_root / "cloud_v2_results.json"
        if stale_agg.is_file() and canonical_cloud_v2_json.is_file():
            hist_dir = runs_root / "historical"
            hist_dir.mkdir(parents=True, exist_ok=True)
            shutil.move(str(stale_agg), str(hist_dir / "cloud_v2_results.raw_before_audit.json"))
            shutil.copy2(canonical_cloud_v2_json, stale_agg)
            moved_stale_agg = 1

        for sp in sorted(runs_root.rglob("summary.json")):
            run_dir = sp.parent
            summary = json.loads(sp.read_text(encoding="utf-8"))
            by_cell = (summary.get("scores") or {}).get("by_cell")
            if isinstance(by_cell, dict):
                normalized: dict[str, Any] = {}
                changed = False
                for k, v in by_cell.items():
                    parts = k.split(":", 1)
                    if len(parts) == 2 and parts[0] in ("cftl", "cfta") and parts[1] in ("spec", "goal", "explore"):
                        normalized[f"{parts[1]}:{parts[0]}"] = v
                        changed = True
                    else:
                        normalized[k] = v
                if changed:
                    summary["scores"]["by_cell"] = {k: normalized[k] for k in sorted(normalized)}
                    sp.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
                    n_norm_summaries += 1

            raw_before = run_dir / "results.raw_before_audit.jsonl"
            rp = run_dir / "results.jsonl"
            if raw_before.is_file() and rp.is_file():
                lines = [ln for ln in rp.read_text(encoding="utf-8").splitlines() if ln.strip()]
                updated_rows: list[dict[str, Any]] = []
                file_changed = False
                for ln in lines:
                    row = json.loads(ln)
                    if (
                        not row.get("passed")
                        and row.get("failure_code") == "unclosed-think"
                        and (row.get("canonical_hash") is not None or bool(row.get("metrics")))
                    ):
                        row["canonical_hash"] = None
                        row["metrics"] = {}
                        n_cleared_rows += 1
                        file_changed = True
                    updated_rows.append(row)
                if file_changed:
                    rp.write_text(
                        "\n".join(json.dumps(r) for r in updated_rows) + "\n",
                        encoding="utf-8",
                    )

        items = [
            (p, p.relative_to(tmp).as_posix())
            for p in sorted(tmp.rglob("*"))
            if p.is_file()
        ]
        _create_deterministic_tar_gz(dst_tar, items)

    return {
        "cleared_refusal_rows": n_cleared_rows,
        "normalized_summaries": n_norm_summaries,
        "moved_stale_agg": moved_stale_agg,
    }


def _find_latest_passing_verify_run(repo_dir: Path) -> Path | None:
    runs_dir = repo_dir / "verify" / "runs"
    if not runs_dir.is_dir():
        return None
    candidates = sorted(
        (d for d in runs_dir.iterdir() if d.is_dir() and (d / "stages.jsonl").is_file()),
        key=lambda d: d.name,
        reverse=True,
    )
    for d in candidates:
        lines = [
            json.loads(ln)
            for ln in (d / "stages.jsonl").read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        if lines and all(row.get("verdict") in ("ok", "ok-cached") for row in lines):
            return d
    return None


def _collect_base_models_metadata(work_dir: Path) -> dict[str, Any]:
    hf_hub = work_dir / "hf-cache" / "hub"
    cached_revs: dict[str, str] = {}
    if hf_hub.is_dir():
        for ref in sorted(hf_hub.glob("models--*/refs/main")):
            model_dir_name = ref.parent.parent.name
            repo_id = model_dir_name.removeprefix("models--").replace("--", "/", 1)
            cached_revs[repo_id] = ref.read_text(encoding="utf-8").strip()

    rev_1_7b = cached_revs.get("unsloth/Qwen3-1.7B") or cached_revs.get("Qwen/Qwen3-1.7B")
    rev_4b = cached_revs.get("unsloth/Qwen3-4B") or cached_revs.get("Qwen/Qwen3-4B")

    def _cloud_entry(mkey: str, repo_id: str, eval_window: str) -> dict[str, Any]:
        rev = cached_revs.get(repo_id)
        return {
            "model_key": mkey,
            "canonical_model_id": repo_id,
            "huggingface_url": f"https://huggingface.co/{repo_id}",
            "cached_snapshot_sha": rev,
            "revision_status": (
                "resolved_from_local_hf_cache"
                if rev
                else f"unresolved_cloud_run_default_main_branch ({eval_window}; evaluated on ephemeral RunPod H200)"
            ),
            "license": APACHE2_LICENSE_URI,
        }

    return {
        "schema_version": 2,
        "note": (
            "Base pretrained checkpoints are third-party Apache-2.0 weights hosted on Hugging Face "
            "and are referenced externally rather than redistributed inside this RO-Crate. "
            "Exact Hugging Face snapshot commit SHAs are recorded for local training/eval bases "
            "present in the local HF cache; cloud-only scaling baselines evaluated on ephemeral "
            "RunPod H200 instances explicitly disclose that their exact HF commit SHA was not "
            "recorded at evaluation time (audit finding F-12)."
        ),
        "primary_experiment_bases": [
            {
                "model_key": "qwen3-1.7b",
                "canonical_model_id": "Qwen/Qwen3-1.7B",
                "unsloth_mirror_id": "unsloth/Qwen3-1.7B",
                "huggingface_url": "https://huggingface.co/Qwen/Qwen3-1.7B",
                "cached_snapshot_sha": rev_1_7b,
                "revision_status": (
                    "resolved_from_local_hf_cache" if rev_1_7b else "unresolved_local_cache_absent"
                ),
                "license": APACHE2_LICENSE_URI,
            },
            {
                "model_key": "qwen3-4b",
                "canonical_model_id": "Qwen/Qwen3-4B",
                "unsloth_mirror_id": "unsloth/Qwen3-4B",
                "huggingface_url": "https://huggingface.co/Qwen/Qwen3-4B",
                "cached_snapshot_sha": rev_4b,
                "revision_status": (
                    "resolved_from_local_hf_cache" if rev_4b else "unresolved_local_cache_absent"
                ),
                "license": APACHE2_LICENSE_URI,
            },
        ],
        "scaling_and_external_open_weights": [
            _cloud_entry("qwen3-8b", "Qwen/Qwen3-8B", "2026-12-13..2026-12-15"),
            _cloud_entry("qwen3-14b", "Qwen/Qwen3-14B", "2026-12-13..2026-12-15"),
            _cloud_entry("qwen3-32b", "Qwen/Qwen3-32B", "2026-12-13..2026-12-15"),
            _cloud_entry("qwen4-35b-a3b", "Qwen/Qwen4-35B-A3B", "2026-12-15"),
        ],
    }


def _collect_environment_lock(
    env_dir: Path,
    *,
    repo_dir: Path,
    cft_fp256_dir: Path,
    date_published: str,
) -> None:
    env_dir.mkdir(parents=True, exist_ok=True)
    # Deterministic, deduplicated installed-package freeze (F-12: avoids duplicate dist-info entries)
    seen_pkgs: dict[str, tuple[str, str]] = {}
    for d in importlib.metadata.distributions():
        raw_name = d.metadata.get("Name") or "unknown"
        norm_name = re.sub(r"[-_.]+", "-", raw_name).lower()
        if norm_name not in seen_pkgs:
            seen_pkgs[norm_name] = (raw_name, d.version)
    dists = sorted(seen_pkgs.values(), key=lambda pair: pair[0].lower())
    freeze_lines = [f"{name}=={ver}" for name, ver in dists]
    (env_dir / "requirements-ml-lock.txt").write_text(
        "\n".join(freeze_lines) + "\n", encoding="utf-8"
    )

    # Exact per-run training recipes & documented script-default divergences (F-12, F-13)
    local_runs_path = repo_dir / "docs" / "training_runs.json"
    local_runs = (
        json.loads(local_runs_path.read_text(encoding="utf-8")).get("runs", [])
        if local_runs_path.is_file()
        else []
    )
    recipes = {
        "schema_version": 1,
        "note": (
            "Exact per-run training hyperparameters recorded directly from training logs and "
            "docs/training_runs.json, plus Phase 3 H200 multi-seed replication recipes. "
            "Explicitly documents historical divergences from helper shell script defaults (F-12, F-13)."
        ),
        "known_script_default_divergences": [
            {
                "script": "scripts/run_grpo_arm.sh",
                "script_defaults": {"max_steps": 60, "grad_accum": 16, "lr": 3e-6},
                "logged_combined_grpo_v1_runs": {"max_steps": 80, "grad_accum": 4, "lr": 1e-5},
                "explanation": (
                    "The two local combined GRPO v1 runs (qwen3-1.7b and qwen3-4b) were launched "
                    "directly via `python -m cft_llm.train.grpo` with 80 steps, grad_accum=4, lr=1e-5 "
                    "as logged in docs/training_runs.json; scripts/run_grpo_arm.sh defaults reflect "
                    "the earlier 60-step template."
                ),
            },
            {
                "script": "scripts/run_cloud_replication.sh",
                "historical_phase3_sft_max_seq_length": 6144,
                "local_sft_max_seq_length": 8192,
                "current_default_sft_max_seq_length": 8192,
                "explanation": (
                    "Historical Phase 3 H200 3-seed SFT runs used `--max-seq-length 6144` "
                    "(shorter than the `8192` sequence cap used in local SFT, truncating 23.2% "
                    "of `cfta-only`, 14.9% of `combined`, and 7.3% of `cftl-only` training rows); "
                    "pass `--historical-6144` to reproduce historical Phase 3 truncation or use "
                    "the default `8192` to match local full-trace SFT."
                ),
            },
        ],
        "local_single_seed_runs": [
            {
                "id": r.get("id"),
                "model_key": r.get("model_key"),
                "arm": r.get("arm"),
                "stage": r.get("stage"),
                "cft_llm_commit": (r.get("train_summary") or {}).get("cft_llm_commit")
                or r.get("cft_llm_commit"),
                "dataset_sha256": (r.get("train_summary") or {}).get("dataset_sha256")
                or r.get("dataset_sha256"),
                "dataset_rows": (r.get("train_summary") or {}).get("dataset_rows")
                or (r.get("train_summary") or {}).get("dataset_prompts")
                or r.get("dataset_rows"),
                "hyperparams": (r.get("train_summary") or {}).get("hyperparams")
                or r.get("hyperparams"),
                "train_metrics": (r.get("train_summary") or {}).get("train_metrics")
                or r.get("train_metrics"),
            }
            for r in local_runs
        ],
        "phase3_cloud_3seed_replication": {
            "seeds": [101, 202, 303],
            "arms": [
                {"model_key": "qwen3-4b", "arm": "combined", "grpo_stage": "grpo-v2", "sft_max_seq_length": 6144},
                {"model_key": "qwen3-4b", "arm": "cftl-only", "grpo_stage": "grpo", "sft_max_seq_length": 6144},
                {"model_key": "qwen3-1.7b", "arm": "combined", "grpo_stage": "grpo-v2", "sft_max_seq_length": 6144},
                {"model_key": "qwen3-1.7b", "arm": "cfta-only", "grpo_stage": "grpo", "sft_max_seq_length": 6144},
            ],
            "repro_command": (
                "bash source/cft-llm/scripts/run_cloud_replication.sh --phase train-multiseed "
                "--historical-6144 --train-seeds '101 202 303'"
            ),
        },
    }
    (env_dir / "training_recipes.json").write_text(
        json.dumps(recipes, indent=2) + "\n", encoding="utf-8"
    )

    # Hardware & authority report (best-effort GPU query without failing on CPU-only machines)
    with _no_bytecode():
        auth = load_authority(cft_fp256_dir)
    gpu_info: dict[str, Any] = {"available": False, "devices": []}
    try:
        import torch

        if torch.cuda.is_available():
            devs = []
            for idx in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(idx)
                devs.append(
                    {
                        "index": idx,
                        "name": props.name,
                        "vram_mib": int(props.total_memory // (1024 * 1024)),
                        "compute_cap": f"{props.major}.{props.minor}",
                    }
                )
            gpu_info = {
                "available": True,
                "torch_version": torch.__version__,
                "cuda_version": torch.version.cuda,
                "devices": devs,
            }
    except Exception as exc:
        gpu_info = {"available": False, "reason": str(exc), "devices": []}

    hw = {
        "date_published": date_published,
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "authority": {
            "commit": auth.commit,
            "pinned_commit": CFT_FP256_COMMIT,
            "lang_version": list(auth.lang_version),
            "pinned_lang_version": list(CFT_LANG_VERSION),
        },
        "local_gpu_environment": gpu_info,
        "cloud_experiment_hardware": {
            "provider": "RunPod Secure Cloud",
            "gpu": "NVIDIA H200 NVL (143 GB HBM3e)",
            "volume_gb": 140,
            "billed_hours": 20.71,
            "total_spend_usd": 79.01,
        },
    }
    (env_dir / "hardware_and_cuda.json").write_text(
        json.dumps(hw, indent=2) + "\n", encoding="utf-8"
    )


def _render_validate_sh() -> str:
    return """#!/usr/bin/env bash
# Clean read-only RO-Crate 1.2 validator wrapper (never writes __pycache__ inside the crate).
set -euo pipefail

CRATE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-python3}"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$CRATE_ROOT/source/cft-llm${PYTHONPATH:+:$PYTHONPATH}"

exec "$PYTHON" -B -m cft_llm.rocrate validate "$CRATE_ROOT" "$@"
"""


def _render_reproduce_md(
    *,
    crate_version: str,
    cft_llm_commit: str,
    cft_fp256_commit: str,
) -> str:
    return f"""# Reproducing `cft-llm` (`v{crate_version}` RO-Crate 1.2)

This RO-Crate 1.2 archive packages the exact code, pinned formal verifier authority, verified training corpus, raw evaluation transcripts, training logs, environment lockfiles, paper PDF, figures, and frontier-model audit framework for **`cft-llm`** (*What specialization buys*).

- **`cft-llm` commit:** `{cft_llm_commit}`
- **Pinned `cft-fp256` authority commit:** `{cft_fp256_commit}` (language version `1.4`)
- **Adapter payload:** In the **`full`** profile, all **42 trained LoRA adapters** (18 local + 24 Phase 3 cloud 3-seed) are bundled locally under `artifacts/models/`. In the lightweight **`audit`** profile (`--no-adapters`), those 3.76 GB tarballs are omitted locally and linked by exact GitHub Release `v1.0.0` URL (`{DEFAULT_RELEASE_BASE_URL}/`) and SHA-256 inside `artifacts/models/SHA256SUMS.txt` and `ro-crate-metadata.json`.
- **Read-only crate discipline (F-07):** Every command below sets `PYTHONDONTWRITEBYTECODE=1` and writes all outputs under a scratch directory `W="$(mktemp -d)"` outside the unpacked crate so running the full reproduction workflow leaves `crate_manifest.json` 100% unmodified.

---

## 1. Verify Crate Integrity & RO-Crate 1.2 Compliance (Offline, CPU)

From the root of this unpacked RO-Crate:

```bash
# Install lightweight offline dependencies (Python 3.11+; reference lockfile built on Python 3.12)
pip install mpmath sympy pytest pyyaml jsonschema roc-validator matplotlib numpy

# Create an external scratch directory so the sealed crate remains strictly read-only
W="$(mktemp -d)"
export PYTHONDONTWRITEBYTECODE=1

# Verify Tier-1 payload manifest, Tier-2 sealed manifest, secret-leak scan,
# all registered frontier-model audit reports, and RO-Crate 1.2 SHACL rules
# (100% offline using the SHA-256-pinned vendored RO-Crate 1.2 JSON-LD context,
#  sha256=27a661f6082735563d9f83145a63876cbe0c0b78624332d3ca05053253eb0d41;
#  4 independent-researcher/external-org RECOMMENDED checks are explicitly exempted:
#  ro-crate-1.2_80.2, 80.3, 89.0, 90.1):
bash validate.sh
# (in containers where BASH_ENV mutates CWD on subshell startup, use: env -u BASH_ENV bash "$PWD/validate.sh")
# (equivalent to: PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=source/cft-llm python3 -B -m cft_llm.rocrate validate .)
# (note: ONLY `source/cft-llm/.git/index` and `source/cft-fp256/.git/index` stat caches are excluded from manifests
#  so read-only `git status` never breaks the seal; any other `.git/index` path is refused as `crate-untracked-file`.
#  Use `GIT_OPTIONAL_LOCKS=0 git ...` if inspecting git metadata without touching disk.)
```

## 2. Verify Authority Pin, Unit Tests, Negative Controls & Benchmarks (Offline, CPU)

Because `source/cft-llm` and `source/cft-fp256` are packaged as siblings, `cft_llm/authority.py` automatically discovers `source/cft-fp256` and verifies its exact git commit SHA (`{cft_fp256_commit}`):

```bash
# Quick gate: authority pin, pytest suite, and all 4 planted-fault negative controls
# STATEROOT redirects verify/runs and disables .pytest_cache inside the sealed crate
STATEROOT="$W/verify-runs" bash source/cft-llm/verify/run.sh --budget quick

# Verify all 30 benchmark_v1 and 90 benchmark_v2 reference solutions + 0% training leakage
PYTHONPATH=source/cft-llm python3 -B -m cft_llm.benchmark.freeze --check
PYTHONPATH=source/cft-llm python3 -B -m cft_llm.benchmark.freeze_v2 --check --recompute-corpus-hashes
```

## 3. Reproduce the Exact `v2_matched` Training Splits Byte-for-Byte (Offline, CPU)

```bash
PYTHONPATH=source/cft-llm python3 -B -m cft_llm.data.build_datasets \\
  --cftl-pools source/cft-llm/data/deepseek_verified/cftl.jsonl.gz \\
  --cfta-pools source/cft-llm/data/deepseek_verified/cfta.jsonl.gz \\
  --n-sft 1800 --n-grpo 300 --max-sft-assistant-chars 24000 --seed 2026 \\
  --out-dir "$W/v2_matched_repro"
```

All 6 SHA-256 digests (`sft_sha256` and `grpo_sha256` for `cftl-only`, `cfta-only`, and `combined`) will match `source/cft-llm/data/v2_matched/dataset_manifest.json` byte-for-byte. (For new splits with zero SFT↔GRPO prompt overlap, add `--disjoint-prompts`.)

## 4. Re-Aggregate Cloud Results, Recompute Exact Statistics & Regenerate All 7 Figures (Offline, CPU)

```bash
# Unpack all 182 H200 benchmark_v2 runs (16,380 verified completions)
mkdir -p "$W/evals" "$W/plots"
tar -xzf artifacts/evals/cloud-eval-v2-182-runs.tar.gz -C "$W/evals"

# Re-aggregate cloud_v2_results.json directly from raw summary.json + results.jsonl
PYTHONPATH=source/cft-llm python3 -B -m cft_llm.eval.cloud_helper aggregate \\
  --runs-root "$W/evals/cloud_runs" \\
  --out-json "$W/cloud_v2_results_recomputed.json"

# Recompute all exact hypothesis tests (seed & task-level paired t, Welch t, Wilcoxon,
# bootstrap 95% CIs, sign-flip, Holm-Bonferroni, McNemar, and clean-vs-overlapped strata)
PYTHONPATH=source/cft-llm python3 -B -m cft_llm.eval.stats \\
  --cloud-tar artifacts/evals/cloud-eval-v2-182-runs.tar.gz \\
  --overlap-json source/cft-llm/docs/answer_overlap_audit.json \\
  --out-json "$W/stats_summary_recomputed.json"

# Verify frontier_v2_results.json (and frontier_results.json score tables) from raw transcripts
PYTHONPATH=source/cft-llm python3 -B -m cft_llm.eval.aggregate_frontier \\
  --local-frontier-tar artifacts/evals/local-and-frontier-evals.tar.gz \\
  --out-v2 source/cft-llm/docs/frontier_v2_results.json \\
  --out-v1 source/cft-llm/docs/frontier_results.json --check

# Verify benchmark_v2.1 reference solutions and trivial-echo/cross-ref non-degeneracy guard
PYTHONPATH=source/cft-llm python3 -B -m cft_llm.benchmark.suite_v2_1 --check

# Regenerate all 7 publication PNG figures outside the sealed crate
# (byte-exact SHA-256 parity holds on the lockfile Matplotlib 3.11.2 / FreeType stack;
#  other FreeType/Matplotlib builds render identical data with minor glyph-edge antialiasing diffs)
ASSETS_DIR="$W/plots" bash source/cft-llm/scripts/make_plots.sh

# Prove the entire offline reproduction left the sealed crate 100% untouched:
bash validate.sh
```

## 5. Full GPU Training & Multi-Seed Evaluation Reproduction (CUDA Required)

Exact deduplicated package versions are pinned in `environment/requirements-ml-lock.txt`, per-run training hyperparameters & historical script-default notes in `environment/training_recipes.json`, and base Hugging Face checkpoint revision statuses in `artifacts/models/base_models.json`.

- **Local RTX 4070 / 5060 Ti (WSL2 Ubuntu 24.04):**
  1. `bash source/cft-llm/scripts/setup_wsl_env.sh`
  2. `bash source/cft-llm/verify/run.sh --require-all` (includes real Triton CUDA kernel & bf16 matmul probe)
  3. `bash source/cft-llm/scripts/run_base_controls.sh`
  4. `bash source/cft-llm/scripts/run_sft_arm.sh`, `run_grpo_arm.sh`, `run_grpo_v2_arm.sh`, `run_star_arm.sh`
- **Cloud H200 / H100 Multi-Seed `benchmark_v2` & Phase 3 Replication:**
  See `source/cft-llm/scripts/cloud/README.md` (`bootstrap_pod.sh`, `install_vllm_sidecar.sh`, `run_all_tmux.sh`, `eval_extensions.sh`, `eval_qwen4_bf16.sh`).

## 6. Submitting & Sealing Frontier-Model Adversarial Audits

Prior audit history (including Round 1's verbatim `FAIL` report, Round 2's verbatim `NEEDS_REVISION` report, Round 3's verbatim `PASS_WITH_CAVEATS` report, Round 4's verbatim `PASS_WITH_CAVEATS` report, and point-by-point remediation responses) is archived under `audits/archive/`. See `audits/AUDITOR_INSTRUCTIONS.md` and `audits/AUDIT_TEMPLATE.md` for submitting new reports under `audits/reports/`:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=source/cft-llm python3 -B -m cft_llm.rocrate register-audits . --zip
```
"""


# RO-Crate 1.2 RECOMMENDED checks that legitimately do not apply to an
# independent researcher (no institutional affiliation) or external AI provider
# organizations (no fabricated ROR IDs or contact points).
EXEMPT_RECOMMENDED_CHECKS: frozenset[str] = frozenset(
    {
        "ro-crate-1.2_80.2",  # Author organizational affiliation (independent researcher)
        "ro-crate-1.2_80.3",  # Author affiliation Contextual Entity (independent researcher)
        "ro-crate-1.2_89.0",  # Organization ROR @id (external AI providers)
        "ro-crate-1.2_90.1",  # Organization contactPoint (external AI providers)
    }
)


def _compact_entity(node: dict[str, Any]) -> dict[str, Any]:
    """Unwrap 1-element lists per RO-Crate 1.2 compact JSON-LD recommendation (ro-crate-1.2_57.1)."""
    out: dict[str, Any] = {}
    for k, v in node.items():
        if isinstance(v, list) and len(v) == 1:
            out[k] = v[0]
        else:
            out[k] = v
    return out


def _build_rocrate_metadata(
    *,
    crate_dir: Path,
    crate_version: str,
    crate_profile: str,
    date_published: str,
    author: AuthorMetadata,
    doi: str | None,
    payload_manifest: dict[str, Any],
    include_adapters: bool,
    sha256_sums: dict[str, str],
    external_adapter_sizes: dict[str, int],
    audits: list[ParsedAuditReport],
) -> dict[str, Any]:
    """Assemble a strict RO-Crate 1.2 JSON-LD graph (`ro-crate-metadata.json`)."""
    cft_llm_commit = payload_manifest["cft_llm_commit"]
    cft_fp256_commit = payload_manifest["cft_fp256_commit"]
    payload_sha = payload_manifest["payload_manifest_sha256"]

    def file_entity(
        rel_id: str,
        *,
        types: str | list[str] = "File",
        name: str,
        description: str,
        encoding_format: str,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        p = crate_dir / rel_id
        node: dict[str, Any] = {
            "@id": rel_id,
            "@type": types,
            "name": name,
            "description": description,
            "encodingFormat": encoding_format,
            "contentSize": str(p.stat().st_size),
            "sha256": sha256_file(p),
        }
        if extra:
            node.update(extra)
        return node

    graph: list[dict[str, Any]] = []

    # 1. RO-Crate 1.2 Metadata File Descriptor (MUST have @id="ro-crate-metadata.json")
    graph.append(
        {
            "@id": "ro-crate-metadata.json",
            "@type": "CreativeWork",
            "conformsTo": {"@id": RO_CRATE_SPEC_URI},
            "about": {"@id": "./"},
        }
    )

    # 2. Root Data Entity ("./")
    root_has_part: list[dict[str, str]] = [
        {"@id": "REPRODUCE.md"},
        {"@id": "payload_manifest.json"},
        {"@id": "source/"},
        {"@id": "artifacts/"},
        {"@id": "environment/"},
        {"@id": "audits/"},
    ]
    if (crate_dir / "validate.sh").is_file():
        root_has_part.insert(1, {"@id": "validate.sh"})
    if not include_adapters:
        for ad in ADAPTER_ARCHIVES:
            root_has_part.append(
                {"@id": f"{DEFAULT_RELEASE_BASE_URL}/{ad['filename']}"}
            )

    provenance_action_ids = [
        {"@id": "#action-build-datasets"},
        {"@id": "#action-train-adapters"},
        {"@id": "#action-eval-benchmarks"},
        {"@id": "#action-verify-gate"},
    ]

    audit_entities, audit_file_refs, audit_review_refs = build_audit_graph_entities(
        audits
    )
    for a in audits:
        provenance_action_ids.append({"@id": f"#assess-{a.audit_id}"})

    publisher_id = author.entity_id
    if author.affiliation:
        publisher_id = "#org-author-affiliation"

    id_value = doi or f"{DEFAULT_REPO_URL}/releases/tag/{DEFAULT_RELEASE_TAG}"
    id_prop_type = (
        "https://registry.identifiers.org/registry/doi" if doi else "URL"
    )

    root_entity: dict[str, Any] = {
        "@id": "./",
        "@type": "Dataset",
        "name": f"cft-llm v{crate_version}: What Specialization Buys (RO-Crate {RO_CRATE_VERSION}, {crate_profile})",
        "description": (
            "Reproducible RO-Crate 1.2 research package for cft-llm: controlled specialization "
            "of Qwen3-1.7B and Qwen3-4B via mechanically verified SFT, Verifiable GRPO, "
            "SFT-KL GRPO v2, and STaR on the unseen dual-abstraction .cftl/.cfta formal "
            "languages from pinned cft-fp256 (commit 6196267e59ca32a8128d7285ab7ff6b220fb3726, "
            "lang v1.4). Includes source code, pinned authority, 4,689 verified training traces, "
            "all 182 H200 benchmark_v2 runs (16,380 completions), local/frontier transcripts, "
            "paper PDF, figures, environment lockfiles, cryptographic manifests, and "
            "frontier-model adversarial audit reports. "
            f"Immutable payload_manifest_sha256={payload_sha}."
        ),
        "version": crate_version,
        "datePublished": date_published,
        "identifier": {"@id": "#crate-identifier"},
        "url": DEFAULT_REPO_URL,
        "license": {"@id": MIT_LICENSE_URI},
        "author": {"@id": author.entity_id},
        "publisher": {"@id": publisher_id},
        "keywords": [
            "small language models",
            "reinforcement learning with verifiable rewards",
            "GRPO",
            "SFT",
            "STaR",
            "formal languages",
            "IEEE 754",
            "dynamical systems",
            "reproducible research",
            "RO-Crate",
            "adversarial audit",
        ],
        "hasPart": root_has_part,
        "mentions": provenance_action_ids
        + [
            {"@id": "#lang-cftl"},
            {"@id": "#lang-cfta"},
            {"@id": "https://huggingface.co/Qwen/Qwen3-1.7B"},
            {"@id": "https://huggingface.co/Qwen/Qwen3-4B"},
            {"@id": HONEST_FRAMEWORK_URL},
        ],
        "mainEntity": {"@id": "source/cft-llm/docs/cft-llm.pdf"},
    }
    if audit_review_refs:
        root_entity["review"] = audit_review_refs
    graph.append(root_entity)

    # 3. Top-level files (NOTE: ro-crate-preview.html and ro-crate-metadata.json are intentionally NOT in hasPart!)
    graph.append(
        file_entity(
            "REPRODUCE.md",
            name="End-to-End Reproduction Guide",
            description="Step-by-step read-only offline verification, dataset rebuild, re-aggregation, plotting, and GPU reproduction guide.",
            encoding_format="text/markdown",
        )
    )
    if (crate_dir / "validate.sh").is_file():
        graph.append(
            file_entity(
                "validate.sh",
                types=["File", "SoftwareSourceCode"],
                name="Read-Only RO-Crate Validator Helper (validate.sh)",
                description="Shell helper running `cft_llm.rocrate validate .` with PYTHONDONTWRITEBYTECODE=1 so validation never dirties the sealed crate.",
                encoding_format="text/x-shellscript",
                extra={"programmingLanguage": {"@id": "#lang-bash"}},
            )
        )
    graph.append(
        file_entity(
            "payload_manifest.json",
            name="Immutable Experiment Payload SHA-256 Manifest",
            description=(
                "Tier-1 cryptographic manifest hashing all immutable experiment payload files "
                f"(payload_manifest_sha256={payload_sha}); pinned by every frontier-model audit report."
            ),
            encoding_format="application/json",
        )
    )

    # 4. Source repositories (`source/cft-llm/` and pinned `source/cft-fp256/`)
    cft_llm_parts: list[dict[str, str]] = [
        {"@id": "source/cft-llm/README.md"},
        {"@id": "source/cft-llm/LICENSE"},
        {"@id": "source/cft-llm/pyproject.toml"},
        {"@id": "source/cft-llm/verify/run.sh"},
        {"@id": "source/cft-llm/cft_llm/authority.py"},
        {"@id": "source/cft-llm/cft_llm/benchmark/heldout_hashes.json"},
        {"@id": "source/cft-llm/cft_llm/benchmark/benchmark_v2_manifest.json"},
        {"@id": "source/cft-llm/data/deepseek_verified/cftl.jsonl.gz"},
        {"@id": "source/cft-llm/data/deepseek_verified/cfta.jsonl.gz"},
        {"@id": "source/cft-llm/data/deepseek_verified/corpus_manifest.json"},
        {"@id": "source/cft-llm/data/v2_matched/dataset_manifest.json"},
        {"@id": "source/cft-llm/docs/cft-llm.pdf"},
        {"@id": "source/cft-llm/docs/LEDGER.md"},
        {"@id": "source/cft-llm/docs/ROADMAP.md"},
        {"@id": "source/cft-llm/docs/results.json"},
        {"@id": "source/cft-llm/docs/frontier_results.json"},
        {"@id": "source/cft-llm/docs/cloud_v2_results.json"},
        {"@id": "source/cft-llm/docs/frontier_v2_results.json"},
        {"@id": "source/cft-llm/docs/training_runs.json"},
    ]
    optional_audited_docs: tuple[tuple[str, str, str], ...] = (
        (
            "source/cft-llm/docs/cloud_v2_1_results.json",
            "Audited benchmark_v2.1 Cloud Results JSON (182 Runs)",
            "All 182 H200 benchmark runs rescored under hardened audited benchmark_v2.1 (F-01 + F-02).",
        ),
        (
            "source/cft-llm/docs/frontier_v2_1_results.json",
            "Audited benchmark_v2.1 Frontier Results JSON (7 Models)",
            "All 7 frontier v2 runs rescored under hardened audited benchmark_v2.1 (native & strict <=8,192).",
        ),
        (
            "source/cft-llm/docs/v2_0_vs_v2_1_delta.json",
            "Frozen benchmark_v2.0 vs Hardened benchmark_v2.1 Delta Report",
            "Exact per-task and per-group pass-rate comparison between frozen v2.0 and audited v2.1.",
        ),
        (
            "source/cft-llm/docs/stats_summary.json",
            "Exact Statistical Tests Summary JSON",
            "Mechanically recomputed seed & task-level paired t, Welch t, Wilcoxon, bootstrap 95% CIs, sign-flip, Holm-Bonferroni, exact McNemar p-values, and stratified clean-vs-overlapped tables.",
        ),
        (
            "source/cft-llm/docs/answer_overlap_audit.json",
            "Answer-Level Overlap & Structural-Copy Audit JSON",
            "Mechanically recomputed hash-vs-answer overlap, passing-completion copy rates, and renamed-copy anti-leakage verification across all 90 benchmark tasks and 4,689 training traces.",
        ),
    )
    for rel, _, _ in optional_audited_docs:
        if (crate_dir / rel).is_file():
            cft_llm_parts.append({"@id": rel})
    for fig_name, _ in PAPER_FIGURES:
        if (crate_dir / "source/cft-llm/docs/assets" / fig_name).is_file():
            cft_llm_parts.append({"@id": f"source/cft-llm/docs/assets/{fig_name}"})

    graph.append(
        {
            "@id": "source/",
            "@type": "Dataset",
            "name": "Pinned Source Repositories",
            "description": "Clean single-commit git snapshots of cft-llm and its sibling formal authority cft-fp256.",
            "hasPart": [
                {"@id": "source/cft-llm/"},
                {"@id": "source/cft-fp256/"},
            ],
        }
    )
    graph.append(
        {
            "@id": "source/cft-llm/",
            "@type": "Dataset",
            "name": "cft-llm Source Repository Snapshot",
            "description": f"Clean single-commit git checkout of cft-llm at commit {cft_llm_commit}.",
            "url": DEFAULT_REPO_URL,
            "version": cft_llm_commit,
            "author": {"@id": author.entity_id},
            "hasPart": cft_llm_parts,
        }
    )
    graph.append(
        {
            "@id": "source/cft-fp256/",
            "@type": "Dataset",
            "name": "Pinned cft-fp256 Formal Authority Snapshot",
            "description": (
                f"Pinned single-commit git checkout of cft-fp256 at commit {cft_fp256_commit} "
                "(language v1.4), providing cft_golden (lang, asm, seq, softfloat) and cftc."
            ),
            "url": CFT_FP256_REPO_URL,
            "version": cft_fp256_commit,
            "license": {"@id": APACHE2_LICENSE_URI},
            "hasPart": [
                {"@id": "source/cft-fp256/LICENSE"},
                {"@id": "source/cft-fp256/README.md"},
            ],
        }
    )

    # Key files inside source/cft-llm/ and source/cft-fp256/
    graph.extend(
        [
            file_entity(
                "source/cft-llm/README.md",
                name="cft-llm Repository README",
                description="Audited summary of experimental design, benchmark results, and reproduction quickstart.",
                encoding_format="text/markdown",
            ),
            file_entity(
                "source/cft-llm/LICENSE",
                name="cft-llm MIT License",
                description="MIT License file for cft-llm.",
                encoding_format="text/plain",
            ),
            file_entity(
                "source/cft-llm/pyproject.toml",
                name="Python Package Configuration (pyproject.toml)",
                description="Build metadata and Python dependency declarations for cft-llm.",
                encoding_format="application/toml",
            ),
            file_entity(
                "source/cft-llm/verify/run.sh",
                types=["File", "SoftwareSourceCode"],
                name="Front-Door Mechanical Verification Gate (verify/run.sh)",
                description="Single-command HonestFramework verification runner with planted-fault negative controls.",
                encoding_format="text/x-shellscript",
                extra={"programmingLanguage": {"@id": "#lang-bash"}},
            ),
            file_entity(
                "source/cft-llm/cft_llm/authority.py",
                types=["File", "SoftwareSourceCode"],
                name="Pinned Authority Loader (authority.py)",
                description="Loads cft-fp256 at commit 6196267e and refuses commit/version drift by error code.",
                encoding_format="text/x-python",
                extra={"programmingLanguage": {"@id": "#lang-python"}},
            ),
            file_entity(
                "source/cft-llm/cft_llm/benchmark/heldout_hashes.json",
                name="Held-Out Anti-Leakage Hash Registry (v1)",
                description="209 canonical/structural hashes locked out of all training pools (benchmark_v1 + cft-fp256/programs).",
                encoding_format="application/json",
            ),
            file_entity(
                "source/cft-llm/cft_llm/benchmark/benchmark_v2_manifest.json",
                name="Frozen 90-Task benchmark_v2 Manifest",
                description="Manifest pinning all 90 benchmark_v2 tasks (30 nested v1 + 60 v2_new), prompt hashes, and reference hashes.",
                encoding_format="application/json",
            ),
            file_entity(
                "source/cft-llm/data/deepseek_verified/cftl.jsonl.gz",
                name="Verified DeepSeek-R1 .cftl Training Pool (2,383 programs)",
                description="Mechanically verified, deduplicated .cftl training programs with <think> traces.",
                encoding_format="application/gzip",
            ),
            file_entity(
                "source/cft-llm/data/deepseek_verified/cfta.jsonl.gz",
                name="Verified DeepSeek-R1 .cfta Training Pool (2,306 programs)",
                description="Mechanically verified, deduplicated idiomatic .cfta training programs with <think> traces.",
                encoding_format="application/gzip",
            ),
            file_entity(
                "source/cft-llm/data/deepseek_verified/corpus_manifest.json",
                name="Verified Training Corpus Manifest",
                description="Uncompressed SHA-256 hashes, record counts, and heldout count for the 4,689-program corpus.",
                encoding_format="application/json",
            ),
            file_entity(
                "source/cft-llm/data/v2_matched/dataset_manifest.json",
                name="Frozen v2_matched SFT/GRPO Split Manifest",
                description="Exact SHA-256 digests reproducing 1,800 SFT + 300 GRPO splits per arm (seed=2026).",
                encoding_format="application/json",
            ),
            file_entity(
                "source/cft-llm/docs/cft-llm.pdf",
                types=["File", "ScholarlyArticle"],
                name="What specialization buys (v1.3 Audited Paper PDF)",
                description=(
                    "Audited v1.3 StoryDocs monograph reporting the cft-llm controlled "
                    "specialization experiment (incorporating Round 1, Round 2, Round 3, and Round 4 "
                    "external adversarial audit remediations, answer-level overlap stratification, "
                    "task-level statistics, and hardened benchmark_v2.1 sensitivity results)."
                ),
                encoding_format="application/pdf",
                extra={
                    "author": {"@id": author.entity_id},
                    "datePublished": date_published,
                    "version": "1.3",
                },
            ),
            file_entity(
                "source/cft-llm/docs/LEDGER.md",
                name="Append-Only Experiment & Verification Ledger",
                description="HonestFramework append-only chronological record of runs, catches, billing audit, and retractions.",
                encoding_format="text/markdown",
            ),
            file_entity(
                "source/cft-llm/docs/ROADMAP.md",
                name="CFT Research Program Roadmap",
                description="3-chapter roadmap covering cft-llm, cft-lmbench, and cft-scratch.",
                encoding_format="text/markdown",
            ),
            file_entity(
                "source/cft-llm/docs/results.json",
                name="Local benchmark_v1 Evaluation Summary JSON",
                description="Aggregated verifier outputs for all 20 local 1.7B/4B checkpoints on benchmark_v1 (8,192 cap).",
                encoding_format="application/json",
            ),
            file_entity(
                "source/cft-llm/docs/frontier_results.json",
                name="Frontier & External benchmark_v1 Summary JSON",
                description="Zero-shot verifier results for 7 external/frontier models on benchmark_v1.",
                encoding_format="application/json",
            ),
            file_entity(
                "source/cft-llm/docs/cloud_v2_results.json",
                name="H200 Cloud benchmark_v2 Multi-Seed Aggregated JSON (182 Runs)",
                description="Aggregated pass@1/3/5, 16k sweep, Qwen3 ladder, audited Qwen4 BF16, and Phase 3 3-seed training results.",
                encoding_format="application/json",
            ),
            file_entity(
                "source/cft-llm/docs/frontier_v2_results.json",
                name="Frontier & External benchmark_v2 Summary JSON (90 Tasks)",
                description="Zero-shot verifier results (uncapped native & strict <=8,192 cutoff) for 7 frontier/external models on benchmark_v2.",
                encoding_format="application/json",
            ),
            file_entity(
                "source/cft-llm/docs/training_runs.json",
                name="Local Training Run Metadata JSON (18 Runs)",
                description="Hyperparameters, commit SHAs, dataset SHA-256s, wall time, loss, and peak VRAM for local training runs.",
                encoding_format="application/json",
            ),
            file_entity(
                "source/cft-fp256/LICENSE",
                name="cft-fp256 Apache-2.0 License",
                description="Apache License 2.0 governing the bundled cft-fp256 formal authority.",
                encoding_format="text/plain",
                extra={"license": {"@id": APACHE2_LICENSE_URI}},
            ),
            file_entity(
                "source/cft-fp256/README.md",
                name="cft-fp256 Authority README",
                description="Documentation for the pinned cft-fp256 formal language and bit-exact IEEE 754 simulator.",
                encoding_format="text/markdown",
                extra={"license": {"@id": APACHE2_LICENSE_URI}},
            ),
        ]
    )

    for rel, doc_name, doc_desc in optional_audited_docs:
        if (crate_dir / rel).is_file():
            graph.append(
                file_entity(
                    rel,
                    name=doc_name,
                    description=doc_desc,
                    encoding_format="application/json",
                )
            )

    for fig_name, fig_desc in PAPER_FIGURES:
        rel = f"source/cft-llm/docs/assets/{fig_name}"
        if (crate_dir / rel).is_file():
            graph.append(
                file_entity(
                    rel,
                    types=["File", "ImageObject"],
                    name=f"Figure: {fig_name}",
                    description=fig_desc,
                    encoding_format="image/png",
                )
            )

    # 5. Artifacts directory (`evals/`, `training_logs/`, `verification/`, `models/`)
    models_has_part: list[dict[str, str]] = [
        {"@id": "artifacts/models/SHA256SUMS.txt"},
        {"@id": "artifacts/models/base_models.json"},
    ]
    if include_adapters:
        for ad in ADAPTER_ARCHIVES:
            models_has_part.append({"@id": f"artifacts/models/{ad['filename']}"})

    artifacts_parts: list[dict[str, str]] = [
        {"@id": "artifacts/evals/"},
        {"@id": "artifacts/training_logs/"},
        {"@id": "artifacts/models/"},
    ]
    verify_receipt_dir = crate_dir / "artifacts" / "verification" / "verify-run-receipt"
    if verify_receipt_dir.is_dir():
        artifacts_parts.append({"@id": "artifacts/verification/"})

    graph.append(
        {
            "@id": "artifacts/",
            "@type": "Dataset",
            "name": "Experimental Artifacts (Transcripts, Logs, Verification, Models)",
            "description": "Raw evaluation transcripts, training logs, verification gate logs, and LoRA adapter archives/manifests.",
            "hasPart": artifacts_parts,
        }
    )

    evals_parts: list[dict[str, str]] = []
    for fname, name, desc in (
        (
            "cloud-eval-v2-182-runs.tar.gz",
            "Cloud benchmark_v2 Raw Evaluation Archive (182 runs, 16,380 completions)",
            "All 182 H200 benchmark_v2 summary.json and results.jsonl files, including pre-audit Qwen4 BF16 raw files.",
        ),
        (
            "local-and-frontier-evals.tar.gz",
            "Local v1 and Frontier v1/v2 Raw Evaluation Archive",
            "All local benchmark_v1 eval transcripts/logs and all 14 frontier v1/v2 transcripts (including Gemini tool-audit records).",
        ),
    ):
        rel = f"artifacts/evals/{fname}"
        if (crate_dir / rel).is_file():
            evals_parts.append({"@id": rel})
            graph.append(
                file_entity(rel, name=name, description=desc, encoding_format="application/gzip")
            )
    graph.append(
        {
            "@id": "artifacts/evals/",
            "@type": "Dataset",
            "name": "Raw Evaluation Transcripts & Summaries",
            "description": "Complete raw JSONL completions and verifier summaries enabling full independent rescoring.",
            "hasPart": evals_parts,
        }
    )

    tlog_parts: list[dict[str, str]] = []
    for fname, name, desc in (
        (
            "local-training-logs.tar.gz",
            "Local Training Logs & Summaries (SFT, GRPO v1, GRPO v2, STaR)",
            "Every local train.log and *_summary.json including superseded/failed diagnostic runs kept per HonestFramework.",
        ),
        (
            "cloud-orchestration-logs.tar.gz",
            "H200 Cloud Orchestration Logs",
            "Master execution logs from the 20.7-hour RunPod H200 NVL multi-seed cloud rigor pass.",
        ),
    ):
        rel = f"artifacts/training_logs/{fname}"
        if (crate_dir / rel).is_file():
            tlog_parts.append({"@id": rel})
            graph.append(
                file_entity(rel, name=name, description=desc, encoding_format="application/gzip")
            )
    graph.append(
        {
            "@id": "artifacts/training_logs/",
            "@type": "Dataset",
            "name": "Training & Cloud Orchestration Logs",
            "description": "Raw training metrics logs and cloud pod execution transcripts.",
            "hasPart": tlog_parts,
        }
    )

    if verify_receipt_dir.is_dir():
        vr_parts: list[dict[str, str]] = []
        stages_rel = "artifacts/verification/verify-run-receipt/stages.jsonl"
        if (crate_dir / stages_rel).is_file():
            vr_parts.append({"@id": stages_rel})
            graph.append(
                file_entity(
                    stages_rel,
                    name="Verification Gate Stage Record (stages.jsonl)",
                    description="Per-stage mechanical verdicts and timings from verify/run.sh.",
                    encoding_format="application/x-ndjson",
                )
            )
        graph.append(
            {
                "@id": "artifacts/verification/",
                "@type": "Dataset",
                "name": "Mechanical Verification Receipts",
                "description": "Archived output of verify/run.sh proving all gates and negative controls passed.",
                "hasPart": [{"@id": "artifacts/verification/verify-run-receipt/"}],
            }
        )
        graph.append(
            {
                "@id": "artifacts/verification/verify-run-receipt/",
                "@type": "Dataset",
                "name": "Latest verify/run.sh Execution Receipt",
                "description": "Stage logs, .ok sentinels, and stages.jsonl from verify/run.sh.",
                "hasPart": vr_parts,
            }
        )

    graph.append(
        {
            "@id": "artifacts/models/",
            "@type": "Dataset",
            "name": "Model Checkpoints & LoRA Adapter Artifacts",
            "description": (
                "SHA-256 checksums, pinned Hugging Face base model revisions, and "
                + (
                    "all 42 locally bundled LoRA adapter archives."
                    if include_adapters
                    else "external GitHub Release v1.0.0 references for all 42 LoRA adapters."
                )
            ),
            "hasPart": models_has_part,
        }
    )
    graph.append(
        file_entity(
            "artifacts/models/SHA256SUMS.txt",
            name="Release v1.0.0 Artifact SHA-256 Checksums",
            description="Canonical SHA-256 digests for the packaged v1.3 paper PDF, eval archives, and all 42 LoRA adapter tarballs.",
            encoding_format="text/plain",
        )
    )
    graph.append(
        file_entity(
            "artifacts/models/base_models.json",
            name="Pinned Base Model Revisions & Licenses",
            description="Hugging Face repo URLs, Apache-2.0 licenses, and exact cached snapshot SHAs for base models.",
            encoding_format="application/json",
        )
    )

    for ad in ADAPTER_ARCHIVES:
        fname = ad["filename"]
        if include_adapters:
            rel = f"artifacts/models/{fname}"
            graph.append(
                file_entity(
                    rel,
                    name=ad["name"],
                    description=ad["description"],
                    encoding_format="application/gzip",
                )
            )
        else:
            ext_url = f"{DEFAULT_RELEASE_BASE_URL}/{fname}"
            ext_node: dict[str, Any] = {
                "@id": ext_url,
                "@type": "File",
                "name": f"{ad['name']} (External Release v1.0.0 Archive)",
                "description": (
                    f"{ad['description']} Referenced externally in the lightweight audit profile; "
                    "verify against artifacts/models/SHA256SUMS.txt."
                ),
                "encodingFormat": "application/gzip",
                "sdDatePublished": date_published,
            }
            if fname in sha256_sums:
                ext_node["sha256"] = sha256_sums[fname]
            if fname in external_adapter_sizes:
                ext_node["contentSize"] = str(external_adapter_sizes[fname])
            graph.append(ext_node)

    # 6. Environment lockfiles
    env_parts: list[dict[str, str]] = [
        {"@id": "environment/requirements-ml-lock.txt"},
        {"@id": "environment/hardware_and_cuda.json"},
    ]
    if (crate_dir / "environment/training_recipes.json").is_file():
        env_parts.append({"@id": "environment/training_recipes.json"})
    graph.append(
        {
            "@id": "environment/",
            "@type": "Dataset",
            "name": "Software & Hardware Environment Locks",
            "description": "Deduplicated Python package lockfile, exact per-run training recipes, and measured GPU/CUDA/authority hardware metadata.",
            "hasPart": env_parts,
        }
    )
    graph.append(
        file_entity(
            "environment/requirements-ml-lock.txt",
            name="Exact Deduplicated Python ML Environment Lockfile",
            description="Sorted, deduplicated package==version freeze of the cft-gpu WSL Python 3.12 ML environment.",
            encoding_format="text/plain",
        )
    )
    graph.append(
        file_entity(
            "environment/hardware_and_cuda.json",
            name="Hardware, CUDA, and Cloud Compute Manifest",
            description="Local GPU compute capabilities (RTX 4070 sm_89, RTX 5060 Ti sm_120), authority pin, and H200 cloud specs.",
            encoding_format="application/json",
        )
    )
    if (crate_dir / "environment/training_recipes.json").is_file():
        graph.append(
            file_entity(
                "environment/training_recipes.json",
                name="Exact Per-Run Training Hyperparameters & Recipes",
                description="Logged per-run training hyperparameters and explicit disclosures of helper-script default divergences (F-12, F-13).",
                encoding_format="application/json",
            )
        )

    # 7. Audits directory (protocol, template, schema, historical archive, and registered frontier-model reports)
    audits_has_part: list[dict[str, str]] = [
        {"@id": "audits/README.md"},
        {"@id": "audits/AUDITOR_INSTRUCTIONS.md"},
        {"@id": "audits/AUDIT_TEMPLATE.md"},
        {"@id": "audits/audit_report.schema.json"},
        {"@id": "audits/reports/"},
    ]
    archive_root = crate_dir / "audits" / "archive"
    archive_file_nodes: list[dict[str, Any]] = []
    archive_file_refs: list[dict[str, str]] = []
    if archive_root.is_dir():
        for af in sorted(archive_root.rglob("*")):
            if af.is_file():
                rel = af.relative_to(crate_dir).as_posix()
                archive_file_refs.append({"@id": rel})
                archive_file_nodes.append(
                    file_entity(
                        rel,
                        name=f"Archived Prior-Round Audit Artifact ({af.name})",
                        description=(
                            f"Preserved historical audit artifact from prior remediation round ({af.parent.name})."
                        ),
                        encoding_format="text/markdown" if af.suffix == ".md" else "text/plain",
                    )
                )
        if archive_file_refs:
            audits_has_part.append({"@id": "audits/archive/"})

    graph.append(
        {
            "@id": "audits/",
            "@type": "Dataset",
            "name": "Multi-Model Frontier Adversarial Audits",
            "description": (
                "Adversarial audit protocol, single-file YAML+Markdown template, JSON Schema, "
                "prior-round audit archive & remediation responses, and submitted frontier-model audit reports."
            ),
            "hasPart": audits_has_part,
        }
    )
    if archive_file_refs:
        graph.append(
            {
                "@id": "audits/archive/",
                "@type": "Dataset",
                "name": "Prior-Round Audit Archive & Remediation Trail",
                "description": (
                    "Preserves verbatim prior-round frontier audit reports (including FAIL verdicts) "
                    "and point-by-point remediation responses per HonestFramework."
                ),
                "hasPart": archive_file_refs,
            }
        )
        graph.extend(archive_file_nodes)
    graph.extend(
        [
            file_entity(
                "audits/README.md",
                name="Multi-Model Audit Workflow Documentation",
                description="Explains the two-tier cryptographic manifest binding and audit registration CLI.",
                encoding_format="text/markdown",
            ),
            file_entity(
                "audits/AUDITOR_INSTRUCTIONS.md",
                name="Frontier-Model Adversarial Audit Protocol",
                description="Read-only adversarial audit instructions, mechanical check playbook, and verdict rubric.",
                encoding_format="text/markdown",
            ),
            file_entity(
                "audits/AUDIT_TEMPLATE.md",
                name="Frontier-Model Audit Report Template",
                description="Single-file YAML-frontmatter + Markdown template for frontier models to fill.",
                encoding_format="text/markdown",
            ),
            file_entity(
                "audits/audit_report.schema.json",
                types=["File", "CreativeWork"],
                name="Audit Report Frontmatter JSON Schema (Draft 2020-12)",
                description="Machine-enforced schema validating every submitted frontier-model audit report.",
                encoding_format="application/schema+json",
            ),
            file_entity(
                "audits/reports/README.md",
                name="Submitted Audit Reports Directory Guide",
                description="Naming conventions and submission instructions for frontier-model *.audit.md reports.",
                encoding_format="text/markdown",
            ),
            {
                "@id": "audits/reports/",
                "@type": "Dataset",
                "name": "Submitted Frontier-Model Adversarial Audit Reports",
                "description": f"Contains {len(audits)} validated frontier-model audit report(s) (*.audit.md).",
                "hasPart": [{"@id": "audits/reports/README.md"}, *audit_file_refs],
            },
        ]
    )

    # 8. Contextual Entities (Identifier PropertyValue, Author, Licenses, Languages, Base Models, HonestFramework, CreateActions)
    graph.append(
        {
            "@id": "#crate-identifier",
            "@type": "PropertyValue",
            "name": f"cft-llm v{crate_version} Identifier",
            "propertyID": id_prop_type,
            "value": id_value,
            "url": id_value,
        }
    )

    contact_id = "#contact-author"
    primary_email = author.emails[0] if author.emails else "logan@loganw.dev"
    graph.append(
        {
            "@id": contact_id,
            "@type": "ContactPoint",
            "name": f"{author.name} Research Contact",
            "contactType": "research correspondence",
            "email": primary_email,
            "identifier": primary_email,
            "url": DEFAULT_REPO_URL,
        }
    )

    person_node: dict[str, Any] = {
        "@id": author.entity_id,
        "@type": "Person",
        "name": author.name,
        "email": list(author.emails) if len(author.emails) > 1 else author.emails[0],
        "contactPoint": {"@id": contact_id},
    }
    if author.affiliation:
        person_node["affiliation"] = {"@id": "#org-author-affiliation"}
        graph.append(
            {
                "@id": "#org-author-affiliation",
                "@type": "Organization",
                "name": author.affiliation,
            }
        )
    graph.append(person_node)

    graph.extend(
        [
            {
                "@id": MIT_LICENSE_URI,
                "@type": "CreativeWork",
                "name": "MIT License",
                "identifier": "MIT",
                "url": MIT_LICENSE_URI,
                "description": "Permissive MIT License governing cft-llm code, datasets, paper, and audit artifacts.",
            },
            {
                "@id": APACHE2_LICENSE_URI,
                "@type": "CreativeWork",
                "name": "Apache License 2.0",
                "identifier": "Apache-2.0",
                "url": APACHE2_LICENSE_URI,
                "description": "Apache License 2.0 governing bundled cft-fp256 authority and external Qwen base weights.",
            },
            {
                "@id": "#lang-python",
                "@type": "ComputerLanguage",
                "name": "Python",
                "alternateName": "py",
                "version": "3.12",
                "url": "https://www.python.org/",
            },
            {
                "@id": "#lang-bash",
                "@type": "ComputerLanguage",
                "name": "Bash",
                "alternateName": "sh",
                "version": "5.2",
                "url": "https://www.gnu.org/software/bash/",
            },
            {
                "@id": "#lang-cftl",
                "@type": "ComputerLanguage",
                "name": "CFTL (.cftl)",
                "alternateName": "cftl",
                "version": f"{CFT_LANG_VERSION[0]}.{CFT_LANG_VERSION[1]}",
                "url": CFT_FP256_REPO_URL,
                "description": "High-level declarative IEEE 754 dynamical systems language from cft-fp256.",
            },
            {
                "@id": "#lang-cfta",
                "@type": "ComputerLanguage",
                "name": "CFTA (.cfta)",
                "alternateName": "cfta",
                "version": f"{CFT_LANG_VERSION[0]}.{CFT_LANG_VERSION[1]}",
                "url": CFT_FP256_REPO_URL,
                "description": "Low-level bit-exact IEEE 754 tile sequencer assembly language from cft-fp256.",
            },
            {
                "@id": "https://huggingface.co/Qwen/Qwen3-1.7B",
                "@type": "CreativeWork",
                "name": "Qwen/Qwen3-1.7B Base Checkpoint",
                "url": "https://huggingface.co/Qwen/Qwen3-1.7B",
                "license": {"@id": APACHE2_LICENSE_URI},
                "description": "External Apache-2.0 1.7B thinking-capable base LLM used for controlled specialization.",
            },
            {
                "@id": "https://huggingface.co/Qwen/Qwen3-4B",
                "@type": "CreativeWork",
                "name": "Qwen/Qwen3-4B Base Checkpoint",
                "url": "https://huggingface.co/Qwen/Qwen3-4B",
                "license": {"@id": APACHE2_LICENSE_URI},
                "description": "External Apache-2.0 4B thinking-capable base LLM used for controlled specialization.",
            },
            {
                "@id": HONEST_FRAMEWORK_URL,
                "@type": "CreativeWork",
                "name": "HonestFramework Verification Discipline",
                "url": HONEST_FRAMEWORK_URL,
                "description": "Mechanical verification, planted-fault negative control, and append-only ledger discipline.",
            },
        ]
    )

    # Provenance CreateActions connecting source -> data -> models -> evals -> paper
    adapter_result_refs = [
        {"@id": f"artifacts/models/{ad['filename']}"}
        if include_adapters
        else {"@id": f"{DEFAULT_RELEASE_BASE_URL}/{ad['filename']}"}
        for ad in ADAPTER_ARCHIVES
    ]
    graph.extend(
        [
            {
                "@id": "#action-build-datasets",
                "@type": "CreateAction",
                "name": "Construct Mechanically Verified Training Corpus & Matched Splits",
                "description": (
                    "Generated 4,689 unique verified .cftl/.cfta programs with <think> traces, "
                    "filtered against 209 heldout hashes, and built deterministic v2_matched splits (seed=2026)."
                ),
                "actionStatus": "http://schema.org/CompletedActionStatus",
                "agent": {"@id": author.entity_id},
                "instrument": [
                    {"@id": "source/cft-llm/"},
                    {"@id": "source/cft-fp256/"},
                ],
                "object": [
                    {"@id": "source/cft-llm/cft_llm/benchmark/heldout_hashes.json"},
                ],
                "result": [
                    {"@id": "source/cft-llm/data/deepseek_verified/cftl.jsonl.gz"},
                    {"@id": "source/cft-llm/data/deepseek_verified/cfta.jsonl.gz"},
                    {"@id": "source/cft-llm/data/v2_matched/dataset_manifest.json"},
                ],
            },
            {
                "@id": "#action-train-adapters",
                "@type": "CreateAction",
                "name": "Train 42 Controlled Specialization LoRA Adapters (SFT, GRPO v1/v2, STaR)",
                "description": (
                    "Trained 18 local single-seed adapters (RTX 4070 / 5060 Ti) and 24 Phase 3 "
                    "3-seed replication adapters (H200 NVL) across Qwen3-1.7B and Qwen3-4B."
                ),
                "actionStatus": "http://schema.org/CompletedActionStatus",
                "agent": {"@id": author.entity_id},
                "instrument": [
                    {"@id": "source/cft-llm/"},
                    {"@id": "source/cft-fp256/"},
                ],
                "object": [
                    {"@id": "source/cft-llm/data/v2_matched/dataset_manifest.json"},
                    {"@id": "https://huggingface.co/Qwen/Qwen3-1.7B"},
                    {"@id": "https://huggingface.co/Qwen/Qwen3-4B"},
                ],
                "result": adapter_result_refs
                + [{"@id": "source/cft-llm/docs/training_runs.json"}],
            },
            {
                "@id": "#action-eval-benchmarks",
                "@type": "CreateAction",
                "name": "Mechanically Evaluate Checkpoints & Baselines on benchmark_v1 and benchmark_v2",
                "description": (
                    "Executed 182 H200 benchmark_v2 evaluations (16,380 completions), local benchmark_v1 "
                    "evaluations, and 7 zero-shot frontier/external baselines, compiling results and figures."
                ),
                "actionStatus": "http://schema.org/CompletedActionStatus",
                "agent": {"@id": author.entity_id},
                "instrument": [
                    {"@id": "source/cft-llm/"},
                    {"@id": "source/cft-fp256/"},
                ],
                "object": [
                    {"@id": "source/cft-llm/cft_llm/benchmark/benchmark_v2_manifest.json"},
                    *adapter_result_refs,
                ],
                "result": [
                    {"@id": "artifacts/evals/"},
                    {"@id": "source/cft-llm/docs/cloud_v2_results.json"},
                    {"@id": "source/cft-llm/docs/frontier_v2_results.json"},
                    {"@id": "source/cft-llm/docs/results.json"},
                    {"@id": "source/cft-llm/docs/cft-llm.pdf"},
                ],
            },
            {
                "@id": "#action-verify-gate",
                "@type": "CreateAction",
                "name": "Execute Front-Door Mechanical Verification Gate (verify/run.sh)",
                "description": (
                    "Verified authority pin, pytest suite, planted-fault negative controls, "
                    "benchmark_v1/v2 freeze checks, and GPU/Triton probes."
                ),
                "actionStatus": "http://schema.org/CompletedActionStatus",
                "agent": {"@id": author.entity_id},
                "instrument": {"@id": "source/cft-llm/verify/run.sh"},
                "object": [
                    {"@id": "source/cft-llm/"},
                    {"@id": "source/cft-fp256/"},
                ],
                "result": (
                    [{"@id": "artifacts/verification/verify-run-receipt/"}]
                    if verify_receipt_dir.is_dir()
                    else [{"@id": "source/cft-llm/docs/LEDGER.md"}]
                ),
            },
        ]
    )

    # 9. Registered Frontier-Model Audit Entities
    graph.extend(audit_entities)

    return {
        "@context": RO_CRATE_CONTEXT,
        "@graph": [_compact_entity(node) for node in graph],
    }


# Official RO-Crate 1.2 JSON-LD context vendored for 100% offline validation (Round 2 F-03):
# Source: https://w3id.org/ro/crate/1.2/context
#         (ResearchObject/ro-crate@acc972ded9a0c2550fc3da957a1ffd1e61c6cece docs/_specification/1.2/context.jsonld)
VENDORED_RO_CRATE_CONTEXT_PATH = Path(__file__).resolve().parent / "ro_crate_1_2_context.jsonld"
VENDORED_RO_CRATE_CONTEXT_SHA256 = "27a661f6082735563d9f83145a63876cbe0c0b78624332d3ca05053253eb0d41"


@contextmanager
def _vendored_rocrate_1_2_context():
    """Serve ONLY `https://w3id.org/ro/crate/1.2/context` from the SHA-256-pinned vendored file."""
    if not VENDORED_RO_CRATE_CONTEXT_PATH.is_file():
        yield
        return
    raw_bytes = VENDORED_RO_CRATE_CONTEXT_PATH.read_bytes()
    actual_sha = sha256_file(VENDORED_RO_CRATE_CONTEXT_PATH)
    if actual_sha != VENDORED_RO_CRATE_CONTEXT_SHA256:
        raise CrateValidationError(
            f"Vendored RO-Crate 1.2 context SHA-256 mismatch: {actual_sha} != {VENDORED_RO_CRATE_CONTEXT_SHA256}",
            code="rocrate-context-corrupt",
        )
    parsed_doc = json.loads(raw_bytes.decode("utf-8"))
    target_urls = {RO_CRATE_CONTEXT, RO_CRATE_CONTEXT.rstrip("/") + "/"}

    import requests
    from rdflib.plugins.shared.jsonld import context as jsonld_context
    from rdflib.plugins.shared.jsonld import util as jsonld_util
    from rocrate_validator.utils import document_loader as rv_doc_loader
    from rocrate_validator.utils.http import HttpRequester

    orig_fetch = rv_doc_loader._fetch_json_ld
    orig_util_s2j = jsonld_util.source_to_json
    orig_ctx_s2j = jsonld_context.source_to_json
    base_rdflib_s2j = rv_doc_loader._original_source_to_json
    orig_http_getattr = HttpRequester.__getattr__

    def _local_fetch(url: str) -> Any:
        if isinstance(url, str) and url in target_urls:
            return parsed_doc
        return orig_fetch(url)

    def _local_s2j(source: Any, fragment_id: Any = None, extract_all_scripts: bool = False):
        if isinstance(source, str) and source in target_urls:
            return parsed_doc, None
        return base_rdflib_s2j(source, fragment_id, extract_all_scripts)

    def _local_http_getattr(self: Any, name: str):
        orig_callable = orig_http_getattr(self, name)
        if name.lower() not in {"get", "head"}:
            return orig_callable

        def _wrapped(url: str, *args: Any, **kwargs: Any):
            if isinstance(url, str) and url in target_urls:
                resp = requests.Response()
                resp.status_code = 200
                resp._content = raw_bytes if name.lower() == "get" else b""
                resp.url = url
                resp.headers["Content-Type"] = "application/ld+json"
                return resp
            return orig_callable(url, *args, **kwargs)

        return _wrapped

    rv_doc_loader._fetch_json_ld = _local_fetch
    jsonld_util.source_to_json = _local_s2j
    jsonld_context.source_to_json = _local_s2j
    HttpRequester.__getattr__ = _local_http_getattr  # type: ignore[method-assign]
    try:
        yield
    finally:
        rv_doc_loader._fetch_json_ld = orig_fetch
        jsonld_util.source_to_json = orig_util_s2j
        jsonld_context.source_to_json = orig_ctx_s2j
        HttpRequester.__getattr__ = orig_http_getattr  # type: ignore[method-assign]


def run_roc_validator(
    crate_dir: Path,
    *,
    strict_recommended: bool = True,
    check_remote_urls: bool = False,
) -> dict[str, Any]:
    """Validate crate_dir against official `roc-validator` `ro-crate-1.2` profile (100% offline)."""
    try:
        from rocrate_validator import models, services
    except ImportError as exc:
        raise CrateValidationError(
            "roc-validator is not installed (`pip install roc-validator`).",
            code="rocrate-validator-missing",
        ) from exc

    severity = models.Severity.RECOMMENDED if strict_recommended else models.Severity.REQUIRED
    settings = services.ValidationSettings(
        rocrate_uri=str(crate_dir.resolve()),
        profile_identifier="ro-crate-1.2",
        requirement_severity=severity,
        skip_availability_check=not check_remote_urls,
    )
    if check_remote_urls:
        result = services.validate(settings)
    else:
        with _vendored_rocrate_1_2_context():
            result = services.validate(settings)

    required_issues = []
    recommended_issues = []
    for issue in result.get_issues():
        entry = {
            "severity": str(issue.severity.name),
            "check": str(issue.check.identifier),
            "message": str(issue.message),
        }
        if issue.severity == models.Severity.REQUIRED:
            required_issues.append(entry)
        elif issue.severity == models.Severity.RECOMMENDED:
            recommended_issues.append(entry)

    non_exempt_recommended = [
        i for i in recommended_issues if i["check"] not in EXEMPT_RECOMMENDED_CHECKS
    ]
    exempt_recommended = [
        i for i in recommended_issues if i["check"] in EXEMPT_RECOMMENDED_CHECKS
    ]

    summary = {
        "profile": "ro-crate-1.2",
        "offline_context_vendored": not check_remote_urls,
        "vendored_context_sha256": VENDORED_RO_CRATE_CONTEXT_SHA256 if not check_remote_urls else None,
        "required_issues": required_issues,
        "recommended_issues": non_exempt_recommended,
        "exempt_recommended_advisories": exempt_recommended,
        "passed_required": len(required_issues) == 0,
        "passed_recommended": len(required_issues) == 0 and len(non_exempt_recommended) == 0,
    }
    if required_issues:
        raise CrateValidationError(
            f"RO-Crate 1.2 REQUIRED validation failed ({len(required_issues)} issue(s)): "
            f"{required_issues[:8]}",
            code="rocrate-validation-failed",
        )
    if strict_recommended and non_exempt_recommended:
        raise CrateValidationError(
            f"RO-Crate 1.2 RECOMMENDED validation failed ({len(non_exempt_recommended)} issue(s)): "
            f"{non_exempt_recommended[:8]}",
            code="rocrate-validation-recommended-failed",
        )
    return summary


def zip_crate(crate_dir: Path, out_zip: Path | None = None) -> Path:
    """Package crate_dir into a clean RO-Crate .zip (preserving empty dirs like .git/refs)."""
    root = crate_dir.resolve()
    zip_path = (out_zip or (root.parent / f"{root.name}.zip")).resolve()
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_zip = zip_path.parent / f"{zip_path.name}.tmp"
    if tmp_zip.exists():
        tmp_zip.unlink()

    all_entries = sorted(root.rglob("*"))
    with zipfile.ZipFile(tmp_zip, "w", allowZip64=True) as zf:
        for p in all_entries:
            rel = p.relative_to(root).as_posix()
            if p.is_dir():
                # Preserve empty directories (required so .git/refs & .git/objects remain valid git repos!)
                if not any(p.iterdir()):
                    zf.writestr(rel.rstrip("/") + "/", b"")
            elif p.is_file():
                comp = (
                    zipfile.ZIP_STORED
                    if p.suffix.lower() in PRECOMPRESSED_SUFFIXES
                    else zipfile.ZIP_DEFLATED
                )
                zf.write(p, arcname=rel, compress_type=comp)

    tmp_zip.replace(zip_path)
    return zip_path


def _write_seal_layer(
    *,
    crate_dir: Path,
    crate_version: str,
    crate_profile: str,
    date_published: str,
    author: AuthorMetadata,
    doi: str | None,
    payload_manifest: dict[str, Any],
    include_adapters: bool,
    sha256_sums: dict[str, str],
    external_adapter_sizes: dict[str, int],
    audits: list[ParsedAuditReport],
) -> dict[str, Any]:
    """Write ro-crate-metadata.json, ro-crate-preview.html, and crate_manifest.json."""
    metadata = _build_rocrate_metadata(
        crate_dir=crate_dir,
        crate_version=crate_version,
        crate_profile=crate_profile,
        date_published=date_published,
        author=author,
        doi=doi,
        payload_manifest=payload_manifest,
        include_adapters=include_adapters,
        sha256_sums=sha256_sums,
        external_adapter_sizes=external_adapter_sizes,
        audits=audits,
    )
    (crate_dir / "ro-crate-metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    preview_html = render_preview_html(
        crate_dir=crate_dir,
        crate_version=crate_version,
        crate_profile=crate_profile,
        date_published=date_published,
        author=author,
        doi=doi,
        payload_manifest=payload_manifest,
        crate_manifest_sha256_placeholder=None,
        audits=audits,
    )
    (crate_dir / "ro-crate-preview.html").write_text(preview_html, encoding="utf-8")

    crate_manifest = build_crate_manifest(
        crate_dir,
        payload_manifest=payload_manifest,
        registered_audits=[a.rel_posix for a in audits],
    )
    write_crate_manifest(crate_dir, crate_manifest)
    return crate_manifest


def build_crate(
    *,
    out_dir: Path,
    repo_dir: Path = REPO_ROOT,
    cft_fp256_dir: Path | None = None,
    work_dir: Path = DEFAULT_WORK_DIR,
    release_dir: Path | None = None,
    include_adapters: bool = True,
    make_zip: bool = False,
    crate_version: str = DEFAULT_CRATE_VERSION,
    date_published: str | None = None,
    author: AuthorMetadata = AuthorMetadata(),
    doi: str | None = None,
    allow_dirty: bool = False,
    extra_audits: list[Path] | None = None,
    strict_roc_validator: bool = True,
    skip_roc_validator: bool = False,
) -> dict[str, Any]:
    """Assemble, seal, and mechanically validate a cft-llm RO-Crate 1.2 directory (+ optional .zip)."""
    repo_abs = repo_dir.resolve()
    if not allow_dirty and _git_is_dirty(repo_abs):
        raise CrateError(
            f"Repository {repo_abs} has uncommitted changes. Commit first or pass --allow-dirty.",
            code="crate-dirty-repo",
        )

    fp256_src = (
        cft_fp256_dir.resolve()
        if cft_fp256_dir is not None
        else (
            (work_dir / "cft-fp256-pinned")
            if (work_dir / "cft-fp256-pinned").is_dir()
            else default_cft_fp256_dir()
        )
    )
    rel_src = (release_dir or (work_dir / "release_v1")).resolve()
    if not rel_src.is_dir():
        raise CrateArtifactMissingError(
            f"Release archive directory not found: {rel_src}",
            code="crate-artifact-missing",
        )

    sums_src = rel_src / "SHA256SUMS.txt"
    if not sums_src.is_file():
        raise CrateArtifactMissingError(
            f"Missing SHA256SUMS.txt in {rel_src}",
            code="crate-artifact-missing",
        )
    sha256_sums = _parse_sha256sums(sums_src)

    crate_profile = "full" if include_adapters else "audit"
    pub_date = date_published or dt.date.today().isoformat()
    out_abs = out_dir.resolve()
    if out_abs.exists():
        shutil.rmtree(out_abs)
    out_abs.mkdir(parents=True, exist_ok=True)

    # 1. Clean single-commit git snapshots of cft-llm and pinned cft-fp256
    cft_llm_commit = _shallow_clone_commit(repo_abs, out_abs / "source" / "cft-llm")
    cft_fp256_commit = _shallow_clone_commit(
        fp256_src, out_abs / "source" / "cft-fp256", expected_commit=CFT_FP256_COMMIT
    )
    # Immediately prove the packaged sibling authority loads cleanly offline (without polluting __pycache__)
    with _no_bytecode():
        load_authority(out_abs / "source" / "cft-fp256")

    # 2. Raw evaluation archives (verified against release_v1/SHA256SUMS.txt, then sanitized per F-06)
    evals_dst = out_abs / "artifacts" / "evals"
    evals_dst.mkdir(parents=True, exist_ok=True)
    sanitized_cloud_sha: str | None = None
    for fname in ("cloud-eval-v2-182-runs.tar.gz", "local-and-frontier-evals.tar.gz"):
        src_file = rel_src / fname
        if not src_file.is_file():
            raise CrateArtifactMissingError(
                f"Missing required eval archive: {src_file}",
                code="crate-artifact-missing",
            )
        if fname in sha256_sums:
            src_actual = sha256_file(src_file)
            if src_actual != sha256_sums[fname]:
                raise CrateError(
                    f"Checksum mismatch on source {fname}: {src_actual} != {sha256_sums[fname]}",
                    code="crate-source-checksum-mismatch",
                )
        dst_file = evals_dst / fname
        if fname == "cloud-eval-v2-182-runs.tar.gz":
            _stage_sanitized_cloud_eval_tar(
                src_file,
                dst_file,
                out_abs / "source" / "cft-llm" / "docs" / "cloud_v2_results.json",
            )
            sanitized_cloud_sha = sha256_file(dst_file)
        else:
            shutil.copy2(src_file, dst_file)

    # 3. Training logs & cloud orchestration logs
    tlogs_dst = out_abs / "artifacts" / "training_logs"
    tlogs_dst.mkdir(parents=True, exist_ok=True)
    _collect_local_training_logs(work_dir, tlogs_dst / "local-training-logs.tar.gz")
    _collect_cloud_orchestration_logs(
        work_dir, tlogs_dst / "cloud-orchestration-logs.tar.gz"
    )

    # 4. Latest passing verify/run.sh receipt
    latest_verify = _find_latest_passing_verify_run(repo_abs)
    if latest_verify is not None:
        vr_dst = out_abs / "artifacts" / "verification" / "verify-run-receipt"
        shutil.copytree(latest_verify, vr_dst)

    # 5. Model artifacts & base model manifest
    models_dst = out_abs / "artifacts" / "models"
    models_dst.mkdir(parents=True, exist_ok=True)
    packaged_pdf_path = out_abs / "source" / "cft-llm" / "docs" / "cft-llm.pdf"
    packaged_pdf_sha = sha256_file(packaged_pdf_path) if packaged_pdf_path.is_file() else ""
    rewritten_sums = _rewrite_sha256sums_text(
        sums_src.read_text(encoding="utf-8"),
        sanitized_cloud_sha=sanitized_cloud_sha,
        packaged_pdf_sha=packaged_pdf_sha or None,
    )
    (models_dst / "SHA256SUMS.txt").write_text(rewritten_sums, encoding="utf-8")
    (models_dst / "base_models.json").write_text(
        json.dumps(_collect_base_models_metadata(work_dir), indent=2) + "\n",
        encoding="utf-8",
    )

    external_adapter_sizes: dict[str, int] = {}
    for ad in ADAPTER_ARCHIVES:
        fname = ad["filename"]
        src_file = rel_src / fname
        if src_file.is_file():
            external_adapter_sizes[fname] = src_file.stat().st_size
        if include_adapters:
            if not src_file.is_file():
                raise CrateArtifactMissingError(
                    f"Missing adapter archive for full profile: {src_file}",
                    code="crate-artifact-missing",
                )
            dst_file = models_dst / fname
            shutil.copy2(src_file, dst_file)
            if fname in sha256_sums:
                actual = sha256_file(dst_file)
                if actual != sha256_sums[fname]:
                    raise CrateError(
                        f"Checksum mismatch copying {fname}: {actual} != {sha256_sums[fname]}",
                        code="crate-source-checksum-mismatch",
                    )

    # 6. Environment lockfiles, per-run training recipes, & hardware snapshot
    _collect_environment_lock(
        out_abs / "environment",
        repo_dir=out_abs / "source" / "cft-llm",
        cft_fp256_dir=out_abs / "source" / "cft-fp256",
        date_published=pub_date,
    )

    # 7. Audits folder (templates, protocol, schema, prior-round archive, and any committed/passed reports)
    audits_src = repo_abs / "audits"
    audits_dst = out_abs / "audits"
    reports_dst = audits_dst / "reports"
    reports_dst.mkdir(parents=True, exist_ok=True)
    for fname in (
        "README.md",
        "AUDITOR_INSTRUCTIONS.md",
        "AUDIT_TEMPLATE.md",
        "audit_report.schema.json",
    ):
        src_f = audits_src / fname
        if not src_f.is_file():
            raise CrateArtifactMissingError(
                f"Missing audit template file: {src_f}",
                code="crate-artifact-missing",
            )
        shutil.copy2(src_f, audits_dst / fname)

    if (audits_src / "archive").is_dir():
        shutil.copytree(audits_src / "archive", audits_dst / "archive")
    if (audits_src / "reports" / "README.md").is_file():
        shutil.copy2(audits_src / "reports" / "README.md", reports_dst / "README.md")
    if (audits_src / "reports").is_dir():
        for r in sorted((audits_src / "reports").glob("*.audit.md")):
            shutil.copy2(r, reports_dst / r.name)
    for extra in extra_audits or []:
        shutil.copy2(extra, reports_dst / extra.name)

    # 8. Top-level REPRODUCE.md & validate.sh (profile-invariant so audit and full crates share identical core_experiment_sha256)
    (out_abs / "REPRODUCE.md").write_text(
        _render_reproduce_md(
            crate_version=crate_version,
            cft_llm_commit=cft_llm_commit,
            cft_fp256_commit=cft_fp256_commit,
        ),
        encoding="utf-8",
    )
    val_sh = out_abs / "validate.sh"
    val_sh.write_text(_render_validate_sh(), encoding="utf-8")
    val_sh.chmod(0o755)

    # 9. Hygiene & secret-leak scan BEFORE freezing payload manifest
    scan_for_leaks(out_abs)

    # 10. Compute and write Tier-1 immutable payload_manifest.json
    payload_manifest = build_payload_manifest(
        out_abs,
        crate_version=crate_version,
        crate_profile=crate_profile,
        cft_llm_commit=cft_llm_commit,
        cft_fp256_commit=cft_fp256_commit,
    )
    # Persist build configuration metadata inside payload_manifest? No — store cleanly in
    # payload_manifest top-level metadata (not in `files` dict) so `register-audits` stays
    # deterministic and preserves author/DOI/date settings without modifying payload files!
    payload_manifest["metadata"] = {
        "date_published": pub_date,
        "author": {
            "name": author.name,
            "orcid": author.orcid,
            "emails": list(author.emails),
            "affiliation": author.affiliation,
        },
        "doi": doi,
        "include_adapters": include_adapters,
        "external_adapter_sizes": external_adapter_sizes,
    }
    write_payload_manifest(out_abs, payload_manifest)

    # 11. Validate any submitted audit reports already present
    parsed_audits: list[ParsedAuditReport] = []
    for report_path in discover_audit_reports(out_abs):
        parsed_audits.append(parse_and_validate_audit(report_path, out_abs))

    # 12. Write RO-Crate 1.2 descriptor, preview HTML, and Tier-2 crate_manifest.json
    crate_manifest = _write_seal_layer(
        crate_dir=out_abs,
        crate_version=crate_version,
        crate_profile=crate_profile,
        date_published=pub_date,
        author=author,
        doi=doi,
        payload_manifest=payload_manifest,
        include_adapters=include_adapters,
        sha256_sums=sha256_sums,
        external_adapter_sizes=external_adapter_sizes,
        audits=parsed_audits,
    )

    # 13. Full validation (manifests + leak scan + audits + official roc-validator)
    val = validate_crate(
        out_abs,
        strict_recommended=strict_roc_validator,
        skip_roc_validator=skip_roc_validator,
    )

    zip_path: Path | None = None
    if make_zip:
        zip_path = zip_crate(out_abs)

    return {
        "crate_dir": str(out_abs),
        "zip_path": str(zip_path) if zip_path else None,
        "crate_profile": crate_profile,
        "crate_version": crate_version,
        "cft_llm_commit": cft_llm_commit,
        "cft_fp256_commit": cft_fp256_commit,
        "payload_manifest_sha256": payload_manifest["payload_manifest_sha256"],
        "core_experiment_sha256": payload_manifest["core_experiment_sha256"],
        "crate_manifest_sha256": crate_manifest["crate_manifest_sha256"],
        "payload_file_count": payload_manifest["file_count"],
        "crate_file_count": crate_manifest["file_count"],
        "registered_audit_count": len(parsed_audits),
        "validation": val,
    }


def register_audits(
    crate_dir: Path,
    *,
    add_audits: list[Path] | None = None,
    make_zip: bool = False,
    doi: str | None = None,
    author_override: AuthorMetadata | None = None,
    date_published_override: str | None = None,
    allow_stale: bool = False,
    strict_roc_validator: bool = True,
    skip_roc_validator: bool = False,
) -> dict[str, Any]:
    """Validate and register all `audits/reports/*.audit.md` into an existing RO-Crate.

    Never touches the immutable experiment payload (nor rebuilds 3.8 GB of adapter archives).
    Verifies every audit report against `payload_manifest_sha256` before resealing.
    """
    root = crate_dir.resolve()
    payload_manifest = load_payload_manifest(root)
    meta = payload_manifest.get("metadata", {})

    # Copy any newly provided audit files into audits/reports/
    reports_dir = root / "audits" / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    for src in add_audits or []:
        src_abs = src.resolve()
        if not src_abs.is_file():
            raise CrateArtifactMissingError(
                f"Audit report not found: {src_abs}", code="audit-file-missing"
            )
        dst = reports_dir / src_abs.name
        if src_abs != dst:
            shutil.copy2(src_abs, dst)

    # Check payload hasn't been tampered with before ingesting audits
    scan_for_leaks(root)
    # Re-verify every payload file against payload_manifest.json
    expected_payload = payload_manifest.get("files", {})
    for rel, finfo in sorted(expected_payload.items()):
        p = root / rel
        if not p.is_file():
            raise CrateError(f"Missing payload file: {rel}", code="crate-missing-file")
        if sha256_file(p) != finfo["sha256"]:
            raise CrateError(
                f"Payload file modified after freeze: {rel}",
                code="crate-manifest-mismatch",
            )

    # Parse & strictly validate every audit report
    parsed_audits = [
        parse_and_validate_audit(p, root, allow_stale=allow_stale)
        for p in discover_audit_reports(root)
    ]

    # Check unique audit_ids across all registered audits
    audit_ids = [a.audit_id for a in parsed_audits]
    if len(audit_ids) != len(set(audit_ids)):
        raise CrateError(
            f"Duplicate audit_id detected among submitted reports: {audit_ids}",
            code="audit-duplicate-id",
        )

    author_dict = meta.get("author", {})
    author = author_override or AuthorMetadata(
        name=author_dict.get("name", AuthorMetadata().name),
        orcid=author_dict.get("orcid", AuthorMetadata().orcid),
        emails=tuple(author_dict.get("emails", AuthorMetadata().emails)),
        affiliation=author_dict.get("affiliation"),
    )
    pub_date = date_published_override or meta.get(
        "date_published", dt.date.today().isoformat()
    )
    final_doi = doi if doi is not None else meta.get("doi")
    include_adapters = bool(
        meta.get("include_adapters", payload_manifest.get("crate_profile") == "full")
    )
    external_adapter_sizes = dict(meta.get("external_adapter_sizes", {}))

    sums_path = root / "artifacts" / "models" / "SHA256SUMS.txt"
    sha256_sums = _parse_sha256sums(sums_path) if sums_path.is_file() else {}

    crate_manifest = _write_seal_layer(
        crate_dir=root,
        crate_version=payload_manifest["crate_version"],
        crate_profile=payload_manifest["crate_profile"],
        date_published=pub_date,
        author=author,
        doi=final_doi,
        payload_manifest=payload_manifest,
        include_adapters=include_adapters,
        sha256_sums=sha256_sums,
        external_adapter_sizes=external_adapter_sizes,
        audits=parsed_audits,
    )

    val = validate_crate(
        root,
        allow_stale_audits=allow_stale,
        strict_recommended=strict_roc_validator,
        skip_roc_validator=skip_roc_validator,
    )

    zip_path: Path | None = None
    if make_zip:
        zip_path = zip_crate(root)

    return {
        "crate_dir": str(root),
        "zip_path": str(zip_path) if zip_path else None,
        "payload_manifest_sha256": payload_manifest["payload_manifest_sha256"],
        "core_experiment_sha256": payload_manifest["core_experiment_sha256"],
        "crate_manifest_sha256": crate_manifest["crate_manifest_sha256"],
        "registered_audit_count": len(parsed_audits),
        "registered_audits": [
            {
                "audit_id": a.audit_id,
                "model_name": a.frontmatter["auditor"]["model_name"],
                "overall_verdict": a.overall_verdict,
                "file": a.rel_posix,
            }
            for a in parsed_audits
        ],
        "validation": val,
    }


def validate_crate(
    crate_dir: Path,
    *,
    allow_stale_audits: bool = False,
    strict_recommended: bool = True,
    skip_roc_validator: bool = False,
    check_remote_urls: bool = False,
) -> dict[str, Any]:
    """Run full mechanical verification of a built RO-Crate 1.2 directory."""
    root = crate_dir.resolve()
    leak_info = scan_for_leaks(root)
    manifest_info = verify_manifests(root)

    parsed_audits = [
        parse_and_validate_audit(p, root, allow_stale=allow_stale_audits)
        for p in discover_audit_reports(root)
    ]

    # Verify every discovered audit is actually registered inside ro-crate-metadata.json
    meta_path = root / "ro-crate-metadata.json"
    if not meta_path.is_file():
        raise CrateValidationError(
            f"Missing ro-crate-metadata.json in {root}",
            code="rocrate-metadata-missing",
        )
    meta_json = json.loads(meta_path.read_text(encoding="utf-8"))
    graph_ids = {node.get("@id") for node in meta_json.get("@graph", []) if isinstance(node, dict)}
    for a in parsed_audits:
        if a.rel_posix not in graph_ids or f"#review-{a.audit_id}" not in graph_ids:
            raise CrateValidationError(
                f"Audit report {a.rel_posix} exists on disk but is not registered in ro-crate-metadata.json. "
                "Run `python -m cft_llm.rocrate register-audits`.",
                code="audit-unregistered",
            )

    roc_result: dict[str, Any]
    if skip_roc_validator:
        roc_result = {"skipped": True}
    else:
        roc_result = run_roc_validator(
            root,
            strict_recommended=strict_recommended,
            check_remote_urls=check_remote_urls,
        )

    return {
        "ok": True,
        "crate_dir": str(root),
        "leak_scan": leak_info,
        "manifests": manifest_info,
        "audits_verified": [
            {
                "audit_id": a.audit_id,
                "model_name": a.frontmatter["auditor"]["model_name"],
                "overall_verdict": a.overall_verdict,
                "file": a.rel_posix,
            }
            for a in parsed_audits
        ],
        "roc_validator": roc_result,
    }
