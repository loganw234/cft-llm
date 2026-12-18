"""Single source of truth for the cft-fp256 authority pin and experiment constants.

HonestFramework §1 & §4:
- One authority defines correctness for .cftl and .cfta: cft-fp256's python/cft_golden
  and python/cftc at a pinned git commit.
- Never reimplement a parser, compiler, or simulator in cft-llm.
- Refuse missing or drifted authorities by name rather than proceeding silently.
"""

from __future__ import annotations

import importlib
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

# Pinned authority commit in sibling repository cft-fp256.
CFT_FP256_COMMIT = "6196267e59ca32a8128d7285ab7ff6b220fb3726"
CFT_LANG_VERSION = (1, 4)

# Heavy artifacts (venv, HF cache, datasets, checkpoints) live on WSL ext4, not C:\.
DEFAULT_WORK_DIR = Path("/root/cft-llm-work")

# Experiment matrix constants (single-sourced here).
MODELS: dict[str, str] = {
    "qwen3-1.7b": "Qwen/Qwen3-1.7B",
    "qwen3-4b": "Qwen/Qwen3-4B",
}
ARMS: tuple[str, ...] = ("base", "cftl-only", "cfta-only", "combined")
STAGES: tuple[str, ...] = ("base", "sft", "grpo")
BENCHMARK_FAMILIES: tuple[str, ...] = ("spec", "goal", "explore")
ABSTRACTION_SLICES: tuple[str, ...] = ("shared", "cftl-native", "cfta-native")


class AuthorityError(RuntimeError):
    """Base error for a refused authority load."""

    code: str = "authority-error"


class AuthorityMissingError(AuthorityError):
    """cft-fp256 repository or python/ directory does not exist."""

    code: str = "authority-missing"


class AuthorityDriftError(AuthorityError):
    """cft-fp256 HEAD commit does not match CFT_FP256_COMMIT."""

    code: str = "authority-commit-drift"


class AuthorityVersionError(AuthorityError):
    """cft_golden.lang.version.VERSION does not match CFT_LANG_VERSION."""

    code: str = "authority-lang-version-drift"


class AuthorityDirtyError(AuthorityError):
    """cft-fp256 working tree has uncommitted edits or untracked files (Round 3 F-07)."""

    code: str = "authority-dirty-tree"


@dataclass(frozen=True)
class Authority:
    """Verified handle to the pinned cft-fp256 oracle modules."""

    repo_root: Path
    commit: str
    lang_version: tuple[int, int]
    lang: ModuleType
    asm: ModuleType
    seq: ModuleType
    softfloat: ModuleType
    cftc: ModuleType


def default_cft_fp256_dir() -> Path:
    """Resolve cft-fp256 location from env or sibling checkout."""
    env_dir = os.environ.get("CFT_FP256_DIR")
    if env_dir:
        return Path(env_dir)
    sibling = Path(__file__).resolve().parents[2] / "cft-fp256"
    if sibling.exists():
        return sibling
    wsl_default = Path("/mnt/c/Users/logan/source/repos/cft-fp256")
    return wsl_default


def read_git_head(repo_root: Path) -> str:
    """Return full 40-char git HEAD SHA of repo_root, or raise AuthorityMissingError."""
    if not repo_root.is_dir():
        raise AuthorityMissingError(f"cft-fp256 directory not found: {repo_root}")
    try:
        proc = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError as exc:
        raise AuthorityMissingError("git executable not found while checking cft-fp256 HEAD") from exc
    if proc.returncode != 0:
        raise AuthorityMissingError(
            f"failed to read git HEAD of {repo_root} (rc={proc.returncode}): {proc.stderr.strip()}"
        )
    return proc.stdout.strip()


def read_git_status_porcelain(repo_root: Path) -> str:
    """Return `git status --porcelain` output without mutating `.git/index` locks.

    Uses `-c core.fileMode=false` so POSIX executable-bit stripping from
    `zipfile.ZipFile.extractall()` or Windows/NTFS unpacks of RO-Crate archives
    does not trigger false dirty-tree refusals, while still catching every
    content edit, deletion, symlink/type change, and untracked file.
    """
    if not repo_root.is_dir():
        raise AuthorityMissingError(f"cft-fp256 directory not found: {repo_root}")
    env = dict(os.environ)
    env["GIT_OPTIONAL_LOCKS"] = "0"
    try:
        proc = subprocess.run(
            ["git", "-C", str(repo_root), "-c", "core.fileMode=false", "status", "--porcelain"],
            capture_output=True,
            text=True,
            check=False,
            env=env,
        )
    except FileNotFoundError as exc:
        raise AuthorityMissingError("git executable not found while checking cft-fp256 status") from exc
    if proc.returncode != 0:
        raise AuthorityMissingError(
            f"failed to read git status of {repo_root} (rc={proc.returncode}): {proc.stderr.strip()}"
        )
    return proc.stdout.strip()


def load_authority(
    repo_root: Path | str | None = None,
    *,
    expected_commit: str = CFT_FP256_COMMIT,
    expected_lang_version: tuple[int, int] = CFT_LANG_VERSION,
    require_exact_commit: bool = True,
    require_clean_tree: bool = True,
) -> Authority:
    """Verify cft-fp256 commit, clean working tree, and language version; return oracle handles."""
    root = Path(repo_root) if repo_root is not None else default_cft_fp256_dir()
    py_dir = root / "python"
    if not py_dir.is_dir():
        raise AuthorityMissingError(f"cft-fp256 python directory missing: {py_dir}")

    actual_commit = read_git_head(root)
    if require_exact_commit and actual_commit != expected_commit:
        raise AuthorityDriftError(
            f"cft-fp256 HEAD {actual_commit} != pinned {expected_commit} (repo: {root})"
        )

    if require_exact_commit and require_clean_tree:
        dirty = read_git_status_porcelain(root)
        if dirty:
            preview = "; ".join(dirty.splitlines()[:5])
            raise AuthorityDirtyError(
                f"cft-fp256 working tree is dirty at {root}: {preview}"
            )

    py_str = str(py_dir)
    if py_str not in sys.path:
        sys.path.insert(0, py_str)

    lang = importlib.import_module("cft_golden.lang")
    lang_ver_mod = importlib.import_module("cft_golden.lang.version")
    asm = importlib.import_module("cft_golden.asm")
    seq = importlib.import_module("cft_golden.seq")
    softfloat = importlib.import_module("cft_golden.softfloat")
    cftc = importlib.import_module("cftc")

    actual_ver = tuple(lang_ver_mod.VERSION)
    if actual_ver != expected_lang_version:
        raise AuthorityVersionError(
            f"cft_golden.lang VERSION {actual_ver} != pinned {expected_lang_version}"
        )

    return Authority(
        repo_root=root,
        commit=actual_commit,
        lang_version=actual_ver,
        lang=lang,
        asm=asm,
        seq=seq,
        softfloat=softfloat,
        cftc=cftc,
    )
