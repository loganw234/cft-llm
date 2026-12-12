"""Environment & GPU verification probe for cft-llm.

Prints concrete, measurable facts about the authority, Python packages, and
every visible CUDA device (running an actual compute op on each GPU rather
than trusting torch.cuda.is_available()).
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import platform
import sys
from pathlib import Path

from .authority import CFT_FP256_COMMIT, CFT_LANG_VERSION, load_authority


CORE_PACKAGES = ("mpmath", "sympy", "pytest")
ML_PACKAGES = ("unsloth", "torch", "transformers", "peft", "trl", "datasets", "bitsandbytes", "vllm", "openai")


def probe_packages(names: tuple[str, ...]) -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for name in names:
        try:
            mod = importlib.import_module(name)
            versions[name] = getattr(mod, "__version__", "installed")
        except Exception as exc:
            versions[name] = None
            _ = exc
    return versions


def probe_triton_cuda() -> dict[str, object]:
    """Compile and execute a real Triton kernel on GPU 0 so missing Python.h fails loudly."""
    try:
        import torch
        import triton
        import triton.language as tl
    except ImportError as exc:
        return {"ok": False, "reason": f"import error: {exc}"}

    if not torch.cuda.is_available():
        return {"ok": False, "reason": "CUDA unavailable"}

    @triton.jit
    def _add_one(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask)
        tl.store(out_ptr + offs, x + 1.0, mask=mask)

    x = torch.arange(16, dtype=torch.float32, device="cuda:0")
    out = torch.empty_like(x)
    _add_one[(1,)](x, out, 16, BLOCK=16)
    torch.cuda.synchronize("cuda:0")
    expected = torch.arange(1, 17, dtype=torch.float32, device="cuda:0")
    if not torch.equal(out, expected):
        raise RuntimeError(f"Triton kernel mismatch: got {out.tolist()}, expected {expected.tolist()}")
    return {"ok": True, "triton_version": triton.__version__}


def probe_gpus() -> dict[str, object]:
    try:
        import torch
    except ImportError:
        return {"available": False, "reason": "torch not installed", "devices": []}

    if not torch.cuda.is_available():
        return {"available": False, "reason": "torch.cuda.is_available() is False", "devices": []}

    devices = []
    for idx in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(idx)
        dev = torch.device(f"cuda:{idx}")
        # Execute an actual bf16 matmul on this specific GPU to prove the
        # kernel compiles & runs for its compute capability (e.g. sm_89 and sm_120).
        a = torch.ones((64, 64), dtype=torch.bfloat16, device=dev)
        b = torch.ones((64, 64), dtype=torch.bfloat16, device=dev)
        c = a @ b
        torch.cuda.synchronize(dev)
        val = float(c[0, 0].item())
        if val != 64.0:
            raise RuntimeError(f"GPU {idx} ({props.name}) bf16 matmul returned {val}, expected 64.0")
        devices.append(
            {
                "index": idx,
                "name": props.name,
                "vram_mib": int(props.total_memory // (1024 * 1024)),
                "compute_cap": f"{props.major}.{props.minor}",
                "bf16_matmul_64x64": val,
            }
        )

    return {
        "available": True,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "devices": devices,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify cft-llm authority, packages, and GPUs.")
    parser.add_argument("--authority-only", action="store_true", help="Skip ML/GPU probes (fast check).")
    parser.add_argument("--require-ml", action="store_true", help="Fail if ML stack or GPUs are unavailable.")
    parser.add_argument("--require-unsloth", action="store_true", help="Fail if unsloth is unavailable.")
    parser.add_argument("--require-vllm", action="store_true", help="Fail if vllm is unavailable.")
    parser.add_argument("--json", action="store_true", help="Emit JSON report.")
    args = parser.parse_args(argv)

    auth = load_authority()
    core = probe_packages(CORE_PACKAGES)
    if args.authority_only and not (args.require_ml or args.require_unsloth or args.require_vllm):
        ml: dict[str, str | None] = {}
        gpu: dict[str, object] = {"available": False, "reason": "skipped (--authority-only)", "devices": []}
        triton_gpu: dict[str, object] = {"ok": False, "reason": "skipped (--authority-only)"}
    else:
        ml = probe_packages(ML_PACKAGES)
        gpu = probe_gpus()
        triton_gpu = probe_triton_cuda() if gpu["available"] else {"ok": False, "reason": "CUDA unavailable"}

    report = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "authority": {
            "repo_root": str(auth.repo_root),
            "commit": auth.commit,
            "pinned_commit": CFT_FP256_COMMIT,
            "lang_version": list(auth.lang_version),
            "pinned_lang_version": list(CFT_LANG_VERSION),
        },
        "hf_home": os.environ.get("HF_HOME"),
        "cuda_device_order": os.environ.get("CUDA_DEVICE_ORDER"),
        "core_packages": core,
        "ml_packages": ml,
        "gpu": gpu,
        "triton_gpu": triton_gpu,
    }

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"python:     {report['python']} ({report['platform']})")
        print(f"authority:  {auth.repo_root} @ {auth.commit[:12]} (lang {auth.lang_version[0]}.{auth.lang_version[1]})")
        print(f"core:       {core}")
        print(f"ml:         {ml}")
        if gpu["available"]:
            print(f"cuda:       torch {gpu['torch_version']} / cuda {gpu['cuda_version']} (order={report['cuda_device_order']})")
            for d in gpu["devices"]:
                print(
                    f"  gpu {d['index']}:   {d['name']} ({d['vram_mib']} MiB, sm_{d['compute_cap'].replace('.', '')}) "
                    f"bf16_64x64={d['bf16_matmul_64x64']}"
                )
            print(f"triton_gpu: {triton_gpu}")
        else:
            print(f"cuda:       UNAVAILABLE ({gpu['reason']})")

    missing_core = [k for k, v in core.items() if v is None]
    if missing_core:
        print(f"ERROR: missing core packages: {missing_core}", file=sys.stderr)
        return 1

    if args.require_ml:
        req = ["torch", "transformers", "peft", "trl", "datasets", "bitsandbytes"]
        missing_ml = [k for k in req if ml.get(k) is None]
        if missing_ml:
            print(f"ERROR: missing ML packages: {missing_ml}", file=sys.stderr)
            return 1
        if not gpu["available"] or not gpu["devices"]:
            print(f"ERROR: no working CUDA GPU: {gpu}", file=sys.stderr)
            return 1
        if not triton_gpu.get("ok"):
            print(f"ERROR: Triton GPU kernel check failed: {triton_gpu}", file=sys.stderr)
            return 1

    if args.require_unsloth and ml.get("unsloth") is None:
        print("ERROR: unsloth not installed", file=sys.stderr)
        return 1

    if args.require_vllm and ml.get("vllm") is None:
        print("ERROR: vllm not installed", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
