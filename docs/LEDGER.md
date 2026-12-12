# Experiment & Verification Ledger

Append-only, dated record of runs, exact commands, versions, and failures
(HonestFramework §7). **Never edit an earlier entry to match a later belief;
append a new entry below.**

---

## 2026-12-12 — M0: Repository bootstrap & authority pin

- **Authority pinned:** `cft-fp256` commit `6196267e59ca32a8128d7285ab7ff6b220fb3726`
  (`nightly data: night 40 (2026-12-10)`), `cft_golden.lang.version.VERSION = (1, 4)`.
- **Host environment measured (`wsl -d cft-gpu`):**
  - OS: Ubuntu 24.04.5 LTS, Python 3.12.3, RAM 47 GiB.
  - Disk: `/` (WSL ext4) 841 GiB free of 1007 GiB; `/mnt/c` 72 GiB free of 1.9 TiB (97% full).
    Heavy artifacts (`venv`, `hf-cache`, `uv-cache`, `datasets`, `runs`) placed in `/root/cft-llm-work`.
  - GPUs visible in WSL `cft-gpu`:
    - `GPU 0`: NVIDIA GeForce RTX 4070 (12,282 MiB, `sm_89`)
    - `GPU 1`: NVIDIA GeForce RTX 5060 Ti (16,311 MiB, `sm_120`)
  - CUDA toolkits present: `/usr/local/cuda-12.9` (`12.9`), `/usr/local/cuda-13.3` (`13.3`).
- **Baseline ML setup:** Installing PyTorch (`cu129`), Unsloth, TRL/PEFT/Transformers/bitsandbytes,
  `mpmath`, `sympy`, `pytest`, `openai`, `httpx` via `scripts/setup_wsl_env.sh`.
  *(Verification gate output appended once installation and `verify/run.sh --require-all` complete.)*

## 2026-12-12 — M0: WSL ML venv verification, catches, and first full gate pass

- **Command 1 (initial setup):** `wsl -d cft-gpu -- bash /mnt/c/Users/logan/source/repos/cft-llm/scripts/setup_wsl_env.sh`
  - Installed `/root/cft-llm-work/venv` (Python 3.12.3): `torch 2.14.1+cu130`, `unsloth 2026.12.8`,
    `unsloth-zoo 2026.12.6`, `trl 1.19.0`, `transformers 5.18.0`, `peft 0.22.0`,
    `bitsandbytes 0.51.0`, `datasets 4.8.5`, `triton 3.8.0`, `mpmath 1.3.0`,
    `sympy 1.14.0`, `pytest 9.2.0`, `openai 3.68.0`, `cft-llm 0.1.0`.
  - **Catches from reading the log (despite `rc=0`):**
    1. `fatal error: Python.h: No such file or directory` caused Triton to print
       `Triton is not supported on current platform, roll back to CPU`. Fixed by repairing
       an interrupted `python3.12` apt state (`apt-get install -f -y`), installing
       `python3.12-dev`, and adding a live Triton CUDA kernel compile+execute check
       (`probe_triton_cuda`) to `cft_llm/env_check.py`.
    2. Heterogeneous GPU ordering warning (`CUDA_DEVICE_ORDER=PCI_BUS_ID` required so
       CUDA indices match `nvidia-smi`). Exported in `verify/run.sh` and `scripts/setup_wsl_env.sh`.
    3. Unsloth import-order warning in `env_check.py`; moved `unsloth` ahead of
       `transformers`/`peft`/`trl` in `ML_PACKAGES`.
- **Command 2 (first gate run, FAILED):**
  `wsl -d cft-gpu -- bash /mnt/c/Users/logan/source/repos/cft-llm/verify/run.sh --require-all`
  (run `20261212-132703-nogit`): 3 passed (`authority`, `controls`, `ml-gpu`), 1 failed (`unit`:
  `test_authority.py` checked `system.name` instead of `system.graph.system`). Fixed test and
  added `--authority-only` so `--budget quick` avoids a 30s ML import.
- **Command 3 (clean gate pass, PASSED):**
  `wsl -d cft-gpu -- bash /mnt/c/Users/logan/source/repos/cft-llm/verify/run.sh --require-all`
  (run `20261212-132853-nogit`):
  - `authority`: ok (2s) — `cft-fp256 @ 6196267e59ca`, lang `1.4`
  - `unit`: ok (2s) — `4 passed in 0.81s` (positive `.cftl`/`.cfta` parse + 3 authority negative controls)
  - `controls`: ok — sabotaged commit pin refused with `AuthorityDriftError` (`authority-commit-drift`)
  - `ml-gpu`: ok (20s) — `torch 2.14.1+cu130` / `cuda 13.0` (`CUDA_DEVICE_ORDER=PCI_BUS_ID`),
    `gpu 0` RTX 4070 (`sm_89`, 12,281 MiB) `bf16_64x64=64.0`,
    `gpu 1` RTX 5060 Ti (`sm_120`, 16,283 MiB) `bf16_64x64=64.0`,
    `triton_gpu={'ok': True, 'triton_version': '3.8.0'}`.
  - Verdict: `passed 4, failed 0, skipped 0, cached 0` (`== PASSED`). Note: `vllm` is not yet
    installed (`None`); will be added/verified when we reach GRPO in M4.
