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

## 2026-12-12 — M1: Verifier & GRPO reward engine + planted-fault negative controls

- **Remote setup (prior to M1):** Created private GitHub remote `https://github.com/loganw234/cft-llm`
  (`isPrivate: true`), pushed `main` (`c1282561e2337864dc249e0361d093b8908f12f1`), verified via
  `gh repo view` and `git ls-remote origin`.
- **Implemented `cft_llm/verify/`:**
  - `encoding.py`: exact IEEE 754 encoding/decoding backed directly by `cft_golden.lang.constants.round_once`,
    `cft_golden.chars`, and `cft_golden.softfloat.unpack` (refuses bare Python `float`).
  - `extract.py`: `<think>...</think>` stripping + code-fence extraction with named refusals (`unclosed-think`, `empty-output`).
  - `cftl.py`: Tier 0 parse + byte-exact canonical round-trip + `graph_sha256`, Tier 1 `cftc` compilation & resource census, Tier 2 `lang.run`.
  - `cfta.py`: Tier 0 `asm.assemble_image` + byte-exact disassemble round-trip + `image_sha256` / `structure_sha256`, Tier 1 `seq.Program.from_bytes`, Tier 2 `seq.run` with explicit `insn_budget`.
  - `scoring.py`: mechanical scorers & graded `[0.0, 1.0]` GRPO rewards for all three benchmark families (`spec`, `goal`, `explore`) across `.cftl` and `.cfta`.
- **Run 1 (`20261212-135528-c128256`, `--budget quick`, FAILED):**
  - Caught 2 bugs in `unit`: swapped `(m, e)` args in hand-rolled `round_pack` (replaced with authority's `cft_golden.lang.constants.round_once`), and `comp.lowered.bank` AttributeError (replaced with `comp.image_obj.n_consts`).
  - **Catch from reading `controls-spec.log`:** `controls-spec` had failed due to the `AttributeError` rather than `oracle-mismatch`, which `MUST_FAIL=1` reported as `ok`. Hardened both `controls` and `controls-spec` in `verify/run.sh` to wrap in `try/except` and exit `0` on any unexpected exception so crashes are caught as `NEGATIVE CONTROL DID NOT FAIL`.
- **Run 2 (`20261212-135651-c128256`, `--budget quick`, FAILED):**
  - Hardened `controls-spec` immediately proved its value, shouting `NEGATIVE CONTROL DID NOT FAIL` on `TypeError: cannot create mpf from Fraction(1, 1)` instead of masking it as a pass. Also caught `res.executed` vs `res.insns_executed` on `seq.Result` and Lorenz-63 transient horizon (`steps=250` from `(1,1,1)` gave FTLE `0.0209`; switched test to on-attractor `(1,1,20)` for `steps=600`).
- **Run 3 (`20261212-135808-c128256`, `--require-all`, PASSED):**
  `wsl -d cft-gpu -- bash /mnt/c/Users/logan/source/repos/cft-llm/verify/run.sh --require-all`
  - `authority`: ok (2s)
  - `unit`: ok (3s) — `19 passed in 2.18s` (authority + extraction + fp256 encoding + `.cftl`↔`.cfta` seam + 5 `.cftl` refusal codes + `.cftl`/`.cfta` spec/goal/explore positive and planted-fault controls)
  - `controls`: ok — `Refused as expected: authority-commit-drift`
  - `controls-spec`: ok — sign-flipped Lorenz-63 compiled (58 insns), ran finitely (`reward=0.5`), and failed textbook oracle with `failure_code='oracle-mismatch'` (`max_err=7.164e-06`)
  - `ml-gpu`: ok (19s) — both GPUs (`sm_89`, `sm_120`) + Triton `3.8.0` CUDA kernel verified
  - Verdict: `passed 5, failed 0, skipped 0, cached 0` (`== PASSED`).
