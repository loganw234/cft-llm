# Working on cft-llm

Short, and only things that are non-obvious AND have already cost hours.
The README says what this project is; this says what will bite you.

## Start here: one command answers "does it still hold?"

Run inside WSL `cft-gpu` (the ML training & GPU environment):

```bash
wsl -d cft-gpu -- bash /mnt/c/Users/logan/source/repos/cft-llm/verify/run.sh --budget quick
wsl -d cft-gpu -- bash /mnt/c/Users/logan/source/repos/cft-llm/verify/run.sh --require-all
wsl -d cft-gpu -- bash /mnt/c/Users/logan/source/repos/cft-llm/verify/run.sh --list
```

There is **no gate cache across runs**. Each invocation creates a new run id
(`<timestamp>-<commit>`) under `verify/runs/`; `--resume` skips only stages that
already passed in that same run id and refuses to cross commits. Any stage whose
tools are absent is **skipped by name with a reason**; `--require-all` makes any
skip a failure.

## The authority

`cft-fp256`'s `python/cft_golden` (`lang`, `asm`, `seq`, `softfloat`) and
`python/cftc`, pinned at commit `6196267e59ca32a8128d7285ab7ff6b220fb3726`
(language version `1.4`) in `cft_llm/authority.py`, **is the authority**.

- Never reimplement a `.cftl` or `.cfta` parser, compiler, or simulator in `cft-llm`.
- Every refusal must name its code; never degrade silently or accept a drifted
  `cft-fp256` checkout without explicitly updating the pin and recording it.
- Keep `cft-fp256/programs/` strictly **held out** of training data.

## The environments (do not confuse them)

| name | what it is | GPUs | free disk (2026-12-12) | role |
|---|---|---|---|---|
| Windows host | Desktop OS (`c:\Users\logan\source\repos\cft-llm`) | RTX 4070 + RTX 5060 Ti | **72 GB free on `C:\` (97% full)** | Git working tree & editing only |
| WSL `cft-gpu` | Ubuntu 24.04.5 LTS, Python 3.12.3, CUDA 12.9 & 13.3 | GPU 0: RTX 4070 (12 GiB, `sm_89`); GPU 1: RTX 5060 Ti (16 GiB, `sm_120`) | **841 GB free on `/`** | **All ML venvs, HF cache, datasets, SFT/GRPO runs** |
| WSL `cft2204` | Ubuntu 22.04 (Vitis/Vivado FPGA distro) | same | shared | Do **not** use for `cft-llm`; has no CUDA toolkit |

**All heavy artifacts live under `/root/cft-llm-work/` inside WSL `cft-gpu`**
(`venv/`, `hf-cache/`, `uv-cache/`, `datasets/`, `runs/`). Never put model
weights, venvs, or HF caches on `/mnt/c`.

## Traps that have already bitten

1. **PowerShell here-strings piped into `wsl -- bash` inject `\r\n` (CRLF).**
   Symptom: `bash: line N: 1\r: ambiguous redirect` or `command not found`.
   Fix: Run committed `.sh` scripts (`.gitattributes` enforces LF) via
   `wsl -d cft-gpu -- bash /mnt/c/.../script.sh`, not piped PowerShell strings.
2. **PowerShell double-quotes inside single-quoted `wsl -d cft-gpu -- bash -c '...'` get mangled or silently exit 0 with no output.**
   Symptom: `wsl` returns `rc=0` immediately with empty stdout, or `syntax error near unexpected token`.
   Fix: Put multi-step commands in a script file, or avoid nested quotes entirely; never trust `rc=0` without reading output.
3. **Heterogeneous GPUs (`sm_89` 12 GiB + `sm_120` 16 GiB) and device indices.**
   Symptom: `CUDA_VISIBLE_DEVICES=1` selects the wrong GPU because CUDA's default
   `FASTEST_FIRST` ordering disagrees with `nvidia-smi`.
   Fix: Always set `export CUDA_DEVICE_ORDER=PCI_BUS_ID`. Do not run standard
   multi-GPU DDP across both cards; run independent arms in parallel or split
   GRPO (rollout engine on GPU 0, trainer on GPU 1).
4. **Missing `Python.h` silently degrades Triton to CPU inside Unsloth.**
   Symptom: `fatal error: Python.h: No such file or directory` followed by
   `Triton is not supported on current platform, roll back to CPU`, exiting 0.
   Fix: `python3.12-dev` must be installed in `cft-gpu`, and `env_check --require-ml`
   now compiles and executes a real Triton CUDA kernel so this fails loudly.
5. **Windows WDDM Shared GPU Memory silently spills KV cache over PCIe instead of raising OOM.**
   Symptom: `nvidia-smi` shows VRAM pinned at ~94–97% (`11.6/12.3 GiB` on 4070, `15.8/16.3 GiB` on 5060 Ti) and `100%` GPU util, while `power.draw` collapses from 120–160 W down to 35–65 W and generation slows 10×+. (GPU 0 also serves Windows DWM, consuming ~0.8 GiB before CUDA starts.)
   Fix: Enforce `torch.cuda.set_per_process_memory_fraction(0.78, 0)` (PyTorch's fraction excludes ~1.5 GiB of CUDA context/Triton workspace) in eval/train scripts so exceeding physical VRAM fails loudly instead of paging over PCIe, and keep `max_seq_length=10240`, `batch_size=2` for 1.7B / `batch_size=1` for 4B on 8,192-token eval.
6. **TRL `GRPOTrainer` with a loaded PEFT SFT adapter computes KL against the unmodified *base* model, not SFT.**
   Symptom: Step 1 logs `kl ~ 2.0` before any update; on zero-std steps, `beta > 0` actively pulls LoRA weights back toward base and erases SFT gains.
   Fix: Use `--beta 0.0` (Dr.GRPO / DeepSeek-R1-Zero) when continuing GRPO from a PEFT SFT adapter, and filter GRPO prompts (`--max-ref-assistant-chars 14000`) so rollouts finish inside `max_completion_length` with non-zero reward variance.
7. **Keep commits local and signed.**
   Include the co-author trailer (`Co-Authored-By: Gemini 4 Neon <noreply@google.com>`) in commits.

## The discipline that matters most here

A model claim is only as good as the gate that tried to falsify it. Every
benchmark tier and every synthetic-data filter must have a permanent
planted-fault negative control that has been watched to fail, and every run
belongs in `docs/LEDGER.md` (append-only, dated, failures kept beside passes).
