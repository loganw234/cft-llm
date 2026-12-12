# cft-llm

Controlled specialization experiment asking whether hyper-specializing small
language models (**1.7B** and **4B**) on mathematics and a custom, zero-contamination
programming language from [cft-fp256](../cft-fp256) yields models that can write
valid, verified, and genuinely interesting programs.

Built on the verification principles of [HonestFramework](../HonestFramework):
**no claim about a model or a generated program ever rests on LLM judgement.**
Every syntax check, compilation, hardware resource check, semantic oracle,
reward signal, and exploration metric is executed mechanically against pinned
`cft-fp256` (`cft_golden` + `cftc`) and independent mathematical oracles.

## Experimental matrix

- **Base checkpoints (Apache-2.0, post-trained, thinking-capable):**
  - `Qwen/Qwen3-1.7B`
  - `Qwen/Qwen3-4B`
- **Four arms per scale (compute/token-matched across trained arms):**
  1. `base` — unmodified checkpoint with language spec + few-shot prompt (control)
  2. `cftl-only` — high-level dynamical systems language (`.cftl`, v1.4)
  3. `cfta-only` — low-level tile sequencer assembly (`.cfta`)
  4. `combined` — 50/50 `.cftl` + `.cfta` (including exact `cftc` compiled pairs)
- **Post-training progression:** `base` → **SFT** → **GRPO (Verifiable RL)** using
  Unsloth + TRL with the exact mechanical verifier as the reward function.
- **Three benchmark families × three abstraction slices (`shared`, `cftl-native`, `cfta-native`):**
  1. **Spec → Program:** math/LaTeX/text spec verified against independent textbook/SymPy/`mpmath` oracles.
  2. **Goal / Optimization → Program:** execution-scored numerical/precision/rounding/instruction-budget goals.
  3. **Open-ended Exploration:** purely mechanical validity, non-degeneracy, dynamical/algorithmic richness, and canonical-graph novelty.

## Quickstart & front-door verification

Set up the isolated WSL `cft-gpu` environment (stores venv, caches, and checkpoints
on WSL ext4 under `/root/cft-llm-work`, keeping `C:\` clean):

```bash
wsl -d cft-gpu -- bash /mnt/c/Users/logan/source/repos/cft-llm/scripts/setup_wsl_env.sh
```

Run the verification gate:

```bash
wsl -d cft-gpu -- bash /mnt/c/Users/logan/source/repos/cft-llm/verify/run.sh --budget quick
wsl -d cft-gpu -- bash /mnt/c/Users/logan/source/repos/cft-llm/verify/run.sh --require-all
wsl -d cft-gpu -- bash /mnt/c/Users/logan/source/repos/cft-llm/verify/run.sh --list
```

## Records

- [AGENTS.md](AGENTS.md) — front door, machine layout, and environment bite-list.
- [docs/LEDGER.md](docs/LEDGER.md) — append-only, dated record of environment checks, verifier runs, dataset builds, and training/eval results.

## License

MIT ([LICENSE](LICENSE)).
