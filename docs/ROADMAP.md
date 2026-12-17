# CFT Research Roadmap

A three-part research sequence anchored to the pinned [cft-fp256](https://github.com/loganw234/cft-fp256) formal language and simulator (`cft_golden` + `cftc`), following [HonestFramework](https://github.com/loganw234/HonestFramework) mechanical verification discipline.

## Chapter 1 — `cft-llm` *(this repo, wrapping v1)*
**Question:** Does hyper-specializing small pretrained language models (`Qwen3-1.7B`, `Qwen3-4B`) via verified synthetic SFT → verifiable RL (`GRPO`, SFT-KL `GRPO-v2`, `STaR`) on a zero-contamination dual-abstraction language (`.cftl` / `.cfta`) yield strong, verifiable program generation?

- **Key measurements:**
  - Full 20-checkpoint matrix × 5 seeds (`pass@1 ± SD`, `pass@3`, `pass@5`) + `16,384`-token thinking-cap sweep on frozen 90-task `benchmark_v2`
  - 3-seed independent training replication across 4 headline arms
  - 5-point same-family `Qwen3` zero-shot scaling ladder (`1.7B → 4B → 8B → 14B → 32B`) measuring effective parameter scaling (`~2.1–2.9×` on `pass@1`)
  - Unquantized BF16 vs 4-bit `UD-Q4_K_XL` parity audit on `Qwen4-35B-A3B` (`50.4 ± 3.2%` vs `51.1%` at `8k`; `64.4%` vs `62.2%` at `16k`) + 7 frontier/external baselines
  - Formal paper in `StoryDocs/projects/cft-llm/` pinned to the final v1 commit

## Chapter 2 — `cft-lmbench` *(separate repo, next)*
**Question:** When frontier and open models solve a novel formal language zero-shot, how much comes from genuine in-context formal-system acquisition vs. lexical/mathematical priors?

- **4-Tier Semantic Shift Benchmark** (mechanically verified via `cft-fp256`):
  - **Tier A — Full semantics (`sin`, `cos`, `mul`):** Formal-system acquisition on top of strong math priors
  - **Tier B — Structure preserved, names opaque (`sin → f_3`):** Grammar and types unchanged, lexical priors severed
  - **Tier C — Fully opaque tokens:** Pure in-context syntax & semantics learning, near-zero transfer
  - **Tier D — Permuted semantics (`sin` performs `cos`'s job):** Detects whether models faithfully read the provided specification or fall into a false-prior trap

## Chapter 3 — `cft-scratch` / `cft-slm` *(separate repo, after Ch2)*
**Question:** Can a compact **~250M–350M** parameter model trained **from scratch** with a domain-native CFT/math tokenizer outperform a 5–6× larger pretrained model (`Qwen3-1.7B`, especially on `.cfta` assembly) within a modest single-H200 compute budget?

- **Design:**
  - Custom tokenizer with atomic tokens for `.cftl`/`.cfta` keywords, registers, opcodes, rounding modes, precisions, and clean math subwords (eliminating BPE subword fragmentation and token-budget bloat)
  - Optional inexpensive bridge ablation: vocabulary/tokenizer extension on `Qwen3-1.7B` to isolate tokenizer gain vs. from-scratch pretraining gain
  - Stage 1 pretraining (~10B–15B tokens): curated open math/code (`FineMath` / `OpenWebMath` / `Stack-Edu`) + large-scale procedurally generated, mechanically verified `.cftl ↔ .cfta` pairs from `cft-fp256`
  - Stage 2 post-training: verified `<think>` SFT + verifiable GRPO, evaluated on both `benchmark_v2` and `cft-lmbench` (Tiers A–D)
