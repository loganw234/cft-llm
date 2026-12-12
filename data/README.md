# `cft-llm` Verified DeepSeek Dataset

Mechanically verified synthetic training corpus for `.cftl` (high-level dynamical systems language v1.4) and `.cfta` (low-level sequencer assembly) generated via `deepseek-reasoner` and filtered strictly by the pinned [`cft-fp256`](https://github.com/loganw234/cft-fp256) authority (`6196267e59ca32a8128d7285ab7ff6b220fb3726`).

## Contents

| File | Examples | Size (gzip) | Description |
|---|---:|---:|---|
| `deepseek_verified/cftl.jsonl.gz` | **2,383** | 7.19 MB | Deduplicated, mechanically verified `.cftl` programs with `<think>` traces (`spec`, `goal`, `explore`, `micro`) |
| `deepseek_verified/cfta.jsonl.gz` | **2,306** | 9.34 MB | Deduplicated, mechanically verified idiomatic `.cfta` programs with `<think>` traces (`spec`, `goal`, `explore`, `micro`) |
| `deepseek_verified/corpus_manifest.json` | — | — | SHA-256 hashes, authority commit, and `v2_matched` reproduction proof |
| `v2_matched/dataset_manifest.json` | 1,800 SFT + 300 GRPO / arm | — | Frozen compute-matched split hashes for `cftl-only`, `cfta-only`, and `combined` |

## Verification & Anti-Leakage Guarantees

Every single record in `cftl.jsonl.gz` and `cfta.jsonl.gz`:
1. Passed authority Tier 0/1/2 verification (`cft_golden.lang` parse + canonical round-trip + `cftc` compilation + finite execution for `.cftl`; `cft_golden.asm` assemble + disassembly round-trip + `seq` loader + finite halt + clean IEEE-754 flags for `.cfta`).
2. Passed independent `mpmath` / reference-execution behavioral checks (`spec` and `.cfta` `goal`), mechanical goal verifiers (`.cftl` `goal`: precision divergence, rounding divergence, positive FTLE), or mechanical non-degeneracy / richness checks (`explore`).
3. Contains **zero** `cftc`-compiled `.cfta` outputs (every `.cfta` example is idiomatic hand-structured assembly).
4. Has **zero** canonical or structural hash overlap with any of the `209` locked held-out hashes in `cft_llm/benchmark/heldout_hashes.json` (covering all 30 frozen benchmark reference solutions and all files in `cft-fp256/programs/`).

## Quick Load (Python)

```python
import gzip, json

with gzip.open("data/deepseek_verified/cftl.jsonl.gz", "rt", encoding="utf-8") as fh:
    cftl_rows = [json.loads(line) for line in fh]
```

## Reproducing the Exact Frozen `v2_matched` Arm Splits

Rebuilds `cftl-only`, `cfta-only`, and `combined` (`1,800` SFT + `300` GRPO prompts per arm) byte-for-byte matching `data/v2_matched/dataset_manifest.json`:

```bash
python -m cft_llm.data.build_datasets \
  --cftl-pools data/deepseek_verified/cftl.jsonl.gz \
  --cfta-pools data/deepseek_verified/cfta.jsonl.gz \
  --n-sft 1800 --n-grpo 300 --max-sft-assistant-chars 24000 --seed 2026 \
  --out-dir /root/cft-llm-work/datasets/v2_matched
```
