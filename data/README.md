# `cft-llm` Verified DeepSeek Dataset

Mechanically verified synthetic training corpus for `.cftl` (high-level dynamical systems language v1.4) and `.cfta` (low-level sequencer assembly) generated via `deepseek-reasoner` and filtered strictly by the pinned [`cft-fp256`](https://github.com/loganw234/cft-fp256) authority (`6196267e59ca32a8128d7285ab7ff6b220fb3726`).

## Contents

| File | Examples | Size (gzip) | Description |
|---|---:|---:|---|
| `deepseek_verified/cftl.jsonl.gz` | **2,383** | 7.19 MB | Deduplicated, mechanically verified `.cftl` programs with `<think>` traces (`spec`, `goal`, `explore`, `micro`) |
| `deepseek_verified/cfta.jsonl.gz` | **2,306** | 9.34 MB | Deduplicated, mechanically verified idiomatic `.cfta` programs with `<think>` traces (`spec`, `goal`, `explore`, `micro`) |
| `deepseek_verified/corpus_manifest.json` | — | — | SHA-256 hashes, authority commit, and `v2_matched` reproduction proof |
| `v2_matched/dataset_manifest.json` | 1,800 SFT + 300 GRPO / arm | — | Frozen example-count-matched split hashes for `cftl-only`, `cfta-only`, and `combined` |

## Verification & Anti-Leakage Guarantees

Every single record in `cftl.jsonl.gz` and `cfta.jsonl.gz`:
1. Passed authority Tier 0/1/2 verification (`cft_golden.lang` parse + canonical round-trip + `cftc` compilation + finite execution for `.cftl`; `cft_golden.asm` assemble + disassembly round-trip + `seq` loader + finite halt + no forbidden IEEE-754 flags — `invalid`, `divzero`, `overflow` forbidden; `inexact` and `underflow` permitted — for `.cfta`).
2. Passed independent `mpmath` / reference-execution behavioral checks (`spec` and `.cfta` `goal`), mechanical goal verifiers (`.cftl` `goal`: precision divergence, rounding divergence, positive FTLE), or mechanical non-degeneracy / richness checks (`explore`).
3. Contains **zero** `cftc`-compiled `.cfta` outputs (every `.cfta` example is idiomatic hand-structured assembly).
4. Has **zero** canonical or structural hash overlap (and zero renamed copies, verified in `docs/answer_overlap_audit.json`) with the unified v1+v2 held-out registries (`cft_llm/benchmark/heldout_hashes.json` + `cft_llm/benchmark/benchmark_v2_manifest.json`, covering all 30 `v1` and 60 `v2_new` reference solutions plus all files in `cft-fp256/programs/`). **Answer-level overlap disclosure (Round 3 `F-01`):** Zero hash collisions with held-out *reference solutions* does not imply zero functional overlap with benchmark *scorers* across all families — `.cftl` Spec (24 tasks) accepts `0` training programs, whereas open-ended `.cftl` Goal/Explore tasks and 11 `.cfta` oracle tasks accept functionally equivalent training templates as-is (quantified in `docs/answer_overlap_audit.json` and stratified in `docs/stats_summary.json`).
5. **Historical split & corpus-ID disclosures (Round 1 `F-03`/`F-05`, Round 3 `F-13`):**
   - Arms are matched on **example count** (`1,800` SFT + `300` GRPO per arm), not raw token length (`cfta-only` SFT traces average `42.1%` more characters than `cftl-only`).
   - In the frozen historical `v2_matched` splits (`seed=2026`), GRPO pools share `4/300` (`cftl-only`), `35/300` (`cfta-only`), and `9/300` (`combined`) prompt strings with their SFT splits (zero canonical-hash overlap). Pass `--disjoint-prompts` to `build_datasets` when building new splits with zero SFT↔GRPO prompt overlap.
   - **Corpus-wide duplicate `id` strings (`F-13`):** Because two generation passes used overlapping sequential ID prefixes, `273` bare `id` strings in `cftl.jsonl.gz` (`546` rows) and `213` in `cfta.jsonl.gz` (`426` rows) each appear on two rows with *distinct* programs (`193` duplicate IDs in `cftl-only/sft.jsonl`, `150` in `cfta-only/sft.jsonl`, `87` in `combined/sft.jsonl`, and `1` in `cfta-only/grpo.jsonl` — `ds_spec_cfta_proc_cfta_00025` on rows 61 and 225). SFT training does not key on `id`, and GRPO reward caching is keyed on content fingerprints (`record_fingerprint` + `DuplicateTaskIdError`), so no training or evaluation result is affected; cite training rows by `(id, canonical_hash)` rather than bare `id` alone.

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
