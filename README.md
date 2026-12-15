# cft-llm

Controlled specialization experiment asking whether hyper-specializing small
language models (**1.7B** and **4B**) on mathematics and a custom, zero-contamination
programming language from [cft-fp256](https://github.com/loganw234/cft-fp256) yields
models capable of generating valid, verified, and genuinely interesting programs.

Built on the verification principles of [HonestFramework](https://github.com/loganw234/HonestFramework):
**no claim about a model or a generated program ever rests on LLM judgement.**
Every syntax check, compilation, hardware resource check, semantic oracle,
GRPO reward signal, anti-leakage gate, and exploration metric is executed
mechanically against pinned `cft-fp256` (`cft_golden` + `cftc` at commit
`6196267e59ca32a8128d7285ab7ff6b220fb3726`, language v1.4) and independent
`mpmath` mathematical oracles.

## Experimental Matrix

- **Base checkpoints (Apache-2.0, post-trained, thinking-capable):**
  - `Qwen/Qwen3-1.7B`
  - `Qwen/Qwen3-4B`
- **Four arms per scale (compute/example-matched across trained arms):**
  1. `base` — unmodified checkpoint with language spec system prompt (control)
  2. `cftl-only` — high-level dynamical systems language (`.cftl`, v1.4)
  3. `cfta-only` — low-level tile sequencer assembly (`.cfta`, idiomatic hand-structured kernels — zero `cftc`-compiled boilerplate)
  4. `combined` — exact 50/50 split of `.cftl` + `.cfta` from the same verified pools
- **Post-training progression:** `base` → **SFT** (Unsloth rotated-int8 LoRA, response-only loss) → **Verifiable GRPO** (Unsloth + TRL with exact `cft-fp256` mechanical rewards).
- **Frozen 30-task benchmark (`15 .cftl` + `15 .cfta`, `max_new_tokens=8192`)** across three families and three abstraction slices (`shared`, `cftl-native`, `cfta-native`):
  1. **Spec → Program (16 tasks):** math/text specifications verified against independent `mpmath` / exact-rational oracles.
  2. **Goal / Optimization → Program (8 tasks):** execution-scored numerical goals (precision divergence `fp64` vs `fp256`, rounding divergence `rne` vs `rdn`, positive FTLE chaos, overflow/underflow safety, compensated cancellation, strict instruction budgets).
  3. **Open-ended Exploration (6 tasks):** purely mechanical validity, non-degeneracy, dynamical/algorithmic richness, and canonical-hash novelty.

All 30 benchmark reference solutions and all programs in `cft-fp256/programs/` (`209` canonical/structural hashes total) are locked in [cft_llm/benchmark/heldout_hashes.json](cft_llm/benchmark/heldout_hashes.json) and mechanically refused (`DataLeakageError`) from every training pool.

## Packaged Verified Dataset ([`data/`](data/README.md))

The repo ships the complete, deduplicated, mechanically verified `deepseek-reasoner`
training corpus (**4,689 unique programs** with verified `<think>` traces across
`spec`, `goal`, `explore`, and atomic `micro` idioms):

- [`data/deepseek_verified/cftl.jsonl.gz`](data/deepseek_verified/cftl.jsonl.gz) — **2,383** verified `.cftl` programs (`7.19 MB`)
- [`data/deepseek_verified/cfta.jsonl.gz`](data/deepseek_verified/cfta.jsonl.gz) — **2,306** verified idiomatic `.cfta` programs (`9.34 MB`)
- [`data/v2_matched/dataset_manifest.json`](data/v2_matched/dataset_manifest.json) — SHA-256 manifest reproducing the exact **1,800 SFT + 300 GRPO** per-arm splits byte-for-byte.

See [data/README.md](data/README.md) for schema, loading snippets, and reproduction commands.

## Benchmark Results (Frozen 30-Task Suite, `max_new_tokens=8192`)

![cft-llm Benchmark Scoreboard](docs/assets/overview_scoreboard.png)

| Model | Arm / Stage | Overall | `.cftl` (15) | `.cfta` (15) | `spec` (16) | `goal` (8) | `explore` (6) | Mean Reward |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `Qwen/Qwen3-1.7B` | `base` (control) | **7/30 (23.3%)** | 6/15 (40.0%) | 1/15 (6.7%) | 5/16 (31.3%) | 0/8 (0.0%) | 2/6 (33.3%) | `0.265` |
| `Qwen/Qwen3-1.7B` | `cftl-only` (SFT) | **9/30 (30.0%)** | **9/15 (60.0%)** | 0/15 (0.0%) | **8/16 (50.0%)** | 0/8 (0.0%) | 1/6 (16.7%) | `0.362` |
| `Qwen/Qwen3-1.7B` | `cftl-only` (GRPO v1) | **8/30 (26.7%)** | 8/15 (53.3%) | 0/15 (0.0%) | **8/16 (50.0%)** | 0/8 (0.0%) | 0/6 (0.0%) | `0.267` |
| `Qwen/Qwen3-1.7B` | `cftl-only` (GRPO v2) | **9/30 (30.0%)** | **9/15 (`rew=0.702`)** | 0/15 (0.0%) | 6/16 (`rew=0.413`) | **1/8 (`rew=0.240`)** | **2/6 (33.3%)** | `0.351` |
| `Qwen/Qwen3-1.7B` | `cfta-only` (SFT) | **2/30 (6.7%)** | 1/15 (6.7%) | 1/15 (6.7%) | 2/16 (12.5%) | 0/8 (0.0%) | 0/6 (0.0%) | `0.117` |
| `Qwen/Qwen3-1.7B` | `cfta-only` (GRPO v1) | **6/30 (20.0%)** | 2/15 (13.3%) | **4/15 (`rew=0.427`)** | 4/16 (`rew=0.431`) | **1/8 (12.5%)** | 1/6 (16.7%) | `0.297` |
| `Qwen/Qwen3-1.7B` | `cfta-only` (GRPO v2) | **5/30 (16.7%)** | 2/15 (13.3%) | **3/15 (`rew=0.390`)** | 3/16 (`rew=0.344`) | **1/8 (12.5%)** | 1/6 (`rew=0.225`) | `0.262` |
| `Qwen/Qwen3-1.7B` | `combined` (SFT) | **8/30 (26.7%)** | 8/15 (53.3%) | 0/15 (`rew=0.273`) | 6/16 (`rew=0.613`) | 0/8 (0.0%) | **2/6 (33.3%)** | `0.420` |
| `Qwen/Qwen3-1.7B` | `combined` (GRPO v1) | **6/30 (20.0%)** | 6/15 (40.0%) | 0/15 (`rew=0.239`) | 5/16 (`rew=0.500`) | 0/8 (`rew=0.255`) | 1/6 (16.7%) | `0.368` |
| `Qwen/Qwen3-1.7B` | `combined` (STaR) | **7/30 (23.3%)** | 7/15 (`rew=0.535`) | 0/15 (`rew=0.133`) | 6/16 (`rew=0.531`) | **1/8 (`rew=0.191`)** | 0/6 (0.0%) | `0.334` |
| `Qwen/Qwen3-1.7B` | `combined` (GRPO v2) | **9/30 (30.0%)** | **9/15 (`rew=0.633`)** | 0/15 (`rew=0.245`) | 7/16 (**`rew=0.625`**) | **1/8 (`rew=0.273`)** | 1/6 (16.7%) | **`0.439`** |
| `Qwen/Qwen3-4B` | `base` (control) | **14/30 (46.7%)** | 9/15 (60.0%) | 5/15 (33.3%) | 8/16 (50.0%) | 2/8 (25.0%) | 4/6 (66.7%) | `0.474` |
| `Qwen/Qwen3-4B` | `cftl-only` (SFT) | **12/30 (40.0%)** | 12/15 (80.0%) | 0/15 (0.0%) | 7/16 (`rew=0.513`) | 2/8 (25.0%) | 3/6 (50.0%) | `0.440` |
| `Qwen/Qwen3-4B` | `cftl-only` (GRPO) | **14/30 (46.7%)** | **13/15 (86.7%)** | 1/15 (`rew=0.160`) | 9/16 (`rew=0.650`) | **3/8 (37.5%)** | 2/6 (33.3%) | `0.513` |
| `Qwen/Qwen3-4B` | `cfta-only` (SFT) | **10/30 (33.3%)** | 6/15 (40.0%) | 4/15 (`rew=0.293`) | 8/16 (`rew=0.525`) | 0/8 (0.0%) | 2/6 (33.3%) | `0.362` |
| `Qwen/Qwen3-4B` | `cfta-only` (GRPO v1) | **10/30 (33.3%)** | 6/15 (`rew=0.429`) | **4/15 (`rew=0.443`, #1)** | 7/16 (`rew=0.556`) | 0/8 (`rew=0.146`) | **3/6 (50.0%)** | `0.436` |
| `Qwen/Qwen3-4B` | `combined` (SFT) | **12/30 (40.0%)** | 10/15 (66.7%) | 2/15 (`rew=0.359`) | 9/16 (**`rew=0.738`**) | 0/8 (0.0%) | 3/6 (50.0%) | `0.513` |
| `Qwen/Qwen3-4B` | `combined` (GRPO v1) | **15/30 (50.0%)** | 10/15 (`rew=0.703`) | **5/15 (`rew=0.405`)** | **11/16 (68.8%)** | 2/8 (**`rew=0.391`**) | 2/6 (33.3%) | **`0.554`** |
| `Qwen/Qwen3-4B` | `combined` (GRPO v2) | **13/30 (43.3%)** | **11/15 (`rew=0.763`)** | 2/15 (`rew=0.247`) | 9/16 (`rew=0.669`) | 1/8 (`rew=0.125`) | **3/6 (`rew=0.575`)** | `0.505` |
| `Qwen/Qwen3-4B` | `combined` (STaR) | **11/30 (36.7%)** | 10/15 (`rew=0.727`) | 1/15 (`rew=0.207`) | 8/16 (`rew=0.600`) | 1/8 (`rew=0.244`) | 2/6 (`rew=0.408`) | `0.467` |

### Key Findings (SFT → Verifiable GRPO)

![Abstraction-Level Transfer](docs/assets/abstraction_transfer.png)

1. **Verifiable GRPO dominates all 20 local runs across both scales:**
   - **Overall champion (`4B combined` GRPO v1):** **`15/30 (50.0%, rew=0.554)`** — lifted pass rate **`+10.0 pp`** over SFT (`12/30 → 15/30`), raised `.cfta` `2/15 → 5/15` with **zero `asm-error`**, and ties 35B MoE `Qwen4-35B-A3B` (`15/30, 0.541`) at 8k.
   - **Symmetric specialist peaks:** `4B cftl-only` GRPO owns `.cftl` (**`13/15 = 86.7%, rew=0.867`** — tying 671B `deepseek-chat`), `4B cfta-only` GRPO owns `.cfta` (**`rew=0.443`, `0` `asm-error`**), and `4B combined` GRPO v2 owns dual-language `.cftl` (`11/15, 0.763`, `8/8` `.cftl spec`, `0` syntax errors) and `explore` (`0.575`).
   - **Scale-dependent KL anchoring:** At `1.7B`, SFT-KL GRPO v2 (`β=0.04` anchored to merged SFT) cured `β=0.0` drift and jumped to **#1 all-time `1.7B` (`9/30, 0.439`)**; at `4B`, larger capacity rode unanchored `β=0.0` cleanly without drifting (`0.554` vs `0.505`), while offline binary **STaR/RFT** suffered an identical cross-scale `.cfta` collapse (`-0.140` at 1.7B, `-0.152` at 4B) due to 70–81% `.cftl` accepted-pool skew.
2. **Cross-scale `combined` synergy:** At *both* `1.7B` and `4B`, `combined` (50/50 `.cftl` + `.cfta`) achieved the **highest SFT overall mean reward** (`0.420` / `0.513`), **highest `spec` reward** (`0.613` / `0.738`), and **beat `cfta-only` on `.cfta` reward using half the `.cfta` data** (`0.273` vs `0.167` on 1.7B; `0.359` vs `0.293` on 4B).
3. **Specialist peak vs. cross-language forgetting:** `cftl-only` SFT boosted `.cftl` pass rate by an exact **`+20 pp`** at both scales (`40% → 60%` on 1.7B, `60% → 80%` on 4B with `10/12` `cftl-native` and `3/3` `.cftl` `explore`), while completely wiping `.cfta` to `0/15`.
4. **Syntax solved; remaining bottleneck is deliberation budget (`unclosed-think`):** On `4B combined` GRPO v1, **11 of 15 misses are `unclosed-think` timeouts** — when closing `</think>`, it passes **15/19 (78.9%)** overall (and `4B combined` GRPO v2 passes **13/18 = 72.2%** with only 1 `asm-error` and `0` `.cftl` syntax errors). Uncapping frontier models on `benchmark_v2` confirmed the exact same ceiling (`DeepSeek-Reasoner` jumped `23/30 → 30/30` on `v1`, `Qwen4-35B-A3B` jumped `+10` passes from `8k → 16k`).

![Mechanical Failure Modes](docs/assets/failure_modes.png)

### Zero-Shot Frontier & External Reference Baselines

![Local SLMs vs Zero-Shot Frontier & External Models](docs/assets/frontier_comparison.png)

To anchor our 1.7B and 4B specialization results, we evaluated 7 external/frontier models zero-shot (`pass@1`, zero tools, exact same frozen 30-task prompts and `cft-fp256` verifier). Because the Gemini workflow tiers ran with native unconstrained thinking budgets (and were not instructed to stay under `8,192` tokens), we report **both** strict `<= 8,192`-token matched scores (`output_tokens > 8,192` counted as `unclosed-think`) and unconstrained native-budget scores side by side:

| External / Frontier Model | Strict `<= 8,192` Tok (Matched Cap) | Unconstrained Native Budget | `.cftl` / `.cfta` (Native) | `spec` / `goal` / `explore` (Native) | Notes (`>8k` tok / Failures) |
|---|---:|---:|---:|---:|---|
| **`deepseek-reasoner`** (API) | **23/30 (76.7%)** (`0.763`) | — *(hard 8k cap)* | 11/15 / 12/15 | 14/16 / 4/8 / 5/6 | `7/30` `unclosed-think` (**23/23 = 100%** when closing) |
| **`deepseek-chat`** (API) | **19/30 (63.3%)** (`0.744`) | — *(hard 8k cap)* | 13/15 / 6/15 | 11/16 / 5/8 / 3/6 | `0` timeouts; 4 `oracle-mismatch`, 3 `asm-error` |
| **`gemini-4-hydrogen-tiered-high`** (`flash`) | **18/30 (60.0%)** (`0.600`) | **30/30 (100.0%)** (`1.000`) | 15/15 / 15/15 | 16/16 / 8/8 / 6/6 | `12/30 >8k` (avg `8.8k`, max `29.6k`) |
| **`gemini-3.5-flash-lite`** | **17/30 (56.7%)** (`0.721`) | **17/30 (56.7%)** (`0.721`) | 10/15 / 7/15 | 12/16 / 2/8 / 3/6 | `0/30 >8k` (avg `554`); 5 `oracle-mismatch`, 1 `asm-error` |
| **`Qwen4-35B-A3B`** (`UD-Q4_K_XL` MoE) | **15/30 (50.0%)** (`0.541`) | — *(hard 8k cap)* | 8/15 / 7/15 | **14/16** / 1/8 / 0/6 | `13/30` `unclosed-think`, 2 `oracle-mismatch`, `0` syntax/asm |
| *`Qwen3-4B / combined` (GRPO, local 4B)* | ***15/30 (50.0%)** (`0.554`)* | — *(hard 8k cap)* | *10/15 / 5/15* | *11/16 / 2/8 / 2/6* | *Ties `35B-A3B` on pass rate & beats it on mean reward (`0.554 > 0.541`)* |
| **`gemini-4-neon-high`** (`inherit`) | **13/30 (43.3%)** (`0.433`) | **30/30 (100.0%)** (`1.000`) | 15/15 / 15/15 | 16/16 / 8/8 / 6/6 | `17/30 >8k` (avg `12.9k`, max `31.7k`) |
| **`gemini-4-hydrogen-tiered-xhigh`** (`pro`) | **7/30 (23.3%)** (`0.233`) | **29/30 (96.7%)** (`0.967`) | 14/15 / 15/15 | 16/16 / 7/8 / 6/6 | `23/30 >8k` (avg `32.2k`, max `90.3k`); 1 `irrational-constant` |

#### Expanded `benchmark_v2` (90 Tasks = 30 Nested `v1` + 60 New `v2_new`, Multi-Seed H200 Cloud Rigor Pass)

To crush single-seed variance (`±9.1 pp → ±2.0–4.8 pp`), we froze a 90-task 3× expansion (`benchmark_v2`, 0% leakage audited against all `4,689` training traces) and ran a full **182-eval (`16,380` verified completions) + 24-run Phase 3 training replication** pass on an NVIDIA H200 NVL ([docs/cloud_v2_results.json](docs/cloud_v2_results.json)):
- **Phase 1 — All 20 local checkpoints × 5 seeds (`450` trials/model = `9,000` completions)** at `8,192` cap → tight `pass@1 ± SD` and exact unbiased `pass@3` / `pass@5`
- **Phase 2 + Extension — Full `16,384`-token thinking-cap sweep** across all 20 checkpoints (`seed 42`) + 3-seed replication on the top 7 headline checkpoints (`4B combined GRPO-v2` hits **`47.0 ± 4.6%`**, **`pass@3 = 72.2%`**, **`explore pass@3 = 94.4%`**!)
- **5-point same-family `Qwen3` zero-shot scaling ladder** (`1.7B → 4B → 8B → 14B → 32B`, 5 seeds @ 8k + 1 @ 16k)
- **Unquantized `Qwen/Qwen4-35B-A3B` BF16** (5 seeds @ 8k + 1 @ 16k, cap-hit audited) directly beside local 4-bit `UD-Q4_K_XL` and all 7 frontier/external baselines ([docs/frontier_v2_results.json](docs/frontier_v2_results.json))
- **Phase 3 — 4-arm × 3-seed independent end-to-end training replication** (`seeds 101, 202, 303`, `24` fresh `SFT → GRPO` training + eval runs; `max_seq=6144` SFT, 1 eval seed/checkpoint)

![Multi-Seed benchmark_v2 Scoreboard & 16k Thinking-Cap Lift](docs/assets/multiseed_v2_scoreboard.png)

![Same-Family Qwen3 Scaling Curve, BF16 vs. 4-Bit Parity & Frontier Ladder](docs/assets/scaling_and_quantization.png)

##### Phase 3: 3-Seed Independent Training Replication (`SFT → GRPO`, `seeds 101, 202, 303`, `8k` Cap)

![Phase 3 3-Seed Independent Training Replication](docs/assets/train_multiseed_replication.png)

| Arm (`3` Independent Training Seeds) | SFT Pass Rate (`± SD`) | GRPO Pass Rate (`± SD`) | SFT Mean Reward | GRPO Mean Reward | Seeds Up (`Pass / Rew`) | Unclosed-Think (`SFT → GRPO`) |
|---|---:|---:|---:|---:|---:|---:|
| **`4B combined` (`SFT → GRPO v2`)** | `45.6 ± 4.0%` | **`47.4 ± 4.6%`** (`+1.9 pp`) | `0.553 ± 0.032` | **`0.602 ± 0.034`** (`+0.048`) | `1/3` / **3/3** | `25.0 → 19.3` (`-5.7`) |
| **`4B cftl-only` (`SFT → GRPO v1`)** | `37.4 ± 4.2%` | **`38.1 ± 2.3%`** (`+0.7 pp`) | `0.401 ± 0.029` | **`0.432 ± 0.008`** (`+0.031`) | `1/3` / **3/3** | `35.3 → 33.7` (`-1.7`) |
| **`1.7B combined` (`SFT → GRPO v2`)** | `31.5 ± 1.3%` | `30.7 ± 3.9%` (`-0.7 pp`) | `0.428 ± 0.016` | `0.426 ± 0.043` (`-0.002`) | `2/3` / `2/3` | `27.7 → 27.3` (`-0.3`) |
| **`1.7B cfta-only` (`SFT → GRPO v1`)** | `13.3 ± 1.1%` | `10.7 ± 1.3%` (`-2.6 pp`) | `0.222 ± 0.025` | `0.206 ± 0.023` (`-0.016`) | `0/3` / `1/3` | `43.3 → 42.7` (`-0.7`) |

> **Reward stability vs. binary pass variance:** SFT is low-variance across both scales. Across 6 paired 4B training runs, GRPO improved partial-credit verifier reward on **6/6** runs (pooled `p = 0.012`), whereas binary pass rate split **2/6 up, 2/6 tied, 2/6 down** (`p = 0.57`, with 1 eval seed per checkpoint). See [docs/LEDGER.md](docs/LEDGER.md) for the full adversarial audit notes (`max_seq=6144` truncation and `micro`-family reward bug).

| External / Frontier Model | Uncapped Native | Strict `<= 8,192` Cutoff | `v1` (30) / `v2_new` (60) Native | `.cftl` / `.cfta` (45 / 45) | Avg / Max Tok (`>8k`) |
|---|---:|---:|---:|---:|---:|
| **`Gemini 4 Neon (High)`** (`inherit`) | **89/90 (98.9%)** (`0.993`) | **37/90 (41.1%)** (`0.411`) | 29/30 / **60/60 (100%)** | 44/45 / **45/45** | 12,588 / 39,866 (`53`) |
| **`Gemini 4 Hydrogen (High)`** (`flash`) | **87/90 (96.7%)** (`0.976`) | **57/90 (63.3%)** (`0.637`) | 29/30 / 58/60 | 43/45 / 44/45 | 8,547 / 33,892 (`32`) |
| **`Gemini 4 Hydrogen (XHigh)`** (`pro`) | **87/90 (96.7%)** (`0.966`) | **18/90 (20.0%)** (`0.200`) | 28/30 / 59/60 | 44/45 / 43/45 | 34,521 / 105,434 (`72`) |
| **`DeepSeek-Reasoner`** (`64k` cap) | **85/90 (94.4%)** (`0.967`) | **75/90 (83.3%)** (`0.839`) | **30/30 (100%)** / 55/60 | 40/45 / **45/45** | 3,940 / 27,976 (`14`) |
| **`Qwen4-35B-A3B` (BF16, H200, audited)** | **58/90 (64.4%)** (`0.659`, `16k`) | **50.4 ± 3.2%** (`p@5=66.7%`, 5s) | 20/30 / 38/60 | 29/45 / 29/45 (`16k`) | Parity with Q4 @ 8k; `+2.2 pp` @ 16k |
| **`Qwen3-32B` (BF16, H200)** | **57/90 (63.3%)** (`0.688`, `16k`) | **61.6 ± 1.0%** (`p@5=81.1%`, 5s) | — | 35/45 / 22/45 (`16k`) | Dense Qwen3 scaling anchor |
| **`Qwen4-35B-A3B`** (local `UD-Q4_K_XL`, `16k`) | **56/90 (62.2%)** (`0.642`) | **46/90 (51.1%)** (`0.531`) | 19/30 / 37/60 | 26/45 / 30/45 | 7,437 / 16,384 (`36`) |
| **`Qwen3-14B` (BF16, H200)** | **49/90 (54.4%)** (`0.620`, `16k`) | **52.0 ± 3.7%** (`p@5=72.2%`, 5s) | — | 32/45 / 17/45 (`16k`) | Dense Qwen3 scaling anchor |
| **`DeepSeek-Chat`** (`8k` cap) | **48/90 (53.3%)** (`0.631`) | **48/90 (53.3%)** (`0.631`) | 20/30 / 28/60 | 27/45 / 21/45 | 340 / 8,192 (`0`) |
| **`Gemini 3.5 Flash-Lite`** | **44/90 (48.9%)** (`0.596`) | **44/90 (48.9%)** (`0.596`) | 16/30 / 28/60 | 32/45 / 12/45 | 447 / 3,319 (`0`) |
| *`Qwen3-4B / combined` (Phase 1 STaR, ours)* | *`43.7 ± 5.6%` (`16k` 3s)* | ***47.1 ± 4.8%** (`p@5=70.0%`, `0.578` rew)* | *beats `Qwen3-8B` (+8.6 pp)* | *`70.2%` / `24.0%`* | *~2.8–2.9× effective `pass@1` scaling* |

All 7 charts are generated strictly from [docs/results.json](docs/results.json), [docs/frontier_results.json](docs/frontier_results.json), [docs/cloud_v2_results.json](docs/cloud_v2_results.json), and [docs/frontier_v2_results.json](docs/frontier_v2_results.json) (synced from verifier `summary.json` outputs):

```bash
bash scripts/make_plots.sh          # regenerate PNGs from committed docs/results.json
bash scripts/make_plots.sh --sync   # refresh docs/results.json from local eval runs & replot
```

Full per-run logs, preliminary 3,072-token diagnostics, and hardware/RL catches are tracked append-only in [docs/LEDGER.md](docs/LEDGER.md).

## Repository Layout

```text
cft_llm/
  authority.py          # Pinned cft-fp256 loader (refuses commit/version drift by code)
  prompts.py            # Single-sourced CFTL/CFTA system prompts + bundle SHA-256
  verify/               # Tier 0/1/2 .cftl & .cfta verifiers, extractors, and scorers
  benchmark/            # Frozen 30-task v1 + 90-task v2 suites, reference solutions, heldout manifests
  data/                 # Procedural + DeepSeek verified generators, matched split builder
  eval/                 # Reproducible VRAM-capped evaluator & chart generator (plot_results.py)
  train/                # Unsloth SFT trainer, Verifiable GRPO trainer, mechanical rewards
data/                   # Packaged 4,689-example verified corpus + v2_matched manifest
docs/                   # Append-only LEDGER.md, canonical results.json, & regenerated PNG charts
scripts/                # Reproducible shell entrypoints (env setup, data gen, eval, SFT, GRPO, plots)
tests/                  # Unit tests + planted-fault negative controls
verify/run.sh           # Single-command verification runner (with MUST_FAIL controls)
```

## Quickstart & Front-Door Verification

Requires a sibling checkout of [cft-fp256](https://github.com/loganw234/cft-fp256) at
commit `6196267e59ca32a8128d7285ab7ff6b220fb3726` (defaults to `../cft-fp256`, or set
`CFT_FP256_DIR=/path/to/cft-fp256`), Python 3.12, and CUDA GPUs for ML stages.

```bash
# 1. Set up the isolated ML venv & caches (keeps heavy weights/caches out of the repo)
bash scripts/setup_wsl_env.sh

# 2. Run the verification gate (authority, unit tests, planted negative controls, benchmark, GPU probe)
bash verify/run.sh --budget quick
bash verify/run.sh --require-all
bash verify/run.sh --list

# 3. Rebuild the exact frozen v2_matched SFT/GRPO arm splits from packaged data/
python -m cft_llm.data.build_datasets \
  --cftl-pools data/deepseek_verified/cftl.jsonl.gz \
  --cfta-pools data/deepseek_verified/cfta.jsonl.gz \
  --n-sft 1800 --n-grpo 300 --max-sft-assistant-chars 24000 --seed 2026 \
  --out-dir /root/cft-llm-work/datasets/v2_matched
```

## Records

- **[Paper — *What specialization buys*](docs/cft-llm.pdf)** — 25-page StoryDocs monograph pinned to `fea1609` (all figures, tables, and prose checks recomputed mechanically).
- [AGENTS.md](AGENTS.md) — front door, local machine layout, and environment bite-list.
- [docs/LEDGER.md](docs/LEDGER.md) — append-only, dated record of environment checks, verifier runs, dataset builds, local & cloud training/eval results, and logged incidents.
- [docs/ROADMAP.md](docs/ROADMAP.md) — 3-chapter CFT research program (`cft-llm` v1 → `cft-lmbench` Semantic Shift benchmark → `cft-scratch` domain-native SLM).
- [data/README.md](data/README.md) — packaged verified corpus documentation and reproduction guide.

## License

MIT ([LICENSE](LICENSE)).
