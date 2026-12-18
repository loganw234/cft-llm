# cft-llm

Controlled specialization experiment asking whether hyper-specializing small
language models (**1.7B** and **4B**) on mathematics and an unseen dual-abstraction
formal grammar (zero verbatim target-language syntax contamination) from
[cft-fp256](https://github.com/loganw234/cft-fp256) yields models capable of
generating valid, verified, and genuinely interesting programs.

> **Read the v1.3 paper:** [docs/cft-llm.pdf](docs/cft-llm.pdf) (*What specialization buys*, StoryDocs `v1.3` incorporating Round 1–4 external frontier-model audit remediations, answer-level overlap stratification, hardened `benchmark_v2.1` sensitivity results, and full task-level statistics; see [Round 1](audits/archive/round1-d333629/REMEDIATION_RESPONSE.md), [Round 2](audits/archive/round2-762aca7/REMEDIATION_RESPONSE.md), [Round 3](audits/archive/round3-26ba9a0/REMEDIATION_RESPONSE.md), and [Round 4](audits/archive/round4-f209cad/REMEDIATION_RESPONSE.md) audit archives)  
> **Download all 42 LoRA adapters & 182 cloud eval archives:** [Release `v1.0.0`](https://github.com/loganw234/cft-llm/releases/tag/v1.0.0)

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
- **Four arms per scale (example-count-matched across trained arms: `1,800` SFT + `300` GRPO per arm):**
  1. `base` — unmodified checkpoint with language spec system prompt (control)
  2. `cftl-only` — high-level dynamical systems language (`.cftl`, v1.4)
  3. `cfta-only` — low-level tile sequencer assembly (`.cfta`, idiomatic hand-structured kernels — zero `cftc`-compiled boilerplate)
  4. `combined` — exact 50/50 split of `.cftl` + `.cfta` from the same verified pools
  *(Note: arms are matched on example count and step/epoch count, not raw token count — `cfta-only` SFT traces average `42.1%` more characters than `cftl-only` — and the frozen historical `v2_matched` GRPO pools share `4/300` `cftl-only`, `35/300` `cfta-only`, and `9/300` `combined` prompt strings with their SFT splits despite zero canonical-hash overlap; new builds support `--disjoint-prompts` for zero prompt reuse.)*
- **Post-training regimes:** `base` → **SFT** (Unsloth LoRA, response-only loss) → **Verifiable GRPO v1** (`β=0.0`), **SFT-KL GRPO v2** (`β=0.04` anchored to merged SFT), and offline **STaR / rejection-sampled SFT** (all graded by exact `cft-fp256` mechanical rewards).
- **Frozen 30-task benchmark (`15 .cftl` + `15 .cfta`, `max_new_tokens=8192`)** across three families and three abstraction slices (`shared`, `cftl-native`, `cfta-native`):
  1. **Spec → Program (16 tasks):** math/text specifications verified against independent `mpmath` / exact-rational oracles.
  2. **Goal / Optimization → Program (8 tasks):** execution-scored numerical goals (precision divergence `fp64` vs `fp256`, rounding divergence `rne` vs `rdn`, positive FTLE chaos, overflow/underflow safety, compensated cancellation, strict instruction budgets).
  3. **Open-ended Exploration (6 tasks):** purely mechanical validity, non-degeneracy, dynamical/algorithmic richness, and canonical-hash novelty.

All 30 `benchmark_v1` reference solutions, all 60 `v2_new` reference solutions, and all programs in `cft-fp256/programs/` are locked in the unified v1+v2 held-out registries ([cft_llm/benchmark/heldout_hashes.json](cft_llm/benchmark/heldout_hashes.json) + [cft_llm/benchmark/benchmark_v2_manifest.json](cft_llm/benchmark/benchmark_v2_manifest.json)) and mechanically refused (`DataLeakageError`) from every training pool and trainer (`load_heldout_hashes_v2()`), with **zero** canonical/structural hash collisions and **zero** renamed copies across all 4,689 training traces. **Hash non-overlap vs. answer-level overlap (`docs/answer_overlap_audit.json`, Round 3 `F-01`):** Because the anti-leakage gate checks hashes of *held-out reference solutions* while benchmark scorers accept any satisfying program, answer-level overlap varies sharply by task family: `.cftl` Spec (24 tasks) accepts **`0/2,383`** training programs (completely clean); `.cfta` Spec & Goal (36 tasks) accept training programs on `15` tasks under `v2.0` (`11` tasks / `70` pairs under hardened `v2.1`), though trained models rarely copy them (`5/805` passes share a `structure_hash` vs. `5/474` zero-shot); `.cftl` Goal (12 tasks) accepts sampled training templates on `11` tasks (`10` under `v2.1`), and `110/283` (`38.9%`) trained `.cftl` Goal passes match a training program ignoring `system` name (`138/283 = 48.8%` masking numeric literals, vs. `22.4%` zero-shot); and Explore (18 tasks) drops from `18/18` (`v2.0`) to `14/18` (`13.2%` of pairs under `v2.1`, with `0/899` trained passes being copies). All headline scaling comparisons are therefore reported both overall and stratified by family and clean (`46`) vs. overlapped (`44`) tasks in [docs/stats_summary.json](docs/stats_summary.json).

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

### Local `benchmark_v1` Diagnostics vs. Multi-Seed `benchmark_v2` Findings

![Abstraction-Level Transfer](docs/assets/abstraction_transfer.png)

> **Important methodological note:** Single-seed `N = 30` evaluation (`±9.1 pp` binomial SE at `p = 0.50`) proved useful for diagnosing failure modes and bugs, but too noisy to rank close post-training methods. On `v1` single-seed, `4B combined` STaR drew a cold `1/15` `.cfta` sample (`11/30 = 36.7%`) and `4B base` scored `14/30 (46.7%)`; when re-evaluated across **5 seeds on 90 tasks (`benchmark_v2`, 450 trials/model)** below, **`4B combined` STaR flipped to `#1` pass@1 (`47.1 ± 4.8%`, `0.578` reward, `24.0%` `.cfta`)** and `4B base` settled at `33.8 ± 4.2%` below every trained `4B` arm. All headline claims therefore rest on `benchmark_v2`:

1. **Effective parameter scaling (`~2.1–2.9×` on `pass@1`):** Specialized `1.7B` (`31.8–32.0%` v2.0; `31.1%` `combined` / `32.0%` `cftl-only` under `v2.1`) approaches zero-shot `Qwen3-4B` (`33.8 ± 4.2%` v2.0 / `32.9%` v2.1; on `pass@5`, `48.9%` vs. `57.8%`, exact McNemar `p = 0.115`). Across all four `4B combined` post-training checkpoints (`STaR 47.1%`, `GRPO v1 45.3%`, `SFT 44.0%`, `GRPO v2 42.4%`), the highest-scoring checkpoint (`4B combined STaR`: `212/450 = 47.1 ± 4.8%` v2.0 / `46.4%` v2.1, `pass@5 = 70.0%`, `0.578` reward) beats zero-shot `Qwen3-8B` (`173/450 = 38.4 ± 3.0%` v2.0 / `37.6%` v2.1, `pass@5 = 55.6%`) by **`+8.7 pp` on `pass@1`** (seed-paired `t` `p = 0.005`; task-level `n=90` paired `t` `p = 0.0066`, Bonferroni-4 `p = 0.026`, Wilcoxon `p = 0.011`, bootstrap 95% CI `[+2.7, +14.9 pp]`; `+8.9 pp` under `v2.1`) and **`+14.4 pp` on `pass@5`** (McNemar `p = 0.011`; the other three `4B combined` checkpoints sit `+4.0` to `+6.9 pp` above `8B`, task-level `p = 0.065–0.229`). The `STaR > 8B` lead holds on the `48` oracle-checked Spec tasks (`+11.3 pp`, `p = 0.005`) and on the `46` clean tasks with zero as-is training answers (`+7.4 pp`, seed `p = 0.048`, task `p = 0.071`, `~2.55×`). Separately, `4B combined GRPO v2` reaches **`73.3% pass@5`** (`66/90` vs. zero-shot `Qwen3-14B`'s `65/90 = 72.2%`, `p = 1.0`): an exact tie on `Spec` (`39` vs. `39/48`), with a deficit on `.cfta` Goal (`2` vs. `7/12`) offset by a surplus on `.cftl` Goal + Explore (`25` vs. `19/30`, the families with answer-level training overlap; `31` vs. `36` on clean `46`, `p = 0.125`).
2. **Post-SFT methods sit close at `8k`; KL-anchored regime preserves diversity:** Across 5 seeds on `benchmark_v2`, no pairwise `pass@1` difference among `4B combined` post-SFT regimes (`STaR 47.1%`, `GRPO v1 45.3%`, `SFT 44.0%`, `GRPO v2 42.4%`) reaches `p < 0.05` ([docs/stats_summary.json](docs/stats_summary.json): minimum unadjusted paired `t` across all 6 pairs is `p = 0.061` for STaR vs. GRPO v2 and `p = 0.073` for GRPO v1 vs. GRPO v2; Holm-Bonferroni adjusted `p >= 0.366` across all 6 pairs — exploratory, not a formal equivalence claim). Directionally, unanchored `β=0.0` GRPO v1 narrows `pass@5` (`71.1% → 65.6%`), while the SFT-KL `β=0.04` GRPO v2 regime (which also varied LR, steps, prompt stratification, and conciseness bonus alongside KL) preserves diversity (`73.3% pass@5`, McNemar vs. GRPO v1 `p = 0.118`) and posts the largest `16k` lift (`47.0 ± 4.6%`, `pass@3 = 72.2%`, `explore pass@3 = 94.4%`).
3. **Asymmetric cross-abstraction transfer & `combined` synergy:** Training only on `.cftl` drives `.cftl` up sharply (`72.9%` at `8k`, `77.8%` single-seed at `16k` on `4B`) while collapsing `.cfta` to `0.0–3.6%`. Training only on `.cfta` at `4B` reaches `#1` `.cfta` among trained arms (`33.3%`) with partial `.cftl` retention (`44.0%` vs. `48.9%` for `4B base`, `-4.9 pp`), whereas `1.7B cfta-only` regresses below `1.7B base` (`12.4–15.1%` vs. `16.9%`). A 50/50 `combined` split resolves forgetting at both scales and delivers the highest overall reward (`0.429` at `1.7B`, `0.578–0.602` at `4B`).
4. **Syntax compressed; remaining bottleneck is deliberation budget (`unclosed-think`):** On `v1`, `4B combined` GRPO v1 and v2 each had only `1` syntax/assembly error across 30 tasks (`11/15` misses on GRPO v1 were `unclosed-think` timeouts — passing `15/19 = 78.9%` when closing `</think>`). Doubling the budget to `16k` on `benchmark_v2` shows no detectable lift for `Qwen3-4B base` on matched seeds `42–44` (`96/270 = 35.6%` → `89/270 = 33.0%`, exact McNemar `p = 0.382`, despite cutting timeouts `15.0 → 3.33` per seed), and lifts across the dense `Qwen3` zero-shot ladder remain small and non-significant (`-2.2` to `+5.6 pp`, all `p >= 0.33`). By contrast, zero-shot `Qwen4-35B-A3B BF16` does show significant budget sensitivity on matched `seed 42` (`44/90 → 58/90`, `+15.6 pp`, exact McNemar `p = 0.0094`, timeouts `41 → 27`).

![Mechanical Failure Modes](docs/assets/failure_modes.png)

### Zero-Shot Frontier & External Reference Baselines

![Local SLMs vs Zero-Shot Frontier & External Models](docs/assets/frontier_comparison.png)

To anchor our 1.7B and 4B specialization results, we evaluated 7 external/frontier models zero-shot (`pass@1`, `n=1`, zero tools as attested by recorded `tool_audit_disqualified: []` summaries—raw API tool-event streams and the external Gemini generation harness were not archived—using the exact same frozen prompts and `cft-fp256` verifier). Note that `Gemini 4 Neon` also served as development co-author on `cft-llm` (see [AGENTS.md](AGENTS.md)); scoring is purely mechanical against pinned `cft-fp256`, so this cannot bias verdicts, and is noted here for interpreting the frontier comparison. Because the Gemini workflow tiers ran with native unconstrained thinking budgets (and were not instructed to stay under `8,192` tokens), we report **both** a retrospective post-hoc `<= 8,192`-token filter (`output_tokens > 8,192` counted as `unclosed-think`, across non-comparable tokenizers; not a hard generation cap) and unconstrained native-budget scores side by side:

| External / Frontier Model | Strict `<= 8,192` Tok (Matched Cap) | Unconstrained Native Budget | `.cftl` / `.cfta` (Native) | `spec` / `goal` / `explore` (Native) | Notes (`>8k` tok / Failures) |
|---|---:|---:|---:|---:|---|
| **`deepseek-reasoner`** (API) | **23/30 (76.7%)** (`0.763`) | — *(hard 8k cap)* | 11/15 / 12/15 | 14/16 / 4/8 / 5/6 | `7/30` `unclosed-think` (**23/23 = 100%** when closing) |
| **`deepseek-chat`** (API) | **19/30 (63.3%)** (`0.744`) | — *(hard 8k cap)* | 13/15 / 6/15 | 11/16 / 5/8 / 3/6 | `0` timeouts; 4 `oracle-mismatch`, 3 `asm-error` |
| **`gemini-4-hydrogen-tiered-high`** (`flash`) | **18/30 (60.0%)** (`0.600`) | **30/30 (100.0%)** (`1.000`) | 15/15 / 15/15 | 16/16 / 8/8 / 6/6 | `12/30 >8k` (avg `8.8k`, max `29.6k`) |
| **`gemini-3.5-flash-lite`** | **17/30 (56.7%)** (`0.721`) | **17/30 (56.7%)** (`0.721`) | 10/15 / 7/15 | 12/16 / 2/8 / 3/6 | `0/30 >8k` (avg `554`); 5 `oracle-mismatch`, 1 `asm-error` |
| **`Qwen4-35B-A3B`** (`UD-Q4_K_XL` MoE) | **15/30 (50.0%)** (`0.541`) | — *(hard 8k cap)* | 8/15 / 7/15 | **14/16** / 1/8 / 0/6 | `13/30` `unclosed-think`, 2 `oracle-mismatch`, `0` syntax/asm |
| *`Qwen3-4B / combined` (GRPO, local 4B)* | ***15/30 (50.0%)** (`0.554`)* | — *(hard 8k cap)* | *10/15 / 5/15* | *11/16 / 2/8 / 2/6* | *Ties `35B-A3B` on pass rate & beats it on mean reward (`0.554 > 0.541`)* |
| **`gemini-4-neon-high`** (`inherit`) | **13/30 (43.3%)** (`0.433`) | **30/30 (100.0%)** (`1.000`) | 15/15 / 15/15 | 16/16 / 8/8 / 6/6 | `17/30 >8k` (avg `13,358`, max `31,748`) |
| **`gemini-4-hydrogen-tiered-xhigh`** (`pro`) | **7/30 (23.3%)** (`0.233`) | **29/30 (96.7%)** (`0.967`) | 14/15 / 15/15 | 16/16 / 7/8 / 6/6 | `23/30 >8k` (avg `32.2k`, max `90.3k`); 1 `irrational-constant` |

#### Expanded `benchmark_v2` (90 Tasks = 30 Nested `v1` + 60 New `v2_new`, Multi-Seed H200 Cloud Rigor Pass)

To tighten statistical precision (cutting task-sampling binomial SE from `±9.1 pp` at `N=30` to `±5.3 pp` at `N=90`, and measuring within-task sampling SD across 5 seeds), we froze a 90-task 3× expansion (`benchmark_v2`, 0% reference-hash or renamed-copy leakage audited against all `4,689` training traces; family-level answer overlap disclosed in [docs/answer_overlap_audit.json](docs/answer_overlap_audit.json)) and ran a full **182-eval (`16,380` verified completions) + 24-run Phase 3 training replication** pass on an NVIDIA H200 NVL ([docs/cloud_v2_results.json](docs/cloud_v2_results.json)):
- **Phase 1 — All 20 local checkpoints × 5 seeds (`450` trials/model = `9,000` completions)** at `8,192` cap → tight `pass@1 ± SD` and exact unbiased `pass@3` / `pass@5`
- **Phase 2 + Extension — Full `16,384`-token thinking-cap sweep** across all 20 checkpoints (`seed 42`) + 3-seed replication on the top 7 headline checkpoints (`4B combined GRPO-v2` hits **`47.0 ± 4.6%`**, **`pass@3 = 72.2%`**, **`explore pass@3 = 94.4%`**!)
- **5-point same-family `Qwen3` zero-shot scaling ladder** (`1.7B → 4B → 8B → 14B → 32B`, 5 seeds @ 8k + 1 @ 16k)
- **Unquantized `Qwen/Qwen4-35B-A3B` BF16** (5 seeds @ 8k + 1 @ 16k on H200 `vLLM`, cap-hit audited) observed beside local 4-bit `UD-Q4_K_XL` (`llama.cpp`, 1 seed — cross-engine observational comparison, not a controlled quantization ablation) and all 7 frontier/external baselines ([docs/frontier_v2_results.json](docs/frontier_v2_results.json))
- **Audited `benchmark_v2.1` Sensitivity Rescore (Round 1 `F-01`/`F-02`; Round 2 `F-02`/`F-05`/`F-10`; Round 3 `F-02`/`F-05`; Round 4 `F-01`):** Preserving frozen `benchmark_v2` (`v2.0`) untouched, we hardened 7 oracle tasks in `benchmark_v2.1` (the 2 compensated-cancellation tasks with exact-`Fraction` asymmetric triples and a repaired `lin3` reference, plus non-degenerate lanes on `v2_cfta_spec_chebyshev_t5_fp64`, `v2_shared_spec_cubic_map_{cfta,cftl}`, `cfta_spec_branchless_clamp_fp64`, and `v2_cfta_spec_smoothstep_fp64`, verified by a freeze-time trivial-echo & cross-reference guard `python -m cft_llm.benchmark.suite_v2_1 --check`), and enforced explicit prompt & exact CFG live-opcode requirements (`repeat >= 2` + per-slot `stl`/`ldl` liveness) across Explore, Spec, and Goal tasks ([docs/v2_0_vs_v2_1_delta.json](docs/v2_0_vs_v2_1_delta.json), [docs/cloud_v2_1_results.json](docs/cloud_v2_1_results.json), [docs/frontier_v2_1_results.json](docs/frontier_v2_1_results.json)). Re-verifying all `v2.0` passes plus every row of all 7 lane-hardened tasks (mathematically equivalent to re-scoring all `16,380` cloud completions, with pure non-hybrid `v2.1` rewards) flipped **`76/5,702` passes (`-1.33%`)** (`17` on `v2_cfta_goal_compensated_lin3`, `1` on `chebyshev_t5`, `2` on `cubic_map_cfta`, `56` on prompt/live-opcode requirements; `0` on `sum3` / `cubic_map_cftl` / `clamp` / `smoothstep`) and **`7` native frontier passes** (`Gemini 4 Neon 89/90`, `DeepSeek-Reasoner 85/90` unchanged). Every headline ranking and scaling conclusion holds (e.g., `4B combined STaR`: `47.1% → 46.4%`, `Qwen3-8B`: `38.4% → 37.6%`, `1.7B combined GRPO`: `31.8% → 31.1%`, `Qwen3-14B`: `52.0% → 50.4%`, `Qwen3-32B`: `61.6% → 59.3%`, `Qwen4-35B BF16`: `50.4% → 50.0%`).
- **Phase 3 — 4-arm × 3-seed independent end-to-end training replication** (`seeds 101, 202, 303`, `24` fresh `SFT → GRPO` training + eval runs; `max_seq=6144` SFT, 1 eval seed/checkpoint)

![Multi-Seed benchmark_v2 Scoreboard & 16k Thinking-Cap Lift](docs/assets/multiseed_v2_scoreboard.png)

![Same-Family Qwen3 Scaling Curve, BF16 vs. 4-Bit Parity & Frontier Ladder](docs/assets/scaling_and_quantization.png)

##### Phase 3: 3-Seed Independent Training Replication (`SFT → GRPO`, `seeds 101, 202, 303`, `8k` Cap)

![Phase 3 3-Seed Independent Training Replication](docs/assets/train_multiseed_replication.png)

| Arm (`3` Independent Training Seeds) | SFT Pass Rate (`± SD`) | GRPO Pass Rate (`± SD`) | SFT Mean Reward | GRPO Mean Reward | Seeds Up (`Pass / Rew`) | Unclosed-Think (`SFT → GRPO`) |
|---|---:|---:|---:|---:|---:|---:|
| **`4B combined` (`SFT → GRPO v2`)** | `45.6 ± 4.0%` | **`47.4 ± 4.6%`** (`+1.9 pp`) | `0.553 ± 0.032` | **`0.602 ± 0.034`** (`+0.048`) | `1/3` / **3/3** | `25.0 → 19.3` (`-5.7`) |
| **`4B cftl-only` (`SFT → GRPO v1`)** | `37.4 ± 4.2%` | **`38.1 ± 2.3%`** (`+0.7 pp`) | `0.401 ± 0.029` | **`0.432 ± 0.008`** (`+0.031`) | `1/3` / **3/3** | `35.3 → 33.7` (`-1.7`) |
| **`1.7B combined` (`SFT → GRPO v2`)** | `31.5 ± 1.3%` | `30.7 ± 3.9%` (`-0.7 pp`) | `0.428 ± 0.016` | `0.427 ± 0.043` (`-0.002`) | `2/3` / `2/3` | `27.7 → 27.3` (`-0.3`) |
| **`1.7B cfta-only` (`SFT → GRPO v1`)** | `13.3 ± 1.1%` | `10.7 ± 1.3%` (`-2.6 pp`) | `0.222 ± 0.025` | `0.206 ± 0.023` (`-0.016`) | `0/3` / `1/3` | `43.3 → 42.7` (`-0.7`) |

> **Reward stability vs. binary pass variance:** SFT is low-variance across both scales. Across 6 paired 4B training runs, GRPO improved partial-credit verifier reward on **6/6** runs (pooled `p = 0.012`), whereas binary pass rate split **2/6 up, 2/6 tied, 2/6 down** (`p = 0.57`, with 1 eval seed per checkpoint). See [docs/LEDGER.md](docs/LEDGER.md) for the full adversarial audit notes (`max_seq=6144` truncation and `micro`-family reward bug).

| External / Frontier Model | Native / Max Cap (16k–64k) | Strict `<= 8,192` Cutoff | `v1` (30) / `v2_new` (60) Native | `.cftl` / `.cfta` (45 / 45) | Avg / Max Tok (`>8k`) |
|---|---:|---:|---:|---:|---:|
| **`Gemini 4 Neon (High)`** (`inherit`) | **89/90 (98.9%)** (`0.993`) | **37/90 (41.1%)** (`0.411`) | 29/30 / **60/60 (100%)** | 44/45 / **45/45** | 12,588 / 39,866 (`53`) |
| **`Gemini 4 Hydrogen (High)`** (`flash`) | **87/90 (96.7%)** (`0.976`) | **57/90 (63.3%)** (`0.637`) | 29/30 / 58/60 | 43/45 / 44/45 | 8,547 / 33,892 (`32`) |
| **`Gemini 4 Hydrogen (XHigh)`** (`pro`) | **87/90 (96.7%)** (`0.966`) | **18/90 (20.0%)** (`0.200`) | 28/30 / 59/60 | 44/45 / 43/45 | 34,521 / 105,434 (`72`) |
| **`DeepSeek-Reasoner`** (`64k` cap) | **85/90 (94.4%)** (`0.967`) | **75/90 (83.3%)** (`0.839`) | **30/30 (100%)** / 55/60 | 40/45 / **45/45** | 3,940 / 27,976 (`14`) |
| **`Qwen4-35B-A3B` (BF16, H200, audited)** | **58/90 (64.4%)** (`0.659`, `16k`, 1s) | **50.4 ± 3.2%** (`p@5=66.7%`, 5s) | 19/30 / 39/60 | 27/45 / 31/45 (`16k`) | Parity with Q4 @ 8k; `+2.2 pp` @ 16k |
| **`Qwen3-32B` (BF16, H200)** | **57/90 (63.3%)** (`0.688`, `16k`) | **61.6 ± 1.0%** (`p@5=81.1%`, 5s) | — | 35/45 / 22/45 (`16k`) | Dense Qwen3 scaling anchor |
| **`Qwen4-35B-A3B`** (local `UD-Q4_K_XL`, `16k`) | **56/90 (62.2%)** (`0.642`) | **46/90 (51.1%)** (`0.531`) | 19/30 / 37/60 | 26/45 / 30/45 | 7,437 / 16,384 (`36`) |
| **`Qwen3-14B` (BF16, H200)** | **49/90 (54.4%)** (`0.620`, `16k`) | **52.0 ± 3.7%** (`p@5=72.2%`, 5s) | — | 32/45 / 17/45 (`16k`) | Dense Qwen3 scaling anchor |
| **`DeepSeek-Chat`** (`8k` cap) | **48/90 (53.3%)** (`0.631`) | **48/90 (53.3%)** (`0.631`) | 20/30 / 28/60 | 27/45 / 21/45 | 340 / 8,192 (`0`) |
| **`Gemini 3.5 Flash-Lite`** | **44/90 (48.9%)** (`0.596`) | **44/90 (48.9%)** (`0.596`) | 16/30 / 28/60 | 32/45 / 12/45 | 447 / 3,319 (`0`) |
| *`Qwen3-4B / combined` (Phase 1 STaR, ours)* | *`43.7 ± 5.6%` (`16k` 3s)* | ***47.1 ± 4.8%** (`p@5=70.0%`, `0.578` rew)* | *beats `Qwen3-8B` (+8.7 pp)* | *`70.2%` / `24.0%`* | *~2.8–2.9× effective `pass@1` scaling* |

All 7 charts are generated strictly from [docs/results.json](docs/results.json), [docs/frontier_results.json](docs/frontier_results.json), [docs/cloud_v2_results.json](docs/cloud_v2_results.json), and [docs/frontier_v2_results.json](docs/frontier_v2_results.json) (synced from verifier `summary.json` outputs):

```bash
bash scripts/make_plots.sh          # regenerate PNGs from committed docs/results.json
bash scripts/make_plots.sh --sync   # refresh docs/results.json from local eval runs & replot
```

Full per-run logs, preliminary 3,072-token diagnostics, and hardware/RL catches are tracked append-only in [docs/LEDGER.md](docs/LEDGER.md).

## Repository Layout

```text
cft_llm/
  authority.py          # Pinned cft-fp256 loader (refuses commit/dirty-tree/version drift by code)
  prompts.py            # Single-sourced CFTL/CFTA system prompts + bundle SHA-256
  verify/               # Tier 0/1/2 .cftl & .cfta verifiers, extractors, and scorers
  benchmark/            # Frozen 30-task v1 + 90-task v2 suites, reference solutions, heldout manifests
  data/                 # Procedural + DeepSeek verified generators, matched split builder
  eval/                 # Local HF & H200 vLLM evaluators, cloud packager/aggregator, chart generators
  train/                # Unsloth SFT, Verifiable GRPO (v1 & SFT-KL v2), STaR/RFT, mechanical rewards
  rocrate/              # RO-Crate 1.2 packager, two-tier manifests, audit validator & HTML preview
audits/                 # Frontier-model adversarial audit protocol, YAML+MD template, JSON Schema & reports
data/                   # Packaged 4,689-example verified corpus + v2_matched manifest
docs/                   # Paper PDF (cft-llm.pdf), append-only LEDGER.md, ROADMAP.md, JSON records & PNG charts
scripts/                # Reproducible shell entrypoints (env setup, data gen, eval, SFT, GRPO, plots)
tests/                  # Unit tests + planted-fault negative controls
verify/run.sh           # Single-command verification runner (with exact refusal-code negative controls)
```

## Quickstart & Front-Door Verification

Requires a sibling checkout of [cft-fp256](https://github.com/loganw234/cft-fp256) at
commit `6196267e59ca32a8128d7285ab7ff6b220fb3726` (defaults to `../cft-fp256`, or set
`CFT_FP256_DIR=/path/to/cft-fp256`), Python 3.11+ (reference lockfile built on Python 3.12), and CUDA GPUs for ML stages.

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

- **[Paper — *What specialization buys* (`v1.3`)](docs/cft-llm.pdf)** — StoryDocs monograph incorporating Round 1–4 external audit remediations, answer-level overlap stratification (`docs/answer_overlap_audit.json`), full task-level `stats_summary.json` bounds, and hardened `benchmark_v2.1` sensitivity results (`76/5,702` flips).
- **[Release `v1.0.0`](https://github.com/loganw234/cft-llm/releases/tag/v1.0.0)** — archived 42 LoRA adapters (18 local + 24 Phase 3 cloud), all 182 H200 `benchmark_v2` eval transcripts, local/frontier evals, paper PDF, and `SHA256SUMS.txt`.
- **[RO-Crate 1.2 & Multi-Model Audit Kit](audits/README.md)** — reproducible RO-Crate 1.2 packager (`bash scripts/build_rocrate.sh`), adversarial audit protocol ([`audits/AUDITOR_INSTRUCTIONS.md`](audits/AUDITOR_INSTRUCTIONS.md)), single-file YAML+Markdown audit template ([`audits/AUDIT_TEMPLATE.md`](audits/AUDIT_TEMPLATE.md)), and JSON Schema validator ([`audits/audit_report.schema.json`](audits/audit_report.schema.json)).
- [AGENTS.md](AGENTS.md) — front door, local machine layout, and environment bite-list.
- [docs/LEDGER.md](docs/LEDGER.md) — append-only, dated record of environment checks, verifier runs, dataset builds, local & cloud training/eval results, and logged incidents.
- [docs/ROADMAP.md](docs/ROADMAP.md) — 3-chapter CFT research program (`cft-llm` v1 → `cft-lmbench` Semantic Shift benchmark → `cft-scratch` domain-native SLM).
- [data/README.md](data/README.md) — packaged verified corpus documentation and reproduction guide.

## License

MIT ([LICENSE](LICENSE)).
