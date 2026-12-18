---
schema_version: "1.0.0"
audit_id: "2026-12-18-gemini-01"
audit_date: "2026-12-18"

auditor:
  model_name: "Gemini"
  model_id: "google-gemini-carbon"
  provider: "Google"
  reasoning_effort: "default"
  harness: "Gemini App Sandbox VM"
  operator: null
  execution_capabilities:
    had_shell_access: true
    had_gpu_access: false
    had_network_access: true
    crate_profile_audited: "audit"

target:
  crate_name: "cft-llm"
  crate_version: "1.0.3"
  audited_payload_sha256: "aba1c5796c8f11aeb5317e2db256d9ceeecf95a834bc9a484e0781eca9801df1"
  audited_core_sha256: "b6ebdb19745158ed85fb077ed730f4769b02ca0d4ae9c7445636b7a36110bd06"
  cft_llm_commit: "f209caddc71c42ec5a83cd6dff4370534ef61463"
  cft_fp256_commit: "6196267e59ca32a8128d7285ab7ff6b220fb3726"
  paper_sha256: "a5abf1e6eb343ee1875288882b94451c857a4e29b225abcbd729d17bb8600170"

overall_verdict: "PASS_WITH_CAVEATS"
reproducibility_verdict: "REPRODUCED_OFFLINE"

dimension_ratings:
  authority_and_verifier_integrity: "PASS_WITH_CAVEATS"
  data_hygiene_and_anti_leakage: "PASS_WITH_CAVEATS"
  experimental_design_and_statistics: "PASS"
  raw_transcript_to_summary_consistency: "PASS"
  paper_and_readme_claim_alignment: "PASS_WITH_CAVEATS"
  training_and_eval_code_correctness: "PASS"
  reproducibility_and_packaging: "PASS"
  honest_framework_compliance: "PASS"

mechanical_checks:
  - check_id: "MC-01-MANIFEST"
    command: "bash validate.sh"
    status: "PASS"
    exit_code: 0
    observed_summary: "ok=true; scanned_text_files=2383 (0 secret/cache leaks); payload_file_count=3348 (payload_manifest_sha256=aba1c5796c8f11aeb5317e2db256d9ceeecf95a834bc9a484e0781eca9801df1, core_experiment_sha256=b6ebdb19745158ed85fb077ed730f4769b02ca0d4ae9c7445636b7a36110bd06); crate_file_count=3351 (crate_manifest_sha256=2d44478c3e10579c6ab5cf731c55f40162adfa927fe3cd4e3ad8096cc57b3b05); offline roc-validator ro-crate-1.2 passed_required=true, passed_recommended=true (0 non-exempt advisories). Re-verified identical digests after full reproduction workflow."
  - check_id: "MC-02-VERIFY-GATE"
    command: "STATEROOT=\"$W/verify-runs\" bash source/cft-llm/verify/run.sh --budget quick"
    status: "PASS"
    exit_code: 0
    observed_summary: "passed 6, failed 0, skipped 0 on commit f209cad (authority ok 1s, unit ok 139s [72 passed in pytest], controls ok 0s, controls-spec ok 1s, controls-leak ok 0s, controls-crate ok 0s) with positive interpreter probe and per-run CONTROL_VERIFIED nonces."
  - check_id: "MC-03-BENCHMARK-FREEZE"
    command: "PYTHONPATH=source/cft-llm python3 -B -m cft_llm.benchmark.freeze --check && PYTHONPATH=source/cft-llm python3 -B -m cft_llm.benchmark.freeze_v2 --check --recompute-corpus-hashes && PYTHONPATH=source/cft-llm python3 -B -m cft_llm.benchmark.suite_v2_1 --check"
    status: "PASS"
    exit_code: 0
    observed_summary: "heldout_hashes.json verified (30 tasks, sha256=a9e055b379a50eb2); benchmark_v2_manifest.json verified (90 tasks, sha=170838177d1e, 0 corpus hash collisions recomputed via cft-fp256); suite_v2_1 --check ok=true (90/90 reference solutions pass, 0 shortcut hits, 0 unexpected cross-ref hits)."
  - check_id: "MC-04-DATASET-REBUILD"
    command: "PYTHONPATH=source/cft-llm python3 -B -m cft_llm.data.build_datasets --cftl-pools source/cft-llm/data/deepseek_verified/cftl.jsonl.gz --cfta-pools source/cft-llm/data/deepseek_verified/cfta.jsonl.gz --n-sft 1800 --n-grpo 300 --max-sft-assistant-chars 24000 --seed 2026 --out-dir \"$W/v2_matched\""
    status: "PASS"
    exit_code: 0
    observed_summary: "All 6 SHA-256 digests (sft_sha256 and grpo_sha256 for cftl-only, cfta-only, and combined) and row counts (1,800 SFT + 300 GRPO per arm from 2,383 .cftl + 2,306 .cfta pools) matched source/cft-llm/data/v2_matched/dataset_manifest.json byte-for-byte."
  - check_id: "MC-05-RAW-RESCORE-AGGREGATE"
    command: "Independent recomputation of docs/cloud_v2_results.json, docs/stats_summary.json, docs/results.json, docs/frontier_v2_results.json, docs/frontier_results.json, SciPy hypothesis-test cross-check, and live cft-fp256 verifier rescoring of 810 raw completions"
    status: "PASS"
    exit_code: 0
    observed_summary: "Verified all 220 archived runs (182 cloud = 16,380 rows; 38 local/frontier = 1,560 rows; 17,940 total rows) with 0 summary-vs-row discrepancies and 0 cap-violating passed rows. Re-aggregated 56 cloud groups (exact JSON match to docs/cloud_v2_results.json), recomputed docs/stats_summary.json (exact JSON match; max p-value delta vs independent scipy.stats = 3.64e-7), verified aggregate_frontier --check (exact match on v2 and v1 score tables), verified 20/20 local 8k runs in docs/results.json (0 diffs), and live-rescored 810 completions (all 540 Qwen4 raw_before_audit rows, 90 4B STaR rows, 90 4B GRPO-v2 rows, 90 Gemini 4 Neon v2 rows) with 0 verdict/reward/failure-code diffs."
  - check_id: "MC-06-GPU-PROBE"
    command: "STATEROOT=\"$W/verify-runs-gpu\" bash source/cft-llm/verify/run.sh --require-all"
    status: "SKIPPED_NO_GPU"
    exit_code: null
    observed_summary: "CPU-only sandbox VM (nvidia-smi unavailable). Confirmed all 8 CPU stages (authority, unit, 4 negative controls, benchmark, benchmark-v2) pass while stage ml-gpu honestly reports SKIP and causes --require-all to exit non-zero (rc=1) as designed."

claim_verifications:
  - claim_id: "C-01"
    claim_summary: "Pinned cft-fp256 authority (6196267e, lang v1.4, clean git tree) is the sole verifier with working planted-fault negative controls."
    status: "SUPPORTED"
    verification_method: "MECHANICAL_RECOMPUTATION"
    evidence_paths:
      - "source/cft-llm/cft_llm/authority.py"
      - "source/cft-llm/cft_llm/verify/cftl.py"
      - "source/cft-llm/cft_llm/verify/cfta.py"
      - "source/cft-llm/verify/run.sh"
    notes: "Verified source/cft-fp256 git HEAD is exact 6196267e59ca32a8128d7285ab7ff6b220fb3726 (lang v1.4, clean working tree checked via read_git_status_porcelain). Code audit of cftl.py and cfta.py confirms 100% delegation to auth.lang, auth.cftc, auth.asm, auth.seq, and auth.softfloat with zero reimplemented parsers or FP simulators. Executed verify/run.sh --budget quick: all 4 negative controls caught exact refusal codes and emitted per-run cryptographic nonces alongside the positive CFT_PY_OK interpreter probe."

  - claim_id: "C-02"
    claim_summary: "Zero reference-hash or renamed-copy leakage across all 4,689 training traces against v1 (209 hashes) and v2 (90 tasks), transparent family-level answer-overlap disclosure (docs/answer_overlap_audit.json), and byte-exact v2_matched split reproducibility."
    status: "SUPPORTED"
    verification_method: "MECHANICAL_RECOMPUTATION"
    evidence_paths:
      - "source/cft-llm/data/v2_matched/dataset_manifest.json"
      - "source/cft-llm/cft_llm/benchmark/heldout_hashes.json"
      - "source/cft-llm/cft_llm/benchmark/benchmark_v2_manifest.json"
      - "source/cft-llm/docs/answer_overlap_audit.json"
      - "source/cft-llm/data/deepseek_verified/cfta.jsonl.gz"
    notes: "Executed freeze --check and freeze_v2 --check --recompute-corpus-hashes across all 2,383 .cftl + 2,306 .cfta = 4,689 records: 0 canonical_hash or structure_hash collisions against v1 (209 hashes) + v2 (90 tasks), 0 renamed held-out copies across 45 .cftl refs + 77 cft-fp256 programs, and 0 cftc-compiled headers in cfta.jsonl.gz. Rebuilt all 6 v2_matched splits (seed 2026) with 6/6 exact SHA-256 matches. Family-level answer overlap (44 overlapped vs 46 clean tasks in v2.0; 35 vs 55 in v2.1) is accurately quantified and disclosed."

  - claim_id: "C-03"
    claim_summary: "5-seed benchmark_v2 headline scaling (~2.1-2.9x pass@1): best of four 4B combined checkpoints (STaR: 212/450 = 47.1+/-4.8%, pass@5 70.0%) beats zero-shot Qwen3-8B (173/450 = 38.4+/-3.0%, pass@5 55.6%) by +8.7 pp (task-level p = 0.0066, Bonf-4 p = 0.026; robust on Spec +11.3 pp and clean tasks +7.4 pp); 4B GRPO v2 matches Qwen3-14B on overall/Spec pass@5 (66 vs 65; 39 vs 39 Spec; family-dependent on Goal/Explore)."
    status: "SUPPORTED"
    verification_method: "MECHANICAL_RECOMPUTATION"
    evidence_paths:
      - "source/cft-llm/docs/cloud_v2_results.json"
      - "source/cft-llm/docs/stats_summary.json"
      - "artifacts/evals/cloud-eval-v2-182-runs.tar.gz"
    notes: "Re-aggregated all 182 raw H200 runs and recomputed stats_summary.json: 4B combined STaR scores 212/450 (47.11%, SD 4.81%, pass@5 70.0%, 63/90) vs Qwen3-8B base 173/450 (38.44%, SD 2.98%, pass@5 55.56%, 50/90), delta +8.67 pp (+8.7 pp), seed paired t p = 0.004992, task-level (n=90) paired t p = 0.006563, Bonferroni-4 p = 0.026252, Wilcoxon p = 0.010858, bootstrap 95% CI [+2.67, +14.89 pp], pass@5 McNemar p = 0.010622. Holds on Spec-48 (+11.25 pp) and clean-46 (+7.4 pp, ~2.55x). 4B GRPO v2 pass@5 is 66/90 (73.3%) vs Qwen3-14B 65/90 (72.2%, McNemar p = 1.0; 39 vs 39/48 on Spec). Log-linear effective parameter ratios span ~2.1-2.9x across 1.7B and 4B."

  - claim_id: "C-04"
    claim_summary: "At 8k cap, no pairwise pass@1 difference among 4B combined post-SFT methods (STaR/GRPO-v1/SFT/GRPO-v2) reaches p < 0.05 (min unadjusted paired t p = 0.061, Holm-adjusted p >= 0.366); directionally, unanchored beta=0.0 narrows pass@5 while SFT-KL beta=0.04 preserves 73.3% pass@5 and posts largest 16k lift (47.0+/-4.6%)."
    status: "SUPPORTED"
    verification_method: "MECHANICAL_RECOMPUTATION"
    evidence_paths:
      - "source/cft-llm/docs/cloud_v2_results.json"
      - "source/cft-llm/docs/stats_summary.json"
      - "source/cft-llm/cft_llm/train/grpo.py"
    notes: "Independently verified all 6 pairwise comparisons via stats.py and scipy.stats.ttest_rel: min unadjusted paired t p = 0.061083 (STaR vs GRPO-v2) and 0.073354 (GRPO-v1 vs GRPO-v2); min Holm-adjusted p = 0.366498; 0 pairs < 0.05. Pass@5 moves 71.1% (SFT, 64/90) -> 65.6% (GRPO-v1, 59/90) vs 73.3% (GRPO-v2, 66/90, McNemar p = 0.118469), and 16k 3-seed GRPO-v2 reaches 47.04 +/- 4.62% (127/270 vs 113/270 on matched seeds 42-44, +5.19 pp, McNemar p = 0.135385, paired t p = 0.166119). Code audit of grpo.py lines 146-150 and 194-225 confirms --merge-sft-for-kl merges SFT into a SHA-256-fingerprinted bf16 base and refuses --beta > 0 without merging."

  - claim_id: "C-05"
    claim_summary: "Asymmetric cross-abstraction transfer & combined synergy: .cftl-only collapses .cfta (0.0-3.6%); 4B .cfta-only hits #1 .cfta among trained arms (33.3%) with partial .cftl retention (44.0% vs 48.9% 4B base); 50/50 combined resolves forgetting at both scales."
    status: "SUPPORTED"
    verification_method: "MECHANICAL_RECOMPUTATION"
    evidence_paths:
      - "source/cft-llm/docs/cloud_v2_results.json"
      - "source/cft-llm/README.md"
    notes: "Verified directly from recomputed cloud_v2_results.json (5-seed 8k): cftl-only arms score 0.0% .cfta at 1.7B (SFT/GRPO-v1/GRPO-v2) and 3.56% (SFT) / 1.78% (GRPO-v1) at 4B. 4B cfta-only GRPO-v1 hits 33.33% .cfta (#1 among all trained 1.7B/4B arms) while retaining 44.00% .cftl vs 48.89% on 4B base (-4.89 pp). 1.7B cfta-only regresses overall (12.44-15.11% vs 16.89% base). 50/50 combined eliminates catastrophic forgetting and yields peak overall rewards at both scales (0.4291 at 1.7B GRPO-v1; 0.5782 at 4B STaR and 0.6016 in Phase 3 4B GRPO-v2)."

  - claim_id: "C-06"
    claim_summary: "Doubling thinking cap to 16k shows no detectable lift for Qwen3-4B base on matched seeds 42-44 (96/270 = 35.6% -> 89/270 = 33.0%, McNemar p = 0.382, despite cutting timeouts 15.0 -> 3.33/seed), contrasting with zero-shot Qwen4-35B-A3B BF16 (44/90 -> 58/90, p = 0.0094)."
    status: "SUPPORTED"
    verification_method: "MECHANICAL_RECOMPUTATION"
    evidence_paths:
      - "source/cft-llm/docs/cloud_v2_results.json"
      - "source/cft-llm/docs/stats_summary.json"
      - "artifacts/evals/cloud-eval-v2-182-runs.tar.gz"
    notes: "Verified from raw transcripts on matched seeds 42, 43, 44: Qwen3-4B base passes 33+30+33 = 96/270 (35.56%) at 8k vs 31+29+29 = 89/270 (32.96%) at 16k (-2.59 pp; 27 8k-only vs 20 16k-only discordant pairs, exact McNemar p = 0.381693; seed paired t p = 0.118083), while unclosed-think drops 15.0 -> 3.333 per seed. Conversely, audited Qwen4-35B-A3B BF16 on matched seed 42 climbs 44/90 (48.89%) -> 58/90 (64.44%, +15.56 pp; 6 8k-only vs 20 16k-only discordant pairs, exact McNemar p = 0.009355, timeouts 41 -> 27)."

  - claim_id: "C-07"
    claim_summary: "Phase 3 3-seed training replication shows 6/6 monotonic 4B verifier-reward gain (pooled p=0.012) while binary pass rate splits 2/6 up / 2/6 tied / 2/6 down; max_seq=6144 truncation and 1-eval-seed confound are honestly disclosed."
    status: "SUPPORTED"
    verification_method: "MECHANICAL_RECOMPUTATION"
    evidence_paths:
      - "source/cft-llm/docs/cloud_v2_results.json"
      - "source/cft-llm/docs/stats_summary.json"
      - "source/cft-llm/docs/LEDGER.md"
      - "source/cft-llm/scripts/run_cloud_replication.sh"
      - "environment/training_recipes.json"
    notes: "Recomputed all 6 paired 4B training seeds (101, 202, 303 across combined SFT->GRPO-v2 and cftl-only SFT->GRPO-v1): verifier reward increased on 6/6 pairs (+0.0832, +0.0346, +0.0276, +0.0398, +0.0463, +0.0067; pooled paired t = 3.8456, df = 5, p = 0.012055; exact sign-flip p = 0.03125), whereas binary pass rate split 2 up (+10.00 pp, +4.45 pp), 2 tied (0.00 pp, 0.00 pp), 2 down (-4.45 pp, -2.22 pp), pooled paired t p = 0.566981. Both the historical max_seq_length=6144 truncation (patched to default 8192 with --historical-6144 in scripts/run_cloud_replication.sh lines 27, 42) and the 1-eval-seed confound are prominently disclosed in README.md, LEDGER.md, docs/cft-llm.pdf, and environment/training_recipes.json."

  - claim_id: "C-08"
    claim_summary: "Audited Qwen4-35B-A3B BF16 matches local 4-bit UD-Q4_K_XL at 8k (50.4+/-3.2% vs 51.1%) and sits +2.2 pp at 16k (64.4% vs 62.2%); prior +9.8/+11.1 pp retraction is cleanly propagated with runner_vllm cap-hit regression guard."
    status: "SUPPORTED"
    verification_method: "MECHANICAL_RECOMPUTATION"
    evidence_paths:
      - "source/cft-llm/cft_llm/eval/runner_vllm.py"
      - "source/cft-llm/cft_llm/eval/cloud_helper.py"
      - "source/cft-llm/tests/test_eval_vllm_cap.py"
      - "source/cft-llm/docs/cloud_v2_results.json"
      - "source/cft-llm/docs/frontier_v2_results.json"
    notes: "Live-rescored all 540 rows across the 6 Qwen4-35B-A3B BF16 results.raw_before_audit.jsonl files through score_completion_with_cap: 0 discrepancies vs rescored results.jsonl (8k seeds 42-46 dropped from 54,59,56,54,51 to 44,49,48,43,43/90 = 50.44 +/- 3.18%, matching local 4-bit UD-Q4_K_XL 46/90 = 51.11%; 16k seed 42 dropped from 66/90 to 58/90 = 64.44% vs local Q4 56/90 = 62.22%, +2.22 pp). Verified skip_special_tokens=False + finish_reason cap guard in runner_vllm.py (lines 217, 271-279) and passing regression tests in test_eval_vllm_cap.py."

  - claim_id: "C-09"
    claim_summary: "Frontier zero-shot baselines (360 Gemini v2 transcripts, DeepSeek, local Qwen4) were scored fairly with attested zero disallowed tool calls (tool_audit_disqualified: [] in summaries; raw API tool-event streams not archived) and both strict <=8,192-token and native/max-cap scores reported."
    status: "SUPPORTED"
    verification_method: "MECHANICAL_RECOMPUTATION"
    evidence_paths:
      - "source/cft-llm/docs/frontier_v2_results.json"
      - "source/cft-llm/docs/frontier_results.json"
      - "source/cft-llm/cft_llm/eval/aggregate_frontier.py"
      - "artifacts/evals/local-and-frontier-evals.tar.gz"
    notes: "Executed aggregate_frontier --check (frontier_v2_exact_match=true, frontier_v1_scores_exact_match=true), inspected all 8 Gemini v1+v2 summary.json files (4x30 v1 + 4x90 v2 = 480 transcripts; all 8 record tool_audit_disqualified=[]), verified exact v2 strict <=8,192 token cutoffs (Neon 89->37/90 with 53 >8k; Hydrogen High 87->57/90 with 32 >8k; Hydrogen XHigh 87->18/90 with 72 >8k; Flash-Lite 44->44/90 with 0 >8k), and live-rescored all 90 Gemini 4 Neon v2 completions via cft-fp256 with 0 diffs. Absence of raw API tool-event streams and v1 per-row Gemini token counts is transparently disclosed."

  - claim_id: "C-10"
    claim_summary: "Known v1 limitations (micro-family reward bug, billing correction to $79.01, single-seed v1 noise) are transparently documented with zero stale pre-retraction claims in paper, README, or docs."
    status: "SUPPORTED"
    verification_method: "CODE_AND_ARTIFACT_INSPECTION"
    evidence_paths:
      - "source/cft-llm/docs/cft-llm.pdf"
      - "source/cft-llm/README.md"
      - "source/cft-llm/docs/LEDGER.md"
      - "source/cft-llm/docs/ROADMAP.md"
      - "source/cft-llm/cft_llm/train/rewards.py"
    notes: "Extracted and audited all 34 pages (87,927 chars) of v1.2 docs/cft-llm.pdf alongside README.md, LEDGER.md, and ROADMAP.md. Confirmed 0 stale instances of 'zero-leakage', 'p > 0.25' (outside historical Round 1 audit table), 'p = 0.72', '~$74.01', '12.9k', '31.3%', or '50.2%'. Confirmed $79.01 corrected cloud spend, historical micro-family RL reward limitation (now patched for new runs via 32 mechanical idiom verifiers in rewards.py lines 122-179), and single-seed v1 binomial noise are accurately documented. (Minor stale annotations in two repo raster PNG charts are logged separately as F-02.)"

findings:
  - finding_id: "F-01"
    severity: "MODERATE"
    category: "correctness"
    title: "Static CFTA live-opcode analyzer accepts 1-trip `repeat 1` non-loops and aliases unread scratch slots via un-killed `SCRATCH_TOK`"
    status: "OPEN"
    evidence_paths:
      - "source/cft-llm/cft_llm/verify/requirements.py"
      - "source/cft-llm/cft_llm/benchmark/suite_v2_1.py"
      - "source/cft-llm/docs/v2_0_vs_v2_1_delta.json"
      - "artifacts/evals/cloud-eval-v2-182-runs.tar.gz"
    description: "In `source/cft-llm/cft_llm/verify/requirements.py`, the CFG builder (lines 228, 251) rightly omits any loop back-edge for `repeat 1` (`trip == 1`), yet loop-liveness propagation (line 364: `int(decoded[lo]['d']['imm']) >= 1`) and `check_cfta_requirements` (`require_scratch_in_loop`, lines 408-414) accept `trip == 1`, allowing a 1-trip straight-line wrapper `repeat 1 ... endrep` to mark `repeat` live and satisfy `require_scratch_in_loop=True` with zero iteration. Second, lines 301, 327-328, and 349-353 collapse all scratch accesses into a single un-killed `SCRATCH_TOK = -1`: whenever any live `ldl`/`ldx` executes, every preceding `stl` to an unrelated, never-read slot (e.g., `recip_seed r7, r0; stl r7, 7` before `stl r3, 0; ldl r4, 0`) is marked live, propagating false liveness into arbitrary dead opcodes feeding `r7` (mechanically verified via synthetic probe). Exhaustive disassembly scan across all 1,633 passing `.cfta` completions in the 220 archived runs confirms 0/1,633 completions contain unread `stl` slots (zero empirical impact from `SCRATCH_TOK` aliasing) and 1/1,633 passing `v2.1` completion (`train_multiseed/qwen3-4b__combined__grpo-v2__seed101/eval_v2` on `v2_cfta_explore_compensated_loop`) passed `v2.1` using a 1-trip `repeat 1` block (`; Repeat once to accumulate r0, r1, r2`). Enforcing `imm >= 2` flips only that 1 Phase 3 row (`75 -> 76/5,702` cloud `v2.1` flips) with zero effect on any Phase 1 5-seed group, scaling ratio, or frontier baseline."
    recommended_fix: "Change `int(decoded[lo]['d']['imm']) >= 1` to `>= 2` at `cft_llm/verify/requirements.py` line 364 (and guard `loop_ranges` by `reachable[lo] and trip >= 2` in `require_scratch_in_loop` at line 408), and track direct immediate scratch slots `stl`/`ldl` per slot index when no indirect `stx`/`ldx` is reachable."

  - finding_id: "F-02"
    severity: "MINOR"
    category: "claim_alignment"
    title: "Standalone repo chart script `plot_cloud_v2.py` (`docs/assets/*.png`) retains three pre-Round-3 labels (`+8.6 pp`, unqualified `3.5x` pass@5 text, and double-rounded `0.426` reward)"
    status: "OPEN"
    evidence_paths:
      - "source/cft-llm/cft_llm/eval/plot_cloud_v2.py"
      - "source/cft-llm/docs/assets/scaling_and_quantization.png"
      - "source/cft-llm/docs/assets/train_multiseed_replication.png"
      - "source/cft-llm/README.md"
    description: "While StoryDocs `v1.2` (`docs/cft-llm.pdf`) and `README.md` prose/tables were updated in Round 2 `F-06` and Round 3 `F-01`/`F-11b`, `source/cft-llm/cft_llm/eval/plot_cloud_v2.py` still renders three superseded strings into `docs/assets/`: (1) line 364 hardcodes `'(+8.6 pp vs 8B base)'` instead of `+8.7 pp` (`212/450 - 173/450 = +8.67 pp`); (2) line 376 hardcodes `'(beats 14B base 72.2% at 3.5x smaller!)'` without the `66 vs 65` (`p = 1.0`) family-stratified parity qualification; and (3) lines 558-598 read 4-dp rounded `overall_mean_reward.mean` (`0.4265`) from `docs/cloud_v2_results.json`, labeling `1.7B combined (GRPO v2)` as `0.426 (-0.002)` in `train_multiseed_replication.png` right above `README.md` line 130's single-rounded `0.427 (-0.001)` table entry."
    recommended_fix: "Sync `cft_llm/eval/plot_cloud_v2.py` lines 364, 376, and 558-598 (reading `unrounded_group_means` from `docs/stats_summary.json` when present) and regenerate `docs/assets/scaling_and_quantization.png` and `docs/assets/train_multiseed_replication.png`."

  - finding_id: "F-03"
    severity: "MINOR"
    category: "documentation"
    title: "Residual `'strictly compute-matched'` docstring in `sft.py`, Python `3.12+` vs `>=3.11` metadata mismatch, and `v1.0.0` literal in `AUDIT_TEMPLATE.md` H1"
    status: "OPEN"
    evidence_paths:
      - "source/cft-llm/cft_llm/train/sft.py"
      - "source/cft-llm/pyproject.toml"
      - "REPRODUCE.md"
      - "audits/AUDIT_TEMPLATE.md"
    description: "Three minor documentation/metadata inconsistencies remain: (1) `source/cft-llm/cft_llm/train/sft.py` lines 3-6 still state that comparisons across arms `'remain strictly compute-matched'`, whereas `README.md` line 30 and `docs/cft-llm.pdf` corrected arm matching to example-count-matched (`cfta-only` SFT traces are `+42.1%` longer in chars); (2) `REPRODUCE.md` line 17, `audits/AUDITOR_INSTRUCTIONS.md` line 24, and `source/cft-llm/README.md` line 182 specify `Python 3.12+`, while `source/cft-llm/pyproject.toml` line 10 declares `requires-python = '>=3.11'` (and the entire offline suite passed cleanly on Python `3.11.2`); and (3) `audits/AUDIT_TEMPLATE.md` line 203 hardcodes `('v1.0.0')` in the H1 report heading for a `v1.0.3` crate."
    recommended_fix: "Update `sft.py`'s module docstring to `'example-count-matched'`, align Python version notes to `'Python 3.11+ (reference lockfile built on 3.12)'`, and update the `AUDIT_TEMPLATE.md` H1 version string."

  - finding_id: "F-04"
    severity: "MINOR"
    category: "reproducibility"
    title: "Container `BASH_ENV` subshell sensitivity on relative `bash validate.sh` invocations and cross-FreeType PNG pixel antialiasing differences"
    status: "ACKNOWLEDGED_LIMITATION"
    evidence_paths:
      - "REPRODUCE.md"
      - "validate.sh"
      - "source/cft-llm/scripts/make_plots.sh"
      - "environment/requirements-ml-lock.txt"
    description: "In container environments where `BASH_ENV` points to a shell startup script that changes working directory on non-interactive `bash` subshells, running `bash validate.sh` with a relative script path fails before `validate.sh` loads (`env -u BASH_ENV bash validate.sh` or `bash \"$PWD/validate.sh\"` succeeds cleanly). Additionally, while `scripts/make_plots.sh` resets `matplotlib.rcdefaults()` and unsets `MATPLOTLIBRC`, regenerating PNGs under `matplotlib 3.10.1` (Debian Bookworm FreeType) vs `matplotlib 3.11.2` (`environment/requirements-ml-lock.txt`, Ubuntu 24.04) produces expected minor glyph-edge antialiasing differences (MAD 2.77-6.62 across identical dimensions on 6/7 charts; 1-pixel `bbox_inches='tight'` height delta `1840 vs 1839` on `multiseed_v2_scoreboard.png`)."
    recommended_fix: "Optionally add `env -u BASH_ENV` or `./validate.sh` guidance and a FreeType/Matplotlib version note for byte-exact PNG hashing in `REPRODUCE.md`."

  - finding_id: "F-05"
    severity: "MINOR"
    category: "leakage"
    title: "Family-dependent answer-level functional overlap on open-ended `.cftl` Goal and Explore tasks (transparently stratified in `v1.0.3`)"
    status: "ACKNOWLEDGED_LIMITATION"
    evidence_paths:
      - "source/cft-llm/docs/answer_overlap_audit.json"
      - "source/cft-llm/cft_llm/benchmark/audit_overlap.py"
      - "source/cft-llm/docs/stats_summary.json"
    description: "Although all 4,689 training traces have zero reference-hash or renamed-copy overlap with held-out benchmarks, open-ended task scorers accept at least one training program on 44/90 `v2.0` tasks (35/90 under `v2.1`), with structural template reuse concentrated in `.cftl` Goal (`110/283 = 38.9%` trained passes match a training program ignoring `system` name vs `22.4%` zero-shot). This boundary is thoroughly quantified in `docs/answer_overlap_audit.json` and stratified in `docs/stats_summary.json` and `docs/cft-llm.pdf` Table 4, where `4B combined STaR > Qwen3-8B` remains robust on both Spec-48 (`+11.3 pp`, `p = 0.005`, `0/2,383` `.cftl` Spec overlap) and Clean-46 (`+7.4 pp`, seed `p = 0.048`, task `p = 0.071`)."
    recommended_fix: "None required for `v1.0.3` archival; enforce template-family disjointness on Goal tasks in future `cft-lmbench` suites."

  - finding_id: "F-06"
    severity: "MINOR"
    category: "packaging"
    title: "Unresolved Hugging Face commit SHAs for ephemeral cloud open-weight scaling anchors and unarchived external Gemini harness / raw API tool-event streams"
    status: "ACKNOWLEDGED_LIMITATION"
    evidence_paths:
      - "artifacts/models/base_models.json"
      - "source/cft-llm/docs/frontier_results.json"
      - "source/cft-llm/docs/frontier_v2_results.json"
    description: "`artifacts/models/base_models.json` pins exact 40-hex HF snapshot commits for `Qwen3-1.7B` (`6262b50d...`) and `Qwen3-4B` (`64033659...`) while honestly recording `cached_snapshot_sha: null` for cloud-evaluated scaling baselines (`Qwen3-8B/14B/32B`, `Qwen4-35B-A3B`). Similarly, Gemini zero-shot tool-free execution (`tool_audit_disqualified: []`) and `v1` Gemini per-model average token counts (where `v1` `results.jsonl` rows omitted per-row token counts, unlike `v2`) rely on external harness summaries rather than bundled raw API event logs. Both boundaries are explicitly disclosed."
    recommended_fix: "None for archived `v1.0.3` runs; record `--revision` SHAs and raw API response metadata in future evaluations."

  - finding_id: "F-07"
    severity: "INFO"
    category: "correctness"
    title: "Falsification probes ruled out cap-truncation `<think>` scraping, summary-to-transcript drift, and `cftc` boilerplate across all 220 runs and 4,689 corpus traces"
    status: "FALSE_POSITIVE_RULED_OUT"
    evidence_paths:
      - "artifacts/evals/cloud-eval-v2-182-runs.tar.gz"
      - "artifacts/evals/local-and-frontier-evals.tar.gz"
      - "source/cft-llm/docs/results.json"
      - "source/cft-llm/data/deepseek_verified/cfta.jsonl.gz"
    description: "Exhaustively verified all 220 `summary.json` + `results.jsonl` pairs (17,940 completions): 0 pass-count or mean-reward mismatches; 0 cloud passes with `finish_reason == 'length'` or `gen_tokens > max_new_tokens`; 0 verdict/reward/failure-code diffs across 810 completions live-rescored through `cft-fp256` (including all 540 `qwen4-35b-a3b-bf16` pre-audit rows); 0 mismatches across all 20 canonical local 8k runs in `docs/results.json`; and 0 `cftc`-compiled headers across all 2,306 `.cfta` training traces."
    recommended_fix: "None (hypotheses falsified and ruled out)."

  - finding_id: "F-08"
    severity: "INFO"
    category: "statistics"
    title: "Independent `scipy.stats` re-implementation confirms `cft_llm/eval/stats.py` p-values and complete Round 1-3 audit remediation"
    status: "FALSE_POSITIVE_RULED_OUT"
    evidence_paths:
      - "source/cft-llm/cft_llm/eval/stats.py"
      - "source/cft-llm/docs/stats_summary.json"
      - "source/cft-llm/docs/cft-llm.pdf"
      - "audits/archive/round3-26ba9a0/REMEDIATION_RESPONSE.md"
    description: "Cross-checked `cft_llm/eval/stats.py` outputs against independent `scipy.stats.ttest_rel`, `scipy.stats.ttest_ind(..., equal_var=False)`, and `scipy.stats.binomtest`: maximum p-value discrepancy is `3.64e-7` (JSON 6-decimal rounding). Verified all prior Round 1 (`d333629`), Round 2 (`762aca7`), and Round 3 (`26ba9a0`) `CRITICAL`, `MAJOR`, and `MODERATE` findings remain closed without regression, and full-text extraction of the 34-page `v1.2` `docs/cft-llm.pdf` confirmed zero lingering pre-retraction figures."
    recommended_fix: "None."

disclosures:
  unverified_areas:
    - "GPU training and inference execution (`verify/run.sh --require-all` stage `ml-gpu`, Unsloth LoRA SFT/GRPO/STaR training, and H200 vLLM/llama.cpp generation) could not be re-executed in this CPU-only VM."
    - "The three external LoRA adapter tarballs (`local-lora-adapters-18.tar.gz`, `phase3-lora-adapters-4b-12.tar.gz`, `phase3-lora-adapters-1.7b-12.tar.gz`, 3.76 GB total) are omitted by design in the `audit` profile and were verified by SHA-256 manifest metadata rather than weight-tensor inspection."
    - "Live DeepSeek and Gemini frontier API endpoints were not re-queried; raw API tool-event streams and `v1` per-row Gemini token counts were not archived."
  potential_biases_or_conflicts: "Auditor belongs to the Google Gemini model family, which appears among the evaluated zero-shot frontier baselines (`gemini-4-neon-high`, `gemini-4-hydrogen-tiered-high`, `gemini-4-hydrogen-tiered-xhigh`, `gemini-3.5-flash-lite`) and served as a development co-author (`Gemini 4 Neon`) noted in `AGENTS.md` and `README.md`. All program verification and statistical checks in this audit were executed mechanically via deterministic Python scripts, `scipy.stats`, and pinned `cft-fp256`."
  confidence: "HIGH"
---

# Adversarial Audit Report: `cft-llm` RO-Crate (`v1.0.3`)

## 1. Executive Summary & Overall Verdict

**Overall Verdict: `PASS_WITH_CAVEATS`** | **Reproducibility Verdict: `REPRODUCED_OFFLINE`** | **Confidence: `HIGH`**

An independent, read-only adversarial audit of the `cft-llm` `v1.0.3-audit` RO-Crate 1.2 research object (`payload_manifest_sha256 = aba1c5796c8f11aeb5317e2db256d9ceeecf95a834bc9a484e0781eca9801df1`, `core_experiment_sha256 = b6ebdb19745158ed85fb077ed730f4769b02ca0d4ae9c7445636b7a36110bd06`, `cft-llm` commit `f209caddc71c42ec5a83cd6dff4370534ef61463`, pinned `cft-fp256` commit `6196267e59ca32a8128d7285ab7ff6b220fb3726`) confirms that **all ten core scientific, statistical, and engineering claims (`C-01` through `C-10`) hold under independent mechanical recomputation**, with **zero `CRITICAL` and zero `MAJOR` findings**. Every offline verification gate—two-tier cryptographic manifest sealing, 100% offline RO-Crate 1.2 SHACL validation (`roc-validator`), 72/72 `pytest` unit and remediation tests, all 4 nonce-verified planted-fault negative controls, `benchmark_v1` (30-task) and `benchmark_v2` (90-task) reference/anti-leakage freezes, `benchmark_v2.1` non-degeneracy checks, byte-for-byte `v2_matched` training split reconstruction, raw transcript re-aggregation across all 220 archived runs (`17,940` completions), independent `scipy.stats` hypothesis-test cross-checks, and 810-row live `cft-fp256` completion rescoring—succeeded cleanly while leaving the unpacked crate 100% unmodified.

Across three prior external audit rounds (`round1-d333629`, `round2-762aca7`, `round3-26ba9a0`), the package has matured into an unusually rigorous, self-auditing empirical artifact. Notably, the rebuilt 34-page StoryDocs `v1.2` monograph (`source/cft-llm/docs/cft-llm.pdf`, `sha256 = a5abf1e6eb343ee1875288882b94451c857a4e29b225abcbd729d17bb8600170`) cleanly incorporates the Round 3 answer-level overlap stratification (`docs/answer_overlap_audit.json`), task-level paired/Wilcoxon/Bonferroni-4/bootstrap bounds (`docs/stats_summary.json`), and hardened `benchmark_v2.1` sensitivity figures (`75/5,702` cloud flips), with zero lingering pre-retraction claims in full-text extraction.

Adversarial code and transcript probing surfaced **one new `MODERATE` static-analyzer precision finding (`F-01`)** and **two `MINOR` code/documentation alignment findings (`F-02`, `F-03`)**, none of which alter any headline result:
- **`F-01` (`MODERATE`, `cft_llm/verify/requirements.py`):** In `benchmark_v2.1`'s static `.cfta` live-opcode analyzer, (a) 1-trip `repeat 1 ... endrep` blocks (which have no CFG back-edge) are marked as live loops (`imm >= 1` at line 364) and satisfy `require_scratch_in_loop`, and (b) all scratch memory slots collapse into a single un-killed `SCRATCH_TOK`, allowing an unread `stl` slot before any live `ldl` to propagate false liveness into arbitrary dead opcode chains. Exhaustive disassembly across all `1,633` passing `.cfta` completions proves **`0/1,633`** completions trigger `SCRATCH_TOK` unread-slot aliasing and **`1/1,633`** Phase 3 completion (`train_multiseed/qwen3-4b__combined__grpo-v2__seed101/eval_v2` on `v2_cfta_explore_compensated_loop`) passed `v2.1` via a 1-trip `repeat 1` block (`75 -> 76/5,702` cloud `v2.1` flips if tightened to `imm >= 2`; `0` changes to any Phase 1 5-seed group, scaling ratio, or frontier baseline).
- **`F-02` & `F-03` (`MINOR`):** The standalone repo PNG chart generator `cft_llm/eval/plot_cloud_v2.py` retains three pre-Round-3 annotations (`+8.6 pp`, unqualified `3.5x` `pass@5` text, and 4-dp->3-dp double-rounded `0.426` reward) that were already updated in `README.md` and `docs/cft-llm.pdf`; `cft_llm/train/sft.py` retains a stale `"strictly compute-matched"` docstring alongside minor `Python 3.12+` vs `requires-python = ">=3.11"` wording drift.

## 2. Audit Scope, Environment & Methodology

- **Auditor Identity & Harness:** Google `Gemini` (`model_id: google-gemini`, `provider: Google`), running inside the Gemini App Linux Sandbox VM (`x86_64`, Debian Bookworm, 2 vCPU, Python `3.11.2`, `mpmath 1.3.0`, `sympy 1.13.3`, `numpy 2.1.3`, `scipy 1.15.2`, `matplotlib 3.10.1`, `pypdf 7.2.0`, `pyyaml 6.0`, `jsonschema 4.23.0`, plus `pytest` and `roc-validator` installed into an external `/tmp` target directory).
- **Execution Capabilities:** Full local shell execution (`had_shell_access: true`), no CUDA GPU (`had_gpu_access: false`), network used solely to install `pytest` and `roc-validator` into `/tmp` (`validate.sh` / `roc-validator` executed offline against the vendored SHA-256-pinned RO-Crate 1.2 JSON-LD context).
- **Audited Artifact & Cryptographic Pins:**
  - **Input archive:** 4-part split `cft-llm-v1.0.3-audit-part[1-4]of4.zip` verified against `README.txt` SHA-256 digests (`01c015cf...`, `b570a396...`, `26b4af9a...`, `5baec426...`), reassembled to `cft-llm-v1.0.3-audit.zip` (`128,845,493` bytes, SHA-256 `57e428489131f3c650d1544e729a8adee9ac387c4b25b192644e1fdd4c16c6e4`).
  - **Crate profile & version:** `audit` profile, `crate_version = 1.0.3` (`3,348` payload files, `3,351` sealed crate files).
  - **`audited_payload_sha256`:** `aba1c5796c8f11aeb5317e2db256d9ceeecf95a834bc9a484e0781eca9801df1`
  - **`audited_core_sha256`:** `b6ebdb19745158ed85fb077ed730f4769b02ca0d4ae9c7445636b7a36110bd06`
  - **`crate_manifest_sha256`:** `2d44478c3e10579c6ab5cf731c55f40162adfa927fe3cd4e3ad8096cc57b3b05`
  - **`cft_llm_commit`:** `f209caddc71c42ec5a83cd6dff4370534ef61463`
  - **`cft_fp256_commit`:** `6196267e59ca32a8128d7285ab7ff6b220fb3726`
  - **`paper_sha256` (`source/cft-llm/docs/cft-llm.pdf`):** `a5abf1e6eb343ee1875288882b94451c857a4e29b225abcbd729d17bb8600170`
- **Read-Only Discipline:** All verification outputs, unpacked evaluation tarballs, rebuilt datasets, regenerated plots, and intermediate scripts were written strictly outside the unpacked RO-Crate (`PYTHONDONTWRITEBYTECODE=1`, `python3 -B`, `GIT_OPTIONAL_LOCKS=0`), and `validate.sh` confirmed identical `crate_manifest_sha256` before and after the entire audit.

## 3. Mechanical Verification & Independent Recomputation

| Check ID | Executed Command / Probe | Status | Observed Result |
|---|---|---|---|
| `MC-01-MANIFEST` | `bash "$CRATE/validate.sh"` (pre- & post-audit) | `PASS` (`rc=0`) | `scanned_text_files=2383` (0 leaks); `3,348` payload files & `3,351` crate files verified with 0 mismatches; offline `roc-validator` (`ro-crate-1.2`, vendored context `27a661f6...0d41`) `passed_required=true`, `passed_recommended=true`, `0` dangling `@id` refs across 91 JSON-LD nodes. |
| `MC-02-VERIFY-GATE` | `STATEROOT="$W/verify-runs" bash "$CRATE/source/cft-llm/verify/run.sh" --budget quick` | `PASS` (`rc=0`) | `6/6` stages passed (`authority` 1s, `unit` 139s with `72 passed` in pytest, `controls`, `controls-spec`, `controls-leak`, `controls-crate`), each verified by `CFT_PY_OK 3.11.2` and per-run `CONTROL_VERIFIED` nonce tokens. |
| `MC-03-BENCHMARK-FREEZE` | `freeze --check`, `freeze_v2 --check --recompute-corpus-hashes`, `suite_v2_1 --check` | `PASS` (`rc=0`) | `v1` 30 tasks (`sha256=a9e055b379a50eb2`) and `v2` 90 tasks (`sha=170838177d1e`) pass 100% of reference oracles with 0 corpus hash collisions across 4,689 training traces; `suite_v2_1 --check` confirms `90/90` refs pass, `0` shortcut hits, `0` unexpected cross-ref hits. |
| `MC-04-DATASET-REBUILD` | `python3 -B -m cft_llm.data.build_datasets ... --seed 2026 --out-dir "$W/v2_matched"` | `PASS` (`rc=0`) | Rebuilt `1,800` SFT + `300` GRPO splits per arm; all 6 SHA-256 digests (`be27f779...`, `6fec86ec...`, `abf58b88...`, `e8010410...`, `e79ca16a...`, `86ca3eb4...`) matched `data/v2_matched/dataset_manifest.json` byte-for-byte. |
| `MC-05-RAW-RESCORE-AGGREGATE` | `cloud_helper aggregate`, `eval.stats`, `aggregate_frontier --check`, `scipy.stats` cross-check, & 810-row live `cft-fp256` rescoring | `PASS` (`rc=0`) | `182` cloud runs (`16,380` rows) + `38` local/frontier runs (`1,560` rows) = `17,940` rows matched `summary.json` with `0` discrepancies; `cloud_v2_results.json` (56 groups) and `stats_summary.json` matched committed JSONs identically; `scipy.stats` agreed to `<= 3.64e-7`; 810 live-rescored completions (including all 540 `Qwen4` pre-audit rows) had `0` diffs. |
| `MC-06-GPU-PROBE` | `STATEROOT="$W/verify-runs-gpu" bash "$CRATE/source/cft-llm/verify/run.sh" --require-all` | `SKIPPED_NO_GPU` | All `8/8` CPU stages (`authority`, `unit`, 4 controls, `benchmark`, `benchmark-v2`) passed; `ml-gpu` reported `SKIP` and `--require-all` exited `rc=1` as designed. |

Additional standalone checks executed during this audit:
1. **Figure regeneration (`ASSETS_DIR="$W/plots" bash source/cft-llm/scripts/make_plots.sh`):** Regenerated all 7 PNG figures from committed JSONs (`rc=0`). Pixel-level comparison against `source/cft-llm/docs/assets/*.png` confirmed identical dimensions on 6/7 charts (`1839` vs `1840` px height on `multiseed_v2_scoreboard.png`) and minor FreeType glyph-antialiasing differences (`MAD 2.77–6.62`) expected between `matplotlib 3.10.1` and the lockfile's `matplotlib 3.11.2`, while code inspection of `plot_cloud_v2.py` surfaced 3 stale text annotations (`F-02`).
2. **Full-text PDF verification (`pypdf`, 34 pages, 87,927 characters):** Verified every headline figure, p-value, and Round 1–3 audit disclosure across `source/cft-llm/docs/cft-llm.pdf` (`v1.2`), confirming `0` stale pre-retraction numbers.
3. **Bytecode scan of all `1,633` passing `.cfta` completions:** Assembled and decoded every passing `.cfta` program across all 220 runs via `auth.asm.assemble_image` and `auth.asm.decode` to quantify the exact empirical blast radius of `F-01`.

## 4. Claim-by-Claim Falsification Review

- **`C-01` (Pinned `cft-fp256` Sole Authority & Negative Controls) — `SUPPORTED`:** `source/cft-fp256` is at exact commit `6196267e59ca32a8128d7285ab7ff6b220fb3726` (`cft_golden.lang.version.VERSION == (1, 4)`), verified clean via `read_git_status_porcelain()` (`GIT_OPTIONAL_LOCKS=0`, `-c core.fileMode=false`). Direct inspection of `cft_llm/verify/cftl.py`, `cfta.py`, `encoding.py`, and `scoring.py` confirms `cft-llm` never reimplements parsing, compilation, assembly, or floating-point execution. All 4 negative-control stages in `verify/run.sh` (`controls`, `controls-spec`, `controls-leak`, `controls-crate`) catch exact Python refusal codes (`authority-commit-drift`, `oracle-mismatch`, `data-leakage-detected` on both `.cftl` `canonical_hash` and `.cfta` `structure_hash`, and `crate-manifest-mismatch`) and emit per-run cryptographic nonces.
- **`C-02` (Reference-Hash Non-Leakage, Answer-Overlap Disclosure & Split Reproducibility) — `SUPPORTED`:** `freeze_v2 --check --recompute-corpus-hashes` re-verified all `2,383` `.cftl` and `2,306` `.cfta` training traces (`4,689` total) through `cft-fp256` with `0` collisions against `heldout_hashes.json` (`209` hashes) and `benchmark_v2_manifest.json` (`90` tasks), and `docs/answer_overlap_audit.json` confirms `0` renamed copies across all 45 `.cftl` benchmark references and 77 `cft-fp256/programs/*.cftl` files. Scanning `cfta.jsonl.gz` confirmed `0` `cftc`-compiled boilerplate headers. All 6 `v2_matched` SHA-256 hashes reproduced byte-for-byte. Answer-level functional overlap (`44/90` `v2.0` tasks, `35/90` `v2.1` tasks) is transparently disclosed and stratified.
- **`C-03` (`benchmark_v2` Effective Parameter Scaling `~2.1–2.9x`) — `SUPPORTED`:** Re-aggregation and `stats.py` + `scipy.stats` verification confirm `4B combined STaR` (`212/450 = 47.11 +/- 4.81%`, `pass@5 = 70.0%`, `63/90`) outperforms zero-shot `Qwen3-8B` (`173/450 = 38.44 +/- 2.98%`, `pass@5 = 55.6%`, `50/90`) by `+8.67 pp` (`+8.7 pp`): seed-level paired `t = 5.6001` (`p = 0.004992`), task-level (`n=90`) paired `t = 2.7837` (`p = 0.006563`, Bonferroni-4 across all four `4B combined` checkpoints `p = 0.026252`), Wilcoxon `p = 0.010858`, task bootstrap 95% CI `[+2.67, +14.89 pp]`, and `pass@5` exact McNemar `p = 0.010622` (`18` vs `5` discordant tasks). The lead persists on `Spec` (`48` tasks, `+11.25 pp`, `p = 0.005`) and `Clean` (`46` tasks, `+7.4 pp`, seed `p = 0.048`, task `p = 0.071`, `2.55x` effective scaling). `4B combined GRPO v2` reaches `66/90` (`73.3%`) `pass@5` vs `Qwen3-14B`'s `65/90` (`72.2%`, exact McNemar `p = 1.0`), with the family breakdown (`39 vs 39/48` on Spec, `2 vs 7/12` on `.cfta` Goal, `25 vs 19/30` on `.cftl` Goal + Explore) explicitly qualified.
- **`C-04` (`4B combined` Post-SFT Pairwise Bounds & KL-Anchored Diversity) — `SUPPORTED`:** Across all 6 pairs among `STaR` (`47.1%`), `GRPO v1` (`45.3%`), `SFT` (`44.0%`), and `GRPO v2` (`42.4%`) at `8k`, `scipy.stats.ttest_rel` confirms minimum unadjusted `p = 0.061083` (`STaR` vs `GRPO v2`) and `0.073354` (`GRPO v1` vs `GRPO v2`), with Holm-Bonferroni `p >= 0.366498` (`any_unadjusted_p_lt_0_05 = false`). Directionally, unanchored `beta=0.0` `GRPO v1` narrows `pass@5` (`71.1% -> 65.6%`) whereas SFT-KL `beta=0.04` `GRPO v2` (with multi-factor hyperparameter differences explicitly disclosed) preserves `73.3%` `pass@5` and achieves `47.0 +/- 4.6%` (`pass@3 = 72.2%`, `explore pass@3 = 94.4%`) across 3 seeds at `16k`.
- **`C-05` (Asymmetric Cross-Abstraction Transfer & `combined` Synergy) — `SUPPORTED`:** Recomputed 5-seed `8k` language splits match every figure: `.cftl-only` collapses `.cfta` to `0.0%` across all three `1.7B` stages and `1.8–3.6%` at `4B`; `4B cfta-only GRPO v1` achieves `33.3%` `.cfta` (`#1` among trained arms) while retaining `44.0%` `.cftl` (`-4.9 pp` vs `4B base` `48.9%`); `1.7B cfta-only` sits at `12.4–15.1%` below `1.7B base` (`16.9%`); and `50/50 combined` resolves catastrophic forgetting at both scales.
- **`C-06` (`8k -> 16k` Thinking-Cap Contrast: `Qwen3-4B base` vs `Qwen4-35B-A3B BF16`) — `SUPPORTED`:** On matched seeds `42–44`, `Qwen3-4B base` scores `96/270` (`35.56%`) at `8k` vs `89/270` (`32.96%`) at `16k` (exact McNemar `p = 0.381693`, `27` vs `20` discordant pairs) despite cutting `unclosed-think` timeouts from `15.0` to `3.33` per seed. On matched `seed 42`, zero-shot `Qwen4-35B-A3B BF16` rises from `44/90` (`48.89%`) to `58/90` (`64.44%`, exact McNemar `p = 0.009355`, `6` vs `20` discordant pairs, timeouts `41 -> 27`).
- **`C-07` (Phase 3 3-Seed Training Replication & Confound Disclosures) — `SUPPORTED`:** All 6 paired `4B` training runs (`seeds 101, 202, 303` across `combined SFT -> GRPO v2` and `cftl-only SFT -> GRPO v1`) gained partial-credit verifier reward (`6/6` positive deltas, mean `+0.0397`, pooled paired `t = 3.8456`, `p = 0.012055`), while binary pass rate split `2/6` up, `2/6` tied, `2/6` down (`p = 0.566981`). Historical `max_seq_length = 6144` SFT truncation and single-eval-seed variance are clearly disclosed across `README.md`, `LEDGER.md`, `docs/cft-llm.pdf`, and `environment/training_recipes.json`, and `scripts/run_cloud_replication.sh` defaults to `SFT_MAX_SEQ_LENGTH=8192` with `--historical-6144` for exact historical replay.
- **`C-08` (Audited `Qwen4-35B-A3B BF16` Parity & Cap-Hit Guard) — `SUPPORTED`:** Live rescoring of all `540` `results.raw_before_audit.jsonl` rows through `score_completion_with_cap` reproduced the exact `55` pass flips (`77` refusal rows) in the sanitized archive: `50.4 +/- 3.2%` at `8k` (vs `51.1%` local 4-bit `UD-Q4_K_XL`) and `58/90 = 64.4%` at `16k` (`27 .cftl / 31 .cfta`, vs `56/90 = 62.2%` local Q4). `runner_vllm.py` enforces `skip_special_tokens=False` and `score_completion_with_cap`, locked by `tests/test_eval_vllm_cap.py`.
- **`C-09` (Frontier Zero-Shot Scoring, Attested Tool-Free Execution & Dual Token Reporting) — `SUPPORTED`:** All `7` external/frontier models on `v1` and `v2` pass `aggregate_frontier --check` (`frontier_v2_exact_match = true`, `frontier_v1_scores_exact_match = true`). All 8 Gemini `summary.json` files record `tool_audit_disqualified: []`; all `360` Gemini `v2` rows store exact token counts reproducing the strict `<= 8,192` cutoffs (`37/90`, `57/90`, `18/90`, `44/90`) and average/max token counts verbatim; and the unarchived status of raw API tool-event streams, external Gemini harness code, and `v1` per-row Gemini token counts is explicitly stated.
- **`C-10` (Transparent Limitation Disclosures & Zero Stale Pre-Retraction Claims) — `SUPPORTED`:** Full-text audit of `docs/cft-llm.pdf` (`v1.2`), `README.md`, `LEDGER.md`, and `ROADMAP.md` confirmed zero stale pre-retraction claims (`+9.8/+11.1 pp` quantization loss, `$74.01` billing, `zero-leakage`, `p > 0.25`, `p = 0.72`, `31.3%`, or `50.2%`). Historical `micro`-family reward fall-through is documented and remediated for future runs via 32 mechanical idiom verifiers in `cft_llm/train/rewards.py`.

## 5. Detailed Findings

### `F-01` (`MODERATE` | `correctness` | `OPEN`) — Static `.cfta` live-opcode analyzer accepts 1-trip `repeat 1` non-loops and aliases unread scratch slots via un-killed `SCRATCH_TOK`
- **Location:** `source/cft-llm/cft_llm/verify/requirements.py` (lines 228–255, 301, 327–328, 349–368, 404–420)
- **Technical Evidence:**
  1. **`repeat 1` vacuous loop liveness:** In Round 3 (`F-05`), `analyze_cfta_live_opcodes` was upgraded to build an exact instruction-level CFG where `repeat 1` rightly omits a back-edge (`if trip >= 2 and lo + 1 < n: outs.append(lo + 1)`, line 251). However, the post-pass marking enclosing `repeat`/`endrep` instructions live (lines 363–367) checks `if reachable[lo] and int(decoded[lo]["d"]["imm"]) >= 1:`, and `check_cfta_requirements` (`require_scratch_in_loop`, lines 408–414) iterates over `loop_ranges` without requiring `trip >= 2`. Consequently, wrapping straight-line instructions inside `repeat 1 ... endrep` marks `"repeat"` as a live opcode and satisfies `require_scratch_in_loop=True` without performing any loop iteration.
  2. **Coarse `SCRATCH_TOK` unread-slot aliasing:** All scratch loads (`ldl`, `ldx`) add a single synthetic token `SCRATCH_TOK = -1` to `uses` (lines 349–350), and no instruction ever kills `SCRATCH_TOK`. At every preceding `stl` or `stx` (lines 327–328), `k_is_live = (SCRATCH_TOK in out_set) or bool(writes_regs[k] & out_set)` evaluates `True` even if `stl` writes to a constant immediate slot (e.g., `stl r7, 7`) that is never read by any `ldl` (when no indirect `ldx` exists). That dead store then marks its source register `r7` live, making arbitrary dead opcode chains feeding `r7` falsely live. We verified both bypasses mechanically with a 10-instruction probe (`recip_seed r7, r0; stl r7, 7; repeat 1; add r3, r0, r1; stl r3, 0; ldl r4, 0; endrep; deposit r4; halt`), which assembled cleanly and returned `live_ops = ['add', 'deposit', 'endrep', 'ldl', 'recip_seed', 'repeat', 'stl']` and `check_cfta_requirements(...) == (True, None, None)`.
  3. **Empirical Impact Across Archived Transcripts:** Scanning all `1,633` passing `.cfta` completions across all `182` cloud runs and `38` local/frontier runs via `auth.asm.assemble_image` + `auth.asm.decode` confirmed:
     - **`0 / 1,633`** passing `.cfta` completions write to an unread `stl` immediate slot (zero empirical impact from `SCRATCH_TOK` aliasing).
     - **`3 / 1,633`** passing `.cfta` completions contain `repeat 1`: `qwen3-1.7b__base__base__seed46` on `v2_cfta_explore_multi_deposit_2d` (which does not require `repeat`), `qwen3-4b__cfta-only__grpo__seed45` on `v2_cfta_explore_compensated_loop` (which already failed `v2.1` due to missing live `augadd`), and **`1` `v2.1`-passing completion**: `cloud_runs/train_multiseed/qwen3-4b__combined__grpo-v2__seed101/eval_v2` on `v2_cfta_explore_compensated_loop`, which unrolled two `augadd`/`augerr` steps inside `repeat 1` (`; Repeat once to accumulate r0, r1, r2`) and passed `v2.1`. Tightening `imm >= 1` to `imm >= 2` would flip only this single Phase 3 row (`75 -> 76/5,702` cloud `v2.1` flips; Phase 3 `4B combined GRPO v2` `v2.1` pass rate `47.0% -> 46.7%`), with **zero changes** to any Phase 1 5-seed checkpoint, effective scaling ratio, or frontier baseline.
- **Recommended Fix:** Change `int(decoded[lo]["d"]["imm"]) >= 1` to `>= 2` at `requirements.py` line 364, filter `loop_ranges` by `reachable[lo] and int(decoded[lo]["d"]["imm"]) >= 2` in `require_scratch_in_loop` (line 408), and when a program contains no reachable `stx`/`ldx`, track per-slot scratch tokens `-(100 + imm)` (with `stl` killing its exact slot when unpredicated) instead of a single global `SCRATCH_TOK`.

### `F-02` (`MINOR` | `claim_alignment` | `OPEN`) — Repo raster chart script `plot_cloud_v2.py` retains three pre-Round-3 labels (`+8.6 pp`, unqualified `3.5x` `pass@5` text, and double-rounded `0.426` reward)
- **Location:** `source/cft-llm/cft_llm/eval/plot_cloud_v2.py` (lines 364, 376, 558–598) and `source/cft-llm/docs/assets/{scaling_and_quantization,train_multiseed_replication}.png`
- **Technical Evidence:** StoryDocs `v1.2` (`docs/cft-llm.pdf`) uses its own external vector figure pipeline and matches all Round 2/3 text updates, as do `README.md`'s prose and Markdown tables. However, the repo's standalone raster PNG script `plot_cloud_v2.py` still emits: (1) `"(+8.6 pp vs 8B base)"` at line 364 (vs `+8.7 pp` from `212/450 - 173/450 = +8.67 pp` in `README.md` line 84); (2) `"(beats 14B base 72.2% at 3.5x smaller!)"` at line 376 (vs the qualified `66/90` vs `65/90`, `p = 1.0` parity framing in `README.md` line 84); and (3) `0.426 (-0.002)` on `1.7B combined (GRPO v2)` in `train_multiseed_replication.png` (from 4-dp `0.4265` in `cloud_v2_results.json`), immediately above `README.md` line 130's single-rounded `0.427 (-0.001)` table cell.
- **Recommended Fix:** Update lines 364 and 376 in `cft_llm/eval/plot_cloud_v2.py`, use `unrounded_group_means` from `docs/stats_summary.json` for 3-decimal reward bar labels, and re-run `scripts/make_plots.sh`.

### `F-03` (`MINOR` | `documentation` | `OPEN`) — Stale `"strictly compute-matched"` docstring in `sft.py`, Python `3.12+` vs `>=3.11` version note drift, and `v1.0.0` literal in `AUDIT_TEMPLATE.md`
- **Location:** `source/cft-llm/cft_llm/train/sft.py` (lines 3–6), `source/cft-llm/pyproject.toml` (line 10), `REPRODUCE.md` (line 17), `audits/AUDIT_TEMPLATE.md` (line 203)
- **Technical Evidence:** `sft.py`'s module docstring still describes the trained arms as `"strictly compute-matched"` (corrected everywhere else to example-count-matched); `REPRODUCE.md`, `AUDITOR_INSTRUCTIONS.md`, and `README.md` state `Python 3.12+` while `pyproject.toml` specifies `requires-python = ">=3.11"` (verified working end-to-end on Python `3.11.2`); and `AUDIT_TEMPLATE.md` line 203 retains `v1.0.0` in its H1 heading.
- **Recommended Fix:** Align `sft.py`'s docstring, clarify `Python 3.11+` compatibility (with `3.12` used for the reference lockfile), and update `AUDIT_TEMPLATE.md`'s H1 heading.

### `F-04` (`MINOR` | `reproducibility` | `ACKNOWLEDGED_LIMITATION`) — Host `BASH_ENV` sensitivity on relative `bash validate.sh` calls and cross-FreeType PNG antialiasing differences
- **Location:** `REPRODUCE.md` (lines 30, 44, 92), `validate.sh`, `source/cft-llm/scripts/make_plots.sh`
- **Technical Evidence:** In container shells where `BASH_ENV` changes CWD on non-interactive `bash` startup, `bash validate.sh` fails to locate the relative script unless run via `env -u BASH_ENV bash validate.sh` or an absolute/dot-qualified path after `cd`. Separately, `make_plots.sh` reproduces all 7 charts cleanly, with minor glyph-edge antialiasing differences across different OS Matplotlib/FreeType versions (`3.10.1` vs `3.11.2`).
- **Recommended Fix:** Optional note in `REPRODUCE.md`.

### `F-05` (`MINOR` | `leakage` | `ACKNOWLEDGED_LIMITATION`) — Answer-level functional overlap on `.cftl` Goal and Explore tasks
- **Location:** `source/cft-llm/docs/answer_overlap_audit.json`, `source/cft-llm/docs/stats_summary.json`
- **Technical Evidence:** Verified `0` reference-hash or renamed-copy leakage across all 4,689 training examples, alongside transparent quantification and clean-vs-overlapped stratification (`Clean 46` vs `Overlapped 44`) showing the `4B combined STaR > Qwen3-8B` scaling result holds on `Spec 48` (`+11.3 pp`, `p = 0.005`) and `Clean 46` (`+7.4 pp`, `~2.55x`).
- **Recommended Fix:** None for `v1.0.3`.

### `F-06` (`MINOR` | `packaging` | `ACKNOWLEDGED_LIMITATION`) — Unpinned HF snapshot SHAs for ephemeral cloud scaling baselines and unarchived external Gemini harness / raw API tool streams
- **Location:** `artifacts/models/base_models.json`, `source/cft-llm/docs/frontier_results.json`, `source/cft-llm/docs/frontier_v2_results.json`
- **Technical Evidence:** Both primary trained bases (`Qwen3-1.7B`, `Qwen3-4B`) carry exact 40-hex HF snapshot commits in `base_models.json`, while cloud-only scaling anchors and external Gemini API event streams / `v1` per-row token counts carry explicit provenance boundary disclosures.
- **Recommended Fix:** None for archived historical runs.

### `F-07` & `F-08` (`INFO` | `FALSE_POSITIVE_RULED_OUT`) — Negative falsification results across all 17,940 completions and statistical tests
- **Technical Evidence:** Exhaustive checks across all 220 runs confirmed `0` summary-to-transcript mismatches, `0` cap-truncated `<think>` passes, `0` live verifier diffs across 810 rescored completions, `0` `cftc` headers in `cfta.jsonl.gz`, `<= 3.64e-7` p-value agreement with `scipy.stats`, and complete closure of all prior Round 1–3 blocking findings.

## 6. Reproducibility & Packaging Assessment

The `cft-llm` `v1.0.3` RO-Crate 1.2 package exemplifies high-assurance computational reproducibility:
1. **Two-Tier Cryptographic Sealing & Cross-Profile Binding:** Separating `payload_manifest.json` (`payload_manifest_sha256` and profile-invariant `core_experiment_sha256`) from `crate_manifest.json` cleanly solves the multi-auditor attestation paradox, allowing independent audit reports to be sealed into both the 123 MB `audit` crate and the 3.8 GB `full` crate without invalidating prior payload pins while refusing any 1-byte experimental drift (`controls-crate` verified).
2. **True Offline Validation:** Vendoring the SHA-256-pinned RO-Crate 1.2 JSON-LD context (`cft_llm/rocrate/ro_crate_1_2_context.jsonld`, `sha256 = 27a661f6...0d41`) allows `roc-validator` SHACL checks to execute 100% offline with zero required or non-exempt recommended issues and zero dangling JSON-LD `@id` edges across all 91 `@graph` entities.
3. **Self-Contained Offline CPU Pipeline:** Bundling clean detached git snapshots of both `source/cft-llm` (`f209cad...`) and pinned sibling authority `source/cft-fp256` (`6196267e...`), the deduplicated 4,689-trace verified corpus, all 220 evaluation transcripts (`17,940` completions), training/orchestration logs, `verify-run-receipt` (`9/9` passing stages at commit `f209cad...`), deduplicated `environment/requirements-ml-lock.txt`, and `environment/training_recipes.json` (`18/18` populated local training records + Phase 3 recipes) enables an independent researcher to verify every dataset hash, verdict, table, and p-value offline on CPU in minutes.
4. **GPU Retraining & Adapter Lineage:** All 42 trained LoRA adapters are bound by SHA-256 and byte size in `artifacts/models/SHA256SUMS.txt` and `payload_manifest.json`, and primary base model HF snapshot SHAs are pinned in `artifacts/models/base_models.json`.

## 7. Unverified Areas, Limitations & Conflict Disclosures

- **Unverified Areas (Hardware & Profile Boundaries):**
  1. **CUDA GPU Execution (`SKIPPED_NO_GPU`):** Because this audit ran on a CPU-only sandbox VM, `verify/run.sh`'s `ml-gpu` Triton/bf16 probe, Unsloth SFT/GRPO/STaR training loops, and vLLM/llama.cpp GPU inference could not be re-executed dynamically; training and inference code paths (`sft.py`, `grpo.py`, `star.py`, `runner.py`, `runner_vllm.py`, `scripts/run_cloud_replication.sh`) were audited statically alongside archived training logs and raw transcripts.
  2. **External LoRA Adapter Tarballs (`audit` Profile):** The three LoRA weight archives (`3.76 GB` total) are linked as external Web Data Entities in the `audit` profile; their SHA-256 digests (`ce2c6d0b...`, `64e0d84d...`, `47bfe9aa...`) are cryptographically bound inside `core_experiment_sha256`, but `.safetensors` weights were not locally unpacked.
  3. **External API Streams:** Live DeepSeek and Gemini API endpoints were not re-called; raw Gemini API tool-event streams and `v1` per-row Gemini token counts were not archived in the crate.
- **Model-Family Conflict Disclosure (Protocol Rule 6):** This audit was performed by Google **Gemini**, which shares a model family with four evaluated zero-shot frontier baselines (`gemini-4-neon-high`, `gemini-4-hydrogen-tiered-high`, `gemini-4-hydrogen-tiered-xhigh`, `gemini-3.5-flash-lite`) and with `Gemini 4 Neon`, disclosed in `AGENTS.md` and `README.md` as a development co-author on `cft-llm`. To prevent any model-family bias, every claim verification in this report was anchored strictly to deterministic Python execution, pinned `cft-fp256` bytecode/oracle checks, and `scipy.stats` recomputations.

## 8. Publication Readiness Recommendation

**Recommendation: GO FOR ARCHIVAL PUBLICATION (`PASS_WITH_CAVEATS` — Ready for Zenodo / OSF / GitHub Release archival).**

- **Mandatory Blockers Before Publication:** **None (`0` `CRITICAL`, `0` `MAJOR`).** All core experimental, statistical, anti-leakage, and manuscript alignment claims (`C-01`–`C-10`) are mechanically verified and reproducibly sealed.
- **Optional Polish Items (Non-Blocking; suitable for an optional `v1.0.4` maintenance point-release or post-publication note):**
  1. Tighten `cft_llm/verify/requirements.py` (`F-01`) to require `repeat` trip count `>= 2` for loop liveness / `require_scratch_in_loop` and per-slot direct `stl`/`ldl` tracking when no indirect `stx`/`ldx` is present.
  2. Sync the three text/rounding annotations in `cft_llm/eval/plot_cloud_v2.py` (`F-02`) with `README.md` and StoryDocs `v1.2`, and regenerate `docs/assets/scaling_and_quantization.png` and `docs/assets/train_multiseed_replication.png`.
  3. Update `cft_llm/train/sft.py`'s docstring (`"example-count-matched"`), `REPRODUCE.md` Python `3.11+` compatibility note, and `audits/AUDIT_TEMPLATE.md`'s H1 version string (`F-03`).
