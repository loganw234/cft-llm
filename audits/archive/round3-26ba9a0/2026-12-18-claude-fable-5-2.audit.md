---
schema_version: "1.0.0"
audit_id: "2026-12-18-claude-fable-5-2-01"
audit_date: "2026-12-18"

auditor:
  model_name: "Claude Fable 5.2"
  model_id: "claude-fable-5-2"
  provider: "Anthropic"
  reasoning_effort: "max"
  harness: "Claude Code (remote cloud session)"
  operator: null
  execution_capabilities:
    had_shell_access: true
    had_gpu_access: false
    had_network_access: true
    crate_profile_audited: "audit"

target:
  crate_name: "cft-llm"
  crate_version: "1.0.2"
  audited_payload_sha256: "4f8b24ea2593fcc772428a6f16a28eb4ae55748d42088a5bd38d440482fb4311"
  audited_core_sha256: "82b7df24ac8173f38079da32639d04bcd13c67e5eff186882a520ef2e71b7a55"
  cft_llm_commit: "26ba9a0a8c987f2351b736c20e45a6f74da12ddb"
  cft_fp256_commit: "6196267e59ca32a8128d7285ab7ff6b220fb3726"
  paper_sha256: "4f42b0e248d390610030394b9b9b21891fbd31bf110ebc9a1089d940320e1244"

overall_verdict: "PASS_WITH_CAVEATS"
reproducibility_verdict: "REPRODUCED_OFFLINE"

dimension_ratings:
  authority_and_verifier_integrity: "PASS_WITH_CAVEATS"
  data_hygiene_and_anti_leakage: "PASS_WITH_CAVEATS"
  experimental_design_and_statistics: "PASS_WITH_CAVEATS"
  raw_transcript_to_summary_consistency: "PASS"
  paper_and_readme_claim_alignment: "PASS_WITH_CAVEATS"
  training_and_eval_code_correctness: "PASS_WITH_CAVEATS"
  reproducibility_and_packaging: "PASS_WITH_CAVEATS"
  honest_framework_compliance: "PASS_WITH_CAVEATS"

mechanical_checks:
  - check_id: "MC-01-MANIFEST"
    command: "unshare -n bash validate.sh"
    status: "PASS"
    exit_code: 0
    observed_summary: >-
      Exit 0 with networking disabled (and again with it enabled). Payload manifest 3,341 files and crate manifest
      3,344 files verified; roc-validator 0.14.0 RO-Crate 1.2 REQUIRED and RECOMMENDED checks pass against the vendored
      JSON-LD context. An independent sha256 pass over every file agrees with both manifests, and the two git work trees
      match their HEAD blobs (git fsck clean). This result is for the crate as delivered, before this report was added.
  - check_id: "MC-02-VERIFY-GATE"
    command: "STATEROOT=\"$W/verify-runs\" bash source/cft-llm/verify/run.sh --budget quick"
    status: "PASS"
    exit_code: 0
    observed_summary: >-
      Exit 0, 6 of 6 quick-budget stages OK (authority, unit with 65 tests passed, controls, controls-spec,
      controls-leak, controls-crate); same result under unshare -n. With the interpreter replaced by /bin/true,
      /bin/false, echo or cat the gate exits 2, so round-2 F-07 is fixed. STATEROOT was outside the crate.
  - check_id: "MC-03-BENCHMARK-FREEZE"
    command: "PYTHONPATH=source/cft-llm python3 -B -m cft_llm.benchmark.freeze --check && PYTHONPATH=source/cft-llm python3 -B -m cft_llm.benchmark.freeze_v2 --check --recompute-corpus-hashes"
    status: "PASS"
    exit_code: 0
    observed_summary: >-
      freeze --check OK (30 tasks, manifest sha a9e055b379a50eb2). freeze_v2 --check --recompute-corpus-hashes OK
      (n_tasks=90, sha 170838177d1e); recomputed canonical and structure hashes of all 4,689 packaged training traces
      (2,383 .cftl + 2,306 .cfta) show 0 collisions with the held-out registries.
  - check_id: "MC-04-DATASET-REBUILD"
    command: "python -m cft_llm.data.build_datasets --cftl-pools source/cft-llm/data/deepseek_verified/cftl.jsonl.gz --cfta-pools source/cft-llm/data/deepseek_verified/cfta.jsonl.gz --n-sft 1800 --n-grpo 300 --max-sft-assistant-chars 24000 --seed 2026 --out-dir $W/v2_matched"
    status: "PASS"
    exit_code: 0
    observed_summary: >-
      All 6 arm split SHA-256 values equal source/cft-llm/data/v2_matched/dataset_manifest.json (output directory
      outside the crate). SFT/GRPO prompt overlap is 4, 35 and 9 of 300 as the crate discloses. Row ids are not unique
      in the corpus or the SFT splits (finding F-13).
  - check_id: "MC-05-RAW-RESCORE-AGGREGATE"
    command: "Independent recomputation of docs/cloud_v2_results.json, docs/results.json, docs/frontier_v2_results.json from artifacts/evals/*.tar.gz"
    status: "PASS"
    exit_code: 0
    observed_summary: >-
      Auditor harness re-scored every archived row, failures included, from its raw completion with the pinned
      authority: 17,940 audited verdicts (cloud 16,380 rows / 5,702 passes, frontier 840 / 659, local v1 720 / 211)
      reproduce with 0 mismatches in pass flag, reward, failure code or canonical hash. Under benchmark_v2.1: 5,630
      cloud passes, 72 pass-to-fail, 0 fail-to-pass. cloud_helper aggregate and eval.stats outputs are byte-identical to
      docs/cloud_v2_results.json and docs/stats_summary.json; 3,879 numeric leaves per aggregate file agree within
      1e-4; docs/results.json regenerates byte-identically. Largest numerical discrepancy against the paper: 0.001 in
      three 3-decimal reward values (double rounding).
  - check_id: "MC-06-GPU-PROBE"
    command: "bash source/cft-llm/verify/run.sh --require-all"
    status: "SKIPPED_NO_GPU"
    exit_code: null
    observed_summary: >-
      Not run: the audit container has 4 vCPUs and no GPU. No training run, vLLM inference or CUDA probe was
      re-executed; every model-generated transcript is taken from the archive as given.
  - check_id: "MC-07-FIGURE-REGEN"
    command: "ASSETS_DIR=\"$W/plots\" bash source/cft-llm/scripts/make_plots.sh"
    status: "PASS"
    exit_code: 0
    observed_summary: >-
      Run with the audit virtual environment (matplotlib 3.11.2, numpy 2.5.5, pillow 13.0.0, the versions in the lock
      file): all 7 regenerated PNG figures are byte-identical to source/cft-llm/docs/assets (round-2 F-09 fixed).
  - check_id: "MC-08-TAMPER-DETECTION"
    command: "On a scratch copy of the crate: change 1 byte of source/cft-llm/docs/stats_summary.json, or add an unlisted file; then unshare -n bash validate.sh"
    status: "PASS"
    exit_code: 2
    observed_summary: >-
      The pristine copy exits 0. One changed byte exits 2 with crate-manifest-mismatch; an extra unlisted file exits 2
      with crate-untracked-file. Detection of modified and unlisted files works (exit 2 is the expected refusal).
  - check_id: "MC-09-GIT-INDEX-EXEMPTION"
    command: "On a scratch copy: create a file artifacts/evals/.git/index with arbitrary content; then unshare -n bash validate.sh"
    status: "FAIL"
    exit_code: 0
    observed_summary: >-
      Exit 0: the planted file is neither hashed nor reported, because the volatile-file exemption matches any path
      ending in /.git/index instead of the two real index files. The same content under the name index2 is refused
      (finding F-08).
  - check_id: "MC-10-AUTHORITY-DIRTY-TREE"
    command: "On a scratch copy: add one uncommitted line to the authority's softfloat module; run load_authority() and python -m cft_llm.env_check --authority-only"
    status: "FAIL"
    exit_code: 0
    observed_summary: >-
      Both accept the modified authority and report the pinned commit: the pin compares git rev-parse HEAD and the
      language VERSION only, so an uncommitted edit is not noticed at load time (finding F-07). The crate-level
      validate.sh does catch such an edit through the payload manifest.
  - check_id: "MC-11-TRAINING-ANSWER-PROBE"
    command: "Auditor script: score every packaged training program with the frozen score_fn of every oracle-checked benchmark task of its language (77,138 scorings after the scorer's own contract pre-filter), plus a stratified 5,184-scoring probe of Goal and Explore tasks"
    status: "FAIL"
    exit_code: 0
    observed_summary: >-
      Property tested: no packaged training program is accepted as-is by a benchmark task. It does not hold. 0 of 24
      .cftl Spec tasks are affected (exhaustive), but 15 of 36 oracle-checked .cfta tasks accept at least one training
      program under benchmark_v2 (191 task-program pairs; 12 tasks and 124 pairs under v2.1); 11 of 12 .cftl Goal tasks
      accept 11-51% of 126 sampled training goal programs (451 of 1,512 pairs; 9 tasks and 298 pairs under v2.1); and
      all 18 Explore tasks accept all 40 sampled training explore programs of their language under v2.0 (15 tasks and
      96 of 720 pairs under v2.1). 0 scorer exceptions. See finding F-01.
  - check_id: "MC-12-EXTRA-TEST-LANES"
    command: "Auditor script: add 240 in-domain test lanes over the 60 oracle-checked tasks (a lane is kept only if the benchmark's own reference solution passes it; none had to be dropped) and re-score with score_cfta_spec / score_cftl_spec every archived completion that passed the published vector, plus the 191 as-is training programs"
    status: "FAIL"
    exit_code: 0
    observed_summary: >-
      Property tested: every archived pass on an oracle-checked task still passes on further in-domain inputs. 4,497
      distinct task/completion pairs from the cloud, frontier and local archives were re-scored; 3 fail, all cloud (2 on
      v2_shared_spec_cubic_map_cfta, 1 on v2_cfta_spec_chebyshev_t5_fp64; all three also pass v2.1). 58 of 60 tasks show
      no flip, and no group moves by more than one pass in 450. Hand-written wrong programs do pass both suite versions
      on three tasks (finding F-02).
  - check_id: "MC-13-V21-DEAD-CODE-PROBE"
    command: "Auditor script: hand-built .cfta programs with the required opcode present only as dead code (straight-line, inside a repeat body, under an all-true setact mask) scored with build_benchmark_v2_1()"
    status: "FAIL"
    exit_code: 0
    observed_summary: >-
      Straight-line dead code and the round-2 setact/actall preamble are rejected (requirement-missing-live-op), but a
      dead fma inside a repeat 1 body or under an all-true setact mask passes v2.1 on shared_spec_horner4_cfta, and the
      repeat form passes two Explore tasks. An exact per-instruction liveness re-analysis of all 1,054 archived v2.1
      passes (886 cloud, 168 frontier) on the 33 .cfta tasks that carry a live-opcode requirement found 0 that rely on
      it (finding F-05).
  - check_id: "MC-14-STATS-RECOMPUTE"
    command: "Auditor script: recompute every p-value cited in the paper and README from the re-scored rows with scipy 1.18.1 (paired t, Welch, exact sign-flip, Holm, exact McNemar) and add task-level tests"
    status: "PASS"
    exit_code: 0
    observed_summary: >-
      All cited values reproduce (0.00499, 0.0106, 0.0227, 0.1153, 1.0, 0.0610 with Holm 0.366, 0.3817, 0.009355,
      0.1663, 0.01206, 0.567) except the STaR-vs-14B reward p-value, cited as 0.72 and recomputed as 0.761 (paired t)
      or 0.714 (Welch). Several headline p-values are not produced by any packaged script (finding F-03).
  - check_id: "MC-15-ADAPTER-CHECKSUMS"
    command: "sha256sum -c against the adapter lines of artifacts/models/SHA256SUMS.txt"
    status: "SKIPPED_NO_ADAPTERS"
    exit_code: null
    observed_summary: >-
      The audit profile ships no LoRA adapters, so adapter digests cannot be compared with files. The paper line of the
      same file is stale (finding F-09).
  - check_id: "MC-16-SECRET-SCAN"
    command: "Auditor script: scan all crate files and the unpacked evaluation archives for 11 credential patterns (API keys, tokens, private keys, URLs with embedded credentials)"
    status: "PASS"
    exit_code: 0
    observed_summary: >-
      No credential-shaped string in 3,346 crate files or 561 unpacked evaluation files. A separate scan found local
      user-profile paths in a few documentation and fixture files (finding F-14).

claim_verifications:
  - claim_id: "C-01"
    claim_summary: "Pinned cft-fp256 authority (6196267e, lang v1.4) is the sole verifier with working planted-fault negative controls."
    status: "SUPPORTED"
    verification_method: "MECHANICAL_RECOMPUTATION"
    evidence_paths:
      - "source/cft-llm/cft_llm/authority.py"
      - "source/cft-llm/verify/run.sh"
      - "source/cft-llm/cft_llm/verify/scoring.py"
      - "artifacts/verification/verify-run-receipt"
    notes: >-
      The packaged authority checkout is at 6196267e with lang VERSION 1.4, its tree matches HEAD, and every one of my
      17,940 re-scored verdicts went through it and matched the archive. The quick gate passes 6/6 stages including the
      four planted-fault controls, and refuses an inert interpreter with exit 2. Caveat: the pin is a commit-and-version
      check, so an uncommitted edit to the authority is accepted at load time (F-07); the crate manifest covers that gap
      for the packaged copy.
  - claim_id: "C-02"
    claim_summary: "Zero canonical/structural leakage across all 4,689 training traces against v1 (209 hashes) and v2 (90 tasks), and byte-exact v2_matched split reproducibility."
    status: "PARTIALLY_SUPPORTED"
    verification_method: "MECHANICAL_RECOMPUTATION"
    evidence_paths:
      - "source/cft-llm/cft_llm/benchmark/freeze_v2.py"
      - "source/cft-llm/cft_llm/benchmark/heldout_hashes.json"
      - "source/cft-llm/cft_llm/benchmark/benchmark_v2_manifest.json"
      - "source/cft-llm/data/deepseek_verified/cftl.jsonl.gz"
      - "source/cft-llm/data/deepseek_verified/cfta.jsonl.gz"
      - "source/cft-llm/data/v2_matched/dataset_manifest.json"
      - "source/cft-fp256/python/cft_golden/lang/graph.py"
    notes: >-
      Supported as a statement about hashes: 0 canonical or structure-hash collisions, all 6 split digests rebuild
      exactly, and a name-insensitive comparison I added found no renamed copy of any of 124 held-out .cftl programs.
      Not supported as a statement about leakage in the ordinary sense: the .cftl canonical hash changes when a single
      identifier is renamed and .cftl has no structure hash; 8 benchmark reference solutions have training programs with
      the same equations, format, rounding and integrator (different constants); and for at least 44 of the 90 tasks
      (36 under v2.1) a packaged training program is accepted by the benchmark scorer as-is (F-01).
  - claim_id: "C-03"
    claim_summary: "5-seed benchmark_v2 headline scaling (~2.1-2.9x pass@1): 4B combined STaR (212/450 = 47.1+/-4.8%, pass@5 70.0%) beats zero-shot Qwen3-8B (173/450 = 38.4+/-3.0%, pass@5 55.6%) by +8.7 pp; 4B combined GRPO v2 reaches 73.3% pass@5 matching Qwen3-14B (72.2%)."
    status: "SUPPORTED"
    verification_method: "MECHANICAL_RECOMPUTATION"
    evidence_paths:
      - "artifacts/evals/cloud-eval-v2-182-runs.tar.gz"
      - "source/cft-llm/docs/cloud_v2_results.json"
      - "source/cft-llm/docs/cloud_v2_1_results.json"
      - "source/cft-llm/docs/stats_summary.json"
      - "source/cft-llm/docs/cft-llm.pdf"
    notes: >-
      Every figure reproduces from raw transcripts (212/450, 173/450, ladder 16.9/33.8/38.4/52.0/61.6%, pass@5 70.0 vs
      55.6 and 73.3 vs 72.2, paired t 0.00499, McNemar 0.0106 and 1.0). The +8.7 pp gap also holds with the 90 tasks as
      the unit of analysis (p = 0.0066, bootstrap 95% CI +2.7 to +14.7 pp), under v2.1 (+8.9 pp), with my extra test
      lanes, on the 48 Spec tasks alone (+11.3 pp, seed-paired p = 0.005) and on the 46 tasks that have no as-is
      training answer (+7.4 pp, seed-paired p = 0.048, task-level p = 0.071, about 2.55x). Two caveats. STaR is the best
      of four 4B checkpoints on this benchmark, and the other three are not individually significant against 8B at task
      level. The pass@5 parity with 14B (66 vs 65 tasks) is exact on Spec (39 vs 39 of 48) and is otherwise the sum of a
      deficit on .cfta Goal (2 vs 7 of 12) and a surplus on .cftl Goal and Explore (25 vs 19 of 30), the two families
      whose scorers accept training-set programs as-is. See F-01 and F-03.
  - claim_id: "C-04"
    claim_summary: "At 8k cap, no pairwise pass@1 difference among 4B combined post-SFT methods (STaR/GRPO-v1/SFT/GRPO-v2) reaches p < 0.05 (min unadjusted paired t p = 0.061, Holm-adjusted p >= 0.366); directionally, unanchored beta=0.0 narrows pass@5 while SFT-KL beta=0.04 preserves 73.3% pass@5 and posts largest 16k lift (47.0+/-4.6%)."
    status: "SUPPORTED"
    verification_method: "MECHANICAL_RECOMPUTATION"
    evidence_paths:
      - "source/cft-llm/docs/stats_summary.json"
      - "source/cft-llm/cft_llm/eval/stats.py"
      - "source/cft-llm/docs/cloud_v2_results.json"
      - "source/cft-llm/docs/training_runs.json"
    notes: >-
      Minimum pairwise p = 0.0610, Holm 0.366; pass@5 values 70.0 (STaR), 65.6 (GRPO v1), 71.1 (SFT) and 73.3 (GRPO v2)
      and the 16k figures reproduce (GRPO v2 16k lift +5.19 pp, paired t 0.1663). The paper itself says GRPO v2 varied
      learning rate, step count, prompt stratification and the conciseness bonus alongside KL, so the beta comparison
      is directional only; the training logs agree with that description.
  - claim_id: "C-05"
    claim_summary: "Asymmetric cross-abstraction transfer & combined synergy: .cftl-only collapses .cfta (0.0-3.6%); 4B .cfta-only hits #1 .cfta among trained arms (33.3%) with partial .cftl retention (44.0% vs 48.9% 4B base); 50/50 combined resolves forgetting at both scales."
    status: "SUPPORTED"
    verification_method: "MECHANICAL_RECOMPUTATION"
    evidence_paths:
      - "source/cft-llm/docs/cloud_v2_results.json"
      - "artifacts/evals/cloud-eval-v2-182-runs.tar.gz"
    notes: >-
      Per-language rates reproduce exactly (.cftl-only arms score 0.0-3.6% on .cfta; 4B cfta-only GRPO 75/225 = 33.3%
      on .cfta and 99/225 = 44.0% on .cftl against 110/225 = 48.9% for the base). The asymmetry survives restriction to
      Spec tasks (4B cftl-only SFT: .cftl 89.2%, .cfta 4.2%; 4B cfta-only GRPO: .cftl 73.3% vs base 74.2%, .cfta 33.3%
      vs base 14.2%). Two details worth stating in the paper: 8 of the 11 .cftl passes that the 4B cfta-only GRPO arm
      loses against its base are .cftl Goal tasks (13.3% to 0%), and at 1.7B the cfta-only arms lose far more .cftl
      (31.6% to 17-20%), so partial retention is a 4B result.
  - claim_id: "C-06"
    claim_summary: "Doubling thinking cap to 16k yields zero lift for Qwen3-4B base on matched seeds 42-44 (96/270 = 35.6% -> 89/270 = 33.0%, McNemar p = 0.382, despite cutting timeouts 15.0 -> 3.33/seed), demonstrating a Qwen3-4B capability ceiling (contrasting with zero-shot Qwen4-35B-A3B BF16, which lifts 44/90 -> 58/90, p = 0.0094)."
    status: "SUPPORTED"
    verification_method: "MECHANICAL_RECOMPUTATION"
    evidence_paths:
      - "artifacts/evals/cloud-eval-v2-182-runs.tar.gz"
      - "source/cft-llm/docs/stats_summary.json"
    notes: >-
      96/270 -> 89/270 (McNemar 0.3817), 44 -> 58 of 90 (0.009355) and the unclosed-think counts (16, 16, 13 at 8k; 4,
      2, 4 at 16k) reproduce. Wording caveats: a non-significant -2.6 pp change on 270 rows shows no detectable lift,
      which is weaker than demonstrating a ceiling; and only 4.6% of the seed-matched 8k/16k completion pairs are
      byte-identical, so seed matching pairs tasks rather than sampled trajectories.
  - claim_id: "C-07"
    claim_summary: "Phase 3 3-seed training replication shows 6/6 monotonic 4B verifier-reward gain (pooled p=0.012) while binary pass rate splits 2/6 up / 2/6 tied / 2/6 down; max_seq=6144 truncation and 1-eval-seed confound are honestly disclosed."
    status: "SUPPORTED"
    verification_method: "MECHANICAL_RECOMPUTATION"
    evidence_paths:
      - "artifacts/evals/cloud-eval-v2-182-runs.tar.gz"
      - "source/cft-llm/docs/stats_summary.json"
      - "source/cft-llm/docs/cft-llm.pdf"
    notes: >-
      Phase 3 means, standard deviations and per-seed directions reproduce; pooled reward p = 0.01206 and pass p =
      0.567. The 24 archived Phase 3 training summaries all record max_seq_length 6144, and each of the 12 GRPO runs
      records the same-seed SFT adapter as its starting point. One SFT run (4B combined, seed 101) is stamped with an
      earlier commit (642bf86) than the other 23 (f720b11). The truncation percentages (23.2 / 14.9 / 7.3%) need the
      tokenizer and were not recomputed.
  - claim_id: "C-08"
    claim_summary: "Audited Qwen4-35B-A3B BF16 matches local 4-bit UD-Q4_K_XL at 8k (50.4+/-3.2% vs 51.1%) and sits +2.2 pp at 16k (64.4% vs 62.2%); prior +9.8/+11.1 pp retraction is cleanly propagated with runner_vllm cap-hit regression guard."
    status: "SUPPORTED"
    verification_method: "MECHANICAL_RECOMPUTATION"
    evidence_paths:
      - "artifacts/evals/cloud-eval-v2-182-runs.tar.gz"
      - "artifacts/evals/local-and-frontier-evals.tar.gz"
      - "source/cft-llm/cft_llm/eval/cloud_helper.py"
      - "source/cft-llm/docs/LEDGER.md"
    notes: >-
      The pre-audit rows give 274/450 and the audited rows 227/450 (50.4%) at 8k, and 66 -> 58 of 90 at 16k. The raw
      completion text is identical in all 540 rows; all 55 withdrawn passes are cap-hit rows now coded unclosed-think,
      and no row below the cap changed. No cap-hit row passes anywhere in the archive (5,253 cap hits). No stale
      +9.8/+11.1 pp statement remains outside retraction context in the paper or README. One of the 227 audited passes
      is a false positive of a weak test vector (F-02), which would make it 226/450 = 50.2%.
  - claim_id: "C-09"
    claim_summary: "Frontier zero-shot baselines (360 Gemini v2 transcripts, DeepSeek, local Qwen4) were scored fairly with attested zero disallowed tool calls (tool_audit_disqualified: [] in summaries; raw API tool-event streams not archived) and both strict <=8,192-token and native/max-cap scores reported."
    status: "PARTIALLY_SUPPORTED"
    verification_method: "PARTIAL_SPOT_CHECK"
    evidence_paths:
      - "artifacts/evals/local-and-frontier-evals.tar.gz"
      - "source/cft-llm/docs/frontier_v2_results.json"
      - "source/cft-llm/docs/frontier_results.json"
      - "source/cft-llm/docs/frontier_v2_1_results.json"
    notes: >-
      Scores are supported: all 840 frontier rows re-score identically (v1 163/210, v2 496/630), the strict and native
      counts in the JSON match my recount, and no frontier pass fails my extra lanes. The tool-use statement is an
      attestation that cannot be checked from the crate, as the claim itself says. The v1 Gemini token statistics
      cannot be recomputed (v1 rows carry no token counts) and are stated inconsistently (12,927 in the ledger, 13,358
      in README and JSON); frontier_results.json and frontier_v2_results.json have no packaged generator (F-12).
  - claim_id: "C-10"
    claim_summary: "Known v1 limitations (micro-family reward bug, billing correction to $79.01, single-seed v1 noise) are transparently documented with zero stale pre-retraction claims in paper, README, or docs."
    status: "PARTIALLY_SUPPORTED"
    verification_method: "CODE_AND_ARTIFACT_INSPECTION"
    evidence_paths:
      - "source/cft-llm/docs/cft-llm.pdf"
      - "source/cft-llm/README.md"
      - "source/cft-llm/docs/LEDGER.md"
      - "environment/training_recipes.json"
      - "artifacts/models/SHA256SUMS.txt"
    notes: >-
      The limitations are documented and I found no stale retracted number in the paper text or README. Residual stale
      or inaccurate statements exist elsewhere in the package: training_recipes.json says Phase 3 used 6144 matching
      local SFT (local SFT used 8192) and has null per-run records (F-04); SHA256SUMS.txt still lists the superseded
      v1.0.0 paper digest (F-09); the paper's audit-trail text overstates what is bundled (F-10). The $79.01 billing
      figure cannot be verified from the crate.
  - claim_id: "C-11"
    claim_summary: "Round-2 remediation: every finding F-01..F-14 of the archived Claude Opus 5.5 audit is resolved in code, manuscript, docs and tests."
    status: "PARTIALLY_SUPPORTED"
    verification_method: "MECHANICAL_RECOMPUTATION"
    evidence_paths:
      - "audits/archive/round2-762aca7/REMEDIATION_RESPONSE.md"
      - "audits/archive/round2-762aca7/2026-12-18-claude-opus-5-5.audit.md"
      - "source/cft-llm/cft_llm/verify/requirements.py"
      - "source/cft-llm/cft_llm/rocrate/builder.py"
    notes: >-
      Verified fixed: F-01 (paper rebuilt; digest matches the manifest), F-03 (validation works with networking
      disabled), F-05 (my every-row re-score equals the published v2.1 passes and rewards), F-07 (inert interpreter
      refused), F-09 (figures byte-identical), F-10 (the two compensated-sum oracles use exact rational arithmetic).
      Not fully fixed: F-02, whose response says static liveness defeats dead-code padding, yet dead code inside a loop
      body still satisfies a requirement (F-05 here); and the commit that installed the PDF claims an automatic
      SHA256SUMS update that never fires (F-09 here).
  - claim_id: "C-12"
    claim_summary: "Under the hardened benchmark_v2.1 sensitivity suite 72 of 5,702 cloud passes flip (-1.26%) and every headline ranking and scaling conclusion holds."
    status: "SUPPORTED"
    verification_method: "MECHANICAL_RECOMPUTATION"
    evidence_paths:
      - "source/cft-llm/cft_llm/benchmark/suite_v2_1.py"
      - "source/cft-llm/cft_llm/benchmark/rescore_v2_1.py"
      - "source/cft-llm/docs/v2_0_vs_v2_1_delta.json"
      - "source/cft-llm/docs/cloud_v2_1_results.json"
    notes: >-
      Re-scoring all 16,380 rows (the packaged script re-scores recorded passes plus every row of the two hardened
      tasks) gives exactly 72 pass-to-fail and 0 fail-to-pass, and the v2.1 rates in the paper (46.4, 37.6, 31.3, 32.0,
      32.9, 50.4, 59.3%). Rankings also hold after removing the 3 further false positives found with extra test lanes.
      v2.1 is still not a tight suite: see F-02, F-05 and F-06.

findings:
  - finding_id: "F-01"
    severity: "MODERATE"
    category: "leakage"
    title: "Zero-leakage holds for hashes only: packaged training programs are accepted as-is by at least 44 of 90 benchmark tasks, and the paper does not say so"
    status: "OPEN"
    evidence_paths:
      - "source/cft-llm/docs/cft-llm.pdf"
      - "source/cft-llm/README.md"
      - "source/cft-llm/data/deepseek_verified/cftl.jsonl.gz"
      - "source/cft-llm/data/deepseek_verified/cfta.jsonl.gz"
      - "source/cft-llm/cft_llm/benchmark/suite.py"
      - "source/cft-llm/cft_llm/benchmark/suite_v2.py"
      - "source/cft-llm/cft_llm/benchmark/suite_v2_1.py"
      - "source/cft-llm/cft_llm/benchmark/freeze_v2.py"
      - "source/cft-fp256/python/cft_golden/lang/graph.py"
      - "artifacts/evals/cloud-eval-v2-182-runs.tar.gz"
      - "audits/archive/round1-d333629/REMEDIATION_RESPONSE.md"
    description: >-
      The paper calls the benchmarks zero-leakage and reports 0% hash collisions; that is true and I reproduced it. The
      gate compares hashes of reference solutions, though, and a task is passed by any program its scorer accepts.
      Scoring the packaged training corpus with the crate's own frozen scorers shows: (1) .cftl Spec, 24 tasks: no
      training program passes any task (exhaustive). (2) Oracle-checked .cfta tasks, 36: 15 accept at least one
      training program as-is under benchmark_v2 (191 pairs) and 12 under v2.1 (124 pairs); 67 programs on 11 tasks are
      true functional equivalents that also pass my extra test lanes, e.g. 18 Newton square-root programs for
      cfta_spec_newton_sqrt_fp64 and 13 three-term compensated-sum programs for v2_cfta_spec_twosum3_fp64, the task
      whose reference the paper describes as replaced with an unseen kernel. (3) .cftl Goal, 12 tasks: 11 accept 11-51%
      of 126 sampled training goal programs (9 tasks under v2.1), and every one of the 126 passes at least one
      benchmark Goal task. (4) Explore, 18 tasks: each of 40 sampled training explore programs per language passes
      every v2.0 Explore task of its language; v2.1 cuts this to 13.3% of pairs on 15 tasks. That is 44 of 90 tasks
      under the frozen v2.0 scorers and 36 under v2.1. How much trained checkpoints use the overlap differs by family.
      On .cftl Goal, 110 of their 283 passing answers (38.9%) equal a training program except for the system name and
      138 (48.8%) equal one after masking numeric literals, against 22.4% for zero-shot models; 88 of those copies are
      the textbook Lorenz-63 system with a tangent vector, in the layout of two training rows. The README discloses 50
      of 5,702 passes by exact graph hash, which understates this, and the paper discloses nothing. On .cfta the
      overlap is latent: 5 of 805 trained-model passes share a structure hash with a training program, no more often
      than zero-shot passes do (5 of 474); 4 of the 5, all on twosum3, assemble to the same program image as a training
      row. On Explore none of 899 trained-model passes is a copy. The .cftl canonical
      hash also changes when one identifier is renamed, so the gate and the Explore novelty check can be evaded by a
      rename; no renamed held-out program exists in the corpus. Effect on conclusions: the comparison with zero-shot 8B
      is robust. 4B STaR leads by 11.3 pp on the 48 Spec tasks (seed-paired p = 0.005), by 7.4 pp on the 46 tasks with
      no as-is training answer (p = 0.048; task-level p = 0.071) and by 10.0 pp on the other 44; specialized 1.7B
      checkpoints equal zero-shot 4B on the clean tasks (44.8 and 45.7 vs 45.2%). The statement that a trained 4B model
      matches zero-shot 14B on pass@5 needs a qualifier: 4B GRPO v2 and 14B each solve 39 of 48 Spec tasks, 14B leads 7
      to 2 on .cfta Goal, and GRPO v2 leads 25 to 19 on .cftl Goal and Explore, the families where training programs
      are accepted as-is. On the clean 46 tasks the count is 31 vs 36 (McNemar p = 0.125), on the other 44 it is 35 vs
      29. Two thirds of 4B STaR's gain over its own base (40 of 60 extra passes) is on the overlapped 44 tasks. The
      round-1 remediation added the README sentence; the rebuilt paper has no equivalent. Severity is MODERATE rather
      than MAJOR because no held-out program or prompt leaked, no published number is wrong and the headline comparison
      is robust; it is a disclosure and benchmark-design limitation, and the one I would most want addressed before
      publication.
    recommended_fix: >-
      State in the paper and README that zero-leakage means zero hash collisions with the held-out reference solutions,
      and report the answer-level overlap: which tasks accept training programs as-is and how many passing completions
      are structural copies. Add a per-family or clean/overlapped table next to the headline and qualify the 14B
      sentence in the abstract. For a future suite, add a name-insensitive .cftl structure hash to the gate and to the
      Explore novelty check, and reject at freeze time any task whose scorer accepts a training program.
  - finding_id: "F-02"
    severity: "MODERATE"
    category: "correctness"
    title: "Degenerate test vectors on three Spec tasks: an echo, an identity and a sign function pass, also under hardened v2.1"
    status: "OPEN"
    evidence_paths:
      - "source/cft-llm/cft_llm/benchmark/suite_v2.py"
      - "source/cft-llm/cft_llm/benchmark/suite_v2_1.py"
      - "source/cft-llm/cft_llm/verify/scoring.py"
      - "source/cft-llm/cft_llm/benchmark/reference_solutions_v2.py"
      - "artifacts/evals/cloud-eval-v2-182-runs.tar.gz"
      - "audits/archive/round1-d333629/2026-12-17-gpt-6.audit.md"
    description: >-
      v2_cfta_spec_chebyshev_t5_fp64 is tested at x = -1, -1/2, 0, 1/2, 1 only, and T5(x) = x at all five points. The
      two-instruction program deposit r0; halt therefore passes benchmark_v2, and an identity routed through one live
      fma passes v2.1. 90 unrelated training programs pass the task under v2.0 and 52 under v2.1; none of them computes
      T5 on any other input I tried. v2_shared_spec_cubic_map_cfta and its .cftl twin are tested from 1/4, 3/4 and
      -1/2, where twelve iterations have already converged to +1 or -1: copysign(1, x) inside repeat 12, and next x = x
      / sqrt(x * x) in .cftl, pass both suite versions. Smaller cases: the clamp vector accepts 4 and the smoothstep
      vector 1 non-equivalent training program. This is the defect class of round-1 F-01, which was fixed for the two
      compensated-sum tasks only. Measured effect on the archive, using 240 extra in-domain lanes that every reference
      solution passes: 3 of 5,702 cloud passes are false positives (a 1.7B combined GRPO v1 seed-43 Chebyshev answer
      whose four chained fma instructions reduce to x; a 4B combined SFT seed-45 cubic map with 13 iterations; a
      Qwen4-35B BF16 seed-45 cubic map that starts from 2x), and no frontier or local pass fails. Affected groups move
      by one pass each (143 to 142, 198 to 197, 227 to 226 of 450). Severity is MODERATE, not higher, because 58 of 60
      oracle-checked tasks show no flip and no ranking or test result changes; round 1 rated the same class CRITICAL
      when most accepted answers on one task were wrong and the reference itself was faulty. Extra lanes are evidence
      of adequacy for the other tasks, not proof.
    recommended_fix: >-
      Add non-degenerate lanes in the v2.1 wrapper as was done for sum3 and lin3: Chebyshev at +/-1/4, +/-3/4, 1/8 and
      7/8; cubic map from 1/1024, 1/256, 1/64 and -1/512 in both languages; one or two more clamp and smoothstep lanes.
      Republish the v2.1 delta, which should lose 3 further passes. Add a freeze-time check that rejects any task whose
      vector is satisfied by depositing an input register or by another task's reference.
  - finding_id: "F-03"
    severity: "MODERATE"
    category: "statistics"
    title: "Headline p-values are not produced by packaged code, rest on five seed pairs, and describe a checkpoint chosen on the test suite"
    status: "OPEN"
    evidence_paths:
      - "source/cft-llm/docs/stats_summary.json"
      - "source/cft-llm/cft_llm/eval/stats.py"
      - "source/cft-llm/docs/cft-llm.pdf"
      - "source/cft-llm/README.md"
    description: >-
      docs/stats_summary.json and cft_llm.eval.stats cover six pairwise 4B comparisons, five pass@5 McNemar pairs, the
      matched 8k/16k tests and Phase 3. The values that carry the abstract are not among them: STaR vs 8B paired t
      0.005 and pass@5 McNemar 0.011, the 1.7B cftl-only pass@5 0.023, GRPO v2 vs 14B 1.0, the 16k paired t 0.166 and
      the STaR vs 14B reward 0.72. I reproduced all but the last independently (0.72 is 0.761 by paired t and 0.714 by
      Welch), so this is a provenance gap rather than an error, but the paper says its exact statistical bounds are
      recomputed from stats_summary.json at build time. Method notes: (a) the paired t-test pairs five sampling seeds
      across two different models, which share no randomness; an exact sign-flip test on five pairs cannot go below
      0.0625. Using the 90 tasks as units gives the same conclusion for the headline (p = 0.0066, Wilcoxon 0.0096,
      bootstrap 95% CI +2.7 to +14.7 pp), so I recommend reporting that. (b) STaR is the highest of four 4B combined
      checkpoints on this suite; at task level the other three are not individually significant against 8B (GRPO v1
      +6.9 pp p = 0.065, SFT +5.6 pp p = 0.099, GRPO v2 +4.0 pp p = 0.23); STaR survives a Bonferroni factor of 4. (c)
      Matched-seed 8k/16k pairs share a seed, but only 4.6% of the completion pairs are byte-identical.
    recommended_fix: >-
      Generate every cited p-value in cft_llm.eval.stats and store it in stats_summary.json; add task-level paired tests
      and bootstrap intervals; say that STaR is the best of four checkpoints and give the range across all four; correct
      0.72.
  - finding_id: "F-04"
    severity: "MINOR"
    category: "reproducibility"
    title: "environment/training_recipes.json has null per-run records and one wrong statement"
    status: "OPEN"
    evidence_paths:
      - "environment/training_recipes.json"
      - "REPRODUCE.md"
      - "source/cft-llm/docs/training_runs.json"
      - "source/cft-llm/cft_llm/rocrate/builder.py"
    description: >-
      REPRODUCE.md sends readers to environment/training_recipes.json for per-run training hyper-parameters. All 18
      local_single_seed_runs entries there have dataset_sha256, hyperparams and train_metrics set to null: the builder
      reads those keys at the top level of each run, while docs/training_runs.json nests them under train_summary. The
      same file says the Phase 3 SFT runs used max_seq_length 6144 matching local SFT, but the local SFT summaries and
      the paper say 8192 locally. The correct values are in docs/training_runs.json and the training logs, which agree
      with the paper, so this is friction and one wrong sentence, not a hidden difference. The file's note on script
      defaults that differ from logged runs is accurate.
    recommended_fix: >-
      Read the per-run fields from train_summary in the builder so the records are populated, add a test that no record
      is null, and correct the 6144 sentence.
  - finding_id: "F-05"
    severity: "MINOR"
    category: "correctness"
    title: "v2.1 live-opcode requirement is still satisfied by dead code inside a loop body"
    status: "OPEN"
    evidence_paths:
      - "source/cft-llm/cft_llm/verify/requirements.py"
      - "source/cft-llm/cft_llm/benchmark/suite_v2_1.py"
      - "audits/archive/round2-762aca7/REMEDIATION_RESPONSE.md"
    description: >-
      The round-2 response says static backward liveness defeats dead-code padding and names identity padding such as
      fma x, 1, 0 as the remaining boundary. Straight-line dead code and the setact r0; actall preamble are now
      rejected, but a required opcode whose result is never used still counts as live when it sits inside a repeat body
      (repeat 1 is enough). On shared_spec_horner4_cfta an unfused mul/add Horner with a dead fma in repeat 1 passes
      v2.1; the same works on v2_cfta_explore_piecewise_clamp and v2_cfta_explore_compensated_loop. A dead fma placed
      after a setact whose mask is always true also passes; that variant is arguably inside the acknowledged boundary,
      since mask truth depends on data. An exact per-instruction liveness analysis of all 1,054 archived v2.1 passes
      (886 cloud, 168 frontier) on the 33 .cfta tasks that carry a live-opcode requirement found none that depends on
      either form, so no published number is affected.
    recommended_fix: >-
      Compute liveness per instruction with a fixed point over the loop back-edge instead of treating a whole loop body
      as live, and require a loop to execute more than once where the prompt asks for iteration. Or state this boundary
      next to the v2.1 result in the paper.
  - finding_id: "F-06"
    severity: "MINOR"
    category: "correctness"
    title: "Several prompt mandates are not enforced by v2.1 requirement maps"
    status: "OPEN"
    evidence_paths:
      - "source/cft-llm/cft_llm/benchmark/suite_v2_1.py"
      - "source/cft-llm/cft_llm/benchmark/suite.py"
      - "source/cft-llm/cft_llm/benchmark/suite_v2.py"
    description: >-
      No .cftl Spec task has a v2.1 requirement entry (the map covers the 12 Goal and 9 Explore .cftl tasks), so
      mandates in Spec prompts such as using fma or declaring a param are unchecked. For .cfta, 34 of 45 tasks have an
      entry (33 of them with a live-opcode requirement); loop mandates check that repeat is live but not its count, so
      repeat 1 satisfies a requirement written for
      a prompt that asks for 12 iterations. The oracle still fixes the computed function on Spec tasks, so the effect
      is on method compliance only. The paper's limitations section discloses unenforced Explore prompt requirements
      under v2.0; this finding records what v2.1 still leaves unchecked.
    recommended_fix: "Either enforce the mandates or reword the prompts so that only checked properties are stated as requirements, and list the unchecked mandates in the paper."
  - finding_id: "F-07"
    severity: "MINOR"
    category: "correctness"
    title: "Authority pin checks HEAD commit and language version only; a modified working tree is accepted"
    status: "OPEN"
    evidence_paths:
      - "source/cft-llm/cft_llm/authority.py"
      - "source/cft-llm/docs/cft-llm.pdf"
    description: >-
      load_authority() compares git rev-parse HEAD and the lang VERSION file. On a scratch copy an uncommitted edit to
      an authority source module was accepted by load_authority() and by env_check --authority-only, and the edited
      module was the one loaded. The paper says any drift in commit SHA or language version raises a named refusal,
      which is accurate but narrower than a reader will assume. Inside the sealed crate the payload manifest closes the
      gap; a plain checkout has no such protection.
    recommended_fix: "Refuse when git status --porcelain is non-empty for the authority checkout, or pin a tree hash of the files the verifier imports."
  - finding_id: "F-08"
    severity: "MINOR"
    category: "packaging"
    title: "Any file named .git/index anywhere in the crate is exempt from both manifests"
    status: "OPEN"
    evidence_paths:
      - "source/cft-llm/cft_llm/rocrate/manifest.py"
      - "validate.sh"
      - "crate_manifest.json"
    description: >-
      The volatile-file exemption matches every path that equals .git/index or ends with /.git/index. A file with
      arbitrary content planted at artifacts/evals/.git/index on a scratch copy left validate.sh at exit 0, whereas the
      same content under the name index2 was refused as crate-untracked-file. Unhashed content can therefore travel
      inside a crate that validates.
    recommended_fix: "Exempt exactly source/cft-llm/.git/index and source/cft-fp256/.git/index, and report any other untracked file."
  - finding_id: "F-09"
    severity: "MINOR"
    category: "packaging"
    title: "artifacts/models/SHA256SUMS.txt still lists the superseded v1.0.0 paper digest"
    status: "OPEN"
    evidence_paths:
      - "artifacts/models/SHA256SUMS.txt"
      - "source/cft-llm/cft_llm/rocrate/builder.py"
      - "payload_manifest.json"
    description: >-
      Line 1 of the file is d5b8b2d3...6e18 for cft-llm-v1.0.0-paper.pdf, a file that is not in the crate; the packaged
      paper is 4f42b0e2...1244. The builder branch that should rewrite the line tests for the name cft-llm.pdf and
      therefore never matches, although the HEAD commit message says the digest update is automatic.
    recommended_fix: "Match the existing line by its real name (or by any name ending in .pdf), rebuild, and add a test that the listed paper digest equals the packaged file."
  - finding_id: "F-10"
    severity: "MINOR"
    category: "claim_alignment"
    title: "The paper's audit-trail text overstates what is bundled and mislabels some severities"
    status: "OPEN"
    evidence_paths:
      - "source/cft-llm/docs/cft-llm.pdf"
      - "audits/archive/round1-d333629/2026-12-17-gpt-6.audit.md"
      - "audits/archive/round2-762aca7/2026-12-18-claude-opus-5-5.audit.md"
      - "audits/README.md"
    description: >-
      The paper says four independent structured audit reports are recorded under audits/ and bundled, and that two
      internal pre-release audits are archived verbatim under audits/archive/. The crate contains the two external
      reports and their remediation responses only. The paper's own assistance statement attributes the pre-release
      auditing to the model that also did the implementation, so independent is a stretch for those two. The summary
      table groups round-1 F-03 to F-14 as MAJOR (the report has 6 MAJOR, 5 MODERATE and 1 MINOR among them), round-2
      F-02 to F-04 as MAJOR (all three are MODERATE) and round-2 F-05 to F-14 as MINOR (5 MINOR, 5 INFO).
    recommended_fix: "Bundle the two internal audit reports or drop the claim that they are archived, describe them as internal, and copy severities from the reports."
  - finding_id: "F-11"
    severity: "MINOR"
    category: "claim_alignment"
    title: "Small paper-versus-artifact drifts: v2.1 re-score scope, three rounded rewards, commit pin and line counts"
    status: "OPEN"
    evidence_paths:
      - "source/cft-llm/docs/cft-llm.pdf"
      - "source/cft-llm/cft_llm/benchmark/rescore_v2_1.py"
      - "source/cft-llm/docs/LEDGER.md"
      - "ro-crate-metadata.json"
    description: >-
      (a) The paper says v2.1 re-scored all 16,380 cloud completions; the script re-scores recorded passes and every
      row of the two hardened tasks. My every-row re-score gives the same result, so only the wording is off. (b) Three
      3-decimal rewards differ by 0.001 from the unrounded aggregates (0.528, 0.518, 0.426), a double-rounding effect.
      (c) The paper is pinned to d2923cb, the parent of the packaged commit 26ba9a0, which installed the PDF; the parent
      is absent from the single-commit checkout. Consistent with that, the paper cites 21,450 lines and a 543-line
      ledger where the package has 21,467 and 554, and a different gate receipt id.
    recommended_fix: "Reword the v2.1 sentence, round once from unrounded values, and either rebuild the paper against the packaged commit or state that the PDF describes its parent."
  - finding_id: "F-12"
    severity: "MINOR"
    category: "documentation"
    title: "Frontier v1 token statistics are inconsistent and not recomputable; two frontier result files have no generator"
    status: "OPEN"
    evidence_paths:
      - "source/cft-llm/docs/frontier_results.json"
      - "source/cft-llm/docs/frontier_v2_results.json"
      - "source/cft-llm/docs/LEDGER.md"
      - "source/cft-llm/README.md"
      - "artifacts/evals/local-and-frontier-evals.tar.gz"
    description: >-
      The v1 Gemini average-token figure is 12,927 in the ledger and 13,358 in the README and JSON, and the v1 Gemini
      rows carry no token counts from which to decide. docs/frontier_results.json and docs/frontier_v2_results.json are
      not produced by any packaged script, unlike docs/results.json and the cloud aggregates, which regenerate
      byte-identically. Their pass counts do match my re-score. The Gemini tool-use audit is attestation only, as the
      crate discloses.
    recommended_fix: "Package the generator for both files, reconcile the token figure, and archive token usage with each frontier row."
  - finding_id: "F-13"
    severity: "MINOR"
    category: "code_quality"
    title: "Row ids are not unique in the packaged corpus and SFT splits; the crate discloses one of the collisions"
    status: "OPEN"
    evidence_paths:
      - "source/cft-llm/data/deepseek_verified/cftl.jsonl.gz"
      - "source/cft-llm/data/deepseek_verified/cfta.jsonl.gz"
      - "source/cft-llm/data/v2_matched/dataset_manifest.json"
      - "source/cft-llm/data/README.md"
      - "audits/archive/round1-d333629/REMEDIATION_RESPONSE.md"
    description: >-
      273 ids in the .cftl corpus and 213 in the .cfta corpus are each used by two rows with different content (546 and
      426 rows). The rebuilt SFT splits contain 193 (cftl-only), 150 (cfta-only) and 87 (combined) such ids. Among the
      GRPO pools, where the id once served as a reward lookup key, only cfta-only has a collision (one id), which is
      the case data/README.md discloses and round-1 F-03 fixed by keying reward caches on a content fingerprint; that
      code is present and the unit suite passes. No result is affected. The ids remain ambiguous for anyone citing a
      training row, as this report has to, and the disclosure understates the extent.
    recommended_fix: "Make ids unique at corpus-build time (for example by appending a short content hash), or state the corpus-wide count in data/README.md."
  - finding_id: "F-14"
    severity: "MINOR"
    category: "packaging"
    title: "Local user-profile paths appear in packaged documentation and fixtures"
    status: "OPEN"
    evidence_paths:
      - "source/cft-llm/docs/LEDGER.md"
      - "source/cft-llm/AGENTS.md"
      - "source/cft-fp256/docs/VALIDATION.md"
      - "source/cft-fp256/docs/ROUND2.md"
    description: >-
      A pattern scan found absolute paths that include local account names in 9 files with Windows-style paths and 13
      files with macOS-style paths, mostly in the cft-fp256 documentation and test fixtures and in the cft-llm ledger
      and agent notes. No credential-shaped string was found anywhere. This is a privacy and hygiene point for a public
      release, not an integrity problem; the names are not repeated here.
    recommended_fix: "Replace account-specific path prefixes with a placeholder before publication, or confirm that publishing them is intended."
  - finding_id: "F-15"
    severity: "INFO"
    category: "correctness"
    title: "Ruled out: archived transcripts, verdicts and published aggregates disagree"
    status: "FALSE_POSITIVE_RULED_OUT"
    evidence_paths:
      - "artifacts/evals/cloud-eval-v2-182-runs.tar.gz"
      - "artifacts/evals/local-and-frontier-evals.tar.gz"
      - "source/cft-llm/docs/cloud_v2_results.json"
      - "source/cft-llm/docs/stats_summary.json"
      - "source/cft-llm/docs/results.json"
    description: >-
      Every archived row was re-scored from its raw completion: 17,940 verdicts match in pass flag, reward, failure
      code and canonical hash. Each run covers the same 90 tasks with the same prompt-bundle digest, no row exceeds its
      token cap and no cap-hit row passes. Aggregates, statistics, the local results file and all seven figures
      regenerate byte-identically with the packaged code.
    recommended_fix: "None; keep an every-row re-score as a release gate."
  - finding_id: "F-16"
    severity: "INFO"
    category: "leakage"
    title: "Ruled out: held-out programs present in the training corpus under renamed identifiers"
    status: "FALSE_POSITIVE_RULED_OUT"
    evidence_paths:
      - "source/cft-llm/data/deepseek_verified/cftl.jsonl.gz"
      - "source/cft-llm/cft_llm/benchmark/reference_solutions.py"
      - "source/cft-llm/cft_llm/benchmark/reference_solutions_v2.py"
      - "source/cft-fp256/python/cft_golden/lang/graph.py"
    description: >-
      Because the .cftl hash is identifier-sensitive I compared 45 .cftl reference solutions and 79 .cftl programs from
      the authority repository with all 2,383 training programs using a signature that ignores names. No training
      program is the same program up to renaming, and none of the authority repository's programs matches at any level.
      Eight references have training programs with the same equations and different constants. Two of the eight are
      Spec references, and the exhaustive probe confirms that no training program passes those tasks; the other six are
      Goal references, where acceptance of training programs is the subject of F-01. An early version of my signature
      ignored step sections and produced false matches; it was corrected before these counts were taken.
    recommended_fix: "None required; adding a name-insensitive hash to the gate would make this guarantee mechanical."
  - finding_id: "F-17"
    severity: "INFO"
    category: "other"
    title: "Round-1 and round-2 remediations verified in this crate"
    status: "FIXED_IN_CRATE"
    evidence_paths:
      - "audits/archive/round1-d333629/REMEDIATION_RESPONSE.md"
      - "audits/archive/round2-762aca7/REMEDIATION_RESPONSE.md"
      - "source/cft-llm/cft_llm/benchmark/suite_v2_1.py"
      - "source/cft-llm/docs/cft-llm.pdf"
    description: >-
      Confirmed by test: under v2.1 no training program passes the two compensated-sum tasks (12 and 7 did under v2.0),
      and the repaired lin3 reference passes 3,000 of 3,000 seeded random cancellation triples against an exact
      rational oracle of mine, where the frozen v2.0 reference passes 2,428; the paper PDF is the rebuilt v1.1 with the
      digest recorded in the manifest; validation runs with networking disabled; the gate refuses inert interpreters;
      figures regenerate byte-identically; the Qwen4 BF16 retraction is propagated and guarded.
    recommended_fix: "None."
  - finding_id: "F-18"
    severity: "INFO"
    category: "reproducibility"
    title: "Disclosed limits that bound this audit: single-commit checkout, unresolved baseline revisions, no adapters"
    status: "ACKNOWLEDGED_LIMITATION"
    evidence_paths:
      - "ro-crate-metadata.json"
      - "artifacts/models/base_models.json"
      - "artifacts/models/SHA256SUMS.txt"
    description: >-
      The source checkout holds one commit, so statements about history (commit counts, co-author trailers) cannot be
      checked. Hugging Face snapshot revisions are not resolved for the 8B, 14B, 32B and Qwen4 baselines. The audit
      profile has no LoRA adapters. All three are stated by the crate.
    recommended_fix: "Record the snapshot revisions of every baseline in a future release."

disclosures:
  unverified_areas:
    - "GPU work of any kind: no training run, vLLM inference or CUDA probe was re-executed (MC-06 skipped). Model-generated transcripts and training logs are taken as authentic records."
    - "LoRA adapter files and their digests (absent from the audit profile)."
    - "Tokenizer-dependent figures: SFT truncation percentages 23.2 / 14.9 / 7.3% and the recorded token counts."
    - "Billing and cost figures, including the corrected $79.01 total."
    - "Git-history statements (commit counts, co-author trailers) and the parent commit d2923cb the paper is pinned to."
    - "Gemini zero-tool-call attestation and v1 frontier token statistics; provider-side model versions and sampling settings of the frontier baselines."
    - "Hugging Face revisions of the 8B, 14B, 32B and Qwen4 baseline weights."
    - "The paper build pipeline is not packaged; paper numbers were checked against artifacts from extracted PDF text, and figures inside the PDF were not compared pixel-for-pixel."
    - "The full-budget verification gate (GPU stage) was not run; only the quick budget and the two benchmark freeze checks were."
    - "Goal and Explore answer-overlap probes are stratified samples (126 goal and 40 explore training programs per language), not exhaustive; only the 60 oracle-checked tasks were probed exhaustively."
    - "Test-vector adequacy was probed with 3 to 7 extra lanes per oracle-checked task; absence of flips on 58 tasks is evidence, not proof. Goal .cftl and Explore tasks have no oracle to extend."
  potential_biases_or_conflicts: >-
    I am an Anthropic model of the same family as the round-2 auditor (Claude Opus 5.5) and as a co-author trailer on
    the pinned authority commit, and I read both earlier audits before forming my own view, which may anchor me toward
    their framing. No Anthropic model is among the evaluated baselines. I had no contact with the authors beyond the
    request to audit this archive. The severity of F-01 is a judgment call that a stricter reviewer could set one level
    higher, which would change the verdict to NEEDS_REVISION.
  confidence: "HIGH"
---

## 1. Executive Summary & Overall Verdict

**Verdict: PASS_WITH_CAVEATS. Reproducibility: REPRODUCED_OFFLINE.** Working without a GPU, I re-scored all 17,940 archived completions from raw text with the pinned authority and got the recorded verdict every time; the aggregates, statistics file and seven figures regenerate byte-for-byte. The central claim (a specialized 4B model beats zero-shot 8B by 8.7 points) survives every stress I applied. Two caveats need text changes: the benchmarks are zero-leakage only at hash level, and three tasks have test vectors that trivially wrong programs pass.

There are no CRITICAL or MAJOR findings. There are three MODERATE findings, eleven MINOR ones and four informational entries.

| ID | Severity | One-line statement |
|---|---|---|
| F-01 | MODERATE | For at least 44 of 90 tasks a packaged training program is accepted by the benchmark as-is; the paper says "zero-leakage" and does not disclose this. The 8B comparison is robust to it. Parity with 14B at pass@5 holds on Spec tasks and otherwise depends on the two loosely scored families. |
| F-02 | MODERATE | Three Spec tasks have degenerate test vectors (`deposit r0; halt` passes the Chebyshev task). Three archived passes out of 5,702 are false positives. |
| F-03 | MODERATE | Several headline p-values are not generated by packaged code; one does not reproduce (0.72); the unit of analysis and checkpoint selection need a sentence. |
| F-04 to F-14 | MINOR | Null training-recipe records, v2.1 dead-code bypass in loops, unenforced prompt mandates, commit-only authority pin, `.git/index` exemption, stale paper digest, audit-trail wording, small paper drifts, frontier token statistics, duplicate row ids, local paths. |

What changed my mind during the audit: I expected the anti-leakage claim to be the strong part of the package, because the hash gate is real and well tested. It is strong against copying held-out programs. It says nothing about whether the training set already contains acceptable answers, and for about half the suite it does.

The severity of F-01 is the one judgment call in this verdict. I rated it MODERATE because nothing leaked, no number is wrong and the main comparison holds on the unaffected tasks. A reviewer who reads "zero-leakage" as a claim about answers, not hashes, could rate it MAJOR, and the verdict would then be NEEDS_REVISION.

## 2. Audit Scope, Environment & Methodology

**Object.** `cft-llm-v1.0.2-audit.zip`, 128,647,477 bytes, sha256 `935af8cebec6e3436b28660604d5c233bf4cd6fe87333400df6a37057a2d1382`, unpacked to 3,347 files. Crate version 1.0.2, audit profile, `cft-llm` commit `26ba9a0`, authority `cft-fp256` commit `6196267e`. The identifiers in the frontmatter were copied from `payload_manifest.json` and recomputed.

**Environment.** A Linux container with 4 vCPUs, no GPU, Python 3.12.3, on 2026-12-18 (UTC). Network access was limited to package registries, used once to build a virtual environment with the numeric and plotting versions pinned in `environment/requirements-ml-lock.txt` (numpy 2.5.5, matplotlib 3.11.2, pillow 13.0.0, mpmath 1.3.0), plus scipy 1.18.1 for my own statistics (the lock file does not pin it and the crate's statistics code does not use it), jsonschema, PyYAML and roc-validator 0.14.0. The validation and gate checks were repeated inside `unshare -n` with identical results.

**Read-only discipline.** Nothing under `source/`, `artifacts/`, `environment/` or the manifests was modified. All outputs went to a scratch directory outside the crate, bytecode writing was disabled, and git was run with optional locks off. Probes that require modifying files (tamper tests, dirty authority tree) ran on a scratch copy. A sha256 listing of every crate file taken before the audit matches the crate after it; this report is the only added file.

**Method.** I followed `audits/AUDITOR_INSTRUCTIONS.md` step by step and added four pieces of independent work the protocol does not prescribe:

1. A re-score of every archived row, failures included, under the suite it was recorded with and under v2.1.
2. An answer-level leakage probe: score every packaged training program against benchmark tasks with the crate's own scorers.
3. A test-vector adequacy probe: 240 extra in-domain lanes, each admitted only if the benchmark's own reference solution passes it, then re-scoring every archived pass on an oracle-checked task.
4. Recomputation of all cited statistics with a second implementation, plus task-level tests and stratified versions of the headline comparisons.

I treated the two earlier audits and their remediation responses as claims to test, not as evidence.

## 3. Mechanical Verification & Independent Recomputation

### 3.1 Protocol checks

| Check | Result |
|---|---|
| MC-01 `validate.sh` | Exit 0, offline. 3,341 payload and 3,344 crate files verified. |
| MC-02 verify gate, quick budget | Exit 0, 6/6 stages, 65 unit tests. Inert interpreters refused with exit 2. |
| MC-03 benchmark freeze | Both manifests reproduce; 0 hash collisions over 4,689 traces. |
| MC-04 split rebuild | 6/6 split digests identical. |
| MC-05 raw re-score and aggregation | 17,940 verdicts, 0 mismatches; aggregates byte-identical. |
| MC-06 GPU probe | Skipped, no GPU. |
| MC-07 figures | 7/7 PNG files byte-identical. |

### 3.2 Headline numbers recomputed from raw transcripts

| Quantity | Paper | Recomputed |
|---|---|---|
| 4B combined STaR, pass@1 | 212/450 = 47.1 ± 4.8% | identical |
| Zero-shot Qwen3-8B, pass@1 | 173/450 = 38.4 ± 3.0% | identical |
| STaR vs 8B, paired t | p = 0.005 | 0.00499 (Welch 0.012; sign-flip 0.0625; task-level t 0.0066) |
| STaR vs 8B, pass@5 | 70.0 vs 55.6%, p = 0.011 | 70.0 vs 55.6%, 0.0106 |
| GRPO v2 vs 14B, pass@5 | 73.3 vs 72.2%, p = 1.0 | identical (12 vs 11 discordant tasks) |
| Zero-shot ladder | 16.9 / 33.8 / 38.4 / 52.0 / 61.6% | identical |
| v2.1 flips | 72 of 5,702 | 72 pass-to-fail, 0 fail-to-pass |
| 4B base, 8k to 16k | 96 to 89 of 270, p = 0.382 | 0.3817 |
| Qwen4-35B BF16, 8k to 16k | 44 to 58 of 90, p = 0.0094 | 0.009355 |
| Qwen4-35B BF16 at 8k after retraction | 50.4 ± 3.2% | 227/450, from 274/450 before the cap guard |
| Phase 3 pooled reward / pass | p = 0.012 / 0.57 | 0.01206 / 0.567 |
| 4B pairwise minimum, Holm | 0.061, 0.366 | 0.0610, 0.366 |
| STaR vs 14B, reward | p = 0.72 | 0.761 paired t, 0.714 Welch |

### 3.3 Answer-level leakage probe (finding F-01)

Each row scores packaged training programs with the frozen benchmark scorer of each task. "Exhaustive" means every training program of that language that meets the task's own format contract.

| Task group | Probe | Tasks accepting a training program as-is, v2.0 | Same under v2.1 |
|---|---|---|---|
| `.cftl` Spec (24) | exhaustive, 2,383 programs | 0 | 0 |
| `.cfta` Spec and Goal (36) | exhaustive, 2,306 programs | 15 tasks, 191 pairs | 12 tasks, 124 pairs |
| `.cftl` Goal (12) | 126 sampled goal programs | 11 tasks, 451 of 1,512 pairs | 9 tasks, 298 pairs |
| Explore (18) | 40 sampled explore programs per language | 18 tasks, 720 of 720 pairs | 15 tasks, 96 of 720 pairs |
| All (90) | | 44 tasks | 36 tasks |

Of the 124 `.cfta` pairs that pass v2.1, 67 on 11 tasks are genuine equivalents that also pass my extra lanes; 57 are accepted only because the test vector is weak (52 on the Chebyshev task, 4 on clamp, 1 on smoothstep).

How much models use the overlap, over all 5,702 passing cloud completions:

| Passing completions | Count | Identical to a training program ignoring the `system` name | Identical after masking numeric literals |
|---|---|---|---|
| Trained checkpoints, `.cftl` Goal | 283 | 110 (38.9%) | 138 (48.8%) |
| Zero-shot models, `.cftl` Goal | 85 | 3 (3.5%) | 19 (22.4%) |
| Trained checkpoints, `.cftl` Spec | 2,580 | 0 | 129 (5.0%) |
| Zero-shot models, `.cftl` Spec | 742 | 0 | 37 (5.0%) |
| Trained checkpoints, Explore | 899 | 0 | 0 |
| Trained checkpoints, `.cfta` Spec and Goal | 500 | 0 | 1 (0.2%) |

`.cfta` programs also have an authority-computed structure hash. 5 of the 805 trained-model `.cfta` passes share one with a training program (4 on `v2_cfta_spec_twosum3_fp64`, 1 on `cfta_goal_exp_poly_budget`), against 5 of 474 zero-shot passes, so the rate is not elevated. The 4 `twosum3` passes also assemble to the same program image as a training row; no zero-shot pass does.

The `.cftl` Spec matches are almost all on the Lorenz-63 task (126 of 129 for trained checkpoints, 34 of 37 for zero-shot models; the rest are on the logistic map), whose equations the prompt dictates; trained and zero-shot models match at the same rate, so they are not copies in any meaningful sense. On `.cftl` Goal the rates differ by a factor of two, and 88 of the 138 trained-model matches are the Lorenz-63 system with `tangent v` in the layout of two training rows (`ds_cftl_1797114319_00025`, `ds_cftl_1797114365_00061`).

Headline comparisons by task family, benchmark_v2 scorer, 5 seeds at the 8k cap. Cells are passes out of rows; the last column counts tasks solved in at least one of five seeds.

| Family | Tasks (with as-is training answer) | 4B base | 8B | 4B STaR | STaR minus 8B | 14B | 4B GRPO v2 | Tasks solved: GRPO v2 vs 14B |
|---|---|---|---|---|---|---|---|---|
| `.cftl` Spec | 24 (0) | 89/120 | 99/120 | 107/120 | +8 | 106/120 | 101/120 | 22 vs 22 |
| `.cfta` Spec | 24 (10) | 17/120 | 11/120 | 30/120 | +19 | 54/120 | 32/120 | 17 vs 17 |
| `.cftl` Goal | 12 (11) | 8/60 | 14/60 | 17/60 | +3 | 17/60 | 12/60 | 9 vs 6 |
| `.cfta` Goal | 12 (5) | 7/60 | 7/60 | 8/60 | +1 | 15/60 | 4/60 | 2 vs 7 |
| `.cftl` Explore | 9 (9) | 13/45 | 25/45 | 34/45 | +9 | 29/45 | 23/45 | 9 vs 8 |
| `.cfta` Explore | 9 (9) | 18/45 | 17/45 | 16/45 | -1 | 13/45 | 19/45 | 7 vs 5 |
| All | 90 (44) | 152/450 | 173/450 | 212/450 | +39 | 234/450 | 191/450 | 66 vs 65 |

The same comparisons split into the 46 tasks for which no training program was accepted ("clean": 24 `.cftl` Spec, 14 `.cfta` Spec, 7 `.cfta` Goal, 1 `.cftl` Goal) and the other 44 ("overlapped"), defined with the frozen v2.0 scorers:

| Comparison | All 90 | Clean 46 | Overlapped 44 |
|---|---|---|---|
| Zero-shot ladder 1.7B / 4B / 8B / 14B / 32B | 16.9 / 33.8 / 38.4 / 52.0 / 61.6 | 29.6 / 45.2 / 46.5 / 63.5 / 64.8 | 3.6 / 21.8 / 30.0 / 40.0 / 58.2 |
| 4B STaR vs 8B, pass@1 | 47.1 vs 38.4, +8.7 pp, p = 0.005 | 53.9 vs 46.5, +7.4 pp, p = 0.048 (task-level 0.071) | 40.0 vs 30.0, +10.0 pp, p = 0.080 (task-level 0.045) |
| 4B STaR effective size | about 11.4B, 2.86x | about 10.2B, 2.55x | about 14B, 3.5x |
| 1.7B combined GRPO v1 vs 4B base | 31.8 vs 33.8 | 44.8 vs 45.2 | 18.2 vs 21.8 |
| 4B STaR vs 14B, pass@1 | 47.1 vs 52.0, task-level p = 0.17 | 53.9 vs 63.5, task-level p = 0.023 | 40.0 vs 40.0 |
| 4B STaR vs 14B, mean reward | 0.578 vs 0.570 | 0.642 vs 0.665, p = 0.49 | 0.512 vs 0.471 |
| 4B GRPO v2 vs 14B, tasks solved in 5 seeds | 66 vs 65 | 31 vs 36, McNemar p = 0.125 | 35 vs 29, p = 0.21 |
| 4B STaR passes gained over its own base | +60 | +20 | +40 |

Reading. The comparison with 8B holds in every stratum, and 27 of STaR's 39 extra passes over 8B are on Spec tasks, the family with oracles. Specialized 1.7B equals zero-shot 4B on the clean tasks. The statement that a trained 4B model matches zero-shot 14B on pass@5 is exact for the suite as a whole and for Spec tasks; outside Spec it is a 5-task deficit on `.cfta` Goal offset by a 6-task surplus on `.cftl` Goal and Explore, the two families whose scorers accept training-set programs. None of the stratum differences against 14B at pass@5 is significant on its own, and the clean/overlapped split is post hoc, so its p-values are descriptive.

### 3.4 Test-vector adequacy probe (finding F-02)

All 240 extra lanes are passed by the benchmark's reference solutions, so none is harder than the reference meets. The probe covers the 60 oracle-checked tasks; `.cftl` Goal and Explore tasks have no oracle to extend.

| Archive | Passes (all tasks) | Passes that fail the extra lanes |
|---|---|---|
| Cloud, 182 runs | 5,702 | 3 |
| Frontier | 659 | 0 |
| Local v1 | 211 | 0 |

The three false positives:

| Run | Task | What the program computes |
|---|---|---|
| `eval_multiseed/qwen3-1.7b__combined__grpo__seed43` | `v2_cfta_spec_chebyshev_t5_fp64` | four chained `fma` instructions, 16x - 20x + 0x + 5x = x |
| `eval_multiseed/qwen3-4b__combined__sft__seed45` | `v2_shared_spec_cubic_map_cfta` | 13 iterations (one before `repeat 12`) |
| `eval_multiseed/qwen4-35b-a3b-bf16__base__base/seed45` | `v2_shared_spec_cubic_map_cfta` | starts from `add x, r0, r0`, i.e. 2x |

Extra lanes used on the weak tasks: Chebyshev at x = 1/4, -1/4, 3/4, -3/4, 1/8, 7/8; cubic map from x0 = 1/1024, -1/512, 1/64, 1/256.

The snippet below reproduces the shortcut programs and three of the training-corpus counts. It runs from the crate root in about 25 seconds and writes nothing.

```python
# PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=source/cft-llm python3 -B snippet.py
import gzip, json
from cft_llm.authority import load_authority
from cft_llm.benchmark import build_benchmark_v2, load_heldout_hashes_v2
from cft_llm.benchmark.suite_v2_1 import build_benchmark_v2_1

auth, held = load_authority(), load_heldout_hashes_v2()
v20 = {t.task_id: t for t in build_benchmark_v2()}
v21 = {t.task_id: t for t in build_benchmark_v2_1()}

def verdicts(task_id, lang, src):
    raw = f"```{lang}\n{src.strip()}\n```"
    return v20[task_id].score_fn(auth, raw, held).passed, v21[task_id].score_fn(auth, raw, held).passed

# F-02: trivially wrong programs; observed output in the trailing comments
print(verdicts("v2_cfta_spec_chebyshev_t5_fp64", "cfta", ".format fp64\n.deposits 1\ndeposit r0\nhalt"))                      # (True, False)
print(verdicts("v2_cfta_spec_chebyshev_t5_fp64", "cfta",
               ".format fp64\n.deposits 1\n.const ONE = 1.0\n.const ZERO = 0.0\nfma r3, r0, ONE, ZERO\ndeposit r3\nhalt"))   # (True, True)
print(verdicts("v2_shared_spec_cubic_map_cfta", "cfta",
               ".format fp64\n.deposits 1\n.const ONE = 1.0\nrepeat 12\n  copysign r3, ONE, r0\nendrep\ndeposit r3\nhalt")) # (True, True)
print(verdicts("v2_shared_spec_cubic_map_cftl", "cftl",
               "system sgn\nformat fp64\nround rne\nstate x\nstep map\nnext x = x / sqrt(x * x)\n"))                          # (True, True)

# F-01: packaged training programs accepted as-is (count under v2.0, count under v2.1)
for task_id in ("cfta_spec_newton_sqrt_fp64", "v2_cfta_spec_twosum3_fp64", "v2_cfta_spec_chebyshev_t5_fp64"):
    n20 = n21 = 0
    for line in gzip.open("source/cft-llm/data/deepseek_verified/cfta.jsonl.gz", "rt", encoding="utf-8"):
        a, b = verdicts(task_id, "cfta", json.loads(line)["code"])
        n20 += a; n21 += b
    print(task_id, n20, n21)   # 23 18 | 14 13 | 90 52
```

### 3.5 Other independent checks

- **Validator tamper probes** (scratch copy): a changed byte and an extra file are refused; a planted `artifacts/evals/.git/index` is not (F-08).
- **v2.1 requirement probes**: dead code in a loop body satisfies a live-opcode requirement; no archived pass depends on it (F-05).
- **Run-level integrity**: every run has the same 90 tasks and prompt-bundle digest; 5,253 cap-hit rows, none passing; the pre-audit and audited Qwen4 rows carry identical raw text and differ only on cap-hit rows.
- **Training records**: the 18 local and 24 Phase 3 run summaries agree with the paper's description of each recipe. This checks what the logs say, not that the runs happened as logged.
- **Reference solutions**: all 90 frozen reference solutions pass their v2.0 scorers, and all 90 references of the v2.1 set pass the v2.1 scorers. The two sets differ in one program: the frozen `v2_cfta_goal_compensated_lin3` reference fails v2.1 (`oracle-mismatch`), as intended, and v2.1 substitutes a repaired one, which passes 3,000 of 3,000 random cancellation triples against an exact rational oracle (the frozen one passes 2,428).
- **Secrets**: no credential-shaped string in the crate or the unpacked evaluation archives.

## 4. Claim-by-Claim Falsification Review

| Claim | Status | What I tried in order to break it | Outcome |
|---|---|---|---|
| C-01 authority pin and controls | SUPPORTED | Inert interpreters; dirty authority tree; re-scoring everything through the pinned checkout | Controls work. The pin does not notice uncommitted edits (F-07). |
| C-02 zero leakage, exact splits | PARTIALLY_SUPPORTED | Hash recomputation; name-insensitive comparison; scoring the training corpus against the benchmark | Hash claim exact. Answer-level overlap on at least 44 tasks (F-01). |
| C-03 headline scaling | SUPPORTED | Every-row re-score; task-level tests; v2.1; extra lanes; Spec-only and clean-task strata | 8B comparison robust. 14B pass@5 parity exact on Spec, family-dependent elsewhere. |
| C-04 no significant pairwise difference | SUPPORTED | Independent p-values and Holm | Reproduces. |
| C-05 asymmetric transfer | SUPPORTED | Restriction to Spec tasks; per-family counts | Asymmetry holds; partial `.cftl` retention is a 4B result. |
| C-06 16k cap | SUPPORTED | Recount, McNemar, completion identity across caps | Numbers reproduce; "ceiling" is stronger than the test shows. |
| C-07 Phase 3 | SUPPORTED | Per-seed recomputation; training summaries | Reproduces; confounds disclosed. |
| C-08 BF16 vs 4-bit | SUPPORTED | Pre-audit vs audited rows; cap-guard scan | Retraction correct and propagated. |
| C-09 frontier baselines | PARTIALLY_SUPPORTED | Re-score of 840 rows | Scores exact; tool attestation and v1 token counts unverifiable. |
| C-10 limitations documented, no stale claims | PARTIALLY_SUPPORTED | Text scan of paper and README for retracted numbers; metadata files | No stale retracted number; stale statements in two metadata files. |
| C-11 round-2 remediation complete | PARTIALLY_SUPPORTED | Re-ran each round-2 probe plus variations | Most fixed; F-02 remediation incomplete; one claimed builder fix never fires. |
| C-12 v2.1 sensitivity | SUPPORTED | v2.1 re-score of all rows | Exactly 72 flips; rankings hold. |

Hypotheses I tested and could not support, beyond those in F-15 and F-16: that the cap-hit re-scoring changed anything except cap-hit rows (the raw text is identical in all 540 Qwen4 rows and all 77 changed verdicts are cap hits); that any group's seeds were evaluated on different task sets or prompts; that the 1.7B `.cfta`-only regression is hidden (the paper states it); that trained models regurgitate `.cfta` training programs (5 of 805 passes share a structure hash with one, no more often than zero-shot passes do).

## 5. Detailed Findings

### F-01 (MODERATE): zero hash leakage is not zero answer leakage

The gate in `freeze_v2.py` refuses a training row whose canonical or structure hash equals that of a held-out reference. I confirmed that it works and that no held-out program is in the corpus, even under renamed identifiers. The benchmark, however, does not ask a model to reproduce the reference. It asks for any program the scorer accepts, and the training corpus was generated from templates of the same kinds as the benchmark tasks: Newton square roots and reciprocals, compensated sums, overflow-safe norms, chaotic systems with a tangent vector, and open-ended "design an original program" prompts.

The consequence differs by family, and the difference is the useful part:

- **`.cftl` Spec is clean.** Not one of 2,383 training programs passes any of the 24 tasks. These tasks fix exact equations, integrator, step and precision, and the corpus does not contain those systems. Results on this family measure what the paper says they measure.
- **`.cfta` Spec and Goal overlap latently.** Functionally equivalent answers to 11 tasks are in the corpus, but trained models almost never reproduce them. The four `twosum3` passes that assemble to the same image as a training row are the exception.
- **`.cftl` Goal overlaps and is used.** Whole training templates are accepted at 13 or 14 out of 14 by the matching benchmark task. About half of the trained models' passing answers are training programs with at most the constants changed, most often Lorenz-63 with a tangent vector. That system is the textbook answer and zero-shot models also write it; the point is that the task is satisfied by it and the training set supplies it.
- **Explore under v2.0 does not discriminate.** Every sampled training explore program passes every Explore task of its language, because the v2.0 scorer checks validity, richness and hash novelty but not the prompt. The paper already concedes the unenforced prompt requirements. v2.1 reduces acceptance to 13.3%, and trained models' `.cftl` Explore passes are unchanged under v2.1, so they did follow the prompts.

Whether this is leakage or simply specialization is partly a matter of definition. Training on the task families is the experiment's design. The problem is the label and one comparison. "Zero-leakage" will be read as "the benchmark cannot be passed from the training set", and the specialized-versus-larger-zero-shot comparison is cleanest where that is true. Where it is true, the 4B-beats-8B result stands (+11.3 points on Spec, +7.4 on the clean 46). The 14B pass@5 parity stands on Spec and needs the qualifier given in section 3.3 elsewhere.

### F-02 (MODERATE): three tasks cannot tell the right program from a trivial wrong one

The Chebyshev vector consists entirely of fixed points of T5. The cubic-map vector consists entirely of starting points that have converged by step 12. Both are easy to miss when choosing "nice" inputs and both are cheap to fix. The measured damage is three archived passes. I rate this below round-1 F-01 because there most accepted answers on one task were wrong and the reference itself was faulty; here 74 of the 77 archived passes on the two affected `.cfta` tasks are right and the references are sound. The risk is forward-looking: a frozen benchmark that others may reuse should not contain a task that `deposit r0` passes.

### F-03 (MODERATE): statistics provenance and framing

Nothing here changes a conclusion. The p-values are right except one, but six of them exist only in prose. The paired t-test on five seed means is a weak instrument for a claim that the task-level data support comfortably, and the paper should say that STaR was the best of four.

### F-04 to F-14 (MINOR)

- **F-04** `environment/training_recipes.json` has null per-run records (a key-path bug in the builder) and says local SFT used 6144; the truth is in `docs/training_runs.json`.
- **F-05** Dead code inside a `repeat` body counts as live. Zero archived passes depend on it.
- **F-06** v2.1 has no requirement entries for `.cftl` Spec tasks and does not check loop counts.
- **F-07** The authority pin is a commit-and-version check.
- **F-08** The `.git/index` exemption is a suffix match.
- **F-09** `SHA256SUMS.txt` names a paper file and digest that are not in the crate; the builder branch meant to update it tests for a different name.
- **F-10** The paper counts four bundled independent audits; two are bundled. Three severity groupings in its table differ from the reports.
- **F-11** "Re-scoring all 16,380" describes a narrower script; three rewards are double-rounded; the PDF is pinned to the parent commit.
- **F-12** A frontier token average appears as both 12,927 and 13,358; two frontier JSON files have no generator.
- **F-13** 273 `.cftl` and 213 `.cfta` corpus ids are each used by two different rows; the crate discloses one such collision.
- **F-14** Local account names appear in absolute paths in documentation and fixtures.

### F-15 to F-18 (INFO)

Positive confirmations and disclosed limits; see the frontmatter entries.

## 6. Reproducibility & Packaging Assessment

**What reproduces offline, exactly:** crate and payload digests; RO-Crate validation without network; the benchmark manifests; all six training splits; every archived verdict; both cloud aggregate files; the statistics file; the local results file; all seven figures.

**What reproduces only as records:** training (hyper-parameters and metrics in logs agree with the paper), inference (transcripts are archived, generation was not repeated), cost.

**Packaging quality.** The two-tier manifest design works as described: changing one byte or adding one file is refused, and a report added under `audits/reports/` leaves the payload digests untouched. Defects are small and listed in F-04, F-08 and F-09. `REPRODUCE.md` was sufficient to run every offline step without guessing. Its install line is unpinned; I used the versions from the lock file where it pins them, and byte-identical figures were obtained with those.

**After this report is added,** `validate.sh` refuses the crate until the maintainer registers the report with `python -m cft_llm.rocrate register-audits`; the observed behaviour is recorded in section 7. `python -m cft_llm.rocrate verify-audit` on this file passes.

## 7. Unverified Areas, Limitations & Conflict Disclosures

Not verified, in order of how much weight the paper places on them:

1. **All GPU work.** I did not train a model or generate a completion. If the archived transcripts were not produced as described, nothing in this audit would detect it. Internal consistency is high (token counts, cap behaviour, per-run metadata, paired pre-audit and audited files), which makes fabrication implausible but does not exclude it.
2. **Adapters.** Absent from this profile.
3. **Frontier baselines' provenance.** Scores are verified; the conditions under which the providers produced the completions are attested only.
4. **Tokenizer-dependent and billing figures.**
5. **Git history.**
6. **The paper build.** I compared numbers in the extracted PDF text with the artifacts; I did not rebuild the PDF.

Limits of my own probes: the Goal and Explore overlap probes are samples; the extra-lane probe uses a handful of inputs per task and cannot cover the 30 tasks without an oracle; the structural-copy measure is textual for `.cftl` and hash-based for `.cfta`, and would miss a copy with reordered equations. The clean/overlapped split is post hoc and defined by me.

State of the crate after this audit: with this report present and not yet registered, `unshare -n bash validate.sh` exits 2 with `crate-untracked-file` naming `audits/reports/2026-12-18-claude-fable-5-2.audit.md`, as the protocol describes. No other file differs from the delivered archive.

Conflicts: stated in the frontmatter. I share a model family with the round-2 auditor and read that audit first. Where I disagree with it (it rated the zero-leakage claim SUPPORTED, and the response to its F-02 was presented as complete) I have shown the probe.

Confidence is high for everything described as recomputed. The severity assigned to F-01 is a judgment, not a measurement.

## 8. Publication Readiness Recommendation

**Ready to publish with caveats.** The data, code and analyses are sound and unusually well instrumented, and the package is honest about most of its limits. No finding requires a new experiment or changes a reported number. I recommend these changes, in priority order, and regard the first as important enough to make before the paper is circulated:

1. **F-01.** Replace "zero-leakage" with wording that says what was checked, disclose the answer-level overlap by family, add a per-family or stratified table, and qualify the sentence in the abstract about matching zero-shot 14B.
2. **F-02.** Add the extra lanes for the Chebyshev and cubic-map tasks to v2.1 and republish the delta (three more flips).
3. **F-03.** Generate all cited p-values from packaged code, correct 0.72, add task-level tests, and state that STaR is the best of four checkpoints.
4. **F-04, F-09, F-10, F-11.** Correct the recipe file, the stale digest, the audit-trail paragraph and the v2.1 re-score sentence. These are edits, not experiments.

Items that can wait for a later revision: F-05 to F-08 and F-12 to F-14.

If item 1 is not addressed, the numbers remain correct but the contamination claim is overstated, and a reader who runs the snippet in section 3.4 will see that in under a minute.
