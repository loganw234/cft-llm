---
schema_version: "1.0.0"
audit_id: "<REPLACE_YYYY-MM-DD-model-slug-01>"
audit_date: "<REPLACE_YYYY-MM-DD>"

auditor:
  model_name: "<REPLACE_Human-Readable Model Name, e.g. Claude Opus 4.6>"
  model_id: "<REPLACE_exact-api-or-checkpoint-id>"
  provider: "<REPLACE_Anthropic | OpenAI | Google | DeepSeek | Other>"
  reasoning_effort: "<REPLACE_high | xhigh | default | null>"
  harness: "<REPLACE_e.g. Claude Code CLI | Codex CLI | Antigravity | Direct API>"
  operator: null
  execution_capabilities:
    had_shell_access: true
    had_gpu_access: false
    had_network_access: false
    crate_profile_audited: "audit" # "full" or "audit"

target:
  crate_name: "cft-llm"
  crate_version: "<REPLACE_crate_version_FROM_payload_manifest.json>"
  # Copy BOTH payload_manifest_sha256 and core_experiment_sha256 verbatim from payload_manifest.json.
  audited_payload_sha256: "<REPLACE_64_HEX_FROM_payload_manifest.json>"
  audited_core_sha256: "<REPLACE_64_HEX_core_experiment_sha256_FROM_payload_manifest.json>"
  # Copy HEAD commit SHA from source/cft-llm (`git -C source/cft-llm rev-parse HEAD`).
  cft_llm_commit: "<REPLACE_40_HEX_CFT_LLM_COMMIT>"
  cft_fp256_commit: "6196267e59ca32a8128d7285ab7ff6b220fb3726"
  # Copy SHA-256 of source/cft-llm/docs/cft-llm.pdf from payload_manifest.json.
  paper_sha256: "<REPLACE_64_HEX_PAPER_SHA256>"

# Overall verdict rubric (see AUDITOR_INSTRUCTIONS.md):
#   PASS | PASS_WITH_CAVEATS | NEEDS_REVISION | FAIL
overall_verdict: "<REPLACE_PASS | PASS_WITH_CAVEATS | NEEDS_REVISION | FAIL>"

# Reproducibility verdict:
#   REPRODUCED_FULL_GPU | REPRODUCED_OFFLINE | PARTIALLY_REPRODUCED | STATIC_INSPECTION_ONLY | FAILED_TO_REPRODUCE
reproducibility_verdict: "<REPLACE_REPRODUCED_OFFLINE | ...>"

# Rate every dimension: PASS | PASS_WITH_CAVEATS | FAIL | NOT_ASSESSED
dimension_ratings:
  authority_and_verifier_integrity: "<REPLACE_RATING>"
  data_hygiene_and_anti_leakage: "<REPLACE_RATING>"
  experimental_design_and_statistics: "<REPLACE_RATING>"
  raw_transcript_to_summary_consistency: "<REPLACE_RATING>"
  paper_and_readme_claim_alignment: "<REPLACE_RATING>"
  training_and_eval_code_correctness: "<REPLACE_RATING>"
  reproducibility_and_packaging: "<REPLACE_RATING>"
  honest_framework_compliance: "<REPLACE_RATING>"

# Record every mechanical command you ran (or honestly mark SKIPPED_NO_SHELL / SKIPPED_NO_GPU).
mechanical_checks:
  - check_id: "MC-01-MANIFEST"
    command: "bash validate.sh"
    status: "<REPLACE_PASS | FAIL | SKIPPED_NO_SHELL>"
    exit_code: null
    observed_summary: "<REPLACE_concrete observed output>"
  - check_id: "MC-02-VERIFY-GATE"
    command: "STATEROOT=\"$W/verify-runs\" bash source/cft-llm/verify/run.sh --budget quick"
    status: "<REPLACE_PASS | FAIL | SKIPPED_NO_SHELL>"
    exit_code: null
    observed_summary: "<REPLACE_concrete observed output including stage counts>"
  - check_id: "MC-03-BENCHMARK-FREEZE"
    command: "PYTHONPATH=source/cft-llm python3 -B -m cft_llm.benchmark.freeze --check && PYTHONPATH=source/cft-llm python3 -B -m cft_llm.benchmark.freeze_v2 --check --recompute-corpus-hashes"
    status: "<REPLACE_PASS | FAIL | SKIPPED_NO_SHELL>"
    exit_code: null
    observed_summary: "<REPLACE_concrete observed output>"
  - check_id: "MC-04-DATASET-REBUILD"
    command: "python -m cft_llm.data.build_datasets --cftl-pools source/cft-llm/data/deepseek_verified/cftl.jsonl.gz --cfta-pools source/cft-llm/data/deepseek_verified/cfta.jsonl.gz --n-sft 1800 --n-grpo 300 --max-sft-assistant-chars 24000 --seed 2026 --out-dir /tmp/audit_v2_matched"
    status: "<REPLACE_PASS | FAIL | SKIPPED_NO_SHELL>"
    exit_code: null
    observed_summary: "<REPLACE_whether all 6 arm split SHA-256 hashes match data/v2_matched/dataset_manifest.json>"
  - check_id: "MC-05-RAW-RESCORE-AGGREGATE"
    command: "Independent recomputation of docs/cloud_v2_results.json, docs/results.json, docs/frontier_v2_results.json from artifacts/evals/*.tar.gz"
    status: "<REPLACE_PASS | FAIL | SKIPPED_NO_SHELL>"
    exit_code: null
    observed_summary: "<REPLACE_number of eval summaries/rows verified and max numerical discrepancy>"
  - check_id: "MC-06-GPU-PROBE"
    command: "bash source/cft-llm/verify/run.sh --require-all"
    status: "<REPLACE_PASS | FAIL | SKIPPED_NO_GPU | SKIPPED_NO_SHELL>"
    exit_code: null
    observed_summary: "<REPLACE_observed GPU/Triton result or honest skip reason>"

# Canonical claim-by-claim falsification ledger (C-01..C-10 are mandatory; add C-11+ as needed).
# Every evidence_paths entry MUST be an existing relative path inside the RO-Crate.
claim_verifications:
  - claim_id: "C-01"
    claim_summary: "Pinned cft-fp256 authority (6196267e, lang v1.4, clean git tree) is the sole verifier with working planted-fault negative controls."
    status: "<REPLACE_SUPPORTED | PARTIALLY_SUPPORTED | REFUTED | UNVERIFIABLE>"
    verification_method: "<REPLACE_MECHANICAL_RECOMPUTATION | CODE_AND_ARTIFACT_INSPECTION | PARTIAL_SPOT_CHECK | NOT_VERIFIED>"
    evidence_paths:
      - "source/cft-llm/cft_llm/authority.py"
      - "source/cft-llm/verify/run.sh"
    notes: "<REPLACE_concrete verification evidence>"

  - claim_id: "C-02"
    claim_summary: "Zero reference-hash or renamed-copy leakage across all 4,689 training traces against v1 (209 hashes) and v2 (90 tasks), transparent family-level answer-overlap disclosure (docs/answer_overlap_audit.json), and byte-exact v2_matched split reproducibility."
    status: "<REPLACE_SUPPORTED | PARTIALLY_SUPPORTED | REFUTED | UNVERIFIABLE>"
    verification_method: "<REPLACE_MECHANICAL_RECOMPUTATION | CODE_AND_ARTIFACT_INSPECTION | PARTIAL_SPOT_CHECK | NOT_VERIFIED>"
    evidence_paths:
      - "source/cft-llm/data/v2_matched/dataset_manifest.json"
      - "source/cft-llm/cft_llm/benchmark/heldout_hashes.json"
      - "source/cft-llm/cft_llm/benchmark/benchmark_v2_manifest.json"
    notes: "<REPLACE_concrete verification evidence>"

  - claim_id: "C-03"
    claim_summary: "5-seed benchmark_v2 headline scaling (~2.1-2.9x pass@1): best of four 4B combined checkpoints (STaR: 212/450 = 47.1+/-4.8%, pass@5 70.0%) beats zero-shot Qwen3-8B (173/450 = 38.4+/-3.0%, pass@5 55.6%) by +8.7 pp (task-level p = 0.0066, Bonf-4 p = 0.026; robust on Spec +11.3 pp and clean tasks +7.4 pp); 4B GRPO v2 matches Qwen3-14B on overall/Spec pass@5 (66 vs 65; 39 vs 39 Spec; family-dependent on Goal/Explore)."
    status: "<REPLACE_SUPPORTED | PARTIALLY_SUPPORTED | REFUTED | UNVERIFIABLE>"
    verification_method: "<REPLACE_MECHANICAL_RECOMPUTATION | CODE_AND_ARTIFACT_INSPECTION | PARTIAL_SPOT_CHECK | NOT_VERIFIED>"
    evidence_paths:
      - "source/cft-llm/docs/cloud_v2_results.json"
      - "artifacts/evals/cloud-eval-v2-182-runs.tar.gz"
    notes: "<REPLACE_recomputed numbers and statistical verification>"

  - claim_id: "C-04"
    claim_summary: "At 8k cap, no pairwise pass@1 difference among 4B combined post-SFT methods (STaR/GRPO-v1/SFT/GRPO-v2) reaches p < 0.05 (min unadjusted paired t p = 0.061, Holm-adjusted p >= 0.366); directionally, unanchored beta=0.0 narrows pass@5 while SFT-KL beta=0.04 preserves 73.3% pass@5 and posts largest 16k lift (47.0+/-4.6%)."
    status: "<REPLACE_SUPPORTED | PARTIALLY_SUPPORTED | REFUTED | UNVERIFIABLE>"
    verification_method: "<REPLACE_MECHANICAL_RECOMPUTATION | CODE_AND_ARTIFACT_INSPECTION | PARTIAL_SPOT_CHECK | NOT_VERIFIED>"
    evidence_paths:
      - "source/cft-llm/docs/cloud_v2_results.json"
      - "source/cft-llm/docs/stats_summary.json"
      - "source/cft-llm/cft_llm/train/grpo.py"
    notes: "<REPLACE_recomputed p-values, pass@k checks, and KL-anchoring code audit>"

  - claim_id: "C-05"
    claim_summary: "Asymmetric cross-abstraction transfer & combined synergy: .cftl-only collapses .cfta (0.0-3.6%); 4B .cfta-only hits #1 .cfta among trained arms (33.3%) with partial .cftl retention (44.0% vs 48.9% 4B base); 50/50 combined resolves forgetting at both scales."
    status: "<REPLACE_SUPPORTED | PARTIALLY_SUPPORTED | REFUTED | UNVERIFIABLE>"
    verification_method: "<REPLACE_MECHANICAL_RECOMPUTATION | CODE_AND_ARTIFACT_INSPECTION | PARTIAL_SPOT_CHECK | NOT_VERIFIED>"
    evidence_paths:
      - "source/cft-llm/docs/cloud_v2_results.json"
      - "source/cft-llm/README.md"
    notes: "<REPLACE_verified per-language numbers across both scales>"

  - claim_id: "C-06"
    claim_summary: "Doubling thinking cap to 16k shows no detectable lift for Qwen3-4B base on matched seeds 42-44 (96/270 = 35.6% -> 89/270 = 33.0%, McNemar p = 0.382, despite cutting timeouts 15.0 -> 3.33/seed), contrasting with zero-shot Qwen4-35B-A3B BF16 (44/90 -> 58/90, p = 0.0094)."
    status: "<REPLACE_SUPPORTED | PARTIALLY_SUPPORTED | REFUTED | UNVERIFIABLE>"
    verification_method: "<REPLACE_MECHANICAL_RECOMPUTATION | CODE_AND_ARTIFACT_INSPECTION | PARTIAL_SPOT_CHECK | NOT_VERIFIED>"
    evidence_paths:
      - "source/cft-llm/docs/cloud_v2_results.json"
      - "source/cft-llm/docs/stats_summary.json"
      - "artifacts/evals/cloud-eval-v2-182-runs.tar.gz"
    notes: "<REPLACE_verified 8k vs 16k 4B base and Qwen4 BF16 metrics>"

  - claim_id: "C-07"
    claim_summary: "Phase 3 3-seed training replication shows 6/6 monotonic 4B verifier-reward gain (pooled p=0.012) while binary pass rate splits 2/6 up / 2/6 tied / 2/6 down; max_seq=6144 truncation and 1-eval-seed confound are honestly disclosed."
    status: "<REPLACE_SUPPORTED | PARTIALLY_SUPPORTED | REFUTED | UNVERIFIABLE>"
    verification_method: "<REPLACE_MECHANICAL_RECOMPUTATION | CODE_AND_ARTIFACT_INSPECTION | PARTIAL_SPOT_CHECK | NOT_VERIFIED>"
    evidence_paths:
      - "source/cft-llm/docs/cloud_v2_results.json"
      - "source/cft-llm/docs/LEDGER.md"
      - "source/cft-llm/scripts/run_cloud_replication.sh"
    notes: "<REPLACE_verified paired seed numbers, p-value check, and disclosure check>"

  - claim_id: "C-08"
    claim_summary: "Audited Qwen4-35B-A3B BF16 matches local 4-bit UD-Q4_K_XL at 8k (50.4+/-3.2% vs 51.1%) and sits +2.2 pp at 16k (64.4% vs 62.2%); prior +9.8/+11.1 pp retraction is cleanly propagated with runner_vllm cap-hit regression guard."
    status: "<REPLACE_SUPPORTED | PARTIALLY_SUPPORTED | REFUTED | UNVERIFIABLE>"
    verification_method: "<REPLACE_MECHANICAL_RECOMPUTATION | CODE_AND_ARTIFACT_INSPECTION | PARTIAL_SPOT_CHECK | NOT_VERIFIED>"
    evidence_paths:
      - "source/cft-llm/cft_llm/eval/runner_vllm.py"
      - "source/cft-llm/tests/test_eval_vllm_cap.py"
      - "source/cft-llm/docs/cloud_v2_results.json"
    notes: "<REPLACE_verified raw_before_audit vs rescored files and code guard>"

  - claim_id: "C-09"
    claim_summary: "Frontier zero-shot baselines (360 Gemini v2 transcripts, DeepSeek, local Qwen4) were scored fairly with attested zero disallowed tool calls (tool_audit_disqualified: [] in summaries; raw API tool-event streams not archived) and both strict <=8,192-token and native/max-cap scores reported."
    status: "<REPLACE_SUPPORTED | PARTIALLY_SUPPORTED | REFUTED | UNVERIFIABLE>"
    verification_method: "<REPLACE_MECHANICAL_RECOMPUTATION | CODE_AND_ARTIFACT_INSPECTION | PARTIAL_SPOT_CHECK | NOT_VERIFIED>"
    evidence_paths:
      - "source/cft-llm/docs/frontier_v2_results.json"
      - "artifacts/evals/local-and-frontier-evals.tar.gz"
    notes: "<REPLACE_verified transcript counts, tool audit counts, and cutoff arithmetic>"

  - claim_id: "C-10"
    claim_summary: "Known v1 limitations (micro-family reward bug, billing correction to $79.01, single-seed v1 noise) are transparently documented with zero stale pre-retraction claims in paper, README, or docs."
    status: "<REPLACE_SUPPORTED | PARTIALLY_SUPPORTED | REFUTED | UNVERIFIABLE>"
    verification_method: "<REPLACE_MECHANICAL_RECOMPUTATION | CODE_AND_ARTIFACT_INSPECTION | PARTIAL_SPOT_CHECK | NOT_VERIFIED>"
    evidence_paths:
      - "source/cft-llm/docs/cft-llm.pdf"
      - "source/cft-llm/README.md"
      - "source/cft-llm/docs/LEDGER.md"
      - "source/cft-llm/cft_llm/train/rewards.py"
    notes: "<REPLACE_cross-document audit notes>"

# Enumerate EVERY finding discovered (Critical, Major, Moderate, Minor, or Info).
# Replace the example below with your actual findings (or `[]` ONLY if truly zero findings).
findings:
  - finding_id: "F-01"
    severity: "<REPLACE_CRITICAL | MAJOR | MODERATE | MINOR | INFO>"
    category: "<REPLACE_correctness | statistics | leakage | reproducibility | claim_alignment | documentation | code_quality | packaging | other>"
    title: "<REPLACE_concise finding title>"
    status: "<REPLACE_OPEN | ACKNOWLEDGED_LIMITATION | FIXED_IN_CRATE | FALSE_POSITIVE_RULED_OUT>"
    evidence_paths:
      - "source/cft-llm/README.md"
    description: "<REPLACE_specific technical evidence with file paths, line numbers, and recomputed values>"
    recommended_fix: "<REPLACE_actionable remediation or 'None'>"

disclosures:
  unverified_areas:
    - "<REPLACE_explicitly list anything you could not verify, e.g. GPU retraining on H200>"
  potential_biases_or_conflicts: "<REPLACE_disclose if auditor model family appears in frontier baselines, or 'None'>"
  confidence: "<REPLACE_HIGH | MEDIUM | LOW>"
---

# Adversarial Audit Report: `cft-llm` RO-Crate (`<REPLACE_crate_version>`)

## 1. Executive Summary & Overall Verdict

<REPLACE: 2–4 concise paragraphs summarizing your independent verdict, what you verified mechanically vs. statically, the strongest strengths of the artifact, and any blocking or non-blocking issues found.>

## 2. Audit Scope, Environment & Methodology

<REPLACE: Specify your exact model ID, harness, shell/GPU/network capabilities, which crate profile (`full` or `audit`) you audited, and the exact `audited_payload_sha256` and commit SHAs you inspected.>

## 3. Mechanical Verification & Independent Recomputation

<REPLACE: Present exact outputs from running `verify/run.sh`, `rocrate validate`, dataset split rebuild SHA-256 comparison, raw `results.jsonl` re-aggregation, leakage verification, and statistical recomputations (pass@k, paired t-test/permutation/Wilcoxon p-values). Explicitly note any checks you could not run.>

## 4. Claim-by-Claim Falsification Review

<REPLACE: Walk through claims `C-01` through `C-10` (plus any additional claims from `docs/cft-llm.pdf` you chose to probe), explicitly trying to falsify each claim against the raw artifacts and code.>

## 5. Detailed Findings

<REPLACE: Expand on every finding `F-01`, `F-02`, ... listed in the YAML frontmatter, with exact file paths, line numbers, code excerpts or numbers, severity justification, and concrete fixes. If you investigated a suspected issue and ruled it out, document it as `FALSE_POSITIVE_RULED_OUT` so future reviewers do not repeat the work.>

## 6. Reproducibility & Packaging Assessment

<REPLACE: Evaluate whether an independent researcher can unpack this RO-Crate and reproduce (a) all offline verification, dataset construction, rescoring, and figure generation, and (b) GPU training/evaluation given the base checkpoints and hardware described. Comment on `ro-crate-metadata.json`, `REPRODUCE.md`, pinned authority `source/cft-fp256`, environment locks, and adapter archives.>

## 7. Unverified Areas, Limitations & Conflict Disclosures

<REPLACE: State clearly what remained outside your verification boundary (e.g., no GPU available to re-run SFT/GRPO/vLLM, could not inspect rendered PDF charts visually, did not re-call DeepSeek/Gemini APIs) and disclose any model-family overlap with the evaluated frontier baselines.>

## 8. Publication Readiness Recommendation

<REPLACE: Provide a clear go / conditional-go / no-go recommendation for archival publication (e.g., Zenodo / OSF / GitHub Release), separating mandatory blockers from optional polish items.>
