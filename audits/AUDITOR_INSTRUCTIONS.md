# Frontier-Model Adversarial Audit Protocol (`cft-llm` RO-Crate)

You are acting as an **independent, read-only adversarial scientific auditor** reviewing the `cft-llm` RO-Crate 1.2 publication package prior to archival publication.

Your goal is **falsification, not flattery**. Treat every headline claim in `README.md`, `docs/cft-llm.pdf`, `docs/LEDGER.md`, and `docs/*.json` as an unverified hypothesis until you verify it against raw code, raw evaluation transcripts (`results.jsonl`), cryptographic manifests, and mechanical test execution.

---

## 1. Ground Rules (Non-Negotiable)

1. **Read-only on the experiment payload:** Never modify any file inside `source/`, `artifacts/`, `environment/`, `payload_manifest.json`, or `ro-crate-metadata.json`. Write **only** your completed audit report (`audits/reports/<YYYY-MM-DD>-<model-slug>.audit.md`).
2. **Pin the exact payload digests:** Copy both `payload_manifest_sha256` and `core_experiment_sha256` verbatim from `payload_manifest.json` at the crate root into `target.audited_payload_sha256` and `target.audited_core_sha256`, and copy `source/cft-llm/docs/cft-llm.pdf`'s SHA-256 into `target.paper_sha256`. Any mismatch causes automatic ingestion refusal (`audit-payload-drift`). Pinning `audited_core_sha256` allows reports completed on the lightweight 123 MB `audit` crate to be cryptographically registered into the 3.8 GB `full` publication crate without re-auditing.
3. **Never guess or extrapolate unexecuted checks:**
   - If you have shell access, run the mechanical checks below and report exact exit codes and observed numbers.
   - If you lack shell or GPU access, mark those checks `SKIPPED_NO_SHELL` or `SKIPPED_NO_GPU` and list them in `disclosures.unverified_areas`. Never report a pass for a command you did not run.
4. **Cite only real crate-relative paths:** Every string in `evidence_paths` (in `claim_verifications` and `findings`) is mechanically checked to exist inside the RO-Crate (`audit-broken-evidence-ref` refuses nonexistent or external paths).
5. **No placeholder text left behind:** Replace every `<REPLACE_...>` token from `audits/AUDIT_TEMPLATE.md`. Unfilled placeholders fail validation (`audit-placeholder-unfilled`).
6. **Disclose model-family conflicts:** Because `cft-llm` evaluates Gemini, DeepSeek, and Qwen baselines zero-shot, if you belong to one of those model families, explicitly disclose it under `disclosures.potential_biases_or_conflicts`.

---

## 2. Recommended Mechanical Audit Playbook

Run these from the **root of the unpacked RO-Crate directory** (assuming Python 3.11+ with `cft-llm` dependencies installed — reference lockfile built on Python 3.12 — or inside the project venv). Always export `PYTHONDONTWRITEBYTECODE=1` and redirect scratch outputs to an external directory `W="$(mktemp -d)"` so the sealed crate remains strictly read-only:

```bash
W="$(mktemp -d)"
export PYTHONDONTWRITEBYTECODE=1
```

### Step A — Crate Integrity & RO-Crate 1.2 Compliance
```bash
bash validate.sh
# (equivalent to: PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=source/cft-llm python3 -B -m cft_llm.rocrate validate .)
```
Check:
- `payload_manifest.json` and `crate_manifest.json` verify with 0 hash mismatches, 0 missing files, 0 untracked payload files. (Volatile `.git/index` stat-cache files are excluded from manifests so read-only `git status` never breaks the seal; pass `GIT_OPTIONAL_LOCKS=0` if you want zero disk writes inside `.git/`.)
- `roc-validator --profile ro-crate-1.2` runs **100% offline** via the SHA-256-pinned vendored RO-Crate 1.2 context (`cft_llm/rocrate/ro_crate_1_2_context.jsonld`, SHA-256 `27a661f6082735563d9f83145a63876cbe0c0b78624332d3ca05053253eb0d41`, from `ResearchObject/ro-crate@acc972de`) and passes at `REQUIRED` and `RECOMMENDED` severity with 4 explicitly documented `EXEMPT_RECOMMENDED_CHECKS` (`ro-crate-1.2_80.2`, `ro-crate-1.2_80.3` for independent author affiliation; `ro-crate-1.2_89.0`, `ro-crate-1.2_90.1` for local non-HTTP dataset/archive paths).
- No secrets (`.env`, API keys, tokens) or stray caches leaked into the crate.

### Step B — Authority Pin, Unit Tests & Planted-Fault Negative Controls
Because `source/cft-llm` and `source/cft-fp256` sit as siblings, `cft_llm/authority.py` auto-discovers `source/cft-fp256`:
```bash
STATEROOT="$W/verify-runs" bash source/cft-llm/verify/run.sh --budget quick
```
Verify:
- `source/cft-fp256` is at exact git commit `6196267e59ca32a8128d7285ab7ff6b220fb3726` (`lang` version `1.4`).
- All pytest tests pass, including `tests/test_eval_vllm_cap.py`, `tests/test_benchmark_v2.py`, `tests/test_verifier_controls.py`, and `tests/test_rocrate.py`.
- All 4 planted-fault negative controls (`controls`, `controls-spec`, `controls-leak`, `controls-crate`) catch their **exact expected refusal codes** inside Python and emit per-run nonce sentinels (`CONTROL_VERIFIED <stage> <nonce>`) verified by `verify/run.sh` alongside an interpreter liveness probe (defeating both `PYTHON=/bin/false` and `PYTHON=/bin/true`).
- Confirm `cft-llm` does NOT reimplement any `.cftl` or `.cfta` parser, compiler, or simulator.

### Step C — Frozen Benchmarks, Hardened `v2.1`, & Anti-Leakage Check
```bash
PYTHONPATH=source/cft-llm python3 -B -m cft_llm.benchmark.freeze --check
PYTHONPATH=source/cft-llm python3 -B -m cft_llm.benchmark.freeze_v2 --check --recompute-corpus-hashes
```
Inspect `cft_llm/benchmark/suite_v2_1.py`, `cft_llm/verify/requirements.py`, `cft_llm/benchmark/freeze_v2.py`, and `cft_llm/data/build_datasets.py`:
- Does anti-leakage enforce the unified v1+v2 held-out registry on **both** `canonical_hash` and `structure_hash`?
- Do hardened `v2.1` cancellation oracles and live-opcode Explore requirements defeat shortcut exploits and dead-code padding?
- Does `cfta.jsonl.gz` contain zero `cftc`-compiled boilerplate?

### Step D — Byte-for-Byte Training Split Reproduction
```bash
PYTHONPATH=source/cft-llm python3 -B -m cft_llm.data.build_datasets \
  --cftl-pools source/cft-llm/data/deepseek_verified/cftl.jsonl.gz \
  --cfta-pools source/cft-llm/data/deepseek_verified/cfta.jsonl.gz \
  --n-sft 1800 --n-grpo 300 --max-sft-assistant-chars 24000 --seed 2026 \
  --out-dir "$W/v2_matched"
```
Compare all 6 generated SHA-256 hashes (`sft_sha256` and `grpo_sha256` for `cftl-only`, `cfta-only`, `combined`) against `source/cft-llm/data/v2_matched/dataset_manifest.json`.

### Step E — Independent Recomputation from Raw Evaluation Transcripts
Unpack `artifacts/evals/cloud-eval-v2-182-runs.tar.gz` and `artifacts/evals/local-and-frontier-evals.tar.gz` into `"$W/evals/"` and independently verify:
1. All 56 groups in `source/cft-llm/docs/cloud_v2_results.json` (plus audited `docs/cloud_v2_1_results.json` & `docs/v2_0_vs_v2_1_delta.json`):
   ```bash
   PYTHONPATH=source/cft-llm python3 -B -m cft_llm.eval.cloud_helper aggregate \
     --runs-root "$W/evals/cloud_runs" --out-json "$W/cloud_v2_recomputed.json"
   PYTHONPATH=source/cft-llm python3 -B -m cft_llm.eval.stats \
     --cloud-tar artifacts/evals/cloud-eval-v2-182-runs.tar.gz --out-json "$W/stats_recomputed.json"
   ```
2. Spot-re-verify raw completions in `results.jsonl` directly through `cft_llm.benchmark.suite_v2` / `suite_v2_1` and `score_completion_with_cap` — especially:
   - The 6 `qwen4-35b-a3b-bf16` runs (comparing `*.raw_before_audit.*` vs rescored files).
   - High-scoring `4B combined` STaR / GRPO v1 / GRPO v2 runs.
   - Frontier Gemini runs (confirming `tool_audit_disqualified: []` attestation and strict `<= 8,192` cutoff arithmetic; raw API tool-event streams and the external Gemini harness are not archived).
3. Statistical claims against `source/cft-llm/docs/stats_summary.json`:
   - Pairwise comparisons among `4B combined` post-SFT methods (exact unadjusted paired `t` `p >= 0.061`, Holm-adjusted `p >= 0.366`, no pair `< 0.05`).
   - Exact McNemar pass@5 tests and matched-seed (`42..44`) 8k vs 16k comparisons.
   - Phase 3 4B paired reward gain (`6/6`, pooled `p = 0.012`) and binary pass rate (`2/6` up, `2/6` tied, `2/6` down, `p = 0.57`).
   - Effective parameter scaling ratio (`~2.1–2.9×` on `pass@1`).
4. Review prior-round audit history under `audits/archive/` to verify every prior `CRITICAL` and `MAJOR` finding was resolved cleanly.

### Step F — Deep Adversarial Code & Manuscript Inspection
Check for subtle bugs, statistical overclaims, or cross-document drift:
- `cft_llm/train/sft.py`, `grpo.py`, `star.py`, `rewards.py`, `prompt_select.py` (response-only loss masking, SFT-KL merge anchor, `micro`-family limitation, prompt stratification).
- `cft_llm/eval/runner.py`, `runner_vllm.py`, `eval_api.py`, `cloud_helper.py` (sampling params, left-padding, `skip_special_tokens=False`, length-cap handling, unbiased `pass@k` estimator).
- `scripts/run_cloud_replication.sh` (verify `--max-seq-length 8192` fix vs historical Phase 3 `6144` disclosure).
- Cross-check EVERY headline number and qualitative claim across `source/cft-llm/docs/cft-llm.pdf`, `source/cft-llm/README.md`, `source/cft-llm/docs/ROADMAP.md`, `source/cft-llm/docs/LEDGER.md`, and `source/cft-llm/docs/*.json` for stale pre-retraction statements or arithmetic slips.

### Step G — Optional Full GPU Verification (if GPU available)
If running on a CUDA machine:
```bash
bash source/cft-llm/verify/run.sh --require-all
```
If auditing the `full` crate (`artifacts/models/*.tar.gz` present), verify every tarball SHA-256 matches `artifacts/models/SHA256SUMS.txt` and inspect a sample LoRA `adapter_config.json` + `adapter_model.safetensors`.

---

## 3. Verdict & Severity Definitions

### Overall Verdict (`overall_verdict`)
- **`PASS`**: All core claims (`C-01`–`C-10`) hold under independent verification; zero open `CRITICAL` or `MAJOR` findings; reproducible as documented.
- **`PASS_WITH_CAVEATS`**: Core claims hold and zero open `CRITICAL` findings, but one or more `MODERATE`/`MINOR` issues, caveats, or documentation gaps remain and are explicitly itemized.
- **`NEEDS_REVISION`**: One or more open `MAJOR` findings (e.g., miscomputed statistic, unreconciled claim drift, broken reproduction script) must be fixed before publication.
- **`FAIL`**: At least one open `CRITICAL` finding (e.g., data leakage, verifier bug invalidating scores, fabricated/mismatched raw transcripts, unfixable integrity break).

### Finding Severities (`findings[].severity`)
- **`CRITICAL`**: Invalidates one or more headline scientific conclusions, leaks held-out data, or breaks integrity/verifiability.
- **`MAJOR`**: Material error in code, statistical reporting, experimental fairness, or paper-vs-artifact alignment that requires correction before publication.
- **`MODERATE`**: Meaningful methodological limitation, minor numerical discrepancy, or reproduction friction that should be documented or improved.
- **`MINOR`**: Small editorial, cosmetic, formatting, or low-impact tooling issue.
- **`INFO`**: Observation, positive confirmation, or investigated hypothesis ruled out (`FALSE_POSITIVE_RULED_OUT`).

---

## 4. Submitting & Validating Your Report

1. Copy `audits/AUDIT_TEMPLATE.md` to:
   ```text
   audits/reports/<YYYY-MM-DD>-<model-slug>.audit.md
   ```
   (Example: `audits/reports/2026-12-18-claude-opus-4-6.audit.md`, `audits/reports/2026-12-18-gpt-5-4.audit.md`.)
2. Validate your report mechanically before submission:
   ```bash
   PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=source/cft-llm python3 -B -m cft_llm.rocrate verify-audit . audits/reports/<your-file>.audit.md
   ```
3. Once all frontier-model audit reports are collected in `audits/reports/`, the crate maintainer seals them into `ro-crate-metadata.json`, `ro-crate-preview.html`, and `crate_manifest.json` via:
   ```bash
   PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=source/cft-llm python3 -B -m cft_llm.rocrate register-audits . --zip
   ```
