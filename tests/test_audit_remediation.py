"""Regression & planted-fault negative-control tests for Round 1 & Round 2 audit findings."""

from __future__ import annotations

from fractions import Fraction
import gzip
import json
import os
from pathlib import Path
import subprocess
import tarfile

import pytest

from cft_llm.authority import load_authority
from cft_llm.benchmark import REFERENCE_SOLUTIONS_V2, load_heldout_hashes_v2
from cft_llm.benchmark.suite_v2_1 import (
    REFERENCE_SOLUTIONS_V2_1,
    REPAIRED_COMPENSATED_LIN3_REF,
    build_benchmark_v2_1,
)
from cft_llm.data.build_datasets import (
    DataLeakageError,
    _normalized_prompt_key,
    build_arm_datasets,
)
from cft_llm.eval.cloud_helper import score_completion_with_cap
from cft_llm.eval.stats import (
    exact_mcnemar_test,
    exact_sign_flip_p,
    holm_bonferroni,
    paired_t_test,
)
from cft_llm.rocrate.builder import _stage_sanitized_cloud_eval_tar
from cft_llm.train.rewards import (
    DuplicateTaskIdError,
    GrpoRewardScorer,
    build_unique_record_map,
    record_fingerprint,
)
from cft_llm.verify import run_cfta, verify_cfta
from cft_llm.verify.requirements import analyze_cfta_live_opcodes

REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# F-01: Cancellation oracle hardening & repaired v2_cfta_goal_compensated_lin3
# ---------------------------------------------------------------------------


def test_f01_shortcut_deposit_r1_fails_both_cancellation_tasks() -> None:
    auth = load_authority()
    tasks = {t.task_id: t for t in build_benchmark_v2_1()}
    heldout = load_heldout_hashes_v2()
    cheat = "```cfta\n.format fp64\n.deposits 1\ndeposit r1\nhalt\n```"

    for tid in ("cfta_goal_compensated_sum3", "v2_cfta_goal_compensated_lin3"):
        v = tasks[tid].score_fn(auth, cheat, heldout)
        assert not v.passed, f"{tid} admitted deposit r1; halt cheat!"
        assert v.failure_code == "oracle-mismatch"


def test_f01_old_broken_reference_fails_and_repaired_reference_passes_counterexamples() -> None:
    auth = load_authority()
    tasks = {t.task_id: t for t in build_benchmark_v2_1()}
    heldout = load_heldout_hashes_v2()
    t = tasks["v2_cfta_goal_compensated_lin3"]

    old_ref = REFERENCE_SOLUTIONS_V2["v2_cfta_goal_compensated_lin3"]
    v_old = t.score_fn(auth, old_ref, heldout)
    assert not v_old.passed
    assert v_old.failure_code == "oracle-mismatch"

    new_ref = REPAIRED_COMPENSATED_LIN3_REF
    v_new = t.score_fn(auth, new_ref, heldout)
    assert v_new.passed, f"Repaired reference failed: {v_new}"

    # Direct GPT-6 counterexample: (1e16, -2e16, 1) -> 2*1e16 + (-2e16) + 2*1 = 2.0
    from cft_llm.verify import extract_program

    ext = extract_program(REPAIRED_COMPENSATED_LIN3_REF, expected_lang="cfta")
    assert ext.ok
    chk, prog = verify_cfta(auth, ext.source)
    assert chk.assemble_ok and prog is not None
    run = run_cfta(
        auth,
        prog,
        [Fraction(10**16), Fraction(1), Fraction(-10**16)],
        [Fraction(-2 * 10**16), Fraction(-2 * 10**16), Fraction(2 * 10**16)],
        [Fraction(1), Fraction(10**16), Fraction(-3)],
    )
    from cft_llm.verify.encoding import decode_to_mpf

    assert run.ok and run.all_deposits_finite
    got = [float(decode_to_mpf(auth, "fp64", lane[0])) for lane in run.deposits_bits]
    assert got == [2.0, 2.0, -6.0]


# ---------------------------------------------------------------------------
# F-02: Explore & explicit prompt requirements + live-opcode dead-code defense
# ---------------------------------------------------------------------------


def test_f02_generic_7insn_program_fails_all_9_cfta_explore_tasks() -> None:
    auth = load_authority()
    tasks = [t for t in build_benchmark_v2_1() if t.family == "explore" and t.language == "cfta"]
    assert len(tasks) == 9
    heldout = load_heldout_hashes_v2()

    generic_prog = (
        "```cfta\n"
        ".format fp64\n"
        ".deposits 1\n"
        "mul r3, r0, r0\n"
        "mul r4, r1, r1\n"
        "mul r5, r2, r2\n"
        "add r3, r3, r4\n"
        "add r3, r3, r5\n"
        "deposit r3\n"
        "halt\n"
        "```"
    )
    passes = [t.task_id for t in tasks if t.score_fn(auth, generic_prog, heldout).passed]
    assert passes == [], f"Generic 7-insn program slipped past v2.1 Explore tasks: {passes}"


def test_f02_dead_code_padding_defeated_by_live_opcode_slice() -> None:
    auth = load_authority()
    tasks = {t.task_id: t for t in build_benchmark_v2_1()}
    heldout = load_heldout_hashes_v2()

    # Padded program executes augadd/augerr into dead regs r8/r9 while depositing r3 = r0*r0 + r1*r1
    dead_padded = (
        "```cfta\n"
        ".format fp64\n"
        ".deposits 1\n"
        "repeat 2\n"
        "augadd r8, r0, r1\n"
        "augerr r9, r0, r1\n"
        "endrep\n"
        "mul r3, r0, r0\n"
        "fma r3, r1, r1, r3\n"
        "deposit r3\n"
        "halt\n"
        "```"
    )
    src = dead_padded.split("```cfta\n", 1)[1].rsplit("\n```", 1)[0]
    _chk, prog = verify_cfta(auth, src)
    assert prog is not None
    live_ops, _live_insns, _loop_ranges = analyze_cfta_live_opcodes(auth, prog)
    assert "augadd" not in live_ops
    assert "augerr" not in live_ops
    assert "repeat" not in live_ops

    v = tasks["v2_cfta_explore_compensated_loop"].score_fn(auth, dead_padded, heldout)
    assert not v.passed
    assert v.failure_code == "requirement-missing-live-op"


# ---------------------------------------------------------------------------
# F-03: Duplicate task_id refusal & content-fingerprint reference cache
# ---------------------------------------------------------------------------


def test_f03_duplicate_id_refusal_and_content_fingerprint_cache() -> None:
    auth = load_authority()
    cfta_gz = REPO_ROOT / "data" / "deepseek_verified" / "cfta.jsonl.gz"
    with gzip.open(cfta_gz, "rt", encoding="utf-8") as fh:
        colliding = [
            json.loads(ln)
            for ln in fh
            if '"ds_spec_cfta_proc_cfta_00025"' in ln
        ]
    assert len(colliding) >= 2, "Expected the two historical colliding records in cfta.jsonl.gz"
    rec_a, rec_b = colliding[0], colliding[1]
    assert rec_a["id"] == rec_b["id"]
    assert record_fingerprint(rec_a) != record_fingerprint(rec_b)

    # Default refuses duplicate IDs loudly
    with pytest.raises(DuplicateTaskIdError, match="duplicate-task-id"):
        build_unique_record_map([rec_a, rec_b], allow_disambiguate=False)

    # Disambiguate mode keeps both records distinct
    rmap, keys = build_unique_record_map([rec_a, rec_b], allow_disambiguate=True)
    assert len(rmap) == 2 and len(set(keys)) == 2

    # Scoring both references through a single GrpoRewardScorer works in BOTH orders
    for first, second in ((rec_a, rec_b), (rec_b, rec_a)):
        scorer = GrpoRewardScorer(auth, heldout_hashes=frozenset())
        r1, c1 = scorer.score(f"```cfta\n{first['code']}\n```", first)
        r2, c2 = scorer.score(f"```cfta\n{second['code']}\n```", second)
        assert r1 == 1.0 and c1 == "ok", f"First record mis-scored: {(r1, c1)}"
        assert r2 == 1.0 and c2 == "ok", f"Second record mis-scored (cache collision!): {(r2, c2)}"


# ---------------------------------------------------------------------------
# F-04: Exact statistical routines (paired t, Holm-Bonferroni, McNemar)
# ---------------------------------------------------------------------------


def test_f04_exact_stats_reproduce_audit_numbers() -> None:
    star = [0.5111, 0.4333, 0.5222, 0.4778, 0.4111]
    grpo_v2 = [0.4222, 0.4, 0.4333, 0.4778, 0.3889]
    pt = paired_t_test(star, grpo_v2)
    assert abs(pt["p_value"] - 0.061083) < 1e-4
    assert exact_sign_flip_p(star, grpo_v2) == 0.125

    adj = holm_bonferroni([0.061083, 0.073354, 0.31824, 0.327429, 0.558385, 0.567878])
    assert min(adj) > 0.36

    # 1.7B combined GRPO vs 4B base pass@5: 38 both, 6 a_only, 14 b_only, 32 neither
    a = [True] * 38 + [True] * 6 + [False] * 14 + [False] * 32
    b = [True] * 38 + [False] * 6 + [True] * 14 + [False] * 32
    mc = exact_mcnemar_test(a, b)
    assert abs(mc["exact_mcnemar_p"] - 0.115318) < 1e-5


# ---------------------------------------------------------------------------
# F-05 & F-09: Disjoint prompt splitting & unified v1+v2 held-out refusal
# ---------------------------------------------------------------------------


def test_f05_and_f09_disjoint_prompts_and_v2_leakage_refusal(tmp_path: Path) -> None:
    cftl_gz = REPO_ROOT / "data" / "deepseek_verified" / "cftl.jsonl.gz"
    cfta_gz = REPO_ROOT / "data" / "deepseek_verified" / "cfta.jsonl.gz"

    with gzip.open(cftl_gz, "rt", encoding="utf-8") as fh:
        cftl_pool = [json.loads(ln) for ln in fh if ln.strip()]
    with gzip.open(cfta_gz, "rt", encoding="utf-8") as fh:
        cfta_pool = [json.loads(ln) for ln in fh if ln.strip()]

    # F-05: --disjoint-prompts guarantees 0 shared (system, user) prompts across SFT & GRPO
    out_disj = tmp_path / "disjoint"
    manifest = build_arm_datasets(
        cftl_pool=cftl_pool,
        cfta_pool=cfta_pool,
        out_dir=out_disj,
        n_sft=40,
        n_grpo=20,
        seed=2026,
        disjoint_prompts=True,
    )
    assert manifest["seed"] == 2026
    for arm in ("cftl-only", "cfta-only", "combined"):
        sft_rows = [json.loads(x) for x in (out_disj / arm / "sft.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
        grpo_rows = [json.loads(x) for x in (out_disj / arm / "grpo.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
        sft_prompts = {_normalized_prompt_key(r) for r in sft_rows}
        grpo_prompts = {_normalized_prompt_key(r) for r in grpo_rows}
        assert len(sft_prompts & grpo_prompts) == 0, f"{arm} still shares prompts under disjoint_prompts=True!"

    # F-09: Unified v1+v2 held-out registry refuses planted v2_new reference
    from cft_llm.verify import extract_program

    auth = load_authority()
    ext_v2 = extract_program(REFERENCE_SOLUTIONS_V2["v2_shared_spec_cubic_map_cfta"], expected_lang="cfta")
    assert ext_v2.ok
    chk, _ = verify_cfta(auth, ext_v2.source)
    assert chk.image_sha256 in load_heldout_hashes_v2()

    planted_rec = {
        "id": "planted_v2_leak",
        "language": "cfta",
        "family": "spec",
        "canonical_hash": chk.image_sha256,
        "structure_hash": chk.structure_sha256,
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "u"},
            {"role": "assistant", "content": "a"},
        ],
        "code": ext_v2.source,
    }
    with pytest.raises(DataLeakageError, match="data-leakage-detected"):
        build_arm_datasets(
            cftl_pool=cftl_pool[:10],
            cfta_pool=[planted_rec, *cfta_pool[:10]],
            out_dir=tmp_path / "leak_out",
            n_sft=2,
            n_grpo=2,
        )

    # F-09: Missing manifest refuses loudly when require_manifests=True
    with pytest.raises(FileNotFoundError):
        load_heldout_hashes_v2(path=tmp_path / "missing.json", require_manifests=True)


# ---------------------------------------------------------------------------
# F-06: Sanitized cloud archive staging
# ---------------------------------------------------------------------------


def test_f06_stage_sanitized_cloud_eval_tar(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw" / "cloud_runs"
    qwen_dir = raw_dir / "eval_multiseed" / "qwen4-35b-a3b-bf16__base__base__seed42"
    qwen_dir.mkdir(parents=True)

    # Plant stale top-level aggregate, reversed by_cell keys, and stale refusal hashes
    (raw_dir / "cloud_v2_results.json").write_text('{"stale": true}\n', encoding="utf-8")
    (qwen_dir / "summary.json").write_text(
        json.dumps({"scores": {"by_cell": {"cfta:spec": {"n": 1}, "cftl:goal": {"n": 1}}}}),
        encoding="utf-8",
    )
    (qwen_dir / "results.raw_before_audit.jsonl").write_text('{"task_id": "t1", "passed": true}\n', encoding="utf-8")
    (qwen_dir / "results.jsonl").write_text(
        json.dumps(
            {
                "task_id": "t1",
                "passed": False,
                "failure_code": "unclosed-think",
                "canonical_hash": "deadbeef",
                "metrics": {"insn_count": 5},
            }
        )
        + "\n",
        encoding="utf-8",
    )

    src_tar = tmp_path / "src.tar.gz"
    with tarfile.open(src_tar, "w:gz") as tf:
        tf.add(raw_dir, arcname="cloud_runs")

    canonical = tmp_path / "canonical.json"
    canonical.write_text('{"audited": true}\n', encoding="utf-8")
    dst_tar = tmp_path / "dst.tar.gz"

    stats = _stage_sanitized_cloud_eval_tar(src_tar, dst_tar, canonical)
    assert stats["moved_stale_agg"] == 1
    assert stats["normalized_summaries"] == 1
    assert stats["cleared_refusal_rows"] == 1

    out_check = tmp_path / "unpacked"
    with tarfile.open(dst_tar, "r:gz") as tf:
        tf.extractall(out_check)
    assert json.loads((out_check / "cloud_runs" / "cloud_v2_results.json").read_text()) == {"audited": True}
    assert json.loads(
        (out_check / "cloud_runs" / "historical" / "cloud_v2_results.raw_before_audit.json").read_text()
    ) == {"stale": True}
    s_new = json.loads(
        (out_check / "cloud_runs" / "eval_multiseed" / "qwen4-35b-a3b-bf16__base__base__seed42" / "summary.json").read_text()
    )
    assert list(s_new["scores"]["by_cell"].keys()) == ["goal:cftl", "spec:cfta"]
    r_new = json.loads(
        (out_check / "cloud_runs" / "eval_multiseed" / "qwen4-35b-a3b-bf16__base__base__seed42" / "results.jsonl").read_text().strip()
    )
    assert r_new["canonical_hash"] is None and r_new["metrics"] == {}


# ---------------------------------------------------------------------------
# F-08: Negative-control runner refuses inert interpreter (no MUST_FAIL inversion)
# ---------------------------------------------------------------------------


def test_f08_verify_run_sh_fails_when_python_is_false(tmp_path: Path) -> None:
    if os.name == "nt":
        pytest.skip("bash verify/run.sh test runs on Linux/WSL")
    env = dict(os.environ)
    env["PYTHON"] = "/bin/false"
    env["STATEROOT"] = str(tmp_path / "verify_runs")
    proc = subprocess.run(
        ["bash", str(REPO_ROOT / "verify" / "run.sh"), "--only", "controls"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0, "Inert PYTHON=/bin/false must FAIL negative-control stage!"


# ---------------------------------------------------------------------------
# F-11 & F-13: Cap-hit refusal & mechanical micro-idiom GRPO scorer
# ---------------------------------------------------------------------------


def test_f11_cap_hit_refuses_draft_code_without_closing_think() -> None:
    auth = load_authority()
    t = next(t for t in build_benchmark_v2_1() if t.task_id == "v2_cfta_goal_compensated_lin3")
    heldout = load_heldout_hashes_v2()
    truncated_draft = f"<think>Draft:\n```cfta\n{REPAIRED_COMPENSATED_LIN3_REF}\n```\nstill checking..."
    v = score_completion_with_cap(
        task=t,
        auth=auth,
        raw_completion=truncated_draft,
        heldout_hashes=heldout,
        gen_tokens=8192,
        max_new_tokens=8192,
        finish_reason="length",
    )
    assert not v.passed
    assert v.failure_code == "unclosed-think"


def test_f13_micro_scorer_rewards_valid_fresh_idiom_and_rejects_missing_idiom() -> None:
    auth = load_authority()
    scorer = GrpoRewardScorer(auth, heldout_hashes=frozenset())

    rec_cfta = {"id": "micro_test_1", "language": "cfta", "family": "micro", "template": "micro_augadd_twosum"}
    good_cfta = (
        "```cfta\n"
        ".format fp64\n"
        ".deposits 2\n"
        "augadd r3, r0, r1\n"
        "augerr r4, r0, r1\n"
        "deposit r3\n"
        "deposit r4\n"
        "halt\n"
        "```"
    )
    bad_cfta = (
        "```cfta\n"
        ".format fp64\n"
        ".deposits 2\n"
        "add r3, r0, r1\n"
        "sub r4, r0, r1\n"
        "deposit r3\n"
        "deposit r4\n"
        "halt\n"
        "```"
    )
    r_good, c_good = scorer.score(good_cfta, rec_cfta)
    r_bad, c_bad = scorer.score(bad_cfta, rec_cfta)
    assert r_good == 1.0 and c_good == "ok"
    assert r_bad < 1.0 and c_bad == "requirement-missing-live-op"

    rec_cftl = {"id": "micro_test_2", "language": "cftl", "family": "micro", "template": "micro_cyclic_ring"}
    good_cftl = (
        "```cftl\n"
        "system micro_ring_test\n"
        "format fp64\n"
        "round rne\n"
        "param k = 1/8\n"
        "state u[4] cyclic\n"
        "d/dt u[i] = k * (u[i+1] - 2 * u[i] + u[i-1])\n"
        "step rk4, h = 1/16\n"
        "```"
    )
    bad_cftl = (
        "```cftl\n"
        "system micro_noncyclic_test\n"
        "format fp64\n"
        "round rne\n"
        "param k = 1/8\n"
        "state a, b, c, d\n"
        "d/dt a = -k * a\n"
        "d/dt b = -k * b\n"
        "d/dt c = -k * c\n"
        "d/dt d = -k * d\n"
        "step rk4, h = 1/16\n"
        "```"
    )
    r_cftl_good, c_cftl_good = scorer.score(good_cftl, rec_cftl)
    r_cftl_bad, c_cftl_bad = scorer.score(bad_cftl, rec_cftl)
    assert r_cftl_good == 1.0 and c_cftl_good == "ok"
    assert r_cftl_bad < 1.0 and c_cftl_bad == "requirement-missing-cyclic"


# ---------------------------------------------------------------------------
# Round 2 F-02: setact/actall preamble bypass defeat & predication tracking
# ---------------------------------------------------------------------------


def test_r2_f02_setact_actall_preamble_defeated_and_true_predication_preserved() -> None:
    auth = load_authority()
    v21_tasks = {t.task_id: t for t in build_benchmark_v2_1()}
    heldout = load_heldout_hashes_v2()

    # Exact Claude Opus 5.5 adversarial construction: `setact r0; actall` preamble
    # before dead writes to r7 (which is immediately overwritten before deposit).
    def _make_preamble_dead_padded(fmt: str = "fp64", deposits: int = 1) -> str:
        dep_lines = "deposit r7\n" if deposits == 1 else "deposit r7\ndeposit r4\n"
        return (
            "```cfta\n"
            f".format {fmt}\n"
            f".deposits {deposits}\n"
            "setact r0\n"
            "actall\n"
            "repeat 2\n"
            "fma r7, r0, r1, r2\n"
            "recip_seed r7, r0\n"
            "rsqrt_seed r7, r0\n"
            "augadd r7, r0, r1\n"
            "augerr r7, r0, r1\n"
            "cmplt r7, r0, r1\n"
            "select r7, r0, r1, r7\n"
            "min r7, r0, r1\n"
            "ixor r7, r0, r1\n"
            "stl r7, 0\n"
            "ldl r7, 0\n"
            "stx r7, r8\n"
            "ldx r7, r8\n"
            "endrep\n"
            "mul r7, r0, r0\n"
            "mul r4, r1, r1\n"
            "mul r5, r2, r2\n"
            "add r7, r7, r4\n"
            "add r7, r7, r5\n"
            f"{dep_lines}"
            "halt\n"
            "```"
        )

    preamble_dead_padded = _make_preamble_dead_padded("fp64", 1)
    # Prove the adversarial program actually assembles cleanly (never passes test via asm-error!)
    raw_src = preamble_dead_padded.split("```cfta\n", 1)[1].rsplit("\n```", 1)[0]
    chk_adv, prog_adv = verify_cfta(auth, raw_src)
    assert chk_adv.assemble_ok and prog_adv is not None, f"Test fixture failed to assemble: {chk_adv}"

    cfta_explore = [t for t in v21_tasks.values() if t.family == "explore" and t.language == "cfta"]
    assert len(cfta_explore) == 9
    for t in cfta_explore:
        v = t.score_fn(auth, preamble_dead_padded, heldout)
        assert not v.passed, f"setact/actall dead-code bypass slipped past {t.task_id}!"

    # Even with matching .format and .deposits 2, all 8 opcode-requiring Explore tasks must refuse
    # specifically with requirement-missing-live-op!
    fmt_by_task = {
        "v2_cfta_explore_fp128_kernel": "fp128",
        "v2_cfta_explore_fp32_compact": "fp32",
    }
    opcode_explore_ids = [t.task_id for t in cfta_explore if t.task_id != "v2_cfta_explore_multi_deposit_2d"]
    assert len(opcode_explore_ids) == 8
    for tid in opcode_explore_ids:
        prog_str = _make_preamble_dead_padded(fmt_by_task.get(tid, "fp64"), 2)
        v = v21_tasks[tid].score_fn(auth, prog_str, heldout)
        assert not v.passed, f"setact/actall dead-code bypass slipped past {tid}!"
        assert v.failure_code == "requirement-missing-live-op", f"{tid} gave {v.failure_code}: {v.failure_detail}"

    # FMA-required spec task: unfused mul+add computing exact 0.2x^4 - (1/3)x^3 + 0.5x^2 - x + 2
    # with a dead fma behind `setact r0; actall` must assemble, match oracle, and fail requirement-missing-live-op
    unfused_horner4 = (
        "```cfta\n"
        ".format fp64\n"
        ".deposits 1\n"
        ".const C4 = 0.2\n"
        ".const C3 = -0.333333333333333333333\n"
        ".const C2 = 0.5\n"
        ".const C1 = -1.0\n"
        ".const C0 = 2.0\n"
        "setact r0\n"
        "actall\n"
        "fma r3, r0, r1, r2\n"
        "mul r3, C4, r0\n"
        "add r3, r3, C3\n"
        "mul r3, r3, r0\n"
        "add r3, r3, C2\n"
        "mul r3, r3, r0\n"
        "add r3, r3, C1\n"
        "mul r3, r3, r0\n"
        "add r3, r3, C0\n"
        "deposit r3\n"
        "halt\n"
        "```"
    )
    chk_h, _ = verify_cfta(auth, unfused_horner4.split("```cfta\n", 1)[1].rsplit("\n```", 1)[0])
    assert chk_h.assemble_ok, f"Unfused horner fixture failed to assemble: {chk_h}"
    v_horner = v21_tasks["shared_spec_horner4_cfta"].score_fn(auth, unfused_horner4, heldout)
    assert not v_horner.passed
    assert v_horner.failure_code == "requirement-missing-live-op"

    # Positive control: genuine active predication preserves both pre-setact init and predicated write
    real_pred = (
        ".format fp64\n"
        ".deposits 1\n"
        "mul r3, r0, r0\n"
        "setact r1\n"
        "fma r3, r0, r2, r3\n"
        "actall\n"
        "deposit r3\n"
        "halt\n"
    )
    _chk, prog_pred = verify_cfta(auth, real_pred)
    assert prog_pred is not None
    live_ops, _, _ = analyze_cfta_live_opcodes(auth, prog_pred)
    assert {"mul", "setact", "fma", "deposit"}.issubset(live_ops)

    # Genuine Collatz reference with active setact predication still passes v2.1
    v_collatz = v21_tasks["cfta_spec_collatz_8steps_fp64"].score_fn(
        auth, REFERENCE_SOLUTIONS_V2_1["cfta_spec_collatz_8steps_fp64"], heldout
    )
    assert v_collatz.passed, f"Collatz predication reference regressed: {v_collatz}"


# ---------------------------------------------------------------------------
# Round 2 F-03: 100% Offline RO-Crate 1.2 validation via vendored context
# ---------------------------------------------------------------------------


def test_r2_f03_roc_validator_runs_offline_with_sockets_blocked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import importlib.util
    import socket
    import urllib.request

    if importlib.util.find_spec("rocrate_validator") is None:
        pytest.skip("roc-validator not installed")

    from cft_llm.rocrate.builder import (
        VENDORED_RO_CRATE_CONTEXT_SHA256,
        run_roc_validator,
    )
    import importlib.util as _ilu

    spec = _ilu.spec_from_file_location("test_rocrate_helper", Path(__file__).with_name("test_rocrate.py"))
    assert spec and spec.loader
    tr_mod = _ilu.module_from_spec(spec)
    spec.loader.exec_module(tr_mod)

    crate = tr_mod._build_fixture_crate(tmp_path)

    def _deny_network(*_args, **_kwargs):
        raise OSError("network disabled in offline test")

    monkeypatch.setattr(socket, "create_connection", _deny_network)
    monkeypatch.setattr(urllib.request, "urlopen", _deny_network)

    res = run_roc_validator(crate, strict_recommended=True)
    assert res["passed_required"] is True
    assert res["passed_recommended"] is True
    assert res["offline_context_vendored"] is True
    assert res["vendored_context_sha256"] == VENDORED_RO_CRATE_CONTEXT_SHA256


# ---------------------------------------------------------------------------
# Round 2 F-05: Pure non-hybrid v2.1 rescore on failing cancellation rows
# ---------------------------------------------------------------------------


def test_r2_f05_rescore_v2_1_updates_failing_cancellation_rows(tmp_path: Path) -> None:
    from cft_llm.benchmark.rescore_v2_1 import HARDENED_ORACLE_TASKS, _rescore_cloud_archive

    assert {
        "cfta_goal_compensated_sum3",
        "v2_cfta_goal_compensated_lin3",
        "v2_cfta_spec_chebyshev_t5_fp64",
        "v2_shared_spec_cubic_map_cfta",
        "v2_shared_spec_cubic_map_cftl",
        "cfta_spec_branchless_clamp_fp64",
        "v2_cfta_spec_smoothstep_fp64",
    } == HARDENED_ORACLE_TASKS

    # Build a synthetic 1-run cloud archive containing a v2.0-failing sum3 completion
    # that passed 2/4 lanes under v2.0 (reward ~ 0.60) but only 2/9 lanes under v2.1 (lower partial credit).
    raw_dir = tmp_path / "cloud_runs" / "eval_multiseed" / "qwen3-4b__base__base__seed42"
    raw_dir.mkdir(parents=True)
    # Program outputs r0 + r1 + r2 naively: loses cancellation lanes but gets exact small-sum lanes
    naive_sum3 = (
        "<think>add them</think>\n"
        "```cfta\n.format fp64\n.deposits 1\nadd r3, r0, r1\nadd r3, r3, r2\ndeposit r3\nhalt\n```"
    )
    # Under v2.0, suppose recorded reward was a dummy 0.7777 (distinct from true v2.1 partial credit)
    row = {
        "task_id": "cfta_goal_compensated_sum3",
        "language": "cfta",
        "family": "goal",
        "slice_name": "cfta-native",
        "source": "v1",
        "passed": False,
        "reward": 0.7777,
        "failure_code": "oracle-mismatch",
        "gen_tokens": 64,
        "raw_completion": naive_sum3,
    }
    (raw_dir / "results.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    (raw_dir / "summary.json").write_text(
        json.dumps(
            {
                "model_key": "qwen3-4b",
                "arm": "base",
                "stage": "base",
                "suite": "v2",
                "seed": 42,
                "gen_kwargs": {"max_new_tokens": 8192, "seed": 42},
                "scores": {"overall": {"n": 1, "passed": 0, "pass_rate": 0.0, "mean_reward": 0.7777}},
            }
        ),
        encoding="utf-8",
    )
    tar_path = tmp_path / "cloud.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        tf.add(tmp_path / "cloud_runs", arcname="cloud_runs")

    out_cloud = tmp_path / "cloud_v2_1.json"
    delta = _rescore_cloud_archive(tar_path, out_cloud, workers=1)
    assert delta["total_rows"] == 1
    assert delta["total_v2_0_passes"] == 0
    assert delta["total_v2_1_passes"] == 0
    agg = json.loads(out_cloud.read_text(encoding="utf-8"))
    assert agg["benchmark_version"] == "v2.1"
    g = agg["groups"][0]
    # Pure v2.1 partial credit must replace the stale v2.0 0.7777 reward on the failing cancellation row!
    assert g["overall_mean_reward"]["mean"] != 0.7777
    assert 0.0 < g["overall_mean_reward"]["mean"] < 0.7777


# ---------------------------------------------------------------------------
# Round 2 F-07: verify/run.sh refuses PYTHON=/bin/true & binds receipt metadata
# ---------------------------------------------------------------------------


def test_r2_f07_verify_run_sh_refuses_bin_true_and_binds_receipt_metadata(tmp_path: Path) -> None:
    if os.name == "nt":
        pytest.skip("bash verify/run.sh test runs on Linux/WSL")
    import sys

    # Inert PYTHON=/bin/true MUST fail (positive liveness probe + stage sentinel)
    env_true = dict(os.environ)
    env_true["PYTHON"] = "/bin/true"
    env_true["STATEROOT"] = str(tmp_path / "runs_true")
    proc_true = subprocess.run(
        ["bash", str(REPO_ROOT / "verify" / "run.sh"), "--only", "controls"],
        env=env_true,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_true.returncode != 0, "Inert PYTHON=/bin/true must FAIL verify/run.sh!"

    # Real interpreter emits commit-bound stages.jsonl metadata & controls-leak nonce
    state_ok = tmp_path / "runs_ok"
    env_ok = dict(os.environ)
    env_ok["PYTHON"] = sys.executable
    env_ok["STATEROOT"] = str(state_ok)
    proc_ok = subprocess.run(
        ["bash", str(REPO_ROOT / "verify" / "run.sh"), "--only", "controls-leak"],
        env=env_ok,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_ok.returncode == 0, f"controls-leak failed: {proc_ok.stdout}\n{proc_ok.stderr}"
    run_dirs = [p for p in state_ok.iterdir() if p.is_dir()]
    assert len(run_dirs) == 1
    stages_lines = (run_dirs[0] / "stages.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(stages_lines) == 1
    rec = json.loads(stages_lines[0])
    assert rec["stage"] == "controls-leak"
    assert rec["verdict"] == "ok"
    assert rec["run_id"] == run_dirs[0].name
    assert len(rec["commit"]) == 40
    assert rec["python"] == sys.executable
    assert rec["python_version"]


# ---------------------------------------------------------------------------
# Round 2 F-08: Volatile .git/index excluded from manifests while .git/HEAD stays sealed
# ---------------------------------------------------------------------------


def test_r2_f08_git_index_mutation_does_not_break_seal_but_head_mutation_does(tmp_path: Path) -> None:
    from cft_llm.rocrate.manifest import (
        build_payload_manifest,
        verify_manifests,
        write_payload_manifest,
    )
    from cft_llm.rocrate.builder import _write_seal_layer
    from cft_llm.rocrate.schema import AuthorMetadata, CrateIntegrityError
    from cft_llm.authority import CFT_FP256_COMMIT
    import importlib.util as _ilu

    spec = _ilu.spec_from_file_location("test_rocrate_helper", Path(__file__).with_name("test_rocrate.py"))
    assert spec and spec.loader
    tr_mod = _ilu.module_from_spec(spec)
    spec.loader.exec_module(tr_mod)

    crate = tr_mod._build_fixture_crate(tmp_path)
    # Add realistic .git/HEAD + .git/index files and re-seal payload/crate manifests
    for repo_name in ("cft-llm", "cft-fp256"):
        gdir = crate / "source" / repo_name / ".git"
        gdir.mkdir(parents=True, exist_ok=True)
        (gdir / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
        (gdir / "index").write_bytes(b"DIRC\x00\x00\x00\x02initial-index-bytes")

    pm_old = json.loads((crate / "payload_manifest.json").read_text(encoding="utf-8"))
    pm = build_payload_manifest(
        crate,
        crate_version="1.0.0",
        crate_profile="audit",
        cft_llm_commit=pm_old["cft_llm_commit"],
        cft_fp256_commit=CFT_FP256_COMMIT,
    )
    pm["metadata"] = pm_old["metadata"]
    write_payload_manifest(crate, pm)
    _write_seal_layer(
        crate_dir=crate,
        crate_version="1.0.0",
        crate_profile="audit",
        date_published="2026-12-17",
        author=AuthorMetadata(),
        doi=None,
        payload_manifest=pm,
        include_adapters=False,
        sha256_sums={},
        external_adapter_sizes={},
        audits=[],
    )

    assert "source/cft-llm/.git/index" not in pm["files"]
    assert "source/cft-fp256/.git/index" not in pm["files"]
    assert "source/cft-llm/.git/HEAD" in pm["files"]
    assert "source/cft-fp256/.git/HEAD" in pm["files"]

    # Simulating `git status` refreshing stat-cache in .git/index MUST NOT break the seal
    (crate / "source" / "cft-llm" / ".git" / "index").write_bytes(b"DIRC\x00\x00\x00\x02refreshed-stat-cache")
    (crate / "source" / "cft-fp256" / ".git" / "index").write_bytes(b"DIRC\x00\x00\x00\x02refreshed-stat-cache")
    verify_manifests(crate)

    # Tampering with .git/HEAD MUST STILL fail loudly
    (crate / "source" / "cft-llm" / ".git" / "HEAD").write_text("deadbeef\n", encoding="utf-8")
    with pytest.raises(CrateIntegrityError) as ei:
        verify_manifests(crate)
    assert ei.value.code == "crate-manifest-mismatch"


# ---------------------------------------------------------------------------
# Round 2 F-10: Exact Fraction oracles at extreme magnitudes (~2^900 / 1e271)
# ---------------------------------------------------------------------------


def test_r2_f10_exact_fraction_oracles_at_extreme_magnitudes() -> None:
    import mpmath
    from cft_llm.benchmark.suite import _oracle_comp_sum3
    from cft_llm.benchmark.suite_v2 import _oracle_comp_lin3

    big = 2**900  # ~8.45e270: completely swamps fixed mpmath.workdps(100)!
    with mpmath.workdps(85):
        # 2*big + (-2*big + 3) + 2*1 = 5 exactly
        got_lin3 = _oracle_comp_lin3(Fraction(big), Fraction(-2 * big + 3), Fraction(1))
        assert got_lin3 == [mpmath.mpf(5)]

        # big + (-big) + 7/4 = 1.75 exactly
        got_sum3 = _oracle_comp_sum3(Fraction(big), Fraction(-big), Fraction(7, 4))
        assert got_sum3 == [mpmath.mpf("1.75")]

        # Also works when passed exact decimal string representations
        got_lin3_str = _oracle_comp_lin3("1e250", "-2e250", "3.5")
        assert got_lin3_str == [mpmath.mpf(7)]


# ---------------------------------------------------------------------------
# Round 3 F-02: Non-degenerate Chebyshev, cubic-map, clamp & smoothstep lanes
# ---------------------------------------------------------------------------


def test_r3_f02_degenerate_shortcuts_refused_and_references_pass() -> None:
    auth = load_authority()
    v21_tasks = {t.task_id: t for t in build_benchmark_v2_1()}
    heldout = load_heldout_hashes_v2()

    # Exact Claude Fable 5.2 shortcut programs that passed v2.0 (and previously v2.1)
    cheb_id = (
        "```cfta\n.format fp64\n.deposits 1\n.const ONE = 1.0\n.const ZERO = 0.0\n"
        "fma r3, r0, ONE, ZERO\ndeposit r3\nhalt\n```"
    )
    cubic_cfta_sgn = (
        "```cfta\n.format fp64\n.deposits 1\n.const ONE = 1.0\n"
        "repeat 12\ncopysign r3, ONE, r0\nendrep\ndeposit r3\nhalt\n```"
    )
    cubic_cftl_sgn = (
        "```cftl\nsystem sgn\nformat fp64\nround rne\nstate x\nstep map\n"
        "next x = x / sqrt(x * x)\n```"
    )

    v_cheb = v21_tasks["v2_cfta_spec_chebyshev_t5_fp64"].score_fn(auth, cheb_id, heldout)
    assert not v_cheb.passed and v_cheb.failure_code == "oracle-mismatch"

    v_ccfta = v21_tasks["v2_shared_spec_cubic_map_cfta"].score_fn(auth, cubic_cfta_sgn, heldout)
    assert not v_ccfta.passed and v_ccfta.failure_code == "oracle-mismatch"

    v_ccftl = v21_tasks["v2_shared_spec_cubic_map_cftl"].score_fn(auth, cubic_cftl_sgn, heldout)
    assert not v_ccftl.passed and v_ccftl.failure_code == "oracle-mismatch"

    # All 5 newly hardened tasks' own reference solutions must still pass v2.1
    for tid in (
        "v2_cfta_spec_chebyshev_t5_fp64",
        "v2_shared_spec_cubic_map_cfta",
        "v2_shared_spec_cubic_map_cftl",
        "cfta_spec_branchless_clamp_fp64",
        "v2_cfta_spec_smoothstep_fp64",
    ):
        vr = v21_tasks[tid].score_fn(auth, REFERENCE_SOLUTIONS_V2_1[tid], heldout)
        assert vr.passed, f"Reference failed hardened {tid}: {vr}"


# ---------------------------------------------------------------------------
# Round 3 F-03: Pure-Python Wilcoxon & deterministic bootstrap CI routines
# ---------------------------------------------------------------------------


def test_r3_f03_wilcoxon_and_bootstrap_ci_routines() -> None:
    from cft_llm.eval.stats import bootstrap_mean_diff_ci, wilcoxon_signed_rank_test

    xs = [0.0, 0.2, 0.4, 0.6, 1.0] * 18
    ys = [min(1.0, x + 0.2) for x in xs]
    w = wilcoxon_signed_rank_test(xs, ys)
    assert w["n_nonzero"] == 72
    assert w["p_value"] < 1e-6

    ci1 = bootstrap_mean_diff_ci(xs, ys, n_boot=2000, seed=2026, scale=100.0)
    ci2 = bootstrap_mean_diff_ci(xs, ys, n_boot=2000, seed=2026, scale=100.0)
    assert ci1 == ci2
    assert 0.0 < ci1["ci95_low"] <= ci1["point_estimate"] <= ci1["ci95_high"]


# ---------------------------------------------------------------------------
# Round 3 F-04: training_recipes.json populates all 18 local runs (0 nulls)
# ---------------------------------------------------------------------------


def test_r3_f04_training_recipes_populated_with_no_nulls(tmp_path: Path) -> None:
    from cft_llm.rocrate.builder import _collect_environment_lock

    auth = load_authority()
    env_dir = tmp_path / "environment"
    _collect_environment_lock(
        env_dir,
        repo_dir=REPO_ROOT,
        cft_fp256_dir=auth.repo_root,
        date_published="2026-12-18",
    )
    recipes = json.loads((env_dir / "training_recipes.json").read_text(encoding="utf-8"))
    runs = recipes["local_single_seed_runs"]
    assert len(runs) == 18
    for r in runs:
        assert r["dataset_sha256"], f"Null dataset_sha256 for {r}"
        assert r["hyperparams"], f"Null hyperparams for {r}"
        assert r["train_metrics"], f"Null train_metrics for {r}"

    # Verify the 6144 divergence note no longer falsely claims local SFT used 6144
    divs = {d["script"]: d for d in recipes["known_script_default_divergences"]}
    p3_note = divs["scripts/run_cloud_replication.sh"]
    assert p3_note["local_sft_max_seq_length"] == 8192
    assert "matching local SFT" not in p3_note["explanation"]


# ---------------------------------------------------------------------------
# Round 3 F-05: Dead code inside repeat 1 / repeat N body is defeated by CFG liveness
# ---------------------------------------------------------------------------


def test_r3_f05_dead_code_inside_repeat_body_defeated() -> None:
    auth = load_authority()
    v21_tasks = {t.task_id: t for t in build_benchmark_v2_1()}
    heldout = load_heldout_hashes_v2()

    # Exact Round 3 F-05 adversarial probe: unfused mul/add Horner with dead fma inside repeat 1
    unfused_rep1 = (
        "```cfta\n"
        ".format fp64\n"
        ".deposits 1\n"
        ".const C4 = 0.2\n"
        ".const C3 = -0.333333333333333333333\n"
        ".const C2 = 0.5\n"
        ".const C1 = -1.0\n"
        ".const C0 = 2.0\n"
        "repeat 1\n"
        "fma r3, r0, r1, r2\n"
        "mul r3, C4, r0\n"
        "add r3, r3, C3\n"
        "mul r3, r3, r0\n"
        "add r3, r3, C2\n"
        "mul r3, r3, r0\n"
        "add r3, r3, C1\n"
        "mul r3, r3, r0\n"
        "add r3, r3, C0\n"
        "endrep\n"
        "deposit r3\n"
        "halt\n"
        "```"
    )
    src1 = unfused_rep1.split("```cfta\n", 1)[1].rsplit("\n```", 1)[0]
    chk1, prog1 = verify_cfta(auth, src1)
    assert chk1.assemble_ok and prog1 is not None
    live_ops1, _, _ = analyze_cfta_live_opcodes(auth, prog1)
    assert "fma" not in live_ops1

    v1 = v21_tasks["shared_spec_horner4_cfta"].score_fn(auth, unfused_rep1, heldout)
    assert not v1.passed and v1.failure_code == "requirement-missing-live-op"

    # Also defeated when dead fma sits at the END of a repeat 4 body (overwritten at top of next iter!)
    dead_tail_rep4 = (
        ".format fp64\n"
        ".deposits 1\n"
        ".const ONE = 1.0\n"
        "repeat 4\n"
        "mul r3, r0, r0\n"
        "add r4, r3, ONE\n"
        "fma r3, r0, r1, r2\n"
        "endrep\n"
        "deposit r4\n"
        "halt\n"
    )
    chk2, prog2 = verify_cfta(auth, dead_tail_rep4)
    assert chk2.assemble_ok and prog2 is not None
    live_ops2, _, _ = analyze_cfta_live_opcodes(auth, prog2)
    assert "fma" not in live_ops2


# ---------------------------------------------------------------------------
# Round 3 F-07: load_authority refuses dirty working tree by error code
# ---------------------------------------------------------------------------


def test_r3_f07_load_authority_refuses_dirty_working_tree(tmp_path: Path) -> None:
    import shutil
    from cft_llm.authority import AuthorityDirtyError

    auth = load_authority()
    # Create a lightweight single-commit clone of the pinned authority in tmp_path
    clone_dir = tmp_path / "cft-fp256-dirty"
    subprocess.run(["git", "init", "-q", str(clone_dir)], check=True)
    subprocess.run(
        ["git", "-C", str(clone_dir), "fetch", "-q", "--depth", "1", auth.repo_root.resolve().as_uri(), "HEAD"],
        check=True,
    )
    subprocess.run(["git", "-C", str(clone_dir), "checkout", "-q", "--detach", "FETCH_HEAD"], check=True)

    # Clean clone loads cleanly
    clean_auth = load_authority(clone_dir)
    assert clean_auth.commit == auth.commit

    # Stripping POSIX +x mode bits (as Python zipfile.extractall() or NTFS does)
    # must NOT falsely trip AuthorityDirtyError
    sh_script = clone_dir / "formal" / "run.sh"
    if sh_script.is_file():
        sh_script.chmod(0o644)
        assert load_authority(clone_dir).commit == auth.commit

    # Uncommitted edit to authority source MUST raise AuthorityDirtyError (`authority-dirty-tree`)
    target = clone_dir / "python" / "cft_golden" / "softfloat.py"
    target.write_text(target.read_text(encoding="utf-8") + "\n# planted uncommitted edit\n", encoding="utf-8")
    with pytest.raises(AuthorityDirtyError) as ei:
        load_authority(clone_dir)
    assert ei.value.code == "authority-dirty-tree"


# ---------------------------------------------------------------------------
# Round 3 F-08: Strict .git/index allowlist catches planted artifacts/evals/.git/index
# ---------------------------------------------------------------------------


def test_r3_f08_planted_git_index_outside_source_repos_refused(tmp_path: Path) -> None:
    from cft_llm.rocrate.manifest import verify_manifests
    from cft_llm.rocrate.schema import CrateIntegrityError
    import importlib.util as _ilu

    spec = _ilu.spec_from_file_location("test_rocrate_helper", Path(__file__).with_name("test_rocrate.py"))
    assert spec and spec.loader
    tr_mod = _ilu.module_from_spec(spec)
    spec.loader.exec_module(tr_mod)

    crate = tr_mod._build_fixture_crate(tmp_path)
    planted = crate / "artifacts" / "evals" / ".git" / "index"
    planted.parent.mkdir(parents=True, exist_ok=True)
    planted.write_bytes(b"planted unhashed payload")
    with pytest.raises(CrateIntegrityError) as ei:
        verify_manifests(crate)
    assert ei.value.code == "crate-untracked-file"


# ---------------------------------------------------------------------------
# Round 3 F-09: _rewrite_sha256sums_text updates cft-llm-v1.0.0-paper.pdf digest
# ---------------------------------------------------------------------------


def test_r3_f09_sha256sums_rewrites_versioned_paper_pdf_line() -> None:
    from cft_llm.rocrate.builder import _rewrite_sha256sums_text

    old_sums = (
        "d5b8b2d3aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa6e18  cft-llm-v1.0.0-paper.pdf\n"
        "1111111111111111111111111111111111111111111111111111111111111111  cloud-eval-v2-182-runs.tar.gz\n"
        "2222222222222222222222222222222222222222222222222222222222222222  local-lora-adapters-18.tar.gz\n"
    )
    new_pdf_sha = "4f42b0e248d390610030394b9b9b21891fbd31bf110ebc9a1089d940320e1244"
    new_cloud_sha = "9999999999999999999999999999999999999999999999999999999999999999"
    rewritten = _rewrite_sha256sums_text(
        old_sums, sanitized_cloud_sha=new_cloud_sha, packaged_pdf_sha=new_pdf_sha
    )
    assert f"{new_pdf_sha}  source/cft-llm/docs/cft-llm.pdf" in rewritten
    assert "# Superseded v1.0.0 cft-llm-v1.0.0-paper.pdf SHA-256 (fea1609):" in rewritten
    assert f"{new_cloud_sha}  cloud-eval-v2-182-runs.tar.gz" in rewritten
    assert "2222222222222222222222222222222222222222222222222222222222222222  local-lora-adapters-18.tar.gz" in rewritten


# ---------------------------------------------------------------------------
# Round 4 F-01: repeat 1 non-loops and unread/overwritten stl slot aliasing
# ---------------------------------------------------------------------------


def test_r4_f01_repeat1_and_unread_stl_slot_aliasing_defeated() -> None:
    from cft_llm.verify.requirements import CftaRequirements, check_cfta_requirements

    auth = load_authority()

    # Exact Round 4 F-01 adversarial probe:
    # 1. Dead `recip_seed r7, r0; stl r7, 7` writes an unread scratch slot 7 while
    #    live code only reads slot 0 (`stl r3, 0; ldl r4, 0`).
    # 2. Straight-line `repeat 1 ... endrep` has no back-edge and must NOT mark
    #    `repeat` live or satisfy `require_scratch_in_loop`.
    probe_src = (
        ".format fp64\n"
        ".deposits 1\n"
        "recip_seed r7, r0\n"
        "stl r7, 7\n"
        "repeat 1\n"
        "add r3, r0, r1\n"
        "stl r3, 0\n"
        "ldl r4, 0\n"
        "endrep\n"
        "deposit r4\n"
        "halt\n"
    )
    chk, img = verify_cfta(auth, probe_src)
    assert chk.assemble_ok and img is not None
    live_ops, _, _ = analyze_cfta_live_opcodes(auth, img)
    assert "recip_seed" not in live_ops, f"Unread stl slot 7 falsely marked recip_seed live: {live_ops}"
    assert "repeat" not in live_ops, f"Vacuous repeat 1 falsely marked repeat live: {live_ops}"
    assert "endrep" not in live_ops

    ok_loop, fcode_loop, _ = check_cfta_requirements(
        auth,
        probe_src,
        chk,
        CftaRequirements(require_scratch_in_loop=True),
    )
    assert not ok_loop and fcode_loop == "requirement-scratch-outside-loop"

    # Overwritten same-slot store (`stl r7, 0` killed by unpredicated `stl r3, 0`)
    # must also defeat dead opcode feeding `r7`
    overwrite_src = (
        ".format fp64\n"
        ".deposits 1\n"
        "recip_seed r7, r0\n"
        "stl r7, 0\n"
        "add r3, r0, r1\n"
        "stl r3, 0\n"
        "ldl r4, 0\n"
        "deposit r4\n"
        "halt\n"
    )
    chk_ow, img_ow = verify_cfta(auth, overwrite_src)
    assert chk_ow.assemble_ok and img_ow is not None
    live_ow, _, _ = analyze_cfta_live_opcodes(auth, img_ow)
    assert "recip_seed" not in live_ow, f"Overwritten stl slot 0 falsely marked recip_seed live: {live_ow}"

    # Positive control: genuine repeat 2 loop with live scratch access still passes
    real_loop_src = (
        ".format fp64\n"
        ".deposits 1\n"
        "add r3, r0, r1\n"
        "repeat 2\n"
        "stl r3, 0\n"
        "ldl r4, 0\n"
        "add r3, r4, r1\n"
        "endrep\n"
        "deposit r3\n"
        "halt\n"
    )
    chk_ok, img_ok = verify_cfta(auth, real_loop_src)
    assert chk_ok.assemble_ok and img_ok is not None
    live_ok, _, _ = analyze_cfta_live_opcodes(auth, img_ok)
    assert {"repeat", "endrep", "stl", "ldl", "add", "deposit"}.issubset(live_ok)
    ok_real, _, _ = check_cfta_requirements(
        auth,
        real_loop_src,
        chk_ok,
        CftaRequirements(
            required_live_op_groups=(frozenset({"repeat"}),),
            require_scratch_in_loop=True,
        ),
    )
    assert ok_real


# ---------------------------------------------------------------------------
# Round 4 F-02: plot_cloud_v2.py labels aligned with README & stats_summary.json
# ---------------------------------------------------------------------------


def test_r4_f02_plot_cloud_v2_labels_aligned() -> None:
    from cft_llm.eval.plot_cloud_v2 import _exact_group_mean, _load_unrounded_group_means

    src = (REPO_ROOT / "cft_llm" / "eval" / "plot_cloud_v2.py").read_text(encoding="utf-8")
    assert "+8.6 pp vs 8B base" not in src
    assert "beats 14B base 72.2% at 3.5" not in src

    unr = _load_unrounded_group_means(REPO_ROOT / "docs" / "stats_summary.json")
    sft_g = {
        "phase": "train_multiseed",
        "model_key": "qwen3-1.7b",
        "arm": "combined",
        "stage": "sft",
        "max_new_tokens": 8192,
        "overall_mean_reward": {"mean": 0.4275},
    }
    grpo_g = {
        "phase": "train_multiseed",
        "model_key": "qwen3-1.7b",
        "arm": "combined",
        "stage": "grpo-v2",
        "max_new_tokens": 8192,
        "overall_mean_reward": {"mean": 0.4265},
    }
    sm = _exact_group_mean(sft_g, "overall_mean_reward", unr)
    gm = _exact_group_mean(grpo_g, "overall_mean_reward", unr)
    assert f"{sm:.3f}" == "0.428"
    assert f"{gm:.3f}" == "0.427"
    assert f"{gm - sm:+.3f}" == "-0.002"
    q8 = {
        "phase": "eval_multiseed",
        "model_key": "qwen3-8b",
        "arm": "base",
        "stage": "base",
        "max_new_tokens": 8192,
        "overall_pass_rate": {"mean": 0.3845},
    }
    assert f"{_exact_group_mean(q8, 'overall_pass_rate', unr) * 100.0:.1f}" == "38.4"
