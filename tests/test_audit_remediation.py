"""Regression & planted-fault negative-control tests for Round 1 audit findings (F-01..F-14)."""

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
