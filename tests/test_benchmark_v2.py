"""Structural integrity, anti-leakage, and negative controls for benchmark_v2 (90 tasks)."""

from __future__ import annotations

import json

from cft_llm.authority import load_authority
from cft_llm.benchmark import (
    REFERENCE_SOLUTIONS,
    REFERENCE_SOLUTIONS_V2,
    build_benchmark,
    build_benchmark_v2,
    build_benchmark_v2_new,
    load_heldout_hashes_v2,
)
from cft_llm.benchmark.freeze_v2 import MANIFEST_V2_PATH
from cft_llm.eval.eval_api import _summarize as summarize_api


def test_benchmark_v2_exact_3x_symmetry_and_nested_v1() -> None:
    v1 = build_benchmark()
    v2_new = build_benchmark_v2_new()
    v2 = build_benchmark_v2()

    assert len(v1) == 30
    assert len(v2_new) == 60
    assert len(v2) == 90
    assert [t.task_id for t in v2[:30]] == [t.task_id for t in v1]
    assert len({t.task_id for t in v2}) == 90

    # Exact 3x scaling of every cell in benchmark_v1.
    assert sum(1 for t in v2 if t.language == "cftl") == 45
    assert sum(1 for t in v2 if t.language == "cfta") == 45
    assert sum(1 for t in v2 if t.family == "spec") == 48
    assert sum(1 for t in v2 if t.family == "goal") == 24
    assert sum(1 for t in v2 if t.family == "explore") == 18
    assert sum(1 for t in v2 if t.slice_name == "shared") == 18
    assert sum(1 for t in v2 if t.slice_name == "cftl-native") == 36
    assert sum(1 for t in v2 if t.slice_name == "cfta-native") == 36

    # Every shared pair must have exactly one cftl and one cfta task.
    pairs: dict[str, set[str]] = {}
    for t in v2:
        if t.slice_name == "shared":
            assert t.shared_pair_id is not None
            pairs.setdefault(t.shared_pair_id, set()).add(t.language)
    assert len(pairs) == 9
    for pid, langs in pairs.items():
        assert langs == {"cftl", "cfta"}, f"pair {pid} missing language: {langs}"

    # Frozen manifest must exist, cover all 90 tasks, and record 4,689 audited training rows.
    assert MANIFEST_V2_PATH.exists()
    manifest = json.loads(MANIFEST_V2_PATH.read_text(encoding="utf-8"))
    assert manifest["n_tasks"] == 90
    assert manifest["n_v1_tasks"] == 30
    assert manifest["n_v2_new_tasks"] == 60
    assert manifest["training_corpus_rows_audited"] >= 4600
    assert len(manifest["v2_new_reference_hashes"]) == 60


def test_benchmark_v2_reference_spot_checks_pass() -> None:
    auth = load_authority()
    by_id = {t.task_id: t for t in build_benchmark_v2()}
    all_refs = {**REFERENCE_SOLUTIONS, **REFERENCE_SOLUTIONS_V2}
    sample_ids = (
        "v2_shared_spec_cubic_map_cftl",
        "v2_shared_spec_cubic_map_cfta",
        "v2_cftl_spec_fpu_ring6_sv",
        "v2_cfta_spec_twosum3_fp64",
        "v2_cftl_goal_prec_div_map_2d",
        "v2_cfta_goal_hypot3_no_overflow",
        "v2_cftl_explore_coupled_map_lattice",
        "v2_cfta_explore_scratch_moving_avg",
    )
    for tid in sample_ids:
        verdict = by_id[tid].score_fn(auth, all_refs[tid], frozenset())
        assert verdict.passed, f"{tid} reference failed: {verdict.failure_code} ({verdict.failure_detail})"


def test_negative_control_v2_explore_rejects_heldout_copies() -> None:
    auth = load_authority()
    heldout = load_heldout_hashes_v2()
    assert len(heldout) > 160
    for task in build_benchmark_v2_new():
        if task.family != "explore":
            continue
        ref = REFERENCE_SOLUTIONS_V2[task.task_id]
        verdict = task.score_fn(auth, ref, heldout)
        assert not verdict.passed, f"{task.task_id} accepted its own held-out reference as novel!"
        assert verdict.failure_code in ("duplicate-canonical-graph", "duplicate-structure")


def test_negative_control_v2_mutated_specs_fail() -> None:
    auth = load_authority()
    by_id = {t.task_id: t for t in build_benchmark_v2_new()}

    # Perturb parameter in CFTL spec -> stays bounded and must fail oracle-mismatch.
    bad_cftl = REFERENCE_SOLUTIONS_V2["v2_shared_spec_cubic_map_cftl"].replace("param b = 1/2", "param b = 1/3")
    v1 = by_id["v2_shared_spec_cubic_map_cftl"].score_fn(auth, bad_cftl, frozenset())
    assert not v1.passed
    assert v1.failure_code == "oracle-mismatch"

    # Mutate constant in CFTA spec -> must fail oracle-mismatch.
    bad_cfta = REFERENCE_SOLUTIONS_V2["v2_cfta_spec_chebyshev_t5_fp64"].replace("NC20 = -20.0", "NC20 = -19.0")
    v2 = by_id["v2_cfta_spec_chebyshev_t5_fp64"].score_fn(auth, bad_cfta, frozenset())
    assert not v2.passed
    assert v2.failure_code == "oracle-mismatch"


def test_summarize_emits_by_subset_for_v2() -> None:
    rows = [
        {"family": "spec", "language": "cftl", "slice_name": "shared", "subset": "v1", "passed": True, "reward": 1.0, "failure_code": None},
        {"family": "goal", "language": "cfta", "slice_name": "cfta-native", "subset": "v2_new", "passed": False, "reward": 0.4, "failure_code": "oracle-mismatch"},
    ]
    out = summarize_api(rows)
    assert "by_subset" in out
    assert out["by_subset"]["v1"]["passed"] == 1
    assert out["by_subset"]["v2_new"]["passed"] == 0
    assert out["by_subset"]["v2_new"]["mean_reward"] == 0.4


def test_cloud_helper_aggregate_eval_summaries(tmp_path) -> None:
    from cft_llm.eval.cloud_helper import aggregate_eval_summaries

    paths = []
    for seed, pr, rw, unclosed in ((42, 0.50, 0.55, 10), (43, 0.56, 0.60, 8), (44, 0.52, 0.58, 9)):
        d = tmp_path / "eval_multiseed" / f"run_seed{seed}"
        d.mkdir(parents=True)
        p = d / "summary.json"
        p.write_text(
            json.dumps(
                {
                    "model_key": "qwen3-4b",
                    "arm": "combined",
                    "stage": "grpo",
                    "suite": "v2",
                    "seed": seed,
                    "gen_kwargs": {"max_new_tokens": 8192},
                    "scores": {
                        "overall": {"n": 90, "passed": int(pr * 90), "pass_rate": pr, "mean_reward": rw},
                        "by_language": {
                            "cftl": {"n": 45, "passed": 30, "pass_rate": 0.6667, "mean_reward": 0.70},
                            "cfta": {"n": 45, "passed": 15, "pass_rate": 0.3333, "mean_reward": 0.40},
                        },
                        "by_subset": {
                            "v1": {"n": 30, "passed": 15, "pass_rate": 0.50, "mean_reward": 0.55},
                            "v2_new": {"n": 60, "passed": 32, "pass_rate": 0.5333, "mean_reward": 0.58},
                        },
                        "failure_codes": {"unclosed-think": unclosed},
                    },
                }
            ),
            encoding="utf-8",
        )
        paths.append(p)

    agg = aggregate_eval_summaries(paths)
    assert agg["n_groups"] == 1
    g = agg["groups"][0]
    assert g["phase"] == "eval_multiseed"
    assert g["n_seeds"] == 3
    assert g["n_tasks_per_seed"] == 90
    assert abs(g["overall_pass_rate"]["mean"] - 0.5267) < 1e-3
    assert g["overall_pass_rate"]["std"] > 0
    assert g["v1_subset_pass_rate"]["mean"] == 0.5
    assert g["unclosed_think_count"]["mean"] == 9.0


def test_cloud_helper_pass_at_k_exact(tmp_path) -> None:
    from cft_llm.eval.cloud_helper import aggregate_eval_summaries

    # 5 seeds x 2 tasks: task A passes 5/5 (1.0), task B passes 1/5 (pass@1=0.2, pass@3=0.6, pass@5=1.0).
    paths = []
    for seed_idx in range(5):
        d = tmp_path / "eval_multiseed" / f"run_seed{42 + seed_idx}"
        d.mkdir(parents=True)
        b_pass = seed_idx == 2
        recs = [
            {"task_id": "t_a", "language": "cftl", "family": "spec", "subset": "v1", "passed": True},
            {"task_id": "t_b", "language": "cfta", "family": "goal", "subset": "v2_new", "passed": b_pass},
        ]
        (d / "results.jsonl").write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")
        p = d / "summary.json"
        pr = 1.0 if b_pass else 0.5
        p.write_text(
            json.dumps(
                {
                    "model_key": "qwen3-4b",
                    "arm": "combined",
                    "stage": "grpo",
                    "suite": "v2",
                    "seed": 42 + seed_idx,
                    "gen_kwargs": {"max_new_tokens": 8192},
                    "scores": {
                        "overall": {"n": 2, "passed": 2 if b_pass else 1, "pass_rate": pr, "mean_reward": pr},
                        "by_language": {
                            "cftl": {"n": 1, "passed": 1, "pass_rate": 1.0, "mean_reward": 1.0},
                            "cfta": {"n": 1, "passed": int(b_pass), "pass_rate": float(b_pass), "mean_reward": float(b_pass)},
                        },
                        "failure_codes": {},
                    },
                }
            ),
            encoding="utf-8",
        )
        paths.append(p)

    agg = aggregate_eval_summaries(paths)
    pk = agg["groups"][0]["pass_at_k"]
    assert pk["n_samples_per_task"] == 5
    # Mean across [1.0, 0.2] = 0.6, [1.0, 0.6] = 0.8, [1.0, 1.0] = 1.0
    assert pk["overall"]["pass@1"] == 0.6
    assert pk["overall"]["pass@3"] == 0.8
    assert pk["overall"]["pass@5"] == 1.0
    assert pk["by_language"]["cfta"]["pass@5"] == 1.0
    assert pk["by_subset"]["v2_new"]["pass@3"] == 0.6
