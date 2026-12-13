"""Unit & negative-control tests for the verifiable GRPO reward scorer."""

from __future__ import annotations

from cft_llm.authority import load_authority
from cft_llm.benchmark import load_heldout_hashes
from cft_llm.data.procedural import generate_verified_cfta_pool, generate_verified_cftl_pool
from cft_llm.train.prompt_select import select_grpo_prompts
from cft_llm.train.rewards import GrpoRewardScorer, make_trl_reward_fn


def test_grpo_cftl_reward_ordering_and_controls() -> None:
    auth = load_authority()
    heldout = load_heldout_hashes()
    recs, _ = generate_verified_cftl_pool(auth, 6, seed=314, heldout_hashes=heldout)
    spec_rec = next(r for r in recs if r["family"] == "spec")
    scorer = GrpoRewardScorer(auth, heldout_hashes=heldout, cftl_steps=12)

    # 1. Reference completion must score 1.0.
    good = f"<think>\nVerified.\n</think>\n\n```cftl\n{spec_rec['code']}```"
    r_good, c_good = scorer.score(good, spec_rec)
    assert r_good == 1.0 and c_good == "ok"

    # 2. Unclosed <think> must get 0.0 (never reward truncated thinking).
    r_trunc, c_trunc = scorer.score("<think>\nstill thinking...", spec_rec)
    assert r_trunc == 0.0 and c_trunc == "unclosed-think"

    # 3. Syntax error gets low partial credit (0.10).
    r_bad_syn, _ = scorer.score("<think>x</think>\n```cftl\nsystem broken\nformat fp999\n```", spec_rec)
    assert r_bad_syn == 0.10

    # 4. Planted held-out collision gets 0.0!
    poison_heldout = heldout | {spec_rec["canonical_hash"]}
    r_leak, c_leak = GrpoRewardScorer(auth, heldout_hashes=poison_heldout).score(good, spec_rec)
    assert r_leak == 0.0 and c_leak == "heldout-collision"

    # 5. Compiling program with wrong dynamics must be strictly penalized (< 0.70).
    wrong_lines = []
    mutated = False
    for ln in spec_rec["code"].splitlines():
        if not mutated and (ln.startswith("d/dt ") or ln.startswith("next ")):
            lhs = ln.split("=", 1)[0]
            wrong_lines.append(f"{lhs}= 0")
            mutated = True
        else:
            wrong_lines.append(ln)
    wrong_src = "\n".join(wrong_lines) + "\n"
    r_wrong, c_wrong = scorer.score(f"<think>ok</think>\n```cftl\n{wrong_src}```", spec_rec)
    assert r_wrong < 0.70, f"expected wrong dynamics < 0.70, got {r_wrong} ({c_wrong})"


def test_grpo_cfta_reward_ordering_and_trl_wrapper() -> None:
    auth = load_authority()
    heldout = load_heldout_hashes()
    recs, _ = generate_verified_cfta_pool(auth, 6, seed=271, heldout_hashes=heldout)
    rec = recs[0]
    scorer = GrpoRewardScorer(auth, heldout_hashes=heldout)

    # 1. Exact reference gets 1.0.
    good = f"<think>done</think>\n```cfta\n{rec['code']}```"
    r_good, c_good = scorer.score(good, rec)
    assert r_good == 1.0 and c_good == "ok"

    # 2. Assembling program that deposits wrong constant (0) must get < 0.70.
    fmt = rec["metrics"]["fmt"]
    n_dep = rec["metrics"]["max_deposits"]
    wrong_cfta = (
        f".format {fmt}\n.deposits {n_dep}\n.const Z = 0.0\n.reg z = r3\nadd z, Z, Z\n"
        + ("deposit z\n" * n_dep)
        + "halt\n"
    )
    r_wrong, c_wrong = scorer.score(f"<think>ok</think>\n```cfta\n{wrong_cfta}```", rec)
    assert r_wrong < 0.70, f"expected wrong deposits < 0.70, got {r_wrong} ({c_wrong})"

    # 3. TRL wrapper handles both plain strings and conversational message dicts.
    trl_fn = make_trl_reward_fn(auth, {rec["id"]: rec}, heldout_hashes=heldout)
    out = trl_fn(
        prompts=[[], []],
        completions=[good, [{"role": "assistant", "content": "<think>cutoff"}]],
        task_id=[rec["id"], rec["id"]],
    )
    assert out == [1.0, 0.0]


def test_grpo_cftl_goal_mechanical_scoring_and_concise_bonus() -> None:
    auth = load_authority()
    heldout = load_heldout_hashes()
    goal_rec = {
        "id": "unit_goal_prec_map",
        "language": "cftl",
        "family": "goal",
        "template": "goal_prec_map",
        "prompt": "Design a bounded discrete map whose fp64 and fp256 orbits diverge by >= 0.01 within 80 steps.",
        "code": "unused_reference_should_not_be_required_for_goal",
    }
    scorer = GrpoRewardScorer(auth, heldout_hashes=heldout, concise_bonus=0.10)

    # 1. Original chaotic logistic map (r=3.97) satisfies precision divergence mechanically!
    chaotic_map = (
        "system chaotic_div_unit\n"
        "format fp64\n"
        "round rne\n"
        "step map\n"
        "state x\n"
        "param r = 3.97\n"
        "next x = r * x * (1 - x)\n"
    )
    short_good = f"<think>Use chaotic r=3.97 logistic map.</think>\n```cftl\n{chaotic_map}```"
    long_good = f"<think>{'x' * 12000}</think>\n```cftl\n{chaotic_map}```"
    r_short, c_short = scorer.score(short_good, goal_rec)
    r_long, c_long = scorer.score(long_good, goal_rec)
    assert c_short == "ok" and c_long == "ok"
    assert 1.0 < r_short <= 1.101
    assert 1.0 <= r_long < r_short, f"concise pass must outrank verbose pass: {r_short} vs {r_long}"

    # 2. Negative control: contracting map fails goal AND receives ZERO concise bonus.
    contracting_map = (
        "system trivial_contract_unit\n"
        "format fp64\n"
        "round rne\n"
        "step map\n"
        "state x\n"
        "param a = 0.5\n"
        "next x = a * x\n"
    )
    r_fail, c_fail = scorer.score(f"<think>short</think>\n```cftl\n{contracting_map}```", goal_rec)
    r_fail_nobonus, _ = GrpoRewardScorer(auth, heldout_hashes=heldout, concise_bonus=0.0).score(
        f"<think>short</think>\n```cftl\n{contracting_map}```", goal_rec
    )
    assert r_fail < 1.0 and c_fail == "insufficient-divergence"
    assert r_fail == r_fail_nobonus, "concise_bonus must NEVER reward non-passing completions"


def test_stratified_grpo_prompt_selection_preserves_long_goal_family() -> None:
    rows = []
    # 30 short spec prompts (3k chars) + 30 long goal prompts (18k chars) across 2 languages.
    for i in range(30):
        rows.append(
            {
                "id": f"spec_{i}",
                "language": "cftl" if i % 2 == 0 else "cfta",
                "family": "spec",
                "messages": [{"role": "assistant", "content": "a" * 3000}],
            }
        )
        rows.append(
            {
                "id": f"goal_{i}",
                "language": "cftl" if i % 2 == 0 else "cfta",
                "family": "goal",
                "messages": [{"role": "assistant", "content": "b" * (16000 + i * 100)}],
            }
        )
    # Flat filter at 14k drops ALL 30 goals.
    flat_kept, flat_counts = select_grpo_prompts(rows, max_ref_assistant_chars=14000, stratified_per_family=0)
    assert flat_counts.get("goal", 0) == 0 and len(flat_kept) == 30

    # Stratified filter preserves balanced goal prompts (both languages) even when > 14k.
    strat_kept, strat_counts = select_grpo_prompts(rows, max_ref_assistant_chars=14000, stratified_per_family=20, seed=42)
    assert strat_counts["spec"] == 20 and strat_counts["goal"] == 20
    assert len(strat_kept) == 40
    goal_langs = {r["language"] for r in strat_kept if r["family"] == "goal"}
    assert goal_langs == {"cftl", "cfta"}
