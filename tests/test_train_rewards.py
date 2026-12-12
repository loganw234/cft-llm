"""Unit & negative-control tests for the verifiable GRPO reward scorer."""

from __future__ import annotations

from cft_llm.authority import load_authority
from cft_llm.benchmark import load_heldout_hashes
from cft_llm.data.procedural import generate_verified_cfta_pool, generate_verified_cftl_pool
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
