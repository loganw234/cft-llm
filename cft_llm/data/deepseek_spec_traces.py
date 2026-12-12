"""Generate mechanically verified DeepSeek-reasoner `<think>` traces for procedural `spec` tasks.

Takes verified procedural tasks (from `procedural_pool/{cftl,cfta}.jsonl`),
prompts `deepseek-reasoner` to solve each math/assembly spec from scratch, and
admits ONLY completions that score 1.0 under `GrpoRewardScorer` (exact
behavioral equivalence against the reference `cft-fp256` execution, exact format/
deposit/integrator agreement, instruction budget compliance, and zero collision
with `heldout_hashes.json`).
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

from ..authority import load_authority
from ..benchmark import load_heldout_hashes
from ..prompts import system_prompt_for
from ..train.rewards import GrpoRewardScorer
from ..verify import extract_program, verify_cfta, verify_cftl


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Distill verified DeepSeek reasoning traces on spec tasks.")
    parser.add_argument("--language", choices=("cftl", "cfta"), required=True)
    parser.add_argument("--input-pool", required=True, help="Input procedural JSONL pool.")
    parser.add_argument("--out-file", required=True, help="Output verified JSONL pool.")
    parser.add_argument("--limit", type=int, default=300, help="Maximum spec tasks to attempt.")
    parser.add_argument("--model", default="deepseek-reasoner")
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--max-tokens", type=int, default=8192)
    args = parser.parse_args(argv)

    api_key = os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        print("ERROR: DEEPSEEK_API_KEY environment variable is not set", file=sys.stderr)
        return 2

    from openai import OpenAI

    auth = load_authority()
    heldout = load_heldout_hashes()
    scorer = GrpoRewardScorer(auth, heldout_hashes=heldout, cftl_steps=16)
    sys_prompt = system_prompt_for(args.language)
    client = OpenAI(api_key=api_key, base_url="https://api.deepseek.com")

    in_rows = [
        json.loads(line)
        for line in Path(args.input_pool).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    # Keep spec and goal tasks (skip explore since deepseek_gen handles open-ended explore).
    spec_rows = [r for r in in_rows if r.get("family") in ("spec", "goal")]

    out_path = Path(args.out_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rej_path = out_path.with_suffix(".rejected.jsonl")

    done_source_ids: set[str] = set()
    seen_hashes: set[str] = set()
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                if row.get("source_task_id"):
                    done_source_ids.add(row["source_task_id"])
                if row.get("canonical_hash"):
                    seen_hashes.add(row["canonical_hash"])

    todo = [r for r in spec_rows if r["id"] not in done_source_ids][: args.limit]
    if not todo:
        print(f"== Nothing left to generate for {args.language} (already done={len(done_source_ids)}) ==")
        return 0

    def _solve_one(rec: dict[str, Any]) -> dict[str, Any]:
        t0 = time.time()
        try:
            resp = client.chat.completions.create(
                model=args.model,
                messages=[
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": rec["prompt"]},
                ],
                max_tokens=args.max_tokens,
            )
            msg = resp.choices[0].message
            return {
                "rec": rec,
                "content": msg.content or "",
                "reasoning": getattr(msg, "reasoning_content", None) or "",
                "usage": resp.usage.model_dump() if resp.usage else {},
                "seconds": round(time.time() - t0, 2),
                "error": None,
            }
        except Exception as exc:
            return {
                "rec": rec,
                "content": "",
                "reasoning": "",
                "usage": {},
                "seconds": round(time.time() - t0, 2),
                "error": f"{type(exc).__name__}: {exc}",
            }

    accepted = 0
    reject_counts: Counter[str] = Counter()
    total_in = 0
    total_cached = 0
    total_out = 0

    with (
        out_path.open("a", encoding="utf-8") as fout,
        rej_path.open("a", encoding="utf-8") as frej,
        ThreadPoolExecutor(max_workers=args.workers) as pool,
    ):
        futures = [pool.submit(_solve_one, r) for r in todo]
        for done_n, fut in enumerate(as_completed(futures), 1):
            res = fut.result()
            rec = res["rec"]
            u = res["usage"]
            total_in += int(u.get("prompt_tokens", 0))
            total_cached += int(u.get("prompt_cache_hit_tokens", 0))
            total_out += int(u.get("completion_tokens", 0))

            if res["error"]:
                reject_counts["api-error"] += 1
                frej.write(json.dumps({"id": rec["id"], "reason": "api-error", "error": res["error"]}) + "\n")
                frej.flush()
            else:
                # Score strictly against exact reference execution via GrpoRewardScorer!
                rew, code_str = scorer.score(res["content"], rec)
                if rew < 1.0:
                    reject_counts[code_str] += 1
                    frej.write(
                        json.dumps(
                            {
                                "id": rec["id"],
                                "reason": code_str,
                                "reward": rew,
                                "content": res["content"],
                                "usage": u,
                            }
                        )
                        + "\n"
                    )
                    frej.flush()
                else:
                    ext = extract_program(res["content"], expected_lang=args.language)
                    assert ext.ok
                    if args.language == "cftl":
                        chk, _g = verify_cftl(auth, ext.source, do_compile=False)
                        c_hash = chk.graph_sha256
                        s_hash = None
                    else:
                        chk, _p = verify_cfta(auth, ext.source)
                        c_hash = chk.image_sha256
                        s_hash = chk.structure_sha256

                    if not c_hash or c_hash in heldout or (s_hash and s_hash in heldout):
                        reject_counts["heldout-collision"] += 1
                    elif c_hash in seen_hashes:
                        reject_counts["duplicate"] += 1
                    else:
                        seen_hashes.add(c_hash)
                        assistant_text = (
                            f"<think>\n{res['reasoning'].strip()}\n</think>\n\n```{args.language}\n{ext.source.rstrip()}\n```"
                            if res["reasoning"].strip()
                            else f"```{args.language}\n{ext.source.rstrip()}\n```"
                        )
                        out_rec: dict[str, Any] = {
                            "id": f"ds_spec_{args.language}_{rec['id']}",
                            "source_task_id": rec["id"],
                            "source": f"deepseek-spec:{args.model}",
                            "template": rec.get("template", "spec"),
                            "family": rec.get("family", "spec"),
                            "language": args.language,
                            "canonical_hash": c_hash,
                            "structure_hash": s_hash,
                            "prompt": rec["prompt"],
                            "code": ext.source,
                            "messages": [
                                {"role": "system", "content": sys_prompt},
                                {"role": "user", "content": rec["prompt"]},
                                {"role": "assistant", "content": assistant_text},
                            ],
                            "metrics": rec.get("metrics", {}),
                            "usage": u,
                        }
                        if "grpo_oracle" in rec:
                            out_rec["grpo_oracle"] = rec["grpo_oracle"]
                        fout.write(json.dumps(out_rec) + "\n")
                        fout.flush()
                        accepted += 1

            if done_n % 15 == 0 or done_n == len(todo):
                print(
                    f"  [{done_n}/{len(todo)}] accepted={accepted} rejected={dict(reject_counts)} "
                    f"tokens(in={total_in}, cached={total_cached}, out={total_out})"
                )
                sys.stdout.flush()

    print(
        f"== DeepSeek spec-traces {args.language} complete: accepted={accepted}/{len(todo)}, "
        f"rejections={dict(reject_counts)}, out={out_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
