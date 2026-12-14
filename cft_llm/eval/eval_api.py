"""Evaluate an OpenAI-compatible API frontier model (e.g. DeepSeek) on the frozen 30-task benchmark.

Zero-shot pass@1, zero tools, identical system prompts, identical 8,192-token cap,
and identical mechanical cft-fp256 verification as `cft_llm.eval.runner`.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import sys
import time
from typing import Any
import urllib.request

from ..authority import CFT_FP256_COMMIT, DEFAULT_WORK_DIR, load_authority
from ..benchmark import (
    build_benchmark,
    build_benchmark_v2,
    load_heldout_hashes,
    load_heldout_hashes_v2,
)
from ..benchmark.freeze import MANIFEST_PATH
from ..benchmark.freeze_v2 import MANIFEST_V2_PATH
from ..prompts import prompt_bundle_sha256


def _summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    def _agg(rows: list[dict[str, Any]]) -> dict[str, Any]:
        if not rows:
            return {"n": 0, "passed": 0, "pass_rate": 0.0, "mean_reward": 0.0}
        n = len(rows)
        passed = sum(1 for r in rows if r["passed"])
        mean_rew = sum(r["reward"] for r in rows) / n
        return {
            "n": n,
            "passed": passed,
            "pass_rate": round(passed / n, 4),
            "mean_reward": round(mean_rew, 4),
        }

    by_family: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_language: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_slice: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_cell: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_subset: dict[str, list[dict[str, Any]]] = defaultdict(list)
    failure_codes: Counter[str] = Counter()
    for r in records:
        by_family[r["family"]].append(r)
        by_language[r["language"]].append(r)
        by_slice[r["slice_name"]].append(r)
        by_cell[f"{r['language']}:{r['family']}"].append(r)
        if r.get("subset"):
            by_subset[r["subset"]].append(r)
        if not r["passed"] and r["failure_code"]:
            failure_codes[r["failure_code"]] += 1
    out: dict[str, Any] = {
        "overall": _agg(records),
        "by_family": {k: _agg(by_family[k]) for k in ("spec", "goal", "explore")},
        "by_language": {k: _agg(by_language[k]) for k in ("cftl", "cfta")},
        "by_slice": {k: _agg(by_slice[k]) for k in ("shared", "cftl-native", "cfta-native")},
        "by_cell": {k: _agg(v) for k, v in sorted(by_cell.items())},
        "failure_codes": dict(failure_codes.most_common()),
    }
    if by_subset:
        out["by_subset"] = {k: _agg(v) for k, v in sorted(by_subset.items())}
    return out


def _call_chat_api(
    base_url: str,
    api_key: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    max_tokens: int,
    temperature: float | None,
    timeout: int = 300,
) -> tuple[str, dict[str, Any]]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "max_tokens": max_tokens,
    }
    if temperature is not None and "reasoner" not in model:
        payload["temperature"] = temperature
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    last_exc: Exception | None = None
    data = None
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            break
        except Exception as exc:
            last_exc = exc
            if attempt < 2:
                time.sleep(2.0 * (attempt + 1))
    if data is None:
        assert last_exc is not None
        raise last_exc
    msg = data["choices"][0]["message"]
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or ""
    finish_reason = data["choices"][0].get("finish_reason")
    if reasoning:
        if finish_reason == "length" and not content.strip():
            # Hit token cap mid-thought (exact equivalent of unclosed <think>).
            raw = f"<think>\n{reasoning}"
        else:
            raw = f"<think>\n{reasoning}\n</think>\n\n{content}"
    else:
        raw = content
    usage = data.get("usage") or {}
    usage["finish_reason"] = finish_reason
    return raw, usage


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Zero-shot API benchmark evaluator (e.g. DeepSeek).")
    parser.add_argument("--suite", choices=("v1", "v2"), default="v1", help="Benchmark suite (v1=30 tasks, v2=90 tasks).")
    parser.add_argument("--model", required=True, help="API model name (e.g. deepseek-reasoner, deepseek-chat).")
    parser.add_argument("--base-url", default="https://api.deepseek.com/v1")
    parser.add_argument("--api-key-env", default="DEEPSEEK_API_KEY")
    parser.add_argument("--no-auth", action="store_true", help="Allow keyless local OpenAI-compatible servers.")
    parser.add_argument("--model-slug", default=None, help="Optional short model key for output paths & summary.json.")
    parser.add_argument("--max-new-tokens", type=int, default=8192)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args(argv)

    api_key = "" if args.no_auth else os.environ.get(args.api_key_env, "").strip()
    if not args.no_auth and not api_key:
        raise RuntimeError(f"api-key-missing: set {args.api_key_env} in environment (or pass --no-auth)")

    auth = load_authority()
    v1_ids = {t.task_id for t in build_benchmark()}
    if args.suite == "v2":
        manifest = json.loads(MANIFEST_V2_PATH.read_text(encoding="utf-8"))
        manifest_sha = manifest["benchmark_v2_manifest_sha256"]
        heldout_hashes = load_heldout_hashes_v2()
        tasks = list(build_benchmark_v2())
    else:
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        manifest_sha = manifest.get("benchmark_manifest_sha256")
        heldout_hashes = load_heldout_hashes()
        tasks = list(build_benchmark())

    ts = time.strftime("%Y%m%d-%H%M%S")
    model_slug = args.model_slug or args.model.replace("/", "_").replace(":", "_")
    suite_tag = f"-{args.suite}" if args.suite != "v1" else ""
    out_dir = (
        Path(args.out_dir)
        if args.out_dir
        else DEFAULT_WORK_DIR / "runs" / "eval_frontier" / f"{ts}-{model_slug}-base-tok{args.max_new_tokens}{suite_tag}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "results.jsonl"
    summary_path = out_dir / "summary.json"

    print(f"== Frontier API Eval: model={args.model} tasks={len(tasks)} max_tokens={args.max_new_tokens} workers={args.workers}")
    sys.stdout.flush()

    t_all = time.time()

    def _run_task(task: Any) -> dict[str, Any]:
        t0 = time.time()
        try:
            raw, usage = _call_chat_api(
                args.base_url,
                api_key,
                args.model,
                task.system_prompt(),
                task.prompt,
                args.max_new_tokens,
                args.temperature,
                timeout=args.timeout,
            )
            api_err = None
        except Exception as exc:
            raw = ""
            usage = {}
            api_err = f"{type(exc).__name__}: {exc}"
        dt = round(time.time() - t0, 2)
        verdict = task.score_fn(auth, raw, heldout_hashes)
        return {
            "task_id": task.task_id,
            "subset": "v1" if task.task_id in v1_ids else "v2_new",
            "family": task.family,
            "language": task.language,
            "slice_name": task.slice_name,
            "shared_pair_id": task.shared_pair_id,
            "passed": verdict.passed,
            "reward": verdict.reward,
            "failure_code": verdict.failure_code if not api_err else "api-error",
            "failure_detail": verdict.failure_detail if not api_err else api_err,
            "canonical_hash": verdict.canonical_hash,
            "metrics": verdict.metrics,
            "usage": usage,
            "seconds": dt,
            "raw_completion": raw,
        }

    records_by_id: dict[str, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(_run_task, t): t for t in tasks}
        for fut in as_completed(futs):
            rec = fut.result()
            records_by_id[rec["task_id"]] = rec
            status_str = "PASS" if rec["passed"] else f"FAIL({rec['failure_code']})"
            ctok = rec["usage"].get("completion_tokens", 0)
            print(f"   {rec['task_id']:<36s} {status_str:<28s} rew={rec['reward']:.2f} tok={ctok} ({rec['seconds']}s)")
            sys.stdout.flush()

    records = [records_by_id[t.task_id] for t in tasks]
    results_path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

    scores = _summarize(records)
    comp_toks = [int((r.get("usage") or {}).get("completion_tokens") or 0) for r in records]
    n_over_8k = sum(1 for c in comp_toks if c > 8192)
    token_stats = {
        "avg_completion_tokens": round(sum(comp_toks) / max(len(comp_toks), 1), 1),
        "max_completion_tokens": max(comp_toks) if comp_toks else 0,
        "n_over_8192": n_over_8k,
    }
    scores_capped_8192 = None
    if args.max_new_tokens > 8192:
        capped_records = []
        for r in records:
            ctok = int((r.get("usage") or {}).get("completion_tokens") or 0)
            if ctok > 8192:
                cr = dict(r)
                cr["passed"] = False
                cr["reward"] = 0.0
                cr["failure_code"] = "unclosed-think"
                cr["failure_detail"] = f"exceeded 8192-token cutoff ({ctok} tokens)"
                capped_records.append(cr)
            else:
                capped_records.append(r)
        scores_capped_8192 = _summarize(capped_records)

    wall_s = round(time.time() - t_all, 2)
    summary = {
        "timestamp": ts,
        "cft_fp256_commit": CFT_FP256_COMMIT,
        "suite": args.suite,
        "benchmark_manifest_sha256": manifest_sha,
        "prompt_bundle_sha256": prompt_bundle_sha256(),
        "model_key": model_slug,
        "model_id": args.model,
        "arm": "frontier",
        "stage": "base",
        "wall_seconds": wall_s,
        "gen_kwargs": {"max_new_tokens": args.max_new_tokens, "temperature": args.temperature},
        "token_stats": token_stats,
        "scores": scores,
    }
    if scores_capped_8192 is not None:
        summary["scores_capped_8192"] = scores_capped_8192
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    ov = scores["overall"]
    print(f"\n== SUMMARY ({args.model}, suite={args.suite}, max_tok={args.max_new_tokens}) ==")
    print(f"   native:      {ov['passed']}/{ov['n']} ({ov['pass_rate']*100:.1f}%) mean_reward={ov['mean_reward']:.3f} | tok avg={token_stats['avg_completion_tokens']} max={token_stats['max_completion_tokens']} (>8k: {n_over_8k})")
    if scores_capped_8192 is not None:
        cov = scores_capped_8192["overall"]
        print(f"   strict<=8k:  {cov['passed']}/{cov['n']} ({cov['pass_rate']*100:.1f}%) mean_reward={cov['mean_reward']:.3f}")
    if "by_subset" in scores:
        print(f"   by_subset:   {scores['by_subset']}")
    print(f"   by_language: {scores['by_language']}")
    print(f"   by_family:   {scores['by_family']}")
    print(f"   failures:    {scores['failure_codes']}")
    print(f"   wall={wall_s}s saved={summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
