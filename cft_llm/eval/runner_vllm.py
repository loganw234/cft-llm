"""High-throughput vLLM benchmark evaluator for cft-llm (H100 / H200 / A100).

Produces the exact same `results.jsonl` and `summary.json` schema as `cft_llm.eval.runner`,
using identical prompts, chat templates, sampling parameters, and pinned `cft-fp256`
mechanical verifiers — while leveraging vLLM PagedAttention, FlashAttention, continuous
batching, and dynamic LoRA loading for ~20-50x faster multi-seed `benchmark_v2` eval.

Supports two modes:
  1. Single checkpoint (one or more seeds in one vLLM engine load):
       python -m cft_llm.eval.runner_vllm --suite v2 --model qwen3-4b --arm combined \\
         --stage sft --adapter /path/to/adapter --seeds 42 43 44 45 46 --out-dir /path/out
  2. Multi-checkpoint batch mode (groups by base model so Qwen3-1.7B / Qwen3-4B load ONCE):
       python -m cft_llm.eval.runner_vllm --suite v2 --batch-manifest checkpoints.json \\
         --bundle-dir /workspace/cft-llm-work/cloud_bundle --seeds 42 43 44 45 46 \\
         --out-root /workspace/cft-llm-work/cloud_runs/eval_multiseed
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import torch
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest

from ..authority import CFT_FP256_COMMIT, DEFAULT_WORK_DIR, MODELS, load_authority
from ..benchmark import (
    build_benchmark,
    build_benchmark_v2,
    build_benchmark_v2_1,
    load_heldout_hashes,
    load_heldout_hashes_v2,
)
from ..benchmark.freeze import MANIFEST_PATH
from ..benchmark.freeze_v2 import MANIFEST_V2_PATH
from ..prompts import PROMPT_VERSION, prompt_bundle_sha256
from .cloud_helper import score_completion_with_cap


def _git_head_short(repo_root: Path) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.stdout.strip() if proc.returncode == 0 else "nogit"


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
        by_cell[f"{r['family']}:{r['language']}"].append(r)
        if r.get("subset"):
            by_subset[r["subset"]].append(r)
        if not r["passed"]:
            failure_codes[r["failure_code"] or "unknown"] += 1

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


def _resolve_base_model(model_key: str, adapter_path: str | None) -> str:
    if adapter_path:
        cfg_path = Path(adapter_path) / "adapter_config.json"
        if cfg_path.exists():
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            base_from_cfg = cfg.get("base_model_name_or_path")
            if base_from_cfg:
                return str(base_from_cfg)
    return MODELS.get(model_key, model_key)


def _eval_one_group(
    *,
    base_model: str,
    jobs: list[dict[str, Any]],
    tasks: list[Any],
    v1_ids: set[str],
    auth: Any,
    heldout_hashes: frozenset[str],
    manifest_sha: str,
    args: argparse.Namespace,
) -> None:
    """Load `base_model` ONCE into vLLM and run all (checkpoint, seed) jobs against it."""
    # Filter to jobs whose summary.json doesn't exist yet.
    pending_jobs: list[dict[str, Any]] = []
    for job in jobs:
        seeds_todo = [s for s in job["seeds"] if not (Path(job["out_dirs"][s]) / "summary.json").exists()]
        if seeds_todo:
            j = dict(job)
            j["seeds"] = seeds_todo
            pending_jobs.append(j)
    if not pending_jobs:
        print(f"== [SKIP] All jobs already done for base={base_model}")
        return

    need_lora = any(j.get("adapter") for j in pending_jobs)
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    repo_root = Path(__file__).resolve().parents[2]
    commit_sha = _git_head_short(repo_root)

    print(
        f"\n== [vLLM] Loading base={base_model} (lora={need_lora}, max_model_len={args.max_seq_length}, "
        f"gpu_util={args.gpu_memory_utilization}) for {len(pending_jobs)} checkpoint(s) =="
    )
    sys.stdout.flush()

    t_load0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=args.trust_remote_code)
    llm_kwargs: dict[str, Any] = {
        "model": base_model,
        "dtype": "bfloat16",
        "max_model_len": args.max_seq_length,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "enable_lora": need_lora,
        "max_lora_rank": 32 if need_lora else 16,
        "max_loras": 4 if need_lora else 1,
        "trust_remote_code": args.trust_remote_code,
    }
    if args.language_model_only:
        llm_kwargs["language_model_only"] = True
    if args.kv_cache_dtype:
        llm_kwargs["kv_cache_dtype"] = args.kv_cache_dtype
    llm = LLM(**llm_kwargs)
    load_seconds = round(time.time() - t_load0, 2)
    print(f"   vLLM engine ready in {load_seconds}s on {gpu_name}")
    sys.stdout.flush()

    # Pre-render prompt strings once for this tokenizer.
    prompt_texts: list[str] = []
    for task in tasks:
        messages = [
            {"role": "system", "content": task.system_prompt()},
            {"role": "user", "content": task.prompt},
        ]
        try:
            rendered = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=not args.no_thinking,
            )
        except TypeError:
            rendered = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        prompt_texts.append(rendered)

    lora_counter = 1
    for job in pending_jobs:
        adapter_path = job.get("adapter")
        lora_req = None
        if adapter_path:
            lora_req = LoRARequest(
                lora_name=f"ad_{lora_counter}_{job['arm']}_{job['stage']}",
                lora_int_id=lora_counter,
                lora_path=str(adapter_path),
            )
            lora_counter += 1

        # Build ALL (seed, task) prompts into ONE continuous-batching vLLM call!
        all_prompts: list[str] = []
        all_params: list[SamplingParams] = []
        index_map: list[tuple[int, int]] = []  # (seed, task_idx)
        for seed in job["seeds"]:
            for t_idx, ptext in enumerate(prompt_texts):
                all_prompts.append(ptext)
                sp_kwargs: dict[str, Any] = {
                    "max_tokens": args.max_new_tokens,
                    "seed": seed + t_idx,
                    # Preserve special tokens like <think> / </think> (e.g. Qwen4) so
                    # unclosed-think detection can never be silently defeated.
                    "skip_special_tokens": False,
                }
                if args.temperature > 0:
                    sp_kwargs.update(
                        temperature=args.temperature,
                        top_p=args.top_p,
                        top_k=args.top_k,
                    )
                else:
                    sp_kwargs["temperature"] = 0.0
                all_params.append(SamplingParams(**sp_kwargs))
                index_map.append((seed, t_idx))

        print(
            f"   [GEN] {job['model_key']} / {job['arm']} / {job['stage']} "
            f"| seeds={job['seeds']} ({len(all_prompts)} completions, max_new={args.max_new_tokens})"
        )
        sys.stdout.flush()

        t_gen0 = time.time()
        outputs = llm.generate(all_prompts, all_params, lora_request=lora_req, use_tqdm=False)
        gen_wall = round(time.time() - t_gen0, 2)
        total_out_toks = sum(len(o.outputs[0].token_ids) for o in outputs)
        agg_tps = round(total_out_toks / max(gen_wall, 1e-6), 1)
        print(f"   [GEN DONE] {len(outputs)} completions ({total_out_toks:,} tok) in {gen_wall}s -> {agg_tps:,} tok/s!")
        sys.stdout.flush()

        # Group outputs back by seed and verify mechanically against cft-fp256.
        by_seed: dict[int, list[tuple[int, Any]]] = defaultdict(list)
        for (seed, t_idx), out in zip(index_map, outputs):
            by_seed[seed].append((t_idx, out))

        t_ver0 = time.time()
        ts = time.strftime("%Y%m%d-%H%M%S")
        n_seeds = len(job["seeds"])
        per_seed_wall = round(gen_wall / max(n_seeds, 1), 2)

        for seed in job["seeds"]:
            out_dir = Path(job["out_dirs"][seed])
            out_dir.mkdir(parents=True, exist_ok=True)
            results_path = out_dir / "results.jsonl"
            summary_path = out_dir / "summary.json"

            records: list[dict[str, Any]] = []
            seed_gen_toks = 0
            for t_idx, out in sorted(by_seed[seed], key=lambda x: x[0]):
                task = tasks[t_idx]
                comp = out.outputs[0]
                raw_completion = comp.text
                gen_tokens = len(comp.token_ids)
                prompt_tokens = len(out.prompt_token_ids)
                finish_reason = getattr(comp, "finish_reason", None)
                seed_gen_toks += gen_tokens

                verdict = score_completion_with_cap(
                    task=task,
                    auth=auth,
                    raw_completion=raw_completion,
                    heldout_hashes=heldout_hashes,
                    gen_tokens=gen_tokens,
                    max_new_tokens=args.max_new_tokens,
                    finish_reason=finish_reason,
                )
                records.append(
                    {
                        "task_id": task.task_id,
                        "subset": "v1" if task.task_id in v1_ids else "v2_new",
                        "family": task.family,
                        "language": task.language,
                        "slice_name": task.slice_name,
                        "shared_pair_id": task.shared_pair_id,
                        "passed": verdict.passed,
                        "reward": verdict.reward,
                        "failure_code": verdict.failure_code,
                        "failure_detail": verdict.failure_detail,
                        "canonical_hash": verdict.canonical_hash,
                        "metrics": verdict.metrics,
                        "prompt_tokens": prompt_tokens,
                        "gen_tokens": gen_tokens,
                        "finish_reason": finish_reason,
                        "raw_completion": raw_completion,
                    }
                )

            results_path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
            sc = _summarize(records)
            summary = {
                "run_dir": str(out_dir),
                "timestamp": ts,
                "engine": "vllm",
                "cft_llm_commit": commit_sha,
                "cft_fp256_commit": CFT_FP256_COMMIT,
                "suite": args.suite,
                "benchmark_manifest_sha256": manifest_sha,
                "prompt_version": PROMPT_VERSION,
                "prompt_bundle_sha256": prompt_bundle_sha256(),
                "model_key": job["model_key"],
                "model_id": job.get("model_id") or MODELS.get(job["model_key"], job["model_key"]),
                "base_model_loaded": base_model,
                "adapter": str(adapter_path) if adapter_path else None,
                "arm": job["arm"],
                "stage": job["stage"],
                "load_in_4bit": False,
                "thinking_enabled": not args.no_thinking,
                "seed": seed,
                "gen_kwargs": {
                    "max_seq_length": args.max_seq_length,
                    "max_new_tokens": args.max_new_tokens,
                    "temperature": args.temperature,
                    "top_p": args.top_p,
                    "top_k": args.top_k,
                },
                "gpu_name": gpu_name,
                "load_seconds": load_seconds,
                "wall_seconds": per_seed_wall,
                "batch_gen_wall_seconds": gen_wall,
                "total_gen_tokens": seed_gen_toks,
                "tokens_per_sec": agg_tps,
                "scores": sc,
            }
            summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
            ov = sc["overall"]
            sub_str = ""
            if "by_subset" in sc:
                sub_str = f" [v1={sc['by_subset']['v1']['passed']}/30 v2n={sc['by_subset']['v2_new']['passed']}/60]"
            print(
                f"      seed={seed}: {ov['passed']}/{ov['n']} ({ov['pass_rate']*100:.1f}%) "
                f"rew={ov['mean_reward']:.3f}{sub_str} unclosed={sc['failure_codes'].get('unclosed-think', 0)}"
            )
            sys.stdout.flush()
        print(f"   [VERIFY DONE] in {round(time.time() - t_ver0, 1)}s")
        sys.stdout.flush()

    del llm
    gc.collect()
    torch.cuda.empty_cache()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="High-throughput vLLM evaluator for cft-llm.")
    parser.add_argument("--suite", choices=("v1", "v2", "v2.1"), default="v2")
    parser.add_argument("--model", default=None, help="Model key or HF repo ID (single-checkpoint mode).")
    parser.add_argument("--model-key", default=None, help="Optional short model_key slug recorded in summary.json.")
    parser.add_argument("--arm", default="base")
    parser.add_argument("--stage", default="base")
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--out-dir", default=None, help="Output dir (single-seed mode) or parent dir (multi-seed).")
    parser.add_argument("--batch-manifest", default=None, help="checkpoints.json path (multi-checkpoint batch mode).")
    parser.add_argument("--bundle-dir", default=None, help="Unpacked cloud_bundle dir (with --batch-manifest).")
    parser.add_argument("--only-ids", nargs="*", default=None, help="Optional subset of checkpoint IDs from manifest.")
    parser.add_argument("--out-root", default=None, help="Output root dir (with --batch-manifest).")
    parser.add_argument("--out-suffix", default="", help="Optional suffix before __seedN (e.g. __tok16384).")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--max-seq-length", type=int, default=10240)
    parser.add_argument("--max-new-tokens", type=int, default=8192)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--language-model-only", action="store_true")
    parser.add_argument("--kv-cache-dtype", default=None, help="Optional vLLM kv_cache_dtype (e.g. nvfp4, fp8).")
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--no-thinking", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args(argv)

    auth = load_authority()
    v1_ids = {t.task_id for t in build_benchmark()}
    if args.suite in ("v2", "v2.1"):
        manifest = json.loads(MANIFEST_V2_PATH.read_text(encoding="utf-8"))
        manifest_sha = manifest["benchmark_v2_manifest_sha256"]
        heldout_hashes = load_heldout_hashes_v2()
        tasks = list(build_benchmark_v2_1() if args.suite == "v2.1" else build_benchmark_v2())
    else:
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        manifest_sha = manifest["benchmark_manifest_sha256"]
        heldout_hashes = load_heldout_hashes()
        tasks = list(build_benchmark())
    if args.limit is not None:
        tasks = tasks[: args.limit]

    jobs_by_base: dict[str, list[dict[str, Any]]] = defaultdict(list)

    if args.batch_manifest:
        if not args.bundle_dir or not args.out_root:
            raise ValueError("--batch-manifest requires --bundle-dir and --out-root")
        bm = json.loads(Path(args.batch_manifest).read_text(encoding="utf-8"))
        bundle_dir = Path(args.bundle_dir)
        out_root = Path(args.out_root)
        only_set = set(args.only_ids) if args.only_ids else None
        for c in bm["checkpoints"]:
            if only_set is not None and c["id"] not in only_set:
                continue
            ad_rel = c.get("bundled_adapter")
            ad_abs = str(bundle_dir / ad_rel) if ad_rel else None
            base_m = _resolve_base_model(c["model_key"], ad_abs)
            out_dirs = {
                s: str(out_root / f"{c['id']}{args.out_suffix}__seed{s}")
                for s in args.seeds
            }
            jobs_by_base[base_m].append(
                {
                    "id": c["id"],
                    "model_key": c["model_key"],
                    "arm": c["arm"],
                    "stage": c["stage"],
                    "adapter": ad_abs,
                    "seeds": list(args.seeds),
                    "out_dirs": out_dirs,
                }
            )
    else:
        if not args.model:
            raise ValueError("Provide either --model or --batch-manifest")
        base_m = _resolve_base_model(args.model, args.adapter)
        model_slug = args.model_key or args.model.replace("/", "__")
        ts = time.strftime("%Y%m%d-%H%M%S")
        if args.out_dir:
            if len(args.seeds) == 1:
                out_dirs = {args.seeds[0]: args.out_dir}
            else:
                out_dirs = {s: str(Path(args.out_dir) / f"seed{s}") for s in args.seeds}
        else:
            base_out = DEFAULT_WORK_DIR / "runs" / "eval" / f"{ts}-{model_slug}-{args.arm}-{args.stage}-{args.suite}"
            out_dirs = {s: str(base_out / f"seed{s}") for s in args.seeds}
        jobs_by_base[base_m].append(
            {
                "id": f"{model_slug}__{args.arm}__{args.stage}",
                "model_key": model_slug,
                "model_id": base_m,
                "arm": args.arm,
                "stage": args.stage,
                "adapter": args.adapter,
                "seeds": list(args.seeds),
                "out_dirs": out_dirs,
            }
        )

    for base_m, group_jobs in jobs_by_base.items():
        _eval_one_group(
            base_model=base_m,
            jobs=group_jobs,
            tasks=tasks,
            v1_ids=v1_ids,
            auth=auth,
            heldout_hashes=heldout_hashes,
            manifest_sha=manifest_sha,
            args=args,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
