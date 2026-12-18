"""Reproducible benchmark evaluation runner for Qwen3 base, SFT, and GRPO checkpoints.

Writes full per-task JSONL traces + a provenance-stamped summary.json into
`/root/cft-llm-work/runs/eval/<run_id>/`. Enforces 100% CUDA VRAM residency
(refusing silent CPU offload) and supports left-padded batched generation.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

# Unsloth MUST be imported before transformers/peft/trl.
import unsloth  # noqa: F401
from unsloth import FastLanguageModel
import torch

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


def _set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _assert_all_cuda(model: torch.nn.Module) -> dict[str, Any]:
    """Verify every model parameter and active buffer lives in CUDA VRAM (no CPU/meta offload).

    Unsloth intentionally leaves tiny RoPE `*.rotary_emb.inv_freq` buffers on CPU while
    keeping `cos_cached`/`sin_cached` and 100% of weights on CUDA; those are recorded
    explicitly while any other off-GPU buffer or any off-GPU parameter is refused.
    """
    if not torch.cuda.is_available():
        raise RuntimeError("vram-offload-detected: CUDA is not available")
    off_gpu: list[str] = []
    allowed_cpu_buffers: list[str] = []
    param_devices: set[str] = set()
    for name, p in model.named_parameters():
        param_devices.add(str(p.device))
        if p.device.type != "cuda":
            off_gpu.append(f"param:{name}@{p.device}")
    for name, b in model.named_buffers():
        if b.device.type != "cuda":
            if name.endswith("rotary_emb.inv_freq") and b.device.type == "cpu":
                allowed_cpu_buffers.append(name)
            else:
                off_gpu.append(f"buf:{name}@{b.device}")
    if off_gpu:
        raise RuntimeError(
            f"vram-offload-detected: {len(off_gpu)} tensors are not on CUDA (first 5: {off_gpu[:5]})"
        )
    return {
        "all_params_on_cuda": True,
        "param_devices": sorted(param_devices),
        "allowed_cpu_buffers": allowed_cpu_buffers,
    }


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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate a checkpoint on the frozen cft-llm benchmark (v1=30, v2/v2.1=90).")
    parser.add_argument("--suite", choices=("v1", "v2", "v2.1"), default="v1", help="Benchmark suite (v1=30, v2=90 frozen, v2.1=90 audited).")
    parser.add_argument("--model", required=True, help="Model key (qwen3-1.7b, qwen3-4b) or HF repo/path.")
    parser.add_argument("--arm", default="base", help="Experiment arm label (base, cftl-only, cfta-only, combined).")
    parser.add_argument("--stage", default="base", help="Training stage label (base, sft, grpo).")
    parser.add_argument("--adapter", default=None, help="Optional LoRA adapter directory to load.")
    parser.add_argument("--load-in-4bit", action="store_true", help="Load base model in 4-bit instead of bf16.")
    parser.add_argument("--max-seq-length", type=int, default=10240)
    parser.add_argument("--max-new-tokens", type=int, default=8192)
    parser.add_argument("--batch-size", type=int, default=2, help="Left-padded generation batch size.")
    parser.add_argument(
        "--vram-fraction",
        type=float,
        default=0.85,
        help="Hard per-process CUDA VRAM cap (refuses silent Windows WDDM PCIe spillover).",
    )
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-thinking", action="store_true", help="Disable Qwen3 thinking mode.")
    parser.add_argument("--only-lang", choices=("cftl", "cfta"), default=None)
    parser.add_argument("--limit", type=int, default=None, help="Evaluate only the first N tasks (smoke test).")
    parser.add_argument("--out-dir", default=None, help="Output directory (defaults under /root/cft-llm-work/runs/eval/).")
    args = parser.parse_args(argv)

    model_id = MODELS.get(args.model, args.model)
    model_slug = args.model.replace("/", "_")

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
    if args.only_lang:
        tasks = [t for t in tasks if t.language == args.only_lang]
    if args.limit is not None:
        tasks = tasks[: args.limit]

    ts = time.strftime("%Y%m%d-%H%M%S")
    suite_tag = f"-{args.suite}" if args.suite != "v1" else ""
    out_dir = (
        Path(args.out_dir)
        if args.out_dir
        else DEFAULT_WORK_DIR / "runs" / "eval" / f"{ts}-{model_slug}-{args.arm}-{args.stage}{suite_tag}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "results.jsonl"
    summary_path = out_dir / "summary.json"

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    if torch.cuda.is_available() and 0.0 < args.vram_fraction < 1.0:
        torch.cuda.set_per_process_memory_fraction(args.vram_fraction, 0)
    print(
        f"== Eval: model={model_id} arm={args.arm} stage={args.stage} gpu={gpu_name} "
        f"tasks={len(tasks)} max_new={args.max_new_tokens} batch={args.batch_size} vram_cap={args.vram_fraction:.2f}"
    )
    print(f"   out_dir={out_dir}")
    sys.stdout.flush()

    t_load0 = time.time()
    load_target = args.adapter if args.adapter else model_id
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=load_target,
        max_seq_length=args.max_seq_length,
        dtype=torch.bfloat16,
        load_in_4bit=args.load_in_4bit,
        device_map={"": 0},
    )
    FastLanguageModel.for_inference(model)
    vram_check = _assert_all_cuda(model)

    # Left-padding is required for correct batched causal LM generation.
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    if getattr(model, "generation_config", None) is not None:
        model.generation_config.max_length = None

    load_seconds = round(time.time() - t_load0, 2)
    alloc_mib = int(torch.cuda.memory_allocated(0) // (1024 * 1024))
    print(f"   loaded in {load_seconds}s | vram_check={vram_check} | weights_vram={alloc_mib} MiB")
    sys.stdout.flush()

    torch.cuda.reset_peak_memory_stats(0)
    records: list[dict[str, Any]] = []
    total_gen_tokens = 0
    t_eval0 = time.time()
    bs = max(1, args.batch_size)

    with results_path.open("w", encoding="utf-8") as fout:
        for batch_start in range(0, len(tasks), bs):
            batch_tasks = tasks[batch_start : batch_start + bs]
            _set_seed(args.seed + batch_start)

            prompt_texts = []
            for task in batch_tasks:
                messages = [
                    {"role": "system", "content": task.system_prompt()},
                    {"role": "user", "content": task.prompt},
                ]
                prompt_texts.append(
                    tokenizer.apply_chat_template(
                        messages,
                        tokenize=False,
                        add_generation_prompt=True,
                        enable_thinking=not args.no_thinking,
                    )
                )

            inputs = tokenizer(prompt_texts, return_tensors="pt", padding=True).to(model.device)
            padded_in_len = int(inputs["input_ids"].shape[1])
            actual_in_lens = [int(mask.sum().item()) for mask in inputs["attention_mask"]]

            t0 = time.time()
            with torch.inference_mode():
                gen_kwargs: dict[str, Any] = {
                    "max_new_tokens": args.max_new_tokens,
                    "pad_token_id": tokenizer.pad_token_id,
                    "eos_token_id": tokenizer.eos_token_id,
                }
                if args.temperature > 0:
                    gen_kwargs.update(
                        do_sample=True,
                        temperature=args.temperature,
                        top_p=args.top_p,
                        top_k=args.top_k,
                    )
                else:
                    gen_kwargs["do_sample"] = False
                output_ids = model.generate(**inputs, **gen_kwargs)
            batch_dt = time.time() - t0
            per_task_dt = batch_dt / len(batch_tasks)

            for offset, task in enumerate(batch_tasks):
                idx = batch_start + offset + 1
                new_ids = output_ids[offset][padded_in_len:]
                # Trim trailing pad tokens beyond first EOS so token count is exact.
                eos_id = tokenizer.eos_token_id
                eos_positions = (new_ids == eos_id).nonzero(as_tuple=False)
                if len(eos_positions) > 0:
                    stop_idx = int(eos_positions[0].item())
                    gen_tokens = stop_idx + 1
                    decode_ids = new_ids[:stop_idx]
                    finish_reason = "stop"
                else:
                    gen_tokens = int(new_ids.shape[0])
                    decode_ids = new_ids
                    finish_reason = "length" if gen_tokens >= args.max_new_tokens else "stop"
                total_gen_tokens += gen_tokens
                # Preserve <think> / </think> special tokens (F-11) and refuse cap-truncated unclosed thoughts.
                raw_completion = tokenizer.decode(decode_ids, skip_special_tokens=False)

                verdict = score_completion_with_cap(
                    task=task,
                    auth=auth,
                    raw_completion=raw_completion,
                    heldout_hashes=heldout_hashes,
                    gen_tokens=gen_tokens,
                    max_new_tokens=args.max_new_tokens,
                    finish_reason=finish_reason,
                )
                rec = {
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
                    "prompt_tokens": actual_in_lens[offset],
                    "gen_tokens": gen_tokens,
                    "finish_reason": finish_reason,
                    "batch_seconds": round(batch_dt, 2),
                    "seconds": round(per_task_dt, 2),
                    "raw_completion": raw_completion,
                }
                records.append(rec)
                fout.write(json.dumps(rec) + "\n")
                fout.flush()

                status_str = "PASS" if verdict.passed else f"FAIL({verdict.failure_code})"
                print(
                    f"   [{idx:02d}/{len(tasks):02d}] {task.task_id:<36s} {status_str:<28s} "
                    f"rew={verdict.reward:.2f} tok={gen_tokens} (batch={batch_dt:.1f}s)"
                )
                sys.stdout.flush()

            del inputs, output_ids
            torch.cuda.empty_cache()

    wall_seconds = round(time.time() - t_eval0, 2)
    peak_vram_mib = int(torch.cuda.max_memory_allocated(0) // (1024 * 1024))
    repo_root = Path(__file__).resolve().parents[2]
    summary = {
        "run_dir": str(out_dir),
        "timestamp": ts,
        "cft_llm_commit": _git_head_short(repo_root),
        "cft_fp256_commit": CFT_FP256_COMMIT,
        "suite": args.suite,
        "benchmark_manifest_sha256": manifest_sha,
        "prompt_version": PROMPT_VERSION,
        "prompt_bundle_sha256": prompt_bundle_sha256(),
        "model_key": args.model,
        "model_id": model_id,
        "adapter": args.adapter,
        "arm": args.arm,
        "stage": args.stage,
        "load_in_4bit": args.load_in_4bit,
        "thinking_enabled": not args.no_thinking,
        "batch_size": bs,
        "seed": args.seed,
        "gen_kwargs": {
            "max_seq_length": args.max_seq_length,
            "max_new_tokens": args.max_new_tokens,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "top_k": args.top_k,
        },
        "gpu_name": gpu_name,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "vram_check": vram_check,
        "weights_vram_mib": alloc_mib,
        "peak_vram_mib": peak_vram_mib,
        "load_seconds": load_seconds,
        "wall_seconds": wall_seconds,
        "total_gen_tokens": total_gen_tokens,
        "tokens_per_sec": round(total_gen_tokens / max(wall_seconds, 1e-6), 2),
        "scores": _summarize(records),
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    sc = summary["scores"]
    print("\n== SUMMARY ==")
    print(f"   overall:     {sc['overall']['passed']}/{sc['overall']['n']} ({sc['overall']['pass_rate']*100:.1f}%) mean_reward={sc['overall']['mean_reward']:.3f}")
    print(f"   by_language: {sc['by_language']}")
    print(f"   by_family:   {sc['by_family']}")
    print(f"   by_slice:    {sc['by_slice']}")
    print(f"   failures:    {sc['failure_codes']}")
    print(
        f"   wall={wall_seconds}s, tok/s={summary['tokens_per_sec']}, "
        f"peak_vram={peak_vram_mib} MiB, saved={summary_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
