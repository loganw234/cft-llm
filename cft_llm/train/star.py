"""STaR / Rejection-Sampled SFT (Expert Iteration) backed strictly by cft-fp256.

Compute- and rollout-matched alternative to Verifiable GRPO for isolating
policy-gradient instability from model capacity:
  1. Sample K rollouts per prompt from the starting SFT adapter across balanced
     families (`spec`, `goal`, `explore`, `micro`) from `grpo.jsonl`.
  2. Mechanically verify every rollout with `GrpoRewardScorer` (`cft-fp256` sole
     authority; zero held-out collisions).
  3. Record `pass@1` and `pass@K` per language and per family.
  4. Select the shortest exact passing self-generated completion(s) per solved
     prompt (optionally mixed with concise SFT replay to prevent forgetting),
     and run stable low-LR response-only SFT on top of the SFT adapter.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gc
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
from typing import Any

# Unsloth MUST be imported before trl/transformers/peft.
import unsloth  # noqa: F401
from unsloth import FastLanguageModel
from unsloth.chat_templates import train_on_responses_only
from datasets import Dataset
import torch
from trl import SFTConfig, SFTTrainer

from ..authority import CFT_FP256_COMMIT, DEFAULT_WORK_DIR, MODELS, load_authority
from ..benchmark import load_heldout_hashes_v2
from ..data.build_datasets import DataLeakageError
from ..eval.runner import _assert_all_cuda
from .prompt_select import ref_assistant_chars, select_grpo_prompts
from .rewards import GrpoRewardScorer, build_unique_record_map


def _git_head(repo_root: Path) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.stdout.strip() if proc.returncode == 0 else "nogit"


def _load_and_verify_jsonl(path: Path, heldout: frozenset[str], label: str) -> tuple[list[dict[str, Any]], str]:
    raw = path.read_text(encoding="utf-8")
    sha = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    for rec in rows:
        ch = rec.get("canonical_hash")
        sh = rec.get("structure_hash")
        if (ch and ch in heldout) or (sh and sh in heldout):
            raise DataLeakageError(
                f"data-leakage-detected: {label} record {rec.get('id')} collides with heldout_hashes.json"
            )
    return rows, sha


def _format_sampling_stats(
    per_prompt_hits: list[dict[str, Any]],
    k: int,
) -> dict[str, Any]:
    def _agg(items: list[dict[str, Any]]) -> dict[str, Any]:
        if not items:
            return {"n_prompts": 0, "pass_at_1": 0.0, f"pass_at_{k}": 0.0, "total_passes": 0}
        n = len(items)
        total_passes = sum(int(x["n_passed"]) for x in items)
        any_passed = sum(1 for x in items if int(x["n_passed"]) > 0)
        return {
            "n_prompts": n,
            "pass_at_1": round(total_passes / (n * k), 4),
            f"pass_at_{k}": round(any_passed / n, 4),
            "prompts_solved": any_passed,
            "total_passes": total_passes,
        }

    by_lang: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_fam: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in per_prompt_hits:
        by_lang[str(item["language"])].append(item)
        by_fam[str(item["family"])].append(item)

    return {
        "overall": _agg(per_prompt_hits),
        "by_language": {lang: _agg(v) for lang, v in sorted(by_lang.items())},
        "by_family": {fam: _agg(v) for fam, v in sorted(by_fam.items())},
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run STaR / Rejection-Sampled SFT for a cft-llm arm.")
    parser.add_argument("--model", required=True, help="Base model key (qwen3-1.7b, qwen3-4b) or HF repo.")
    parser.add_argument("--arm", required=True, choices=("cftl-only", "cfta-only", "combined"))
    parser.add_argument("--adapter", required=True, help="Starting SFT LoRA adapter directory.")
    parser.add_argument("--dataset", required=True, help="Path to arm grpo.jsonl prompt pool.")
    parser.add_argument("--sft-replay", default=None, help="Optional path to arm sft.jsonl for concise replay mixing.")
    parser.add_argument("--replay-ratio", type=float, default=0.5, help="Ratio of concise SFT replay rows per accepted STaR row.")
    parser.add_argument("--out-dir", default=None, help="Output directory (defaults under /root/cft-llm-work/runs/star/).")
    parser.add_argument("--stratified-per-family", type=int, default=45, help="Balanced prompts per family (0=all).")
    parser.add_argument("--max-ref-assistant-chars", type=int, default=26000)
    parser.add_argument("--num-samples", type=int, default=4, help="Rollouts K sampled per prompt.")
    parser.add_argument("--keep-top-k", type=int, default=2, help="Max shortest passing rollouts kept per prompt.")
    parser.add_argument("--sample-batch-size", type=int, default=2, help="Generation batch size during rejection sampling.")
    parser.add_argument("--max-completion-length", type=int, default=4096)
    parser.add_argument("--max-seq-length", type=int, default=8192)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--vram-fraction", type=float, default=0.78)
    parser.add_argument(
        "--allow-duplicate-ids",
        action="store_true",
        help="Disambiguate colliding record IDs via content fingerprint instead of refusing.",
    )
    args = parser.parse_args(argv)

    auth = load_authority()
    heldout = load_heldout_hashes_v2()
    dataset_path = Path(args.dataset)
    rows, data_sha = _load_and_verify_jsonl(dataset_path, heldout, "star-prompt")
    before = len(rows)
    rows, family_counts = select_grpo_prompts(
        rows,
        max_ref_assistant_chars=args.max_ref_assistant_chars,
        stratified_per_family=args.stratified_per_family,
        seed=args.seed,
    )
    if not rows:
        raise RuntimeError(f"star-empty-dataset: {dataset_path}")
    _records_by_key, row_keys = build_unique_record_map(
        rows, allow_disambiguate=args.allow_duplicate_ids
    )

    model_id = MODELS.get(args.model, args.model)
    model_slug = args.model.replace("/", "_")
    ts = time.strftime("%Y%m%d-%H%M%S")
    out_dir = (
        Path(args.out_dir)
        if args.out_dir
        else DEFAULT_WORK_DIR / "runs" / "star" / f"{ts}-{model_slug}-{args.arm}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    adapter_dir = out_dir / "adapter"

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    if torch.cuda.is_available() and 0.0 < args.vram_fraction < 1.0:
        torch.cuda.set_per_process_memory_fraction(args.vram_fraction, 0)

    print(
        f"== STaR: model={model_id} adapter={args.adapter} arm={args.arm} gpu={gpu_name} "
        f"prompts={len(rows)}/{before} K={args.num_samples} sample_bs={args.sample_batch_size} families={family_counts}"
    )
    print(f"   out_dir={out_dir}")
    sys.stdout.flush()

    # ------------------------------------------------------------------
    # Phase 1: Rejection sampling & exact cft-fp256 mechanical verification
    # ------------------------------------------------------------------
    t0 = time.time()
    torch.manual_seed(args.seed)
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.adapter,
        max_seq_length=min(args.max_seq_length, 6144),
        dtype=torch.bfloat16,
        load_in_4bit=False,
        device_map={"": 0},
    )
    FastLanguageModel.for_inference(model)
    vram_check = _assert_all_cuda(model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "left"

    scorer = GrpoRewardScorer(auth, heldout_hashes=heldout)
    accepted_rows: list[dict[str, Any]] = []
    per_prompt_hits: list[dict[str, Any]] = []
    failure_codes: Counter[str] = Counter()

    # Build flat list of (prompt_idx, sample_idx) jobs so batch_size utilizes GPU cleanly.
    prompt_texts: list[str] = []
    for r in rows:
        prompt_msgs = [m for m in r["messages"] if m["role"] in ("system", "user")]
        prompt_texts.append(
            tokenizer.apply_chat_template(
                prompt_msgs,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=True,
            )
        )

    samples_by_prompt: dict[int, list[tuple[int, str, float, str]]] = defaultdict(list)
    jobs: list[tuple[int, int]] = [(i, k) for i in range(len(rows)) for k in range(args.num_samples)]

    torch.cuda.reset_peak_memory_stats(0)
    t_sample = time.time()
    for start in range(0, len(jobs), args.sample_batch_size):
        batch_jobs = jobs[start : start + args.sample_batch_size]
        batch_prompts = [prompt_texts[p_idx] for p_idx, _ in batch_jobs]
        inputs = tokenizer(
            batch_prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=2048,
        ).to("cuda:0")
        padded_in_len = int(inputs["input_ids"].shape[1])

        with torch.inference_mode():
            out_ids = model.generate(
                **inputs,
                max_new_tokens=args.max_completion_length,
                do_sample=True,
                temperature=args.temperature,
                top_p=0.95,
                top_k=20,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

        eos_id = tokenizer.eos_token_id
        for off, (p_idx, s_idx) in enumerate(batch_jobs):
            new_ids = out_ids[off][padded_in_len:]
            eos_pos = (new_ids == eos_id).nonzero(as_tuple=False)
            if len(eos_pos) > 0:
                stop_idx = int(eos_pos[0].item())
                gen_tok = stop_idx + 1
                decode_ids = new_ids[:stop_idx]
            else:
                gen_tok = int(new_ids.shape[0])
                decode_ids = new_ids
            text = tokenizer.decode(decode_ids, skip_special_tokens=False)
            rew, code = scorer.score(text, rows[p_idx])
            samples_by_prompt[p_idx].append((gen_tok, text, float(rew), code))
            if rew < 0.999:
                failure_codes[code] += 1

        done_rollouts = min(len(jobs), start + len(batch_jobs))
        if done_rollouts % (args.sample_batch_size * 10) == 0 or done_rollouts == len(jobs):
            elapsed = time.time() - t_sample
            solved_so_far = sum(
                1 for vals in samples_by_prompt.values() if any(r >= 0.999 for _, _, r, _ in vals)
            )
            print(
                f"   [sample {done_rollouts:4d}/{len(jobs)}] elapsed={elapsed:.0f}s "
                f"prompts_seen={len(samples_by_prompt)} solved={solved_so_far}"
            )
            sys.stdout.flush()

    sample_wall_s = round(time.time() - t_sample, 2)
    sample_peak_vram = int(torch.cuda.max_memory_allocated(0) // (1024 * 1024))

    for p_idx, rec in enumerate(rows):
        rec_key = row_keys[p_idx]
        cand = samples_by_prompt.get(p_idx, [])
        passing = [c for c in cand if c[2] >= 0.999]
        per_prompt_hits.append(
            {
                "id": rec_key,
                "language": rec.get("language"),
                "family": rec.get("family"),
                "n_samples": len(cand),
                "n_passed": len(passing),
                "min_pass_tokens": min((c[0] for c in passing), default=None),
            }
        )
        if not passing:
            continue
        # Shortest exact passing completion(s) first (teaches concise verified reasoning).
        passing.sort(key=lambda c: (c[0], len(c[1])))
        seen_texts: set[str] = set()
        kept = 0
        prompt_msgs = [m for m in rec["messages"] if m["role"] in ("system", "user")]
        for gen_tok, text, rew, _code in passing:
            sig = hashlib.sha256(text.encode("utf-8")).hexdigest()
            if sig in seen_texts:
                continue
            seen_texts.add(sig)
            accepted_rows.append(
                {
                    "id": f"star_{rec_key}_{kept}",
                    "source_prompt_id": rec_key,
                    "language": rec.get("language"),
                    "family": rec.get("family"),
                    "gen_tokens": gen_tok,
                    "reward": rew,
                    "messages": [*prompt_msgs, {"role": "assistant", "content": text}],
                }
            )
            kept += 1
            if kept >= args.keep_top_k:
                break

    sampling_stats = _format_sampling_stats(per_prompt_hits, args.num_samples)
    accepted_path = out_dir / "star_accepted.jsonl"
    accepted_path.write_text(
        "\n".join(json.dumps(r) for r in accepted_rows) + ("\n" if accepted_rows else ""),
        encoding="utf-8",
    )
    sampling_summary = {
        "model_key": args.model,
        "arm": args.arm,
        "start_adapter": args.adapter,
        "dataset_path": str(dataset_path),
        "dataset_sha256": data_sha,
        "n_prompts": len(rows),
        "num_samples": args.num_samples,
        "accepted_rows": len(accepted_rows),
        "sample_wall_seconds": sample_wall_s,
        "sample_peak_vram_mib": sample_peak_vram,
        "stats": sampling_stats,
        "failure_codes": dict(failure_codes.most_common()),
    }
    (out_dir / "star_sampling_summary.json").write_text(
        json.dumps(sampling_summary, indent=2) + "\n", encoding="utf-8"
    )
    print(f"== STaR SAMPLING DONE: accepted={len(accepted_rows)} stats={sampling_stats['overall']}")
    print(f"   by_language={sampling_stats['by_language']}")
    print(f"   by_family={sampling_stats['by_family']}")
    sys.stdout.flush()

    # Free inference model before Phase 2 training.
    del model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()

    if not accepted_rows:
        raise RuntimeError("star-zero-accepted: no rollouts passed mechanical verification")

    # ------------------------------------------------------------------
    # Phase 2: Stable low-LR response-only SFT on accepted self-verified traces
    #          (+ optional concise verified SFT replay to prevent forgetting)
    # ------------------------------------------------------------------
    train_rows: list[dict[str, Any]] = list(accepted_rows)
    n_replay = 0
    if args.sft_replay and args.replay_ratio > 0:
        replay_all, _ = _load_and_verify_jsonl(Path(args.sft_replay), heldout, "star-replay")
        target_replay = max(1, int(round(len(accepted_rows) * args.replay_ratio)))
        # Pick concise replay traces balanced across (language, family).
        by_bucket: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        for r in replay_all:
            by_bucket[(str(r.get("language")), str(r.get("family")))].append(r)
        per_bucket = max(1, (target_replay + len(by_bucket) - 1) // max(1, len(by_bucket)))
        replay_picked: list[dict[str, Any]] = []
        for key in sorted(by_bucket):
            bucket = sorted(by_bucket[key], key=ref_assistant_chars)
            replay_picked.extend(bucket[:per_bucket])
        rng = random.Random(args.seed)
        rng.shuffle(replay_picked)
        replay_picked = replay_picked[:target_replay]
        n_replay = len(replay_picked)
        train_rows.extend(replay_picked)

    rng = random.Random(args.seed + 1)
    rng.shuffle(train_rows)
    print(f"== STaR TRAIN: accepted={len(accepted_rows)} replay={n_replay} total={len(train_rows)} epochs={args.epochs} lr={args.lr}")
    sys.stdout.flush()

    t_train = time.time()
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.adapter,
        max_seq_length=args.max_seq_length,
        dtype=torch.bfloat16,
        load_in_4bit=False,
        device_map={"": 0},
    )
    FastLanguageModel.for_training(model, use_gradient_checkpointing="unsloth")
    for name, param in model.named_parameters():
        if "lora_" in name:
            param.requires_grad = True
    off_lora = [n for n, p in model.named_parameters() if p.requires_grad and p.device.type != "cuda"]
    if off_lora:
        raise RuntimeError(f"vram-offload-detected: trainable LoRA params off CUDA: {off_lora[:5]}")

    formatted_texts = [
        tokenizer.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=False)
        for r in train_rows
    ]
    train_ds = Dataset.from_dict({"text": formatted_texts})

    sft_cfg = SFTConfig(
        output_dir=str(out_dir / "checkpoints"),
        dataset_text_field="text",
        max_length=args.max_seq_length,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        warmup_steps=5,
        lr_scheduler_type="cosine",
        optim="adamw_8bit",
        weight_decay=0.01,
        bf16=True,
        fp16=False,
        logging_steps=2,
        save_strategy="no",
        seed=args.seed,
        report_to="none",
        packing=False,
    )
    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=train_ds,
        args=sft_cfg,
    )
    trainer = train_on_responses_only(
        trainer,
        instruction_part="<|im_start|>user\n",
        response_part="<|im_start|>assistant\n",
    )

    torch.cuda.reset_peak_memory_stats(0)
    train_res = trainer.train()
    train_wall_s = round(time.time() - t_train, 2)
    train_peak_vram = int(torch.cuda.max_memory_allocated(0) // (1024 * 1024))
    total_wall_s = round(time.time() - t0, 2)

    adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    repo_root = Path(__file__).resolve().parents[2]
    summary = {
        "stage": "star",
        "timestamp": ts,
        "cft_llm_commit": _git_head(repo_root),
        "cft_fp256_commit": CFT_FP256_COMMIT,
        "model_key": args.model,
        "model_id": model_id,
        "start_adapter": args.adapter,
        "arm": args.arm,
        "dataset_path": str(dataset_path),
        "dataset_sha256": data_sha,
        "dataset_prompts": len(rows),
        "family_counts": family_counts,
        "accepted_rows": len(accepted_rows),
        "replay_rows": n_replay,
        "train_rows": len(train_rows),
        "adapter_dir": str(adapter_dir),
        "gpu_name": gpu_name,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "vram_check": vram_check,
        "sample_peak_vram_mib": sample_peak_vram,
        "train_peak_vram_mib": train_peak_vram,
        "sampling_stats": sampling_stats,
        "hyperparams": {
            "num_samples": args.num_samples,
            "keep_top_k": args.keep_top_k,
            "sample_batch_size": args.sample_batch_size,
            "max_completion_length": args.max_completion_length,
            "max_seq_length": args.max_seq_length,
            "stratified_per_family": args.stratified_per_family,
            "replay_ratio": args.replay_ratio,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "grad_accum": args.grad_accum,
            "lr": args.lr,
            "temperature": args.temperature,
            "seed": args.seed,
            "response_only_loss": True,
        },
        "train_metrics": {
            "global_step": int(train_res.global_step),
            "training_loss": float(train_res.training_loss),
            "sample_wall_seconds": sample_wall_s,
            "train_wall_seconds": train_wall_s,
            "total_wall_seconds": total_wall_s,
        },
    }
    (out_dir / "star_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"== STaR COMPLETE: accepted={len(accepted_rows)} steps={train_res.global_step} "
        f"loss={train_res.training_loss:.4f} peak_vram={max(sample_peak_vram, train_peak_vram)} MiB "
        f"wall={total_wall_s}s adapter={adapter_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
