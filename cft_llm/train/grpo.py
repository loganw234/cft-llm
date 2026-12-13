"""Unsloth Verifiable GRPO trainer backed strictly by cft-fp256 mechanical rewards.

Takes an SFT LoRA adapter (or base model), runs GRPO rollouts with thinking
enabled, scores every completion via `cft_llm.train.rewards` (exact `cft_golden`
+ `cftc` + `seq` verification), and saves the RL-tuned LoRA adapter alongside a
provenance-stamped `grpo_summary.json`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

# Unsloth MUST be imported before trl/transformers/peft.
import unsloth  # noqa: F401
from unsloth import FastLanguageModel
from datasets import Dataset
import torch
from trl import GRPOConfig, GRPOTrainer

from ..authority import CFT_FP256_COMMIT, DEFAULT_WORK_DIR, MODELS, load_authority
from ..benchmark import load_heldout_hashes
from ..data.build_datasets import DataLeakageError
from ..eval.runner import _assert_all_cuda
from .rewards import make_trl_reward_fn
from .sft import LORA_TARGET_MODULES


def _git_head(repo_root: Path) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.stdout.strip() if proc.returncode == 0 else "nogit"


def _load_and_verify_grpo_jsonl(path: Path, heldout: frozenset[str]) -> tuple[list[dict[str, Any]], str]:
    raw = path.read_text(encoding="utf-8")
    sha = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    for rec in rows:
        ch = rec.get("canonical_hash")
        sh = rec.get("structure_hash")
        if (ch and ch in heldout) or (sh and sh in heldout):
            raise DataLeakageError(
                f"data-leakage-detected: GRPO record {rec.get('id')} collides with heldout_hashes.json"
            )
    return rows, sha


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Unsloth Verifiable GRPO for a cft-llm arm.")
    parser.add_argument("--model", required=True, help="Base model key (qwen3-1.7b, qwen3-4b) or HF repo.")
    parser.add_argument("--arm", required=True, choices=("cftl-only", "cfta-only", "combined"))
    parser.add_argument("--adapter", default=None, help="Starting SFT LoRA adapter directory (recommended).")
    parser.add_argument("--dataset", required=True, help="Path to arm grpo.jsonl.")
    parser.add_argument("--out-dir", default=None, help="Output directory (defaults under /root/cft-llm-work/runs/grpo/).")
    parser.add_argument("--max-seq-length", type=int, default=6144)
    parser.add_argument("--max-completion-length", type=int, default=4096)
    parser.add_argument(
        "--max-ref-assistant-chars",
        type=int,
        default=14000,
        help="Skip ultra-long GRPO prompts whose reference trace exceeds this char budget (prevents 100%-clipped zero-std steps).",
    )
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--num-generations", type=int, default=4)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-6)
    parser.add_argument(
        "--beta",
        type=float,
        default=0.0,
        help="KL penalty coefficient. Keep 0.0 when resuming a PEFT SFT adapter (TRL's disable_adapter() ref is the base model, not SFT!).",
    )
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--vram-fraction", type=float, default=0.78)
    args = parser.parse_args(argv)

    auth = load_authority()
    heldout = load_heldout_hashes()
    dataset_path = Path(args.dataset)
    rows, data_sha = _load_and_verify_grpo_jsonl(dataset_path, heldout)
    if args.max_ref_assistant_chars > 0:
        before = len(rows)
        rows = [
            r for r in rows
            if len(next((m.get("content", "") for m in reversed(r.get("messages", [])) if m.get("role") == "assistant"), ""))
            <= args.max_ref_assistant_chars
        ]
        print(f"   filtered GRPO prompts by ref_chars <= {args.max_ref_assistant_chars}: {len(rows)}/{before} kept")
    if not rows:
        raise RuntimeError(f"grpo-empty-dataset: {dataset_path}")

    model_id = MODELS.get(args.model, args.model)
    model_slug = args.model.replace("/", "_")
    ts = time.strftime("%Y%m%d-%H%M%S")
    out_dir = (
        Path(args.out_dir)
        if args.out_dir
        else DEFAULT_WORK_DIR / "runs" / "grpo" / f"{ts}-{model_slug}-{args.arm}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    adapter_dir = out_dir / "adapter"

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    if torch.cuda.is_available() and 0.0 < args.vram_fraction < 1.0:
        torch.cuda.set_per_process_memory_fraction(args.vram_fraction, 0)
    print(
        f"== GRPO: model={model_id} adapter={args.adapter} arm={args.arm} gpu={gpu_name} "
        f"prompts={len(rows)} G={args.num_generations} max_comp={args.max_completion_length}"
    )
    print(f"   dataset={dataset_path} (sha256={data_sha[:16]})")
    print(f"   out_dir={out_dir}")
    sys.stdout.flush()

    t0 = time.time()
    load_target = args.adapter if args.adapter else model_id
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=load_target,
        max_seq_length=args.max_seq_length,
        dtype=torch.bfloat16,
        load_in_4bit=args.load_in_4bit,
        device_map={"": 0},
    )
    if not args.adapter:
        vram_check = _assert_all_cuda(model)
        model = FastLanguageModel.get_peft_model(
            model,
            r=args.lora_r,
            target_modules=LORA_TARGET_MODULES,
            lora_alpha=args.lora_alpha,
            lora_dropout=0.0,
            bias="none",
            use_gradient_checkpointing="unsloth",
            random_state=args.seed,
            use_rslora=False,
        )
    else:
        # Ensure loaded SFT LoRA adapter has Unsloth training kernels + gradient checkpointing enabled.
        FastLanguageModel.for_training(model, use_gradient_checkpointing="unsloth")
        for name, param in model.named_parameters():
            if "lora_" in name:
                param.requires_grad = True
        vram_check = {"loaded_from_adapter": True}
    off_lora = [n for n, p in model.named_parameters() if p.requires_grad and p.device.type != "cuda"]
    if off_lora:
        raise RuntimeError(f"vram-offload-detected: trainable LoRA params off CUDA: {off_lora[:5]}")
    vram_check["trainable_params_on_cuda"] = True

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "left"

    records_by_id = {str(r["id"]): r for r in rows}
    prompt_ds = Dataset.from_list(
        [
            {
                "task_id": str(r["id"]),
                "prompt": [m for m in r["messages"] if m["role"] in ("system", "user")],
            }
            for r in rows
        ]
    )

    reward_fn = make_trl_reward_fn(auth, records_by_id, heldout_hashes=heldout)

    grpo_cfg = GRPOConfig(
        output_dir=str(out_dir / "checkpoints"),
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_generations=args.num_generations,
        generation_batch_size=args.num_generations,
        max_completion_length=args.max_completion_length,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        learning_rate=args.lr,
        beta=args.beta,
        temperature=args.temperature,
        top_p=0.95,
        top_k=20,
        loss_type="dr_grpo",
        # Keep truncated completions in the loss so unclosed-think loops get actively penalized (reward=0.0).
        mask_truncated_completions=False,
        chat_template_kwargs={"enable_thinking": True},
        optim="adamw_8bit",
        bf16=True,
        fp16=False,
        logging_steps=1,
        save_strategy="no",
        seed=args.seed,
        report_to="none",
        use_vllm=False,
    )

    trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        reward_funcs=[reward_fn],
        args=grpo_cfg,
        train_dataset=prompt_ds,
    )

    torch.cuda.reset_peak_memory_stats(0)
    train_res = trainer.train()
    wall_s = round(time.time() - t0, 2)
    peak_vram_mib = int(torch.cuda.max_memory_allocated(0) // (1024 * 1024))

    adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    repo_root = Path(__file__).resolve().parents[2]
    summary = {
        "stage": "grpo",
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
        "adapter_dir": str(adapter_dir),
        "gpu_name": gpu_name,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "vram_check": vram_check,
        "peak_vram_mib": peak_vram_mib,
        "hyperparams": {
            "max_seq_length": args.max_seq_length,
            "max_completion_length": args.max_completion_length,
            "load_in_4bit": args.load_in_4bit,
            "num_generations": args.num_generations,
            "epochs": args.epochs,
            "max_steps": args.max_steps,
            "batch_size": args.batch_size,
            "grad_accum": args.grad_accum,
            "lr": args.lr,
            "beta": args.beta,
            "temperature": args.temperature,
            "loss_type": "dr_grpo",
            "seed": args.seed,
        },
        "train_metrics": {
            "global_step": int(train_res.global_step),
            "training_loss": float(train_res.training_loss),
            "wall_seconds": wall_s,
        },
    }
    summary_path = out_dir / "grpo_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"== GRPO COMPLETE: steps={train_res.global_step} loss={train_res.training_loss:.4f} "
        f"peak_vram={peak_vram_mib} MiB wall={wall_s}s adapter={adapter_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
