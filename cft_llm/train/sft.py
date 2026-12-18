"""Unsloth LoRA/QLoRA SFT trainer for cft-llm experimental arms.

Trained arms (`cftl-only`, `cfta-only`, `combined`) share identical
hyperparameters, step/epoch budget, LoRA rank, and response-only loss masking so
comparisons across arms and scales (Qwen3-1.7B vs Qwen3-4B) remain
example-count-matched (1,800 SFT examples per arm).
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
from unsloth.chat_templates import train_on_responses_only
from datasets import Dataset
import torch
from trl import SFTConfig, SFTTrainer

from ..authority import CFT_FP256_COMMIT, DEFAULT_WORK_DIR, MODELS, load_authority
from ..benchmark import load_heldout_hashes_v2
from ..data.build_datasets import DataLeakageError
from ..eval.runner import _assert_all_cuda


LORA_TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


def _git_head(repo_root: Path) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.stdout.strip() if proc.returncode == 0 else "nogit"


def _load_and_verify_sft_jsonl(path: Path, heldout: frozenset[str]) -> tuple[list[dict[str, Any]], str]:
    raw = path.read_text(encoding="utf-8")
    sha = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    for rec in rows:
        ch = rec.get("canonical_hash")
        sh = rec.get("structure_hash")
        if (ch and ch in heldout) or (sh and sh in heldout):
            raise DataLeakageError(
                f"data-leakage-detected: SFT record {rec.get('id')} collides with heldout_hashes.json"
            )
    return rows, sha


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Unsloth SFT for a cft-llm arm.")
    parser.add_argument("--model", required=True, help="Model key (qwen3-1.7b, qwen3-4b) or HF repo.")
    parser.add_argument("--arm", required=True, choices=("cftl-only", "cfta-only", "combined"))
    parser.add_argument("--dataset", required=True, help="Path to arm sft.jsonl.")
    parser.add_argument("--out-dir", default=None, help="Output directory (defaults under /root/cft-llm-work/runs/sft/).")
    parser.add_argument("--max-seq-length", type=int, default=6144)
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--max-steps", type=int, default=-1, help="Override epochs with exact step count when > 0.")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--warmup-steps", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--vram-fraction", type=float, default=0.78)
    args = parser.parse_args(argv)

    load_authority()
    heldout = load_heldout_hashes_v2()
    dataset_path = Path(args.dataset)
    rows, data_sha = _load_and_verify_sft_jsonl(dataset_path, heldout)
    if not rows:
        raise RuntimeError(f"sft-empty-dataset: {dataset_path}")

    model_id = MODELS.get(args.model, args.model)
    model_slug = args.model.replace("/", "_")
    ts = time.strftime("%Y%m%d-%H%M%S")
    out_dir = (
        Path(args.out_dir)
        if args.out_dir
        else DEFAULT_WORK_DIR / "runs" / "sft" / f"{ts}-{model_slug}-{args.arm}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    adapter_dir = out_dir / "adapter"

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    if torch.cuda.is_available() and 0.0 < args.vram_fraction < 1.0:
        torch.cuda.set_per_process_memory_fraction(args.vram_fraction, 0)
    print(
        f"== SFT: model={model_id} arm={args.arm} gpu={gpu_name} "
        f"rows={len(rows)} epochs={args.epochs} max_steps={args.max_steps} lr={args.lr}"
    )
    print(f"   dataset={dataset_path} (sha256={data_sha[:16]})")
    print(f"   out_dir={out_dir}")
    sys.stdout.flush()

    t0 = time.time()
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_id,
        max_seq_length=args.max_seq_length,
        dtype=torch.bfloat16,
        load_in_4bit=args.load_in_4bit,
        device_map={"": 0},
    )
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
    # Note: Unsloth's rotated int8 LoRA base keeps active int8 weights on CUDA while
    # parking unused bf16 shadows on CPU; verify 100% of trainable LoRA params are on CUDA.
    off_lora = [n for n, p in model.named_parameters() if p.requires_grad and p.device.type != "cuda"]
    if off_lora:
        raise RuntimeError(f"vram-offload-detected: trainable LoRA params off CUDA: {off_lora[:5]}")
    vram_check["trainable_params_on_cuda"] = True

    formatted_texts = [
        tokenizer.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=False)
        for r in rows
    ]
    train_ds = Dataset.from_dict({"text": formatted_texts})

    sft_cfg = SFTConfig(
        output_dir=str(out_dir / "checkpoints"),
        dataset_text_field="text",
        max_length=args.max_seq_length,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        learning_rate=args.lr,
        warmup_steps=args.warmup_steps,
        lr_scheduler_type="cosine",
        optim="adamw_8bit",
        weight_decay=0.01,
        bf16=True,
        fp16=False,
        logging_steps=5,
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
    wall_s = round(time.time() - t0, 2)
    peak_vram_mib = int(torch.cuda.max_memory_allocated(0) // (1024 * 1024))

    adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    repo_root = Path(__file__).resolve().parents[2]
    summary = {
        "stage": "sft",
        "timestamp": ts,
        "cft_llm_commit": _git_head(repo_root),
        "cft_fp256_commit": CFT_FP256_COMMIT,
        "model_key": args.model,
        "model_id": model_id,
        "arm": args.arm,
        "dataset_path": str(dataset_path),
        "dataset_sha256": data_sha,
        "dataset_rows": len(rows),
        "adapter_dir": str(adapter_dir),
        "gpu_name": gpu_name,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "vram_check": vram_check,
        "peak_vram_mib": peak_vram_mib,
        "hyperparams": {
            "max_seq_length": args.max_seq_length,
            "load_in_4bit": args.load_in_4bit,
            "lora_r": args.lora_r,
            "lora_alpha": args.lora_alpha,
            "epochs": args.epochs,
            "max_steps": args.max_steps,
            "batch_size": args.batch_size,
            "grad_accum": args.grad_accum,
            "lr": args.lr,
            "warmup_steps": args.warmup_steps,
            "seed": args.seed,
            "response_only_loss": True,
        },
        "train_metrics": {
            "global_step": int(train_res.global_step),
            "training_loss": float(train_res.training_loss),
            "wall_seconds": wall_s,
        },
    }
    summary_path = out_dir / "sft_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"== SFT COMPLETE: steps={train_res.global_step} loss={train_res.training_loss:.4f} "
        f"peak_vram={peak_vram_mib} MiB wall={wall_s}s adapter={adapter_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
