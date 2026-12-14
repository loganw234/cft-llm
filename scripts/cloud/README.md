# Cloud GPU Replication Playbook (RunPod H200 / H100)

Self-contained utilities to reproduce or extend `cft-llm`'s multi-seed `benchmark_v2` (90-task) evaluation (`pass@1/3/5`), `16,384`-token thinking-cap sweep, and 3-seed SFT → GRPO training replication on a rented cloud GPU.

## Files

- `runpod_ops.py` — RunPod GraphQL lifecycle CLI (`public-catalog`, `catalog`, `deploy`, `status`, `terminate`). Reads `RUNPOD_API_KEY` from env or `$CFT_LLM_WORK_DIR/.runpod.env` (never stored in the repo).
- `bootstrap_pod.sh` — Clones `cft-llm` + pinned `cft-fp256 @ 6196267e`, creates an isolated `uv` venv with Unsloth/TRL/mpmath, and runs `cft_llm.env_check --require-ml --require-unsloth` (including a real Triton CUDA kernel probe).
- `install_vllm_sidecar.sh` — Installs an isolated vLLM sidecar venv (`venv_vllm`) beside Unsloth so `runner_vllm.py` evaluates `benchmark_v2` at `~6,300–6,800 tok/s` (~35× faster than HF `model.generate`) via FlashAttention-3 + PagedAttention + Punica GPU LoRA.
- `eval_extensions.sh` — Runs the expanded 16k thinking-cap sweep (all 20 checkpoints × seed 42 + 3 seeds on the top 6 checkpoints) and the same-family zero-shot Qwen3 scaling ladder (`Qwen3-8B`, `Qwen3-14B`, `Qwen3-32B`, 5 seeds @ 8k + 1 seed @ 16k, staged one-by-one in `/dev/shm`).
- `eval_qwen4_bf16.sh` — Installs an isolated vLLM nightly (`>=0.36.0`) sidecar and evaluates unquantized BF16 `Qwen/Qwen4-35B-A3B` (`--language-model-only --trust-remote-code`) on `benchmark_v2` (5 seeds @ 8k + 1 seed @ 16k), staging the 114 GB weights in `/dev/shm` when available and re-aggregating `cloud_v2_results.json`.
- `run_all_tmux.sh` — Zero-idle master orchestrator meant to run inside `tmux`: runs Phase 1 (`eval-multiseed`, 5 seeds → `pass@1/3/5`), Phase 2 (`eval-16k`), Phase 3 (`train-multiseed`), and Phase 4 (`aggregate`).

## Recommended Batch Sizes (Qwen3-4B bf16 GQA KV-Cache Math)

Qwen3-4B uses 36 layers × 8 KV heads × 128 head-dim × 2 (K+V) × 2 B = **144 KiB/token** (~1.37 GB/seq at 8k, ~2.55 GB/seq at 16k):

| GPU | VRAM | HBM BW | `--bs-8k` (90 tasks) | `--bs-16k` (90 tasks) | Peak Eval VRAM |
|---|---:|---:|---:|---:|---:|
| **H200 NVL / SXM** *(Recommended)* | 141–143 GB | 4.80 TB/s | `45` (2 batches) | `30` (3 batches) | ~70–85 GB |
| **H100 SXM** | 80 GB | 3.35 TB/s | `30` (3 batches) | `15` (6 batches) | ~49–55 GB |
| **A100 80GB SXM** | 80 GB | 2.04 TB/s | `30` (3 batches) | `15` (6 batches) | ~49–55 GB |

## End-to-End 5-Step Workflow

```bash
# 1. Locally: package all canonical LoRA adapters (~1.5 GiB instead of 25+ GiB merged weights)
python -m cft_llm.eval.cloud_helper package --out-tar /root/cft-llm-work/cloud_bundle/adapters.tar.gz

# 2. Deploy a Secure Cloud GPU pod (ensure SSH public key is in RunPod Settings)
python scripts/cloud/runpod_ops.py catalog
python scripts/cloud/runpod_ops.py deploy --gpu-id "NVIDIA H200 NVL" --cloud-type SECURE --vol-gb 140
python scripts/cloud/runpod_ops.py status --pod-id <POD_ID>   # prints IP and exposed TCP port

# 3. Bootstrap the pod & upload adapters.tar.gz in parallel
ssh -p <PORT> root@<IP> 'bash -s' < scripts/cloud/bootstrap_pod.sh
scp -P <PORT> /root/cft-llm-work/cloud_bundle/adapters.tar.gz root@<IP>:/workspace/adapters.tar.gz
# Once upload finishes, verify tarball and touch sentinel:
ssh -p <PORT> root@<IP> 'tar -tzf /workspace/adapters.tar.gz >/dev/null && touch /workspace/adapters.tar.gz.ready'

# 4. Launch all 3 phases inside tmux (resumable; skips completed summary.json files)
ssh -p <PORT> root@<IP> 'tmux new-session -d -s cft-cloud bash /workspace/repos/cft-llm/scripts/cloud/run_all_tmux.sh --bs-8k 45 --bs-16k 30'

# 5. Once /workspace/cft-llm-work/cloud_runs/DONE_ALL exists, download results & terminate pod!
scp -P <PORT> root@<IP>:/workspace/cft-llm-work/cloud_runs/cloud_v2_results.json docs/cloud_v2_results.json
python scripts/cloud/runpod_ops.py terminate --pod-id <POD_ID>
```
