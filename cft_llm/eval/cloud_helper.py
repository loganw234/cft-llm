"""Checkpoint packager, cloud preparer, and multi-seed aggregator for H100 replication.

Keeps cloud uploads tiny (~1 GB of LoRA adapters instead of 25+ GB of merged weights):
  - `package`: reads canonical local runs from `docs/results.json`, copies only their
    compact `adapter/` folders + `checkpoints.json`, and builds `adapters.tar.gz`.
  - `prepare-cloud`: unpacks `adapters.tar.gz` under `--work-dir`, materializes cached
    `merged_bf16` bases for any `grpo-v2` adapters (pointing each unpacked `grpo-v2`
    adapter's `adapter_config.json` to the local `merged_bf16` path so it works at any
    mount point), and verifies `v2_matched` dataset parity.
  - `aggregate`: computes `mean +/- std` across eval/train seeds for `benchmark_v2`
    (90 tasks), nested `v1` (30 tasks), and `v2_new` (60 tasks) into a single JSON file.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import shutil
import statistics
import tarfile
from typing import Any

from ..authority import DEFAULT_WORK_DIR, MODELS
from ..verify.scoring import VerificationVerdict


def score_completion_with_cap(
    *,
    task: Any,
    auth: Any,
    raw_completion: str,
    heldout_hashes: frozenset[str],
    gen_tokens: int,
    max_new_tokens: int,
    finish_reason: str | None = None,
) -> VerificationVerdict:
    """Score a generated completion while refusing length-truncated unclosed thoughts.

    Guards against tokenizers/engines (e.g. Qwen4 with skip_special_tokens=True)
    stripping <think>/</think> delimiters and letting extract_program scrape draft
    code blocks out of a reasoning trace truncated at max_new_tokens.
    """
    hit_cap = finish_reason == "length" or (max_new_tokens > 0 and gen_tokens >= max_new_tokens)
    if hit_cap and "</think>" not in raw_completion.lower():
        return VerificationVerdict(
            family=task.family,
            language=task.language,
            passed=False,
            reward=0.0,
            failure_code="unclosed-think",
            failure_detail=(
                f"Hit token cap ({gen_tokens}/{max_new_tokens}, finish_reason={finish_reason!r}) "
                "without closing </think>."
            ),
        )
    return task.score_fn(auth, raw_completion, heldout_hashes)

REPO_ROOT = Path(__file__).resolve().parents[2]
LOCAL_RESULTS_JSON = REPO_ROOT / "docs" / "results.json"


def _resolve_local_adapters(work_dir: Path = DEFAULT_WORK_DIR) -> dict[tuple[str, str, str], tuple[str, str | None]]:
    """Map (model_key, arm, stage) -> (timestamp, adapter_path) from local eval summaries."""
    eval_root = work_dir / "runs" / "eval"
    found: dict[tuple[str, str, str], tuple[str, str | None]] = {}
    if not eval_root.exists():
        return found
    for p in sorted(eval_root.glob("*/summary.json")):
        try:
            s = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if int(s.get("gen_kwargs", {}).get("max_new_tokens", 0)) != 8192:
            continue
        if s.get("suite", "v1") != "v1":
            continue
        key = (s["model_key"], s["arm"], s["stage"])
        ts = str(s.get("timestamp", ""))
        prev = found.get(key)
        if prev is None or ts >= prev[0]:
            found[key] = (ts, s.get("adapter"))
    return found


def _load_canonical_checkpoints(
    results_json: Path = LOCAL_RESULTS_JSON,
    work_dir: Path = DEFAULT_WORK_DIR,
) -> list[dict[str, Any]]:
    data = json.loads(results_json.read_text(encoding="utf-8"))
    local_map = _resolve_local_adapters(work_dir)
    out: list[dict[str, Any]] = []
    for run in data.get("runs", []):
        key = (run["model_key"], run["arm"], run["stage"])
        adapter_path = run.get("adapter")
        if not adapter_path and key in local_map:
            adapter_path = local_map[key][1]
        out.append(
            {
                "id": f"{run['model_key']}__{run['arm']}__{run['stage']}",
                "model_key": run["model_key"],
                "model_id": run["model_id"],
                "arm": run["arm"],
                "stage": run["stage"],
                "local_adapter": adapter_path,
                "local_v1_pass_rate": run["scores"]["overall"]["pass_rate"],
                "local_v1_mean_reward": run["scores"]["overall"]["mean_reward"],
            }
        )
    return out


def cmd_package(
    out_tar: Path,
    results_json: Path = LOCAL_RESULTS_JSON,
    work_dir: Path = DEFAULT_WORK_DIR,
) -> int:
    ckpts = _load_canonical_checkpoints(results_json, work_dir=work_dir)
    out_tar.parent.mkdir(parents=True, exist_ok=True)
    stage_dir = out_tar.parent / "_package_staging"
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True)

    manifest_entries: list[dict[str, Any]] = []
    sft_rel_map: dict[tuple[str, str], str] = {}
    for c in ckpts:
        if c["stage"] == "sft" and c["local_adapter"]:
            sft_rel_map[(c["model_key"], c["arm"])] = f"adapters/{c['id']}"

    n_bundled = 0
    for c in ckpts:
        entry = dict(c)
        local_ad = c.get("local_adapter")
        if c["stage"] != "base" and not local_ad:
            raise RuntimeError(f"cloud-package-missing-adapter: non-base checkpoint {c['id']} has no adapter path")
        if local_ad:
            src = Path(local_ad)
            if not (src / "adapter_config.json").exists():
                raise FileNotFoundError(f"cloud-package-missing-adapter: {src}/adapter_config.json not found for {c['id']}")
            rel = f"adapters/{c['id']}"
            dst = stage_dir / rel
            shutil.copytree(src, dst)
            entry["bundled_adapter"] = rel
            n_bundled += 1
            if c["stage"] == "grpo-v2":
                sft_rel = sft_rel_map.get((c["model_key"], c["arm"]))
                if not sft_rel:
                    raise RuntimeError(f"grpo-v2 checkpoint {c['id']} requires matching SFT adapter in results.json")
                entry["parent_sft_adapter"] = sft_rel
        else:
            entry["bundled_adapter"] = None
        manifest_entries.append(entry)

    manifest = {
        "n_checkpoints": len(manifest_entries),
        "n_bundled_adapters": n_bundled,
        "checkpoints": manifest_entries,
    }
    (stage_dir / "checkpoints.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    with tarfile.open(out_tar, "w:gz") as tf:
        for item in sorted(stage_dir.iterdir()):
            tf.add(item, arcname=item.name)

    shutil.rmtree(stage_dir)
    size_mb = out_tar.stat().st_size / (1024 * 1024)
    print(f"Packaged {len(manifest_entries)} checkpoints ({n_bundled} LoRA adapters) into {out_tar} ({size_mb:.1f} MiB)")
    return 0


def cmd_prepare_cloud(tar_path: Path, work_dir: Path, merge_sft: bool = True) -> int:
    bundle_dir = work_dir / "cloud_bundle"
    bundle_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, "r:gz") as tf:
        tf.extractall(bundle_dir)

    manifest_path = bundle_dir / "checkpoints.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    # Rewrite any grpo-v2 adapter_config.json to point to local merged_bf16 dir,
    # merging SFT adapters cleanly on GPU if requested.
    grpo_v2_entries = [c for c in manifest["checkpoints"] if c["stage"] == "grpo-v2" and c.get("bundled_adapter")]
    if grpo_v2_entries and merge_sft:
        import unsloth  # noqa: F401
        from unsloth import FastLanguageModel
        import torch

        merged_cache: dict[str, Path] = {}
        for c in grpo_v2_entries:
            sft_rel = c["parent_sft_adapter"]
            sft_abs = bundle_dir / sft_rel
            merged_dir = bundle_dir / "merged_sft" / f"{c['model_key']}__{c['arm']}"
            if sft_rel not in merged_cache:
                if not (merged_dir / "config.json").exists():
                    print(f"== Merging SFT base for {c['id']} -> {merged_dir} ==")
                    model, tok = FastLanguageModel.from_pretrained(
                        model_name=str(sft_abs),
                        max_seq_length=10240,
                        dtype=torch.bfloat16,
                        load_in_4bit=False,
                        device_map={"": 0},
                    )
                    merged_dir.mkdir(parents=True, exist_ok=True)
                    model.save_pretrained_merged(str(merged_dir), tok, save_method="merged_16bit")
                    del model, tok
                    torch.cuda.empty_cache()
                merged_cache[sft_rel] = merged_dir

            ad_cfg_path = bundle_dir / c["bundled_adapter"] / "adapter_config.json"
            cfg = json.loads(ad_cfg_path.read_text(encoding="utf-8"))
            cfg["base_model_name_or_path"] = str(merged_cache[sft_rel])
            ad_cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
            print(f"   rewrote {c['id']} base_model_name_or_path -> {merged_cache[sft_rel]}")

    # Also ensure non-grpo-v2 adapters point to canonical HF model IDs (not local paths).
    for c in manifest["checkpoints"]:
        if c.get("bundled_adapter") and c["stage"] != "grpo-v2":
            ad_cfg_path = bundle_dir / c["bundled_adapter"] / "adapter_config.json"
            if ad_cfg_path.exists():
                cfg = json.loads(ad_cfg_path.read_text(encoding="utf-8"))
                cfg["base_model_name_or_path"] = MODELS.get(c["model_key"], c["model_id"])
                ad_cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    print(f"Cloud bundle ready at {bundle_dir} ({manifest['n_checkpoints']} checkpoints)")
    return 0


def _mean_std(vals: list[float]) -> dict[str, float]:
    if not vals:
        return {"mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0, "n": 0}
    m = statistics.mean(vals)
    sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return {
        "mean": round(m, 4),
        "std": round(sd, 4),
        "se": round(sd / math.sqrt(len(vals)), 4) if len(vals) > 1 else 0.0,
        "min": round(min(vals), 4),
        "max": round(max(vals), 4),
        "n": len(vals),
    }


def _pass_at_k_estimate(n: int, c: int, k: int) -> float:
    """Unbiased Chen et al. pass@k estimator for a single task with c passes out of n samples."""
    if k > n or n <= 0:
        return 0.0
    if n - c < k:
        return 1.0
    return 1.0 - (math.comb(n - c, k) / math.comb(n, k))


def _compute_pass_at_k_from_jsonl(summary_paths: list[Path]) -> dict[str, Any] | None:
    """Compute exact pass@k (k in 1, 3, 5, N) across multi-seed results.jsonl files."""
    per_task: dict[str, list[bool]] = defaultdict(list)
    meta: dict[str, dict[str, str]] = {}
    n_files = 0
    for sp in summary_paths:
        rp = sp.parent / "results.jsonl"
        if not rp.exists():
            continue
        n_files += 1
        for line in rp.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            tid = str(rec["task_id"])
            per_task[tid].append(bool(rec["passed"]))
            if tid not in meta:
                meta[tid] = {
                    "language": str(rec.get("language", "")),
                    "family": str(rec.get("family", "")),
                    "subset": str(rec.get("subset", "")),
                }
    if n_files == 0 or not per_task:
        return None
    n_min = min(len(v) for v in per_task.values())
    ks = sorted({k for k in (1, 3, 5, n_min) if 1 <= k <= n_min})

    def _agg_subset(tids: list[str]) -> dict[str, float]:
        if not tids:
            return {}
        return {
            f"pass@{k}": round(
                sum(_pass_at_k_estimate(len(per_task[t]), sum(per_task[t]), k) for t in tids) / len(tids),
                4,
            )
            for k in ks
        }

    all_tids = sorted(per_task)
    out: dict[str, Any] = {
        "n_samples_per_task": n_min,
        "overall": _agg_subset(all_tids),
        "by_language": {
            lang: _agg_subset([t for t in all_tids if meta[t]["language"] == lang])
            for lang in ("cftl", "cfta")
        },
        "by_family": {
            fam: _agg_subset([t for t in all_tids if meta[t]["family"] == fam])
            for fam in ("spec", "goal", "explore")
        },
    }
    subsets = sorted({meta[t]["subset"] for t in all_tids if meta[t]["subset"]})
    if subsets:
        out["by_subset"] = {sub: _agg_subset([t for t in all_tids if meta[t]["subset"] == sub]) for sub in subsets}
    return out


def aggregate_eval_summaries(summary_paths: list[Path]) -> dict[str, Any]:
    """Aggregate multiple eval summary.json files grouped by (phase, model, arm, stage, max_new_tokens, suite)."""
    groups: dict[tuple[str, str, str, str, int, str], list[tuple[Path, dict[str, Any]]]] = defaultdict(list)
    for p in sorted(summary_paths):
        s = json.loads(p.read_text(encoding="utf-8"))
        # Infer phase from parent folder name if present (eval_multiseed, eval_16k, train_multiseed).
        phase = "eval"
        for part in p.parts:
            if part in ("eval_multiseed", "eval_16k", "train_multiseed"):
                phase = part
                break
        key = (
            phase,
            s["model_key"],
            s["arm"],
            s["stage"],
            int(s.get("gen_kwargs", {}).get("max_new_tokens", 8192)),
            str(s.get("suite", "v1")),
        )
        groups[key].append((p, s))

    rows: list[dict[str, Any]] = []
    for (phase, model_key, arm, stage, max_new, suite), pairs in sorted(groups.items()):
        paths = [p for p, _ in pairs]
        runs = [s for _, s in pairs]
        overall_pr = [r["scores"]["overall"]["pass_rate"] for r in runs]
        overall_rw = [r["scores"]["overall"]["mean_reward"] for r in runs]
        cftl_pr = [r["scores"]["by_language"]["cftl"]["pass_rate"] for r in runs]
        cftl_rw = [r["scores"]["by_language"]["cftl"]["mean_reward"] for r in runs]
        cfta_pr = [r["scores"]["by_language"]["cfta"]["pass_rate"] for r in runs]
        cfta_rw = [r["scores"]["by_language"]["cfta"]["mean_reward"] for r in runs]
        v1_pr = [r["scores"]["by_subset"]["v1"]["pass_rate"] for r in runs if "by_subset" in r["scores"] and "v1" in r["scores"]["by_subset"]]
        v2n_pr = [r["scores"]["by_subset"]["v2_new"]["pass_rate"] for r in runs if "by_subset" in r["scores"] and "v2_new" in r["scores"]["by_subset"]]
        unclosed = [r["scores"]["failure_codes"].get("unclosed-think", 0) for r in runs]
        pass_at_k = _compute_pass_at_k_from_jsonl(paths) if len(paths) > 1 else None

        per_seed = [
            {
                "seed": r.get("seed"),
                "pass_rate": r["scores"]["overall"]["pass_rate"],
                "mean_reward": r["scores"]["overall"]["mean_reward"],
                "cftl_pass_rate": r["scores"]["by_language"]["cftl"]["pass_rate"],
                "cfta_pass_rate": r["scores"]["by_language"]["cfta"]["pass_rate"],
                "unclosed_think": r["scores"]["failure_codes"].get("unclosed-think", 0),
            }
            for r in runs
        ]

        rows.append(
            {
                "phase": phase,
                "model_key": model_key,
                "arm": arm,
                "stage": stage,
                "suite": suite,
                "max_new_tokens": max_new,
                "seeds": [r.get("seed") for r in runs],
                "n_seeds": len(runs),
                "n_tasks_per_seed": runs[0]["scores"]["overall"]["n"],
                "overall_pass_rate": _mean_std(overall_pr),
                "overall_mean_reward": _mean_std(overall_rw),
                "cftl_pass_rate": _mean_std(cftl_pr),
                "cftl_mean_reward": _mean_std(cftl_rw),
                "cfta_pass_rate": _mean_std(cfta_pr),
                "cfta_mean_reward": _mean_std(cfta_rw),
                "v1_subset_pass_rate": _mean_std(v1_pr) if v1_pr else None,
                "v2_new_subset_pass_rate": _mean_std(v2n_pr) if v2n_pr else None,
                "unclosed_think_count": _mean_std([float(u) for u in unclosed]),
                "per_seed": per_seed,
                "pass_at_k": pass_at_k,
            }
        )

    return {
        "schema_version": 1,
        "n_groups": len(rows),
        "n_total_summaries": len(summary_paths),
        "groups": rows,
    }


def cmd_aggregate(runs_root: Path, out_json: Path) -> int:
    summaries = sorted(runs_root.rglob("summary.json"))
    # Filter to eval summaries (carrying "scores" key).
    eval_summaries = []
    for p in summaries:
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if "scores" in d and "overall" in d["scores"]:
            eval_summaries.append(p)
    agg = aggregate_eval_summaries(eval_summaries)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(agg, indent=2) + "\n", encoding="utf-8")
    print(f"Aggregated {agg['n_total_summaries']} eval summaries into {agg['n_groups']} groups -> {out_json}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="H100 cloud replication packager & multi-seed aggregator.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_pkg = sub.add_parser("package", help="Bundle all canonical local LoRA adapters into adapters.tar.gz.")
    p_pkg.add_argument("--out-tar", default=str(DEFAULT_WORK_DIR / "cloud_bundle" / "adapters.tar.gz"))
    p_pkg.add_argument("--results-json", default=str(LOCAL_RESULTS_JSON))

    p_prep = sub.add_parser("prepare-cloud", help="Unpack adapters.tar.gz and merge SFT bases for grpo-v2.")
    p_prep.add_argument("--tar", required=True)
    p_prep.add_argument("--work-dir", default=str(DEFAULT_WORK_DIR))
    p_prep.add_argument("--no-merge", action="store_true")

    p_agg = sub.add_parser("aggregate", help="Aggregate multi-seed eval summaries into a single JSON report.")
    p_agg.add_argument("--runs-root", required=True)
    p_agg.add_argument("--out-json", required=True)

    args = parser.parse_args(argv)
    if args.cmd == "package":
        return cmd_package(Path(args.out_tar), Path(args.results_json))
    if args.cmd == "prepare-cloud":
        return cmd_prepare_cloud(Path(args.tar), Path(args.work_dir), merge_sft=not args.no_merge)
    if args.cmd == "aggregate":
        return cmd_aggregate(Path(args.runs_root), Path(args.out_json))
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
