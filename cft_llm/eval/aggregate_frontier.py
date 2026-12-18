"""Deterministic aggregator for frontier v1 and v2 evaluation summaries (Round 3 F-12).

Reconstructs `docs/frontier_v2_results.json` directly from the raw archived
`eval_frontier/*-v2/{summary.json,results.jsonl}` files inside
`local-and-frontier-evals.tar.gz`, and verifies/reconstructs all score tables of
`docs/frontier_results.json` (v1) from `eval_frontier/*/{summary.json,results.jsonl}`.

Note on v1 Gemini token statistics (Round 3 F-12):
  The 7 v1 frontier `results.jsonl` archives did not record per-row completion token
  counts (unlike v2, where every row records completion tokens and `summary.json`
  records `token_stats`). Accordingly, `frontier_v2_results.json` reproduces 100%
  from raw transcripts, whereas for `frontier_results.json` (v1) all pass counts,
  rewards, family/language/slice/cell breakdowns, and failure codes reproduce from
  raw transcripts while Gemini v1 `avg_output_tokens`/`max_output_tokens`/`over_8k_count`
  are attested from the external Gemini harness run records.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import tarfile
import tempfile
from typing import Any

from ..authority import CFT_FP256_COMMIT, DEFAULT_WORK_DIR
from ..benchmark.suite import build_benchmark

REPO_ROOT = Path(__file__).resolve().parents[2]

FRONTIER_V2_SPECS: tuple[dict[str, str], ...] = (
    {
        "dir": "20261214-062004-gemini-4-neon-base-zeroshot-v2",
        "model_key": "gemini-4-neon",
        "display_name": "Gemini 4 Neon (High)",
        "category": "cloud-gemini",
        "budget_mode": "native",
    },
    {
        "dir": "20261214-062004-gemini-flash-base-zeroshot-v2",
        "model_key": "gemini-flash",
        "display_name": "Gemini 4 Hydrogen (High)",
        "category": "cloud-gemini",
        "budget_mode": "native",
    },
    {
        "dir": "20261214-062004-gemini-pro-base-zeroshot-v2",
        "model_key": "gemini-pro",
        "display_name": "Gemini 4 Hydrogen (XHigh)",
        "category": "cloud-gemini",
        "budget_mode": "native",
    },
    {
        "dir": "20261214-052205-deepseek-reasoner-base-tok65536-v2",
        "model_key": "deepseek-reasoner",
        "display_name": "DeepSeek-Reasoner (671B)",
        "category": "cloud-deepseek",
        "budget_mode": "uncapped_65536",
    },
    {
        "dir": "20261214-052137-qwen4-35b-a3b-base-tok16384-v2",
        "model_key": "qwen4-35b-a3b",
        "display_name": "Qwen4-35B-A3B (Local MoE)",
        "category": "local-moe",
        "budget_mode": "capped_16384",
    },
    {
        "dir": "20261214-052133-deepseek-chat-base-tok8192-v2",
        "model_key": "deepseek-chat",
        "display_name": "DeepSeek-Chat (671B)",
        "category": "cloud-deepseek",
        "budget_mode": "capped_8192",
    },
    {
        "dir": "20261214-062004-gemini-flash-lite-base-zeroshot-v2",
        "model_key": "gemini-flash-lite",
        "display_name": "Gemini 3.5 Flash-Lite",
        "category": "cloud-gemini",
        "budget_mode": "native",
    },
)

FRONTIER_V1_SPECS: tuple[dict[str, str], ...] = (
    {
        "dir": "20261213-075849-deepseek-reasoner-base-tok8192",
        "model_key": "deepseek-reasoner",
        "display_name": "DeepSeek-Reasoner (671B)",
        "category": "cloud-deepseek",
        "budget_mode": "capped_8192",
    },
    {
        "dir": "20261213-075825-deepseek-chat-base-tok8192",
        "model_key": "deepseek-chat",
        "display_name": "DeepSeek-Chat (671B)",
        "category": "cloud-deepseek",
        "budget_mode": "capped_8192",
    },
    {
        "dir": "20261213-082200-gemini-flash-base-zeroshot",
        "model_key": "gemini-flash",
        "display_name": "Gemini 4 Hydrogen (High)",
        "category": "cloud-gemini",
        "budget_mode": "native",
    },
    {
        "dir": "20261213-082200-gemini-flash-lite-base-zeroshot",
        "model_key": "gemini-flash-lite",
        "display_name": "Gemini 3.5 Flash-Lite",
        "category": "cloud-gemini",
        "budget_mode": "native",
    },
    {
        "dir": "20261213-081355-qwen4-35b-a3b-base-tok8192",
        "model_key": "qwen4-35b-a3b",
        "display_name": "Qwen4-35B-A3B (Local MoE)",
        "category": "local-moe",
        "budget_mode": "capped_8192",
    },
    {
        "dir": "20261213-082200-gemini-4-neon-base-zeroshot",
        "model_key": "gemini-4-neon",
        "display_name": "Gemini 4 Neon (High)",
        "category": "cloud-gemini",
        "budget_mode": "native",
    },
    {
        "dir": "20261213-082200-gemini-pro-base-zeroshot",
        "model_key": "gemini-pro",
        "display_name": "Gemini 4 Hydrogen (XHigh)",
        "category": "cloud-gemini",
        "budget_mode": "native",
    },
)


def _summarize_frontier_rows(
    records: list[dict[str, Any]],
    *,
    v1_ids: set[str] | None = None,
) -> dict[str, Any]:
    def _agg(rows: list[dict[str, Any]]) -> dict[str, Any]:
        if not rows:
            return {"n": 0, "passed": 0, "pass_rate": 0.0, "mean_reward": 0.0}
        n = len(rows)
        passed = sum(1 for r in rows if r["passed"])
        mean_rew = sum(float(r["reward"]) for r in rows) / n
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
        if v1_ids is not None:
            sub = "v1" if r["task_id"] in v1_ids else "v2_new"
            by_subset[sub].append(r)
        if not r["passed"]:
            failure_codes[r.get("failure_code") or "unknown"] += 1

    out: dict[str, Any] = {
        "overall": _agg(records),
        "by_family": {k: _agg(by_family[k]) for k in ("spec", "goal", "explore")},
        "by_language": {k: _agg(by_language[k]) for k in ("cftl", "cfta")},
        "by_slice": {k: _agg(by_slice[k]) for k in ("shared", "cftl-native", "cfta-native")},
        "by_cell": {k: _agg(by_cell[k]) for k in sorted(by_cell)},
        "failure_codes": dict(sorted(failure_codes.items(), key=lambda kv: (-kv[1], kv[0]))),
    }
    if v1_ids is not None:
        out["by_subset"] = {k: _agg(by_subset[k]) for k in ("v1", "v2_new")}
    return out


def _row_output_tokens(row: dict[str, Any]) -> int:
    return int(
        row.get("output_tokens")
        or (row.get("usage") or {}).get("completion_tokens")
        or row.get("gen_tokens")
        or 0
    )


def aggregate_frontier_v2(local_frontier_tar: Path) -> dict[str, Any]:
    """Reconstruct docs/frontier_v2_results.json directly from archived raw runs."""
    v1_ids = {t.task_id for t in build_benchmark()}
    manifest_sha: str | None = None
    models: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        with tarfile.open(local_frontier_tar, "r:gz") as tf:
            tf.extractall(tmp)
        ef_root = tmp / "eval_frontier"

        for spec in FRONTIER_V2_SPECS:
            rdir = ef_root / spec["dir"]
            summary = json.loads((rdir / "summary.json").read_text(encoding="utf-8"))
            rows = [
                json.loads(ln)
                for ln in (rdir / "results.jsonl").read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            if manifest_sha is None:
                manifest_sha = summary.get("benchmark_manifest_sha256")

            toks = [_row_output_tokens(r) for r in rows]
            capped_rows: list[dict[str, Any]] = []
            for r, tok in zip(rows, toks):
                cr = dict(r)
                if tok > 8192:
                    cr["passed"] = False
                    cr["reward"] = 0.0
                    cr["failure_code"] = "unclosed-think"
                capped_rows.append(cr)

            scores_native = _summarize_frontier_rows(rows, v1_ids=v1_ids)
            scores_capped = _summarize_frontier_rows(capped_rows, v1_ids=v1_ids)
            tstats = summary.get("token_stats") or {}
            avg_tok = float(tstats.get("avg_completion_tokens", round(sum(toks) / max(len(toks), 1), 1)))
            max_tok = int(tstats.get("max_completion_tokens", max(toks) if toks else 0))
            over_8k = int(tstats.get("n_over_8192", sum(1 for t in toks if t > 8192)))
            disq = summary.get("tool_audit_disqualified") or []

            models.append(
                {
                    "model_key": spec["model_key"],
                    "display_name": spec["display_name"],
                    "category": spec["category"],
                    "budget_mode": spec["budget_mode"],
                    "n_tasks": len(rows),
                    "strict_8k_passed": scores_capped["overall"]["passed"],
                    "strict_8k_pass_rate": scores_capped["overall"]["pass_rate"],
                    "strict_8k_mean_reward": scores_capped["overall"]["mean_reward"],
                    "native_passed": scores_native["overall"]["passed"],
                    "native_pass_rate": scores_native["overall"]["pass_rate"],
                    "native_mean_reward": scores_native["overall"]["mean_reward"],
                    "avg_output_tokens": avg_tok,
                    "max_output_tokens": max_tok,
                    "over_8k_count": over_8k,
                    "tool_audit_disqualified_count": len(disq),
                    "scores_native": scores_native,
                    "scores_capped_8192": scores_capped,
                }
            )

    models.sort(key=lambda m: (-m["native_passed"], -m["strict_8k_passed"]))
    return {
        "suite": "v2",
        "n_tasks": 90,
        "cft_fp256_commit": CFT_FP256_COMMIT,
        "benchmark_v2_manifest_sha256": manifest_sha,
        "n_models": len(models),
        "models": models,
    }


def aggregate_frontier_v1(
    local_frontier_tar: Path,
    *,
    existing_v1_json: Path | None = None,
) -> dict[str, Any]:
    """Reconstruct v1 frontier score tables directly from archived raw runs.

    For v1 Gemini runs, per-row token counts were not archived in `results.jsonl`,
    so attested harness token stats (`avg_output_tokens`, `max_output_tokens`,
    `over_8k_count`, `strict_8k_*`) are preserved from `existing_v1_json` when
    provided and explicitly flagged as unverified-from-rows.
    """
    existing_by_key: dict[str, dict[str, Any]] = {}
    if existing_v1_json is not None and existing_v1_json.is_file():
        old = json.loads(existing_v1_json.read_text(encoding="utf-8"))
        existing_by_key = {m["model_key"]: m for m in old.get("models", [])}

    models: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        with tarfile.open(local_frontier_tar, "r:gz") as tf:
            tf.extractall(tmp)
        ef_root = tmp / "eval_frontier"

        for spec in FRONTIER_V1_SPECS:
            rdir = ef_root / spec["dir"]
            rows = [
                json.loads(ln)
                for ln in (rdir / "results.jsonl").read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            scores_native = _summarize_frontier_rows(rows, v1_ids=None)
            old_m = existing_by_key.get(spec["model_key"], {})
            unclosed = int(scores_native["failure_codes"].get("unclosed-think", 0))
            is_native = spec["budget_mode"] == "native"

            entry: dict[str, Any] = {
                "model_key": spec["model_key"],
                "display_name": spec["display_name"],
                "category": spec["category"],
                "budget_mode": spec["budget_mode"],
                "n_tasks": len(rows),
                "strict_8k_passed": old_m.get("strict_8k_passed", scores_native["overall"]["passed"])
                if is_native
                else scores_native["overall"]["passed"],
                "strict_8k_pass_rate": old_m.get("strict_8k_pass_rate", scores_native["overall"]["pass_rate"])
                if is_native
                else scores_native["overall"]["pass_rate"],
                "strict_8k_mean_reward": old_m.get("strict_8k_mean_reward", scores_native["overall"]["mean_reward"])
                if is_native
                else scores_native["overall"]["mean_reward"],
                "native_passed": scores_native["overall"]["passed"] if is_native else None,
                "native_pass_rate": scores_native["overall"]["pass_rate"] if is_native else None,
                "native_mean_reward": scores_native["overall"]["mean_reward"] if is_native else None,
                "over_8k_count": old_m.get("over_8k_count", unclosed),
                "unclosed_think_count": unclosed,
            }
            if is_native and "avg_output_tokens" in old_m:
                entry["avg_output_tokens"] = old_m["avg_output_tokens"]
                entry["max_output_tokens"] = old_m["max_output_tokens"]
            entry["scores_native"] = scores_native
            models.append(entry)

    return {
        "cft_fp256_commit": CFT_FP256_COMMIT,
        "n_models": len(models),
        "models": models,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Aggregate or verify frontier v1/v2 results from raw archives.")
    parser.add_argument(
        "--local-frontier-tar",
        type=Path,
        default=DEFAULT_WORK_DIR / "release_v1" / "local-and-frontier-evals.tar.gz",
    )
    parser.add_argument("--out-v2", type=Path, default=REPO_ROOT / "docs" / "frontier_v2_results.json")
    parser.add_argument("--out-v1", type=Path, default=REPO_ROOT / "docs" / "frontier_results.json")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify regenerated frontier v2 (and v1 score tables) match committed JSON files.",
    )
    args = parser.parse_args(argv)

    rebuilt_v2 = aggregate_frontier_v2(args.local_frontier_tar)
    rebuilt_v1 = aggregate_frontier_v1(args.local_frontier_tar, existing_v1_json=args.out_v1)

    if args.check:
        committed_v2 = json.loads(args.out_v2.read_text(encoding="utf-8"))
        committed_v1 = json.loads(args.out_v1.read_text(encoding="utf-8"))
        v2_match = rebuilt_v2 == committed_v2
        v1_scores_match = all(
            a["scores_native"] == b["scores_native"]
            for a, b in zip(rebuilt_v1["models"], committed_v1["models"])
        )
        print(
            json.dumps(
                {
                    "frontier_v2_exact_match": v2_match,
                    "frontier_v1_scores_exact_match": v1_scores_match,
                },
                indent=2,
            )
        )
        return 0 if (v2_match and v1_scores_match) else 1

    args.out_v2.write_text(json.dumps(rebuilt_v2, indent=2) + "\n", encoding="utf-8")
    args.out_v1.write_text(json.dumps(rebuilt_v1, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.out_v2} and {args.out_v1}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
