"""Generate publication-quality, reproducible benchmark charts for cft-llm.

Single source of truth:
  - `--sync-from-runs` scans `/root/cft-llm-work/runs/eval/*/summary.json`,
    selects the latest official 8,192-token run per `(model_key, arm, stage)`
    (excluding known pre-fix beta=0.04 GRPO runs), and writes `docs/results.json`.
  - Reads `docs/results.json` (committed in the repo so anyone can regenerate
    identical PNGs without local run logs) and renders 3 charts under `docs/assets/`:
      1. overview_scoreboard.png    — Pass rate & mean reward across scales & arms
      2. abstraction_transfer.png   — .cftl vs .cfta transfer & Pareto frontier
      3. failure_modes.png          — Mechanical failure taxonomy across arms
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
matplotlib.rcdefaults()
import matplotlib.pyplot as plt
import numpy as np

from ..authority import CFT_FP256_COMMIT, DEFAULT_WORK_DIR


# Superseded pre-fix GRPO runs (TRL beta=0.04 KL-to-base trap, documented in LEDGER.md).
EXCLUDED_RUN_NAMES = {
    "20261213-010714-qwen3-1.7b-combined-grpo-tok8192",
    "20261212-235034-qwen3-4b-cfta-only-grpo-tok8192",
}

STAGE_ORDER = ("base", "sft", "grpo", "grpo-v2", "star")
ARM_ORDER = ("base", "cftl-only", "cfta-only", "combined")
MODEL_ORDER = ("qwen3-1.7b", "qwen3-4b")

PALETTE = {
    "cftl": "#0F766E",       # deep teal
    "cfta": "#4F46E5",       # indigo
    "pass": "#059669",       # emerald
    "near": "#F59E0B",       # amber (compiled/ran, numeric/goal miss)
    "syn": "#EA580C",        # orange (syntax / asm error)
    "think": "#64748B",      # slate (unclosed-think)
    "1.7b": "#0284C7",       # sky blue
    "4b": "#7C3AED",         # violet
    "accent": "#0F172A",     # slate-900
    "muted": "#475569",      # slate-600
    "grid": "#E2E8F0",       # slate-200
}

SYNTAX_CODES = {
    "syntax",
    "asm-error",
    "power",
    "character",
    "reserved-name",
    "arity",
    "missing-equation",
    "duplicate-equation",
    "not-state",
    "unused",
    "unbound-index",
    "empty-output",
    "no-code-found",
}


STAGE_DISPLAY = {
    "base": "base",
    "sft": "SFT",
    "grpo": "GRPO",
    "grpo-v2": "GRPO-v2",
    "star": "STaR",
}


def _arm_stage_label(arm: str, stage: str) -> str:
    if stage == "base":
        return "base"
    return f"{arm}\n({STAGE_DISPLAY.get(stage, stage.upper())})"


def _arm_stage_short(arm: str, stage: str) -> str:
    if stage == "base":
        return "base"
    return f"{arm} ({STAGE_DISPLAY.get(stage, stage.upper())})"


def _sort_key(row: dict[str, Any]) -> tuple[int, int, int]:
    m_i = MODEL_ORDER.index(row["model_key"]) if row["model_key"] in MODEL_ORDER else 99
    s_i = STAGE_ORDER.index(row["stage"]) if row["stage"] in STAGE_ORDER else 99
    a_i = ARM_ORDER.index(row["arm"]) if row["arm"] in ARM_ORDER else 99
    return (m_i, s_i, a_i)


def sync_from_runs(runs_eval_dir: Path, out_json: Path) -> list[dict[str, Any]]:
    """Scan local eval summary.json files and write canonical docs/results.json."""
    latest: dict[tuple[str, str, str], dict[str, Any]] = {}
    for summary_path in sorted(runs_eval_dir.glob("*/summary.json")):
        run_name = summary_path.parent.name
        if run_name in EXCLUDED_RUN_NAMES:
            continue
        data = json.loads(summary_path.read_text(encoding="utf-8"))
        max_new = int(data.get("gen_kwargs", {}).get("max_new_tokens", 0))
        n_tasks = int(data.get("scores", {}).get("overall", {}).get("n", 0))
        if max_new != 8192 or n_tasks != 30:
            continue
        key = (str(data["model_key"]), str(data["arm"]), str(data["stage"]))
        # Keep the latest timestamped run per (model_key, arm, stage).
        prev = latest.get(key)
        if prev is None or str(data.get("timestamp", "")) >= str(prev.get("timestamp", "")):
            latest[key] = {
                "run_name": run_name,
                "timestamp": data.get("timestamp"),
                "model_key": data["model_key"],
                "model_id": data["model_id"],
                "arm": data["arm"],
                "stage": data["stage"],
                "max_new_tokens": max_new,
                "wall_seconds": data.get("wall_seconds"),
                "tokens_per_sec": data.get("tokens_per_sec"),
                "peak_vram_mib": data.get("peak_vram_mib"),
                "scores": data["scores"],
            }

    rows = sorted(latest.values(), key=_sort_key)
    payload = {
        "schema_version": 1,
        "cft_fp256_commit": CFT_FP256_COMMIT,
        "max_new_tokens": 8192,
        "benchmark_tasks": 30,
        "runs": rows,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
    return rows


def _style_ax(ax: plt.Axes) -> None:
    ax.set_facecolor("#FFFFFF")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.tick_params(colors=PALETTE["accent"], labelsize=9.5)
    ax.grid(axis="y", color=PALETTE["grid"], linestyle="--", linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)


def plot_overview_scoreboard(rows: list[dict[str, Any]], out_path: Path) -> None:
    """Two-panel bar chart: Pass Rate (%) and Mean Verifier Reward for 1.7B vs 4B."""
    # Collect ordered (arm, stage) columns present in either model.
    cols_seen: list[tuple[str, str]] = []
    for r in rows:
        k = (r["arm"], r["stage"])
        if k not in cols_seen:
            cols_seen.append(k)
    cols_seen.sort(
        key=lambda x: (
            STAGE_ORDER.index(x[1]) if x[1] in STAGE_ORDER else 99,
            ARM_ORDER.index(x[0]) if x[0] in ARM_ORDER else 99,
        )
    )
    lookup = {(r["model_key"], r["arm"], r["stage"]): r for r in rows}
    labels = [_arm_stage_short(a, s) for a, s in cols_seen]
    x = np.arange(len(cols_seen))
    width = 0.38

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.2, 5.6), dpi=200, facecolor="#FFFFFF")
    fig.subplots_adjust(top=0.80, bottom=0.24, left=0.055, right=0.985, wspace=0.18)

    for ax, metric, ylabel, ymax, fmt_fn in (
        (ax1, "pass_rate", "Pass Rate (% of 30 tasks)", 68.0, lambda v: f"{v:.1f}%"),
        (ax2, "mean_reward", "Mean Verifier Reward [0, 1]", 0.68, lambda v: f"{v:.3f}"),
    ):
        _style_ax(ax)
        for offset, mkey, mlabel, color in (
            (-width / 2, "qwen3-1.7b", "Qwen3-1.7B", PALETTE["1.7b"]),
            (+width / 2, "qwen3-4b", "Qwen3-4B", PALETTE["4b"]),
        ):
            vals = []
            present = []
            for a, s in cols_seen:
                rec = lookup.get((mkey, a, s))
                if rec is None:
                    vals.append(0.0)
                    present.append(False)
                else:
                    v = rec["scores"]["overall"][metric]
                    vals.append(v * 100.0 if metric == "pass_rate" else v)
                    present.append(True)
            bars = ax.bar(x + offset, vals, width=width, label=mlabel, color=color, edgecolor="white", linewidth=0.8, zorder=3)
            for bar, v, ok in zip(bars, vals, present):
                if ok:
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        v + ymax * 0.018,
                        fmt_fn(v),
                        ha="center",
                        va="bottom",
                        fontsize=6.5 if len(cols_seen) >= 9 else (7.0 if len(cols_seen) >= 7 else 8.0),
                        fontweight="bold",
                        color=PALETTE["accent"],
                        rotation=90 if len(cols_seen) >= 9 else 0,
                    )
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=28 if len(cols_seen) >= 8 else 0, ha="right" if len(cols_seen) >= 8 else "center", fontsize=8.3)
        ax.set_ylabel(ylabel, fontsize=10, fontweight="bold", color=PALETTE["accent"])
        ax.set_ylim(0, ymax)
        ax.set_title(
            "Overall Pass Rate" if metric == "pass_rate" else "Overall Mean Verifier Reward",
            fontsize=11.5,
            fontweight="bold",
            color=PALETTE["accent"],
            pad=10,
        )
        ax.legend(frameon=False, loc="upper left", fontsize=9.5)

    fig.suptitle(
        "cft-llm Benchmark Scoreboard — Qwen3-1.7B vs Qwen3-4B (Frozen 30 Tasks, 8,192-Token Cap)",
        fontsize=13.5,
        fontweight="bold",
        color=PALETTE["accent"],
        y=0.95,
    )
    fig.text(
        0.5,
        0.885,
        f"Mechanically verified against pinned cft-fp256 @ {CFT_FP256_COMMIT[:8]} (15 .cftl + 15 .cfta; 0 LLM-as-judge)",
        ha="center",
        fontsize=9.5,
        color=PALETTE["muted"],
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_abstraction_transfer(rows: list[dict[str, Any]], out_path: Path) -> None:
    """Two-panel .cftl vs .cfta abstraction-level transfer & Pareto chart."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4), dpi=200, facecolor="#FFFFFF")
    fig.subplots_adjust(top=0.80, bottom=0.18, left=0.06, right=0.98, wspace=0.24)

    # Panel 1: Grouped .cftl vs .cfta mean reward for both scales
    _style_ax(ax1)
    y_labels = [
        f"{'1.7B' if r['model_key'] == 'qwen3-1.7b' else '4B'} {_arm_stage_short(r['arm'], r['stage'])}"
        for r in rows
    ]
    x = np.arange(len(rows))
    w = 0.37
    cftl_vals = [r["scores"]["by_language"]["cftl"]["mean_reward"] for r in rows]
    cfta_vals = [r["scores"]["by_language"]["cfta"]["mean_reward"] for r in rows]

    b1 = ax1.bar(x - w / 2, cftl_vals, width=w, label=".cftl (High-level ODE/Map)", color=PALETTE["cftl"], zorder=3)
    b2 = ax1.bar(x + w / 2, cfta_vals, width=w, label=".cfta (Low-level Assembly)", color=PALETTE["cfta"], zorder=3)
    for bars in (b1, b2):
        for bar in bars:
            v = bar.get_height()
            if v > 0.01:
                ax1.text(
                    bar.get_x() + bar.get_width() / 2,
                    v + 0.015,
                    f"{v:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                    fontweight="bold",
                    color=PALETTE["accent"],
                )
    # Visual separator between 1.7B and 4B blocks
    n_17 = sum(1 for r in rows if r["model_key"] == "qwen3-1.7b")
    if 0 < n_17 < len(rows):
        ax1.axvline(n_17 - 0.5, color="#94A3B8", linestyle=":", linewidth=1.2)
    ax1.set_xticks(x)
    ax1.set_xticklabels(y_labels, rotation=26, ha="right", fontsize=8.3)
    ax1.set_ylim(0, 1.0)
    ax1.set_ylabel("Mean Verifier Reward [0, 1]", fontsize=10, fontweight="bold", color=PALETTE["accent"])
    ax1.set_title("Per-Language Reward (.cftl vs .cfta)", fontsize=11.5, fontweight="bold", color=PALETTE["accent"], pad=10)
    ax1.legend(frameon=False, loc="upper left", fontsize=8.8)

    # Panel 2: 2D Specialization vs Transfer Plane (.cftl reward vs .cfta reward)
    _style_ax(ax2)
    ax2.grid(axis="x", color=PALETTE["grid"], linestyle="--", linewidth=0.8, zorder=0)
    markers = {"base": "o", "cftl-only": "^", "cfta-only": "s", "combined": "D"}
    scale_colors = {"qwen3-1.7b": PALETTE["1.7b"], "qwen3-4b": PALETTE["4b"]}

    # Draw arrows: base -> SFT (solid), and SFT -> GRPO (dashed)
    by_key = {(r["model_key"], r["arm"], r["stage"]): r for r in rows}
    for mkey in MODEL_ORDER:
        base = by_key.get((mkey, "base", "base"))
        for r in rows:
            if r["model_key"] != mkey or r["stage"] == "base":
                continue
            rx = r["scores"]["by_language"]["cftl"]["mean_reward"]
            ry = r["scores"]["by_language"]["cfta"]["mean_reward"]
            if r["stage"] in ("grpo", "grpo-v2", "star") and (mkey, r["arm"], "sft") in by_key:
                src = by_key[(mkey, r["arm"], "sft")]
                sx = src["scores"]["by_language"]["cftl"]["mean_reward"]
                sy = src["scores"]["by_language"]["cfta"]["mean_reward"]
                ax2.annotate(
                    "",
                    xy=(rx, ry),
                    xytext=(sx, sy),
                    arrowprops=dict(
                        arrowstyle="->",
                        color=scale_colors[mkey],
                        alpha=0.75,
                        lw=1.4,
                        ls=":" if r["stage"] == "star" else "--",
                        shrinkA=7,
                        shrinkB=8,
                    ),
                    zorder=2,
                )
            elif base:
                bx = base["scores"]["by_language"]["cftl"]["mean_reward"]
                by = base["scores"]["by_language"]["cfta"]["mean_reward"]
                ax2.annotate(
                    "",
                    xy=(rx, ry),
                    xytext=(bx, by),
                    arrowprops=dict(arrowstyle="->", color=scale_colors[mkey], alpha=0.35, lw=1.3, shrinkA=6, shrinkB=7),
                    zorder=2,
                )

    # Custom label offsets to prevent any collision
    offsets = {
        ("qwen3-1.7b", "base", "base"): (-18, -16),
        ("qwen3-1.7b", "cftl-only", "sft"): (-26, 12),
        ("qwen3-1.7b", "cftl-only", "grpo"): (-110, -14),
        ("qwen3-1.7b", "cftl-only", "grpo-v2"): (-30, -15),
        ("qwen3-1.7b", "cfta-only", "sft"): (8, -4),
        ("qwen3-1.7b", "cfta-only", "grpo"): (8, 10),
        ("qwen3-1.7b", "cfta-only", "grpo-v2"): (16, -8),
        ("qwen3-1.7b", "combined", "sft"): (-78, 17),
        ("qwen3-1.7b", "combined", "grpo"): (-126, -4),
        ("qwen3-1.7b", "combined", "grpo-v2"): (-48, -28),
        ("qwen3-1.7b", "combined", "star"): (-112, -4),
        ("qwen3-4b", "base", "base"): (10, -5),
        ("qwen3-4b", "cftl-only", "sft"): (-52, 10),
        ("qwen3-4b", "cftl-only", "grpo"): (-52, -16),
        ("qwen3-4b", "cfta-only", "sft"): (-104, 8),
        ("qwen3-4b", "cfta-only", "grpo"): (10, 4),
        ("qwen3-4b", "combined", "sft"): (10, -4),
        ("qwen3-4b", "combined", "grpo"): (8, 8),
        ("qwen3-4b", "combined", "grpo-v2"): (4, 12),
        ("qwen3-4b", "combined", "star"): (9, -4),
    }
    for r in rows:
        rx = r["scores"]["by_language"]["cftl"]["mean_reward"]
        ry = r["scores"]["by_language"]["cfta"]["mean_reward"]
        mkey = r["model_key"]
        arm = r["arm"]
        stage = r["stage"]
        is_grpo = stage in ("grpo", "grpo-v2")
        is_star = stage == "star"
        marker = "*" if is_star else ("H" if is_grpo else markers.get(arm, "o"))
        ax2.scatter(
            rx,
            ry,
            s=165 if is_star else (115 if (arm == "combined" or is_grpo) else 85),
            marker=marker,
            color=scale_colors[mkey],
            edgecolor="#0F172A" if (arm == "combined" or is_grpo or is_star) else "white",
            linewidth=1.3 if (arm == "combined" or is_grpo or is_star) else 0.9,
            zorder=4,
        )
        dx, dy = offsets.get((mkey, arm, stage), (7, 7))
        tag = f"{'1.7B' if mkey == 'qwen3-1.7b' else '4B'} {_arm_stage_short(arm, stage)}"
        ax2.annotate(
            tag,
            (rx, ry),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.8,
            fontweight="bold" if arm == "combined" else "normal",
            color=PALETTE["accent"],
            zorder=5,
        )

    # Compact legend for model scale + stage highlights
    from matplotlib.lines import Line2D
    legend_handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=PALETTE["1.7b"], markersize=7.5, label="Qwen3-1.7B"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=PALETTE["4b"], markersize=7.5, label="Qwen3-4B"),
        Line2D([0], [0], marker="D", color="w", markerfacecolor="#94A3B8", markeredgecolor="#0F172A", markersize=7.5, label="combined (SFT)"),
    ]
    if any(r["stage"] in ("grpo", "grpo-v2") for r in rows):
        legend_handles.append(
            Line2D([0], [0], marker="H", color="w", markerfacecolor="#94A3B8", markeredgecolor="#0F172A", markersize=8.5, label="GRPO (RL)")
        )
    if any(r["stage"] == "star" for r in rows):
        legend_handles.append(
            Line2D([0], [0], marker="*", color="w", markerfacecolor="#94A3B8", markeredgecolor="#0F172A", markersize=11.0, label="STaR / RFT")
        )
    ax2.legend(handles=legend_handles, frameon=False, loc="upper left", fontsize=8.3)

    ax2.set_xlim(-0.02, 1.04)
    ax2.set_ylim(-0.04, 0.56)
    ax2.set_xlabel(".cftl Mean Verifier Reward (High-Level)", fontsize=10, fontweight="bold", color=PALETTE["accent"])
    ax2.set_ylabel(".cfta Mean Verifier Reward (Low-Level)", fontsize=10, fontweight="bold", color=PALETTE["accent"])
    ax2.set_title("Cross-Abstraction Transfer & Pareto Frontier", fontsize=11.5, fontweight="bold", color=PALETTE["accent"], pad=10)

    fig.suptitle(
        "Abstraction-Level Specialization: High-Level (.cftl) vs Low-Level (.cfta) Transfer",
        fontsize=13.5,
        fontweight="bold",
        color=PALETTE["accent"],
        y=0.95,
    )
    fig.text(
        0.5,
        0.885,
        "At both 1.7B & 4B, cftl-only peaks on .cftl (+20 pp) while forgetting .cfta; combined (50/50) beats cfta-only on .cfta using half the .cfta data",
        ha="center",
        fontsize=9.3,
        color=PALETTE["muted"],
    )
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_failure_modes(rows: list[dict[str, Any]], out_path: Path) -> None:
    """Horizontal stacked bar chart of exact mechanical verifier outcomes across all 30 tasks."""
    fig, ax = plt.subplots(figsize=(11.8, max(4.6, 0.58 * len(rows) + 1.8)), dpi=200, facecolor="#FFFFFF")
    fig.subplots_adjust(top=0.80, bottom=0.14, left=0.22, right=0.97)
    _style_ax(ax)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=PALETTE["grid"], linestyle="--", linewidth=0.8, zorder=0)

    labels = []
    n_pass, n_near, n_syn, n_think = [], [], [], []
    for r in rows:
        sc = r["scores"]
        total = sc["overall"]["n"]
        passed = sc["overall"]["passed"]
        fc = sc.get("failure_codes", {})
        think = int(fc.get("unclosed-think", 0))
        syn = sum(int(v) for k, v in fc.items() if k in SYNTAX_CODES)
        near = max(0, total - passed - think - syn)
        labels.append(f"{'1.7B' if r['model_key'] == 'qwen3-1.7b' else '4B'}  {_arm_stage_short(r['arm'], r['stage'])}")
        n_pass.append(passed)
        n_near.append(near)
        n_syn.append(syn)
        n_think.append(think)

    y = np.arange(len(rows))[::-1]
    h = 0.62
    p1 = np.array(n_pass)
    p2 = np.array(n_near)
    p3 = np.array(n_syn)
    p4 = np.array(n_think)

    ax.barh(y, p1, height=h, color=PALETTE["pass"], label="Passed (Exact Verifier = 1.0)", zorder=3)
    ax.barh(y, p2, left=p1, height=h, color=PALETTE["near"], label="Compiled / Ran — Numeric or Goal Miss", zorder=3)
    ax.barh(y, p3, left=p1 + p2, height=h, color=PALETTE["syn"], label="Syntax / Asm / Parse Error", zorder=3)
    ax.barh(y, p4, left=p1 + p2 + p3, height=h, color=PALETTE["think"], label="Unclosed <think> (Hit 8,192-Token Cap)", zorder=3)

    for yi, a, b, c, d in zip(y, p1, p2, p3, p4):
        for start, val in ((0, a), (a, b), (a + b, c), (a + b + c, d)):
            if val >= 2:
                ax.text(
                    start + val / 2,
                    yi,
                    str(int(val)),
                    ha="center",
                    va="center",
                    fontsize=8.8,
                    fontweight="bold",
                    color="white",
                    zorder=4,
                )

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9.2, fontweight="bold", color=PALETTE["accent"])
    ax.set_xlim(0, 30)
    ax.set_xlabel("Tasks (out of 30 frozen benchmark tasks)", fontsize=10, fontweight="bold", color=PALETTE["accent"])
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.48, 1.13), ncol=2, fontsize=8.8)

    fig.suptitle(
        "Mechanical Verifier Outcome Breakdown Across All 30 Benchmark Tasks",
        fontsize=13,
        fontweight="bold",
        color=PALETTE["accent"],
        y=0.96,
    )
    fig.text(
        0.55,
        0.905,
        "SFT slashes syntax/asm errors (down to 2/30 on 4B combined) while exposing quantitative near-misses & unclosed-think timeouts for GRPO",
        ha="center",
        fontsize=9.0,
        color=PALETTE["muted"],
    )
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_frontier_comparison(
    local_rows: list[dict[str, Any]],
    frontier_rows: list[dict[str, Any]],
    out_path: Path,
) -> None:
    """Two-panel comparison: Local Specialized SLMs vs External/Frontier Zero-Shot Baselines.

    Panel 1: Strict <= 8,192-token matched pass rate across all external/frontier models
             and local 1.7B / 4B controls & best trained models.
    Panel 2: Thinking-budget sensitivity — strict <= 8k pass rate vs unconstrained native
             passes (for Gemini tiers) or 8k unclosed-think ceiling (for capped models).
    """
    # Dynamically pick base + best trained local model for each scale.
    local_picks: list[dict[str, Any]] = []
    for mkey, short_scale, cat in (
        ("qwen3-4b", "Qwen3-4B", "local-4b"),
        ("qwen3-1.7b", "Qwen3-1.7B", "local-1.7b"),
    ):
        m_rows = [r for r in local_rows if r["model_key"] == mkey]
        base = next((r for r in m_rows if r["stage"] == "base"), None)
        trained = [r for r in m_rows if r["stage"] != "base"]
        best = (
            max(
                trained,
                key=lambda r: (
                    r["scores"]["overall"]["pass_rate"],
                    r["scores"]["overall"]["mean_reward"],
                ),
            )
            if trained
            else None
        )
        for rec, is_best in ((best, True), (base, False)):
            if rec is None:
                continue
            ov = rec["scores"]["overall"]
            unclosed = int(rec["scores"].get("failure_codes", {}).get("unclosed-think", 0))
            stage_lbl = "base" if rec["stage"] == "base" else _arm_stage_short(rec["arm"], rec["stage"])
            local_picks.append(
                {
                    "model_key": f"{mkey}-{rec['arm']}-{rec['stage']}",
                    "display_name": f"{short_scale} {stage_lbl} (Local)",
                    "category": cat if is_best else "local-base",
                    "budget_mode": "capped_8192",
                    "n_tasks": ov["n"],
                    "strict_8k_passed": ov["passed"],
                    "strict_8k_pass_rate": ov["pass_rate"],
                    "strict_8k_mean_reward": ov["mean_reward"],
                    "native_passed": None,
                    "native_pass_rate": None,
                    "over_8k_count": unclosed,
                    "unclosed_think_count": unclosed,
                    "is_local_best": is_best and mkey == "qwen3-4b",
                }
            )

    combined = list(frontier_rows) + local_picks
    combined.sort(key=lambda e: (-e["strict_8k_pass_rate"], -e["strict_8k_mean_reward"], e["display_name"]))

    cat_colors = {
        "cloud-deepseek": "#334155",  # slate-700
        "cloud-gemini": "#4F46E5",    # indigo-600
        "local-moe": "#D97706",       # amber-600
        "local-4b": PALETTE["4b"],    # violet
        "local-1.7b": PALETTE["1.7b"],
        "local-base": "#94A3B8",      # slate-400
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.2, 6.8), dpi=200, facecolor="#FFFFFF")
    fig.subplots_adjust(top=0.81, bottom=0.25, left=0.20, right=0.97, wspace=0.62)

    # --- Panel 1: Strict <= 8,192-Token Matched Pass Rate ---
    _style_ax(ax1)
    ax1.grid(axis="y", visible=False)
    ax1.grid(axis="x", color=PALETTE["grid"], linestyle="--", linewidth=0.8, zorder=0)
    y1 = np.arange(len(combined))[::-1]
    vals1 = [e["strict_8k_pass_rate"] * 100.0 for e in combined]
    cols1 = [cat_colors.get(e["category"], "#64748B") for e in combined]
    edges1 = ["#0F172A" if e.get("is_local_best") else "white" for e in combined]
    lws1 = [1.8 if e.get("is_local_best") else 0.7 for e in combined]

    bars1 = ax1.barh(y1, vals1, height=0.64, color=cols1, edgecolor=edges1, linewidth=lws1, zorder=3)
    for bar, e in zip(bars1, combined):
        v = bar.get_width()
        ax1.text(
            v + 1.4,
            bar.get_y() + bar.get_height() / 2,
            f"{e['strict_8k_passed']}/30 ({v:.1f}%)",
            ha="left",
            va="center",
            fontsize=8.0,
            fontweight="bold" if e.get("is_local_best") or e["category"] in ("local-4b", "local-moe") else "normal",
            color=PALETTE["accent"],
        )

    ax1.set_yticks(y1)
    ax1.set_yticklabels([e["display_name"] for e in combined], fontsize=8.5, color=PALETTE["accent"])
    for tick_lbl, e in zip(ax1.get_yticklabels(), combined):
        if e.get("is_local_best"):
            tick_lbl.set_fontweight("bold")
    ax1.set_xlim(0, 102)
    ax1.set_xlabel("Pass Rate (% of 30 tasks, strict <= 8,192 tok)", fontsize=9.5, fontweight="bold", color=PALETTE["accent"])
    ax1.set_title("Strict <= 8,192-Token Matched Comparison", fontsize=11.0, fontweight="bold", color=PALETTE["accent"], pad=10)

    from matplotlib.patches import Patch
    leg1 = [
        Patch(facecolor=cat_colors["cloud-deepseek"], label="Cloud DeepSeek (671B, 8k cap)"),
        Patch(facecolor=cat_colors["cloud-gemini"], label="Cloud Gemini (strict <=8k slice)"),
        Patch(facecolor=cat_colors["local-moe"], label="Local MoE (35B-A3B, 8k cap)"),
        Patch(facecolor=cat_colors["local-4b"], edgecolor="#0F172A", linewidth=1.2, label="Local Specialized 4B (Ours)"),
        Patch(facecolor=cat_colors["local-1.7b"], label="Local Specialized 1.7B (Ours)"),
        Patch(facecolor=cat_colors["local-base"], label="Local Unmodified Base"),
    ]
    ax1.legend(handles=leg1, frameon=False, loc="upper center", bbox_to_anchor=(0.48, -0.15), ncol=2, fontsize=7.6)

    # --- Panel 2: Thinking-Budget Effect (Strict <= 8k vs Native / Unclosed-Think Ceiling) ---
    _style_ax(ax2)
    ax2.grid(axis="y", visible=False)
    ax2.grid(axis="x", color=PALETTE["grid"], linestyle="--", linewidth=0.8, zorder=0)

    # Select models where token-budget effect is directly informative.
    p2_order = [
        "gemini-4-neon",
        "gemini-flash",
        "gemini-pro",
        "gemini-flash-lite",
        "deepseek-reasoner",
        "qwen4-35b-a3b",
    ]
    by_mk = {e["model_key"]: e for e in frontier_rows}
    p2_rows = [by_mk[k] for k in p2_order if k in by_mk]
    best_4b = next((e for e in local_picks if e.get("is_local_best")), None)
    best_17 = next((e for e in local_picks if e["category"] == "local-1.7b"), None)
    if best_4b:
        p2_rows.append(best_4b)
    if best_17:
        p2_rows.append(best_17)

    y2 = np.arange(len(p2_rows))[::-1]
    strict_pct = [e["strict_8k_pass_rate"] * 100.0 for e in p2_rows]
    native_extra = [
        max(0.0, (e["native_pass_rate"] - e["strict_8k_pass_rate"]) * 100.0)
        if e["native_pass_rate"] is not None
        else 0.0
        for e in p2_rows
    ]
    capped_think = [
        (e["unclosed_think_count"] / e["n_tasks"]) * 100.0
        if e["native_pass_rate"] is None
        else 0.0
        for e in p2_rows
    ]
    cols2 = [cat_colors.get(e["category"], "#64748B") for e in p2_rows]

    ax2.barh(y2, strict_pct, height=0.60, color=cols2, edgecolor="white", linewidth=0.7, label="Verified Pass (<= 8,192 tok)", zorder=3)
    ax2.barh(
        y2,
        native_extra,
        left=strict_pct,
        height=0.60,
        color="#A5B4FC",
        edgecolor="#4F46E5",
        hatch="///",
        linewidth=0.8,
        label="Verified Pass (> 8,192 tok, Native Budget)",
        zorder=3,
    )
    ax2.barh(
        y2,
        capped_think,
        left=strict_pct,
        height=0.60,
        color="#CBD5E1",
        edgecolor="#64748B",
        linestyle="--",
        linewidth=0.8,
        label="Hit 8,192 Cap (unclosed-think ceiling)",
        zorder=3,
    )

    for yi, e, sp, ne, ct in zip(y2, p2_rows, strict_pct, native_extra, capped_think):
        if e["native_pass_rate"] is not None:
            tot = e["native_pass_rate"] * 100.0
            lbl = f"{e['native_passed']}/30 ({tot:.0f}%)" if ne > 0 else f"{e['strict_8k_passed']}/30 ({sp:.1f}%)"
            ax2.text(tot + 1.5, yi, lbl, ha="left", va="center", fontsize=8.0, fontweight="bold", color=PALETTE["accent"])
        else:
            tot = sp + ct
            lbl = f"{e['strict_8k_passed']}/30 + {e['unclosed_think_count']} cap"
            ax2.text(tot + 1.5, yi, lbl, ha="left", va="center", fontsize=7.8, color=PALETTE["muted"])

    ax2.set_yticks(y2)
    ax2.set_yticklabels([e["display_name"] for e in p2_rows], fontsize=8.5, color=PALETTE["accent"])
    for tick_lbl, e in zip(ax2.get_yticklabels(), p2_rows):
        if e.get("is_local_best"):
            tick_lbl.set_fontweight("bold")
    ax2.set_xlim(0, 122)
    ax2.set_xlabel("% of Frozen 30-Task Suite", fontsize=9.5, fontweight="bold", color=PALETTE["accent"])
    ax2.set_title("Effect of 8,192-Token Cap vs Native Thinking", fontsize=11.0, fontweight="bold", color=PALETTE["accent"], pad=10)
    ax2.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.48, -0.15), ncol=1, fontsize=7.8)

    fig.suptitle(
        "Local Specialized SLMs vs Zero-Shot Frontier & External Models (Frozen 30 Tasks)",
        fontsize=13.5,
        fontweight="bold",
        color=PALETTE["accent"],
        y=0.95,
    )
    fig.text(
        0.5,
        0.888,
        "Left: strict <= 8,192-token apples-to-apples pass rate (4B GRPO ties 35B-A3B MoE). Right: Gemini native budgets (10k-90k tok) vs 8k-capped models.",
        ha="center",
        fontsize=9.2,
        color=PALETTE["muted"],
    )
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    repo_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description="Regenerate cft-llm benchmark charts from docs/results.json.")
    parser.add_argument(
        "--sync-from-runs",
        action="store_true",
        help="Sync docs/results.json from /root/cft-llm-work/runs/eval/*/summary.json before plotting.",
    )
    parser.add_argument("--runs-dir", default=str(DEFAULT_WORK_DIR / "runs" / "eval"))
    parser.add_argument("--results-json", default=str(repo_root / "docs" / "results.json"))
    parser.add_argument("--frontier-json", default=str(repo_root / "docs" / "frontier_results.json"))
    parser.add_argument("--cloud-v2-json", default=str(repo_root / "docs" / "cloud_v2_results.json"))
    parser.add_argument("--frontier-v2-json", default=str(repo_root / "docs" / "frontier_v2_results.json"))
    parser.add_argument("--assets-dir", default=str(repo_root / "docs" / "assets"))
    args = parser.parse_args(argv)

    results_path = Path(args.results_json)
    frontier_path = Path(args.frontier_json)
    cloud_v2_path = Path(args.cloud_v2_json)
    frontier_v2_path = Path(args.frontier_v2_json)
    assets_dir = Path(args.assets_dir)

    if args.sync_from_runs:
        rows = sync_from_runs(Path(args.runs_dir), results_path)
    else:
        payload = json.loads(results_path.read_text(encoding="utf-8"))
        rows = payload["runs"]

    if not rows:
        raise RuntimeError(f"No 8,192-token benchmark runs found in {results_path}")

    plot_overview_scoreboard(rows, assets_dir / "overview_scoreboard.png")
    plot_abstraction_transfer(rows, assets_dir / "abstraction_transfer.png")
    plot_failure_modes(rows, assets_dir / "failure_modes.png")
    n_charts = 3
    if frontier_path.exists():
        frontier_rows = json.loads(frontier_path.read_text(encoding="utf-8")).get("models", [])
        if frontier_rows:
            plot_frontier_comparison(rows, frontier_rows, assets_dir / "frontier_comparison.png")
            n_charts += 1
    if cloud_v2_path.exists():
        from .plot_cloud_v2 import generate_cloud_v2_charts

        outs = generate_cloud_v2_charts(cloud_v2_path, frontier_v2_path, assets_dir)
        n_charts += len(outs)
    print(f"Generated {n_charts} charts from {len(rows)} local runs into {assets_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
