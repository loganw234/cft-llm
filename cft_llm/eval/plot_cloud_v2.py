"""Generate publication-quality multi-seed benchmark_v2 (90-task) charts.

Reads `docs/cloud_v2_results.json` (and `docs/frontier_v2_results.json`) and renders:
  1. multiseed_v2_scoreboard.png    — 5-seed pass@1 (+/- std) vs pass@5 dumbbell chart
                                      across all 20 checkpoints + 8k -> 16k lift panel.
  2. scaling_and_quantization.png   — Same-family Qwen3 log-parameter scaling curve
                                      (1.7B -> 4B -> 8B -> 14B -> 32B) with specialized
                                      SLM overlays + BF16 vs 4-bit & frontier v2 ladder.
  3. train_multiseed_replication.png — 3-seed independent training replication (SFT -> GRPO)
                                       across all 4 headline arms (Pass Rate & Verifier Reward).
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
from matplotlib.lines import Line2D
import matplotlib.ticker as mticker
import numpy as np

PALETTE = {
    "1.7b": "#0284C7",      # sky blue
    "4b": "#7C3AED",        # violet
    "pass5": "#0F766E",     # deep teal
    "cftl": "#0F766E",      # teal
    "cfta": "#4F46E5",      # indigo
    "star": "#D97706",      # warm amber
    "grpo2": "#7C3AED",     # violet
    "qwen3": "#334155",     # slate-700
    "qwen4_bf16": "#059669",# emerald
    "qwen4_q4": "#64748B",  # slate-500
    "frontier": "#2563EB",  # royal blue
    "cap8k": "#94A3B8",     # slate-400
    "cap16k": "#059669",    # emerald
    "accent": "#0F172A",    # slate-900
    "muted": "#475569",     # slate-600
    "grid": "#E2E8F0",      # slate-200
}

STAGE_SHORT = {
    "base": "base",
    "sft": "SFT",
    "grpo": "GRPO v1",
    "grpo-v2": "GRPO v2",
    "star": "STaR",
}


def _style_ax(ax: plt.Axes, grid_axis: str = "x") -> None:
    ax.set_facecolor("#FFFFFF")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.tick_params(colors=PALETTE["accent"], labelsize=9.0)
    ax.grid(axis=grid_axis, color=PALETTE["grid"], linestyle="--", linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)


def _label_ckpt(model_key: str, arm: str, stage: str) -> str:
    m = "4B" if "4b" in model_key else "1.7B"
    if stage == "base":
        return f"Qwen3-{m} base"
    return f"{m} {arm} ({STAGE_SHORT.get(stage, stage)})"


def _index_groups(groups: list[dict[str, Any]]) -> dict[tuple[str, str, str, str, int], dict[str, Any]]:
    idx: dict[tuple[str, str, str, str, int], dict[str, Any]] = {}
    for g in groups:
        key = (g["phase"], g["model_key"], g["arm"], g["stage"], int(g["max_new_tokens"]))
        idx[key] = g
    return idx


def plot_multiseed_v2_scoreboard(
    cloud_groups: list[dict[str, Any]],
    frontier_rows: list[dict[str, Any]],
    out_path: Path,
) -> None:
    """Two-panel chart: (L) 5-seed pass@1 +/- std & pass@5; (R) 8k vs 16k lift."""
    idx = _index_groups(cloud_groups)

    # Left panel: all 20 local checkpoints from eval_multiseed (8,192 cap, 5 seeds = 450 trials/model).
    ms_rows = [
        g for g in cloud_groups
        if g["phase"] == "eval_multiseed"
        and g["model_key"] in ("qwen3-1.7b", "qwen3-4b")
        and int(g["max_new_tokens"]) == 8192
    ]
    # Sort 4B block then 1.7B block, descending by pass@1 within each scale.
    rows_4b = sorted([r for r in ms_rows if r["model_key"] == "qwen3-4b"],
                     key=lambda r: r["overall_pass_rate"]["mean"], reverse=True)
    rows_17b = sorted([r for r in ms_rows if r["model_key"] == "qwen3-1.7b"],
                      key=lambda r: r["overall_pass_rate"]["mean"], reverse=True)

    ordered = rows_4b + [None] + rows_17b  # None creates a clean visual spacer between 4B and 1.7B

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(16.5, 9.2),
        gridspec_kw={"width_ratios": [1.32, 1.0], "wspace": 0.34},
    )
    fig.patch.set_facecolor("#FFFFFF")
    fig.subplots_adjust(left=0.175, right=0.965, top=0.84, bottom=0.12)

    # ---------------- LEFT PANEL: pass@1 +/- std vs pass@5 dumbbell ----------------
    _style_ax(ax1, grid_axis="x")
    y_positions: list[float] = []
    y_labels: list[str] = []
    cur_y = 0.0
    plot_items: list[tuple[float, dict[str, Any]]] = []
    for item in reversed(ordered):
        if item is None:
            cur_y += 0.85
            continue
        y_positions.append(cur_y)
        y_labels.append(_label_ckpt(item["model_key"], item["arm"], item["stage"]))
        plot_items.append((cur_y, item))
        cur_y += 1.0

    # Horizontal divider line between 4B and 1.7B sections.
    divider_y = len(rows_17b) - 0.08
    ax1.axhline(divider_y, color="#CBD5E1", linestyle="-", linewidth=1.0, zorder=1)
    ax1.text(90.5, divider_y + 0.14, "Qwen3-4B (9 ckpts)", ha="right", va="bottom",
             fontsize=8.2, fontweight="bold", color=PALETTE["4b"])
    ax1.text(90.5, divider_y - 0.14, "Qwen3-1.7B (11 ckpts)", ha="right", va="top",
             fontsize=8.2, fontweight="bold", color=PALETTE["1.7b"])

    # Vertical dashed lines for zero-shot base pass@1 references.
    base_4b = idx.get(("eval_multiseed", "qwen3-4b", "base", "base", 8192))
    base_17b = idx.get(("eval_multiseed", "qwen3-1.7b", "base", "base", 8192))
    if base_4b:
        b4 = base_4b["overall_pass_rate"]["mean"] * 100.0
        ax1.axvline(b4, color=PALETTE["4b"], linestyle=":", linewidth=1.1, alpha=0.55, zorder=1)
    if base_17b:
        b17 = base_17b["overall_pass_rate"]["mean"] * 100.0
        ax1.axvline(b17, color=PALETTE["1.7b"], linestyle=":", linewidth=1.1, alpha=0.55, zorder=1)

    for yi, r in plot_items:
        p1 = r["overall_pass_rate"]["mean"] * 100.0
        sd = r["overall_pass_rate"]["std"] * 100.0
        p5 = (r.get("pass_at_k") or {}).get("overall", {}).get("pass@5", 0.0) * 100.0
        col = PALETTE["4b"] if r["model_key"] == "qwen3-4b" else PALETTE["1.7b"]
        is_base = r["stage"] == "base"
        marker = "s" if is_base else ("*" if r["stage"] == "star" else "o")
        msize = 10.5 if marker == "*" else 6.8

        # Dumbbell connector from pass@1 to pass@5
        ax1.plot([p1, p5], [yi, yi], color=col, linewidth=2.0, alpha=0.45, zorder=2)
        # +/- 1 std error bar on pass@1
        ax1.errorbar(
            p1, yi, xerr=sd, fmt=marker, color=col,
            ecolor=col, elinewidth=1.4, capsize=3.0, markersize=msize,
            markeredgecolor="#FFFFFF", markeredgewidth=0.6, zorder=4,
        )
        # pass@5 hollow/filled diamond
        ax1.scatter(
            [p5], [yi], s=42, marker="D", color=PALETTE["pass5"],
            edgecolors="#FFFFFF", linewidths=0.7, zorder=5,
        )
        # Clean right-side annotation
        ax1.text(
            p5 + 1.4, yi, f"{p1:.1f}%  →  {p5:.1f}%",
            ha="left", va="center", fontsize=7.8,
            fontweight="bold" if (r["arm"] == "combined" and r["stage"] in ("star", "grpo-v2") and r["model_key"] == "qwen3-4b") else "normal",
            color=PALETTE["accent"] if not is_base else PALETTE["muted"],
        )

    ax1.set_yticks(y_positions)
    ax1.set_yticklabels(y_labels, fontsize=8.4)
    for tick, (_, r) in zip(ax1.get_yticklabels(), plot_items):
        if r["stage"] == "base":
            tick.set_color(PALETTE["muted"])
        elif r["arm"] == "combined" and r["stage"] in ("star", "grpo-v2") and r["model_key"] == "qwen3-4b":
            tick.set_fontweight("bold")
    ax1.set_xlim(0, 92)
    ax1.set_ylim(-0.8, cur_y - 0.15)
    ax1.set_xlabel("Pass Rate on Frozen benchmark_v2 (%, 90 Tasks × 5 Seeds = 450 Trials)", fontsize=9.2, fontweight="bold", color=PALETTE["accent"])
    ax1.set_title("5-Seed pass@1 (± 1 SD) vs Unbiased pass@5 (8,192-Token Cap)", fontsize=10.8, fontweight="bold", color=PALETTE["accent"], pad=10)

    leg1 = [
        Line2D([0], [0], marker="o", color=PALETTE["4b"], markersize=6.8, lw=1.4, label="pass@1 ± SD (4B / 1.7B)"),
        Line2D([0], [0], marker="*", color=PALETTE["4b"], markersize=10, lw=0, label="STaR (pass@1)"),
        Line2D([0], [0], marker="D", color=PALETTE["pass5"], markersize=6.5, lw=0, label="pass@5 (unbiased)"),
    ]
    ax1.legend(handles=leg1, frameon=False, loc="upper center", bbox_to_anchor=(0.48, -0.085), ncol=3, fontsize=8.3)

    # ---------------- RIGHT PANEL: 8k -> 16k Thinking-Cap Effect ----------------
    _style_ax(ax2, grid_axis="x")
    # Curated set of key models with both 8k (5-seed) and 16k (3-seed or 1-seed) results + Qwen4 GGUF vs BF16.
    q4_local = next((m for m in frontier_rows if "qwen4" in m.get("model_key", "").lower()), None)
    p2_specs: list[tuple[str, float, float, float, float, str]] = []
    # Tuple: (label, p8k, sd8k, p16k, sd16k, note_tag)

    def _add_cloud_pair(label: str, mk: str, arm: str, st: str) -> None:
        g8 = idx.get(("eval_multiseed", mk, arm, st, 8192))
        g16 = idx.get(("eval_16k", mk, arm, st, 16384))
        if not g8 or not g16:
            return
        n16 = g16["n_seeds"]
        tag = f"({n16}s)" if n16 > 1 else "(1s)"
        p2_specs.append((
            label,
            g8["overall_pass_rate"]["mean"] * 100.0,
            g8["overall_pass_rate"]["std"] * 100.0,
            g16["overall_pass_rate"]["mean"] * 100.0,
            g16["overall_pass_rate"]["std"] * 100.0,
            tag,
        ))

    _add_cloud_pair("Qwen4-35B-A3B BF16", "qwen4-35b-a3b-bf16", "base", "base")
    if q4_local:
        p2_specs.append((
            "Qwen4-35B-A3B Q4 (local)",
            q4_local["strict_8k_pass_rate"] * 100.0, 0.0,
            q4_local["native_pass_rate"] * 100.0, 0.0,
            "(1s)",
        ))
    _add_cloud_pair("Qwen3-32B base", "qwen3-32b", "base", "base")
    _add_cloud_pair("Qwen3-14B base", "qwen3-14b", "base", "base")
    _add_cloud_pair("4B combined (GRPO v2)", "qwen3-4b", "combined", "grpo-v2")
    _add_cloud_pair("4B combined (SFT)", "qwen3-4b", "combined", "sft")
    _add_cloud_pair("4B combined (GRPO v1)", "qwen3-4b", "combined", "grpo")
    _add_cloud_pair("4B combined (STaR)", "qwen3-4b", "combined", "star")
    _add_cloud_pair("4B cftl-only (GRPO v1)", "qwen3-4b", "cftl-only", "grpo")
    _add_cloud_pair("Qwen3-8B base", "qwen3-8b", "base", "base")
    _add_cloud_pair("Qwen3-4B base", "qwen3-4b", "base", "base")
    _add_cloud_pair("1.7B combined (GRPO v1)", "qwen3-1.7b", "combined", "grpo")

    y2 = np.arange(len(p2_specs))[::-1]
    h = 0.36
    for yi, (lbl, p8, sd8, p16, sd16, tag) in zip(y2, p2_specs):
        ax2.barh(yi + h / 2, p8, height=h, color=PALETTE["cap8k"], alpha=0.88, zorder=3,
                 xerr=sd8 if sd8 > 0 else None, error_kw={"ecolor": "#475569", "elinewidth": 1.0, "capsize": 2.2})
        bar16_col = PALETTE["grpo2"] if "GRPO v2" in lbl else (PALETTE["qwen4_bf16"] if "Qwen4" in lbl and "BF16" in lbl else PALETTE["cap16k"])
        ax2.barh(yi - h / 2, p16, height=h, color=bar16_col, alpha=0.90, zorder=3,
                 xerr=sd16 if sd16 > 0 else None, error_kw={"ecolor": "#0F172A", "elinewidth": 1.0, "capsize": 2.2})
        delta = p16 - p8
        sign = "+" if delta >= 0 else ""
        x_txt = max(p8 + sd8, p16 + sd16) + 1.5
        d_col = "#047857" if delta >= 2.5 else ("#B91C1C" if delta <= -2.5 else PALETTE["muted"])
        ax2.text(x_txt, yi, f"{p16:.1f}% ({sign}{delta:.1f} pp) {tag}",
                 ha="left", va="center", fontsize=7.8,
                 fontweight="bold" if abs(delta) >= 4.0 else "normal", color=d_col)

    ax2.set_yticks(y2)
    ax2.set_yticklabels([s[0] for s in p2_specs], fontsize=8.4)
    for tick, s in zip(ax2.get_yticklabels(), p2_specs):
        if "GRPO v2" in s[0] or "BF16" in s[0]:
            tick.set_fontweight("bold")
    ax2.set_xlim(0, 99)
    ax2.set_xlabel("Pass Rate on benchmark_v2 (%, 90 Tasks)", fontsize=9.2, fontweight="bold", color=PALETTE["accent"])
    ax2.set_title("Thinking-Budget Lift: 8,192-Cap vs 16,384-Cap", fontsize=10.8, fontweight="bold", color=PALETTE["accent"], pad=10)

    leg2 = [
        plt.Rectangle((0, 0), 1, 1, color=PALETTE["cap8k"], alpha=0.88, label="8,192 cap (5-seed mean ± SD)"),
        plt.Rectangle((0, 0), 1, 1, color=PALETTE["cap16k"], alpha=0.90, label="16,384 cap (3s or 1s)"),
        plt.Rectangle((0, 0), 1, 1, color=PALETTE["grpo2"], alpha=0.90, label="4B GRPO-v2 (+4.6 pp, pass@3=72.2%)"),
    ]
    ax2.legend(handles=leg2, frameon=False, loc="upper center", bbox_to_anchor=(0.45, -0.085), ncol=2, fontsize=8.0)

    fig.suptitle(
        "Multi-Seed Specialization & Thinking-Budget Results on benchmark_v2 (90 Tasks)",
        fontsize=13.8, fontweight="bold", color=PALETTE["accent"], y=0.955,
    )
    fig.text(
        0.5, 0.905,
        "Left: 9,000 H200 vLLM completions (20 checkpoints × 5 seeds) separate mode-sharpening (GRPO v1) from diversity-preserving SFT-KL (GRPO v2, 73.3% pass@5) and STaR (47.1% pass@1). Right: 16k lift.",
        ha="center", fontsize=8.9, color=PALETTE["muted"],
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _load_unrounded_group_means(stats_json: Path | None) -> dict[str, dict[str, Any]]:
    """Load raw-row unrounded group means from docs/stats_summary.json (Round 4 F-02)."""
    if stats_json is None or not stats_json.is_file():
        return {}
    try:
        return json.loads(stats_json.read_text(encoding="utf-8")).get("unrounded_group_means", {})
    except Exception:
        return {}


def _exact_group_mean(
    group: dict[str, Any],
    metric_key: str,
    unrounded: dict[str, dict[str, Any]],
) -> float:
    """Return single-rounded raw-row mean from stats_summary.json when available."""
    phase = group.get("phase", group.get("category", ""))
    key = f"{phase}|{group['model_key']}|{group['arm']}|{group['stage']}|{int(group['max_new_tokens'])}"
    entry = unrounded.get(key)
    if entry is not None:
        if metric_key == "overall_mean_reward" and "mean_reward" in entry:
            return float(entry["mean_reward"])
        if metric_key == "overall_pass_rate" and "pass_rate" in entry:
            return float(entry["pass_rate"])
    return float(group[metric_key]["mean"])


def plot_scaling_and_quantization(
    cloud_groups: list[dict[str, Any]],
    frontier_rows: list[dict[str, Any]],
    out_path: Path,
    unrounded: dict[str, dict[str, Any]] | None = None,
) -> None:
    """Two-panel chart: (L) Same-family Qwen3 scaling curve + SLM overlay; (R) BF16 vs Q4 & frontier v2 ladder."""
    idx = _index_groups(cloud_groups)

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(16.5, 7.6),
        gridspec_kw={"width_ratios": [1.08, 1.15], "wspace": 0.36},
    )
    fig.patch.set_facecolor("#FFFFFF")
    fig.subplots_adjust(left=0.075, right=0.965, top=0.83, bottom=0.14)

    # ---------------- LEFT PANEL: Same-Family Qwen3 Log-Parameter Scaling Curve ----------------
    _style_ax(ax1, grid_axis="y")
    ax1.grid(axis="x", color=PALETTE["grid"], linestyle=":", linewidth=0.7, zorder=0)

    ladder = [
        (1.7, "qwen3-1.7b"),
        (4.0, "qwen3-4b"),
        (8.0, "qwen3-8b"),
        (14.0, "qwen3-14b"),
        (32.0, "qwen3-32b"),
    ]
    unr = unrounded or {}
    xs, p1s, sds, p5s = [], [], [], []
    for params_b, mk in ladder:
        g = idx.get(("eval_multiseed", mk, "base", "base", 8192))
        if not g:
            continue
        xs.append(params_b)
        p1s.append(_exact_group_mean(g, "overall_pass_rate", unr) * 100.0)
        sds.append(g["overall_pass_rate"]["std"] * 100.0)
        p5s.append((g.get("pass_at_k") or {}).get("overall", {}).get("pass@5", 0.0) * 100.0)

    # Plot zero-shot pass@1 +/- std and pass@5 curves
    ax1.errorbar(
        xs, p1s, yerr=sds, fmt="-o", color=PALETTE["qwen3"], linewidth=2.3,
        markersize=7.0, capsize=3.5, elinewidth=1.4, label="Zero-shot Qwen3 pass@1 (± SD)", zorder=3,
    )
    ax1.plot(
        xs, p5s, "--s", color="#64748B", linewidth=1.8, markersize=5.8,
        alpha=0.85, label="Zero-shot Qwen3 pass@5", zorder=2,
    )

    # Label zero-shot pass@1 points cleanly below error-bar caps & pass@5 above markers
    for x, y, sd, y5 in zip(xs, p1s, sds, p5s):
        ax1.text(x, y - sd - 2.0, f"{y:.1f}%", ha="center", va="top", fontsize=8.0, color=PALETTE["qwen3"], fontweight="bold")
        y5_off = 2.0 if x != 1.7 else -2.2
        y5_va = "bottom" if x != 1.7 else "top"
        ax1.text(x, y5 + y5_off, f"{y5:.1f}%", ha="center", va=y5_va, fontsize=7.6, color="#64748B")

    # Overlay specialized 1.7B & 4B headline points!
    sp_17_comb = idx.get(("eval_multiseed", "qwen3-1.7b", "combined", "grpo", 8192))
    sp_4_star = idx.get(("eval_multiseed", "qwen3-4b", "combined", "star", 8192))
    sp_4_grpo2 = idx.get(("eval_multiseed", "qwen3-4b", "combined", "grpo-v2", 8192))

    if sp_17_comb:
        y17 = sp_17_comb["overall_pass_rate"]["mean"] * 100.0
        y17_5 = sp_17_comb["pass_at_k"]["overall"]["pass@5"] * 100.0
        ax1.scatter([1.7], [y17], s=145, marker="*", color=PALETTE["1.7b"], edgecolors="#FFFFFF", lw=0.8, zorder=6)
        ax1.scatter([1.7], [y17_5], s=65, marker="D", color=PALETTE["1.7b"], edgecolors="#FFFFFF", lw=0.8, zorder=6)
        ax1.hlines(y17, 1.7, 4.0, colors=PALETTE["1.7b"], linestyles=":", linewidth=1.1, alpha=0.75, zorder=2)
        ax1.annotate(
            f"1.7B combined GRPO: {y17:.1f}%\n(≈ 4B base at 2.4× smaller)",
            xy=(1.7, y17), xytext=(2.85, 13.5),
            fontsize=7.8, fontweight="bold", color=PALETTE["1.7b"],
            arrowprops={"arrowstyle": "->", "color": PALETTE["1.7b"], "lw": 1.0, "connectionstyle": "arc3,rad=-0.15"},
        )
        ax1.annotate(
            f"1.7B pass@5: {y17_5:.1f}%",
            xy=(1.7, y17_5), xytext=(1.50, 62.5),
            fontsize=7.7, fontweight="bold", color=PALETTE["1.7b"],
            arrowprops={"arrowstyle": "->", "color": PALETTE["1.7b"], "lw": 0.9},
        )

    if sp_4_star:
        q8_base = idx.get(("eval_multiseed", "qwen3-8b", "base", "base", 8192))
        y8 = _exact_group_mean(q8_base, "overall_pass_rate", unr) * 100.0 if q8_base else 38.4444
        y4s = _exact_group_mean(sp_4_star, "overall_pass_rate", unr) * 100.0
        delta_8b = y4s - y8
        ax1.scatter([4.0], [y4s], s=180, marker="*", color=PALETTE["star"], edgecolors="#FFFFFF", lw=0.8, zorder=7)
        ax1.hlines(y4s, 4.0, 11.2, colors=PALETTE["star"], linestyles=":", linewidth=1.1, alpha=0.75, zorder=2)
        ax1.annotate(
            f"4B combined STaR: {y4s:.1f}%\n(+{delta_8b:.1f} pp vs 8B base)",
            xy=(4.0, y4s), xytext=(6.2, 23.5),
            fontsize=7.9, fontweight="bold", color="#B45309",
            arrowprops={"arrowstyle": "->", "color": "#B45309", "lw": 1.0, "connectionstyle": "arc3,rad=-0.12"},
        )

    if sp_4_grpo2:
        y4p5 = sp_4_grpo2["pass_at_k"]["overall"]["pass@5"] * 100.0
        ax1.scatter([4.0], [y4p5], s=85, marker="D", color=PALETTE["4b"], edgecolors="#FFFFFF", lw=0.8, zorder=7)
        # Horizontal dashed arrow to Qwen3-14B pass@5 (72.2%)!
        ax1.hlines(y4p5, 4.0, 14.0, colors=PALETTE["4b"], linestyles=":", linewidth=1.3, alpha=0.8, zorder=2)
        ax1.annotate(
            f"4B GRPO-v2 pass@5 = {y4p5:.1f}%\n(matches 14B 72.2%: 66 vs 65, p=1.0)",
            xy=(4.0, y4p5), xytext=(2.1, 83.5),
            fontsize=8.0, fontweight="bold", color=PALETTE["4b"],
            arrowprops={"arrowstyle": "->", "color": PALETTE["4b"], "lw": 1.1},
        )

    ax1.set_xscale("log")
    ax1.xaxis.set_major_locator(mticker.FixedLocator([1.7, 4.0, 8.0, 14.0, 32.0]))
    ax1.xaxis.set_major_formatter(mticker.FixedFormatter(["1.7B", "4B", "8B", "14B", "32B"]))
    ax1.xaxis.set_minor_locator(mticker.NullLocator())
    ax1.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax1.tick_params(axis="x", labelsize=9.2)
    for lbl in ax1.get_xticklabels():
        lbl.set_fontweight("bold")
    ax1.set_xlim(1.35, 40.0)
    ax1.set_ylim(8, 95)
    ax1.set_xlabel("Qwen3 Dense Parameter Count (Log Scale)", fontsize=9.3, fontweight="bold", color=PALETTE["accent"])
    ax1.set_ylabel("Pass Rate on benchmark_v2 (%, 8k Cap, 5 Seeds)", fontsize=9.3, fontweight="bold", color=PALETTE["accent"])
    ax1.set_title("Same-Family Scaling Curve & Effective Parameter Multiplier", fontsize=10.8, fontweight="bold", color=PALETTE["accent"], pad=10)

    leg_l = [
        Line2D([0], [0], color=PALETTE["qwen3"], marker="o", lw=2.2, markersize=6.5, label="Zero-shot Qwen3 pass@1 (± SD)"),
        Line2D([0], [0], color="#64748B", marker="s", ls="--", lw=1.8, markersize=5.5, label="Zero-shot Qwen3 pass@5"),
        Line2D([0], [0], color=PALETTE["star"], marker="*", lw=0, markersize=11, label="Specialized SLM pass@1"),
        Line2D([0], [0], color=PALETTE["4b"], marker="D", lw=0, markersize=6.8, label="Specialized SLM pass@5"),
    ]
    ax1.legend(handles=leg_l, frameon=False, loc="upper center", bbox_to_anchor=(0.48, -0.125), ncol=2, fontsize=8.0)

    # ---------------- RIGHT PANEL: BF16 vs 4-bit Quantization & Frontier v2 Ladder ----------------
    _style_ax(ax2, grid_axis="x")
    # Build unified benchmark_v2 (90-task) comparison rows:
    # (label, strict_8k_pct, native_or_16k_pct, bar_color, tag_str)
    f_map = {m["model_key"]: m for m in frontier_rows}

    g_q4_8 = idx.get(("eval_multiseed", "qwen4-35b-a3b-bf16", "base", "base", 8192))
    g_q4_16 = idx.get(("eval_16k", "qwen4-35b-a3b-bf16", "base", "base", 16384))
    g_q32_8 = idx.get(("eval_multiseed", "qwen3-32b", "base", "base", 8192))
    g_q32_16 = idx.get(("eval_16k", "qwen3-32b", "base", "base", 16384))
    g_q14_8 = idx.get(("eval_multiseed", "qwen3-14b", "base", "base", 8192))
    g_q14_16 = idx.get(("eval_16k", "qwen3-14b", "base", "base", 16384))
    g_4g2_8 = idx.get(("eval_multiseed", "qwen3-4b", "combined", "grpo-v2", 8192))
    g_4g2_16 = idx.get(("eval_16k", "qwen3-4b", "combined", "grpo-v2", 16384))
    g_4st_8 = idx.get(("eval_multiseed", "qwen3-4b", "combined", "star", 8192))

    ladder_r: list[tuple[str, float, float, str, str]] = []
    if "gemini-4-neon" in f_map:
        m = f_map["gemini-4-neon"]
        ladder_r.append(("Gemini 4 Neon (High)", m["strict_8k_pass_rate"] * 100, m["native_pass_rate"] * 100, PALETTE["frontier"], "native"))
    if "gemini-flash" in f_map:
        m = f_map["gemini-flash"]
        ladder_r.append(("Gemini 4 Hydrogen (High)", m["strict_8k_pass_rate"] * 100, m["native_pass_rate"] * 100, PALETTE["frontier"], "native"))
    if "deepseek-reasoner" in f_map:
        m = f_map["deepseek-reasoner"]
        ladder_r.append(("DeepSeek-Reasoner", m["strict_8k_pass_rate"] * 100, m["native_pass_rate"] * 100, "#0EA5E9", "64k"))
    if g_q4_8 and g_q4_16:
        ladder_r.append((
            "Qwen4-35B-A3B (BF16)",
            g_q4_8["overall_pass_rate"]["mean"] * 100,
            g_q4_16["overall_pass_rate"]["mean"] * 100,
            PALETTE["qwen4_bf16"],
            "16k",
        ))
    if g_q32_8 and g_q32_16:
        ladder_r.append((
            "Qwen3-32B (BF16)",
            g_q32_8["overall_pass_rate"]["mean"] * 100,
            g_q32_16["overall_pass_rate"]["mean"] * 100,
            PALETTE["qwen3"],
            "16k",
        ))
    if "qwen4-35b-a3b" in f_map:
        m = f_map["qwen4-35b-a3b"]
        ladder_r.append(("Qwen4-35B-A3B (UD-Q4)", m["strict_8k_pass_rate"] * 100, m["native_pass_rate"] * 100, PALETTE["qwen4_q4"], "16k"))
    if g_q14_8 and g_q14_16:
        ladder_r.append((
            "Qwen3-14B (BF16)",
            g_q14_8["overall_pass_rate"]["mean"] * 100,
            g_q14_16["overall_pass_rate"]["mean"] * 100,
            PALETTE["qwen3"],
            "16k",
        ))
    if "deepseek-chat" in f_map:
        m = f_map["deepseek-chat"]
        ladder_r.append(("DeepSeek-Chat", m["strict_8k_pass_rate"] * 100, m["native_pass_rate"] * 100, "#38BDF8", "8k"))
    if "gemini-flash-lite" in f_map:
        m = f_map["gemini-flash-lite"]
        ladder_r.append(("Gemini 3.5 Flash-Lite", m["strict_8k_pass_rate"] * 100, m["native_pass_rate"] * 100, "#60A5FA", "8k"))
    if g_4st_8:
        ladder_r.append(("4B combined STaR (ours)", g_4st_8["overall_pass_rate"]["mean"] * 100, g_4st_8["overall_pass_rate"]["mean"] * 100, PALETTE["star"], "8k (5s)"))
    if g_4g2_8 and g_4g2_16:
        ladder_r.append((
            "4B combined GRPO-v2 (ours)",
            g_4g2_8["overall_pass_rate"]["mean"] * 100,
            g_4g2_16["overall_pass_rate"]["mean"] * 100,
            PALETTE["4b"],
            "16k (3s)",
        ))

    y_r = np.arange(len(ladder_r))[::-1]
    for yi, (lbl, p8, pnat, col, tag) in zip(y_r, ladder_r):
        # Solid bar for strict <= 8k
        ax2.barh(yi, p8, height=0.62, color=col, alpha=0.92, zorder=3)
        # Hatched extension for >8k (16k or native budget)
        if pnat > p8 + 0.3:
            ax2.barh(
                yi, pnat - p8, left=p8, height=0.62, color=col, alpha=0.28,
                edgecolor=col, hatch="///", linewidth=0.9, zorder=3,
            )
            ax2.text(pnat + 1.5, yi, f"{p8:.1f}% → {pnat:.1f}% ({tag})",
                     ha="left", va="center", fontsize=7.9,
                     fontweight="bold" if ("BF16" in lbl and "Qwen4" in lbl) or "ours" in lbl else "normal",
                     color=PALETTE["accent"])
        else:
            ax2.text(p8 + 1.5, yi, f"{p8:.1f}% ({tag})",
                     ha="left", va="center", fontsize=7.9,
                     fontweight="bold" if "ours" in lbl else "normal",
                     color=PALETTE["accent"])

    ax2.set_yticks(y_r)
    ax2.set_yticklabels([r[0] for r in ladder_r], fontsize=8.5)
    for tick, r in zip(ax2.get_yticklabels(), ladder_r):
        if "ours" in r[0] or ("Qwen4" in r[0] and "BF16" in r[0]):
            tick.set_fontweight("bold")
    ax2.set_xlim(0, 128)
    ax2.set_xlabel("Pass Rate on Frozen benchmark_v2 (%, 90 Tasks)", fontsize=9.3, fontweight="bold", color=PALETTE["accent"])
    ax2.set_title("BF16 vs 4-Bit Quantization & Frontier Ladder (90 Tasks)", fontsize=10.8, fontweight="bold", color=PALETTE["accent"], pad=10)

    leg_r = [
        plt.Rectangle((0, 0), 1, 1, color="#475569", alpha=0.92, label="Strict ≤ 8,192-token pass rate"),
        plt.Rectangle((0, 0), 1, 1, facecolor="#CBD5E1", edgecolor="#475569", hatch="///", label="Extra passes at 16k / native budget"),
    ]
    ax2.legend(handles=leg_r, frameon=False, loc="upper center", bbox_to_anchor=(0.45, -0.125), ncol=2, fontsize=8.0)

    fig.suptitle(
        "Parameter Scaling, BF16 vs. 4-Bit Parity, and Frontier Positioning (benchmark_v2)",
        fontsize=13.4, fontweight="bold", color=PALETTE["accent"], y=0.955,
    )
    fig.text(
        0.5, 0.898,
        "Left: specialization buys ~2.1–2.9× pass@1 scaling inside Qwen3. Right: after cap-hit audit, 4-bit Qwen4-35B-A3B matches BF16 at 8k and trails by 2.2 pp at 16k.",
        ha="center", fontsize=8.9, color=PALETTE["muted"],
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_train_multiseed_replication(
    cloud_groups: list[dict[str, Any]],
    out_path: Path,
    unrounded: dict[str, dict[str, Any]] | None = None,
) -> None:
    """Two-panel paired SFT -> GRPO 3-seed replication chart (Pass Rate & Mean Reward)."""
    unr = unrounded or {}
    idx = _index_groups(cloud_groups)
    arms = [
        ("4B combined\n(GRPO v2)", "qwen3-4b", "combined", "grpo-v2", PALETTE["4b"]),
        ("4B cftl-only\n(GRPO v1)", "qwen3-4b", "cftl-only", "grpo", "#6D28D9"),
        ("1.7B combined\n(GRPO v2)", "qwen3-1.7b", "combined", "grpo-v2", PALETTE["1.7b"]),
        ("1.7B cfta-only\n(GRPO v1)", "qwen3-1.7b", "cfta-only", "grpo", "#0369A1"),
    ]
    # Check all 4 arms have train_multiseed groups.
    present = []
    for lbl, mk, arm, gstage, col in arms:
        g_sft = idx.get(("train_multiseed", mk, arm, "sft", 8192))
        g_grpo = idx.get(("train_multiseed", mk, arm, gstage, 8192))
        if g_sft and g_grpo:
            present.append((lbl, g_sft, g_grpo, col, mk))
    if not present:
        return

    base_4b = idx.get(("eval_multiseed", "qwen3-4b", "base", "base", 8192))
    base_17b = idx.get(("eval_multiseed", "qwen3-1.7b", "base", "base", 8192))
    q14 = idx.get(("eval_multiseed", "qwen3-14b", "base", "base", 8192))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 6.4), gridspec_kw={"wspace": 0.25})
    fig.patch.set_facecolor("#FFFFFF")
    fig.subplots_adjust(left=0.075, right=0.965, top=0.81, bottom=0.20)

    x = np.arange(len(present))
    w = 0.34

    for ax, metric_key, scale, ylabel, title, ylim, fmt in (
        (ax1, "overall_pass_rate", 100.0, "Pass Rate on benchmark_v2 (%, 90 Tasks)", "Pass Rate Across 3 Training Seeds (101, 202, 303)", (0, 64), "{:.1f}%"),
        (ax2, "overall_mean_reward", 1.0, "Mean Mechanical Verifier Reward [0–1]", "Verifier Reward Across 3 Training Seeds (6/6 4B Gains)", (0, 0.74), "{:.3f}"),
    ):
        _style_ax(ax, grid_axis="y")
        sft_means = [_exact_group_mean(s, metric_key, unr) * scale for _, s, _, _, _ in present]
        sft_sds = [s[metric_key]["std"] * scale for _, s, _, _, _ in present]
        grpo_means = [_exact_group_mean(g, metric_key, unr) * scale for _, _, g, _, _ in present]
        grpo_sds = [g[metric_key]["std"] * scale for _, _, g, _, _ in present]
        cols = [c for _, _, _, c, _ in present]

        ax.bar(x - w / 2, sft_means, width=w, color="#94A3B8", alpha=0.88, yerr=sft_sds,
               error_kw={"ecolor": "#334155", "elinewidth": 1.3, "capsize": 4.0}, zorder=3, label="SFT (3 seeds, mean ± SD)")
        ax.bar(x + w / 2, grpo_means, width=w, color=cols, alpha=0.92, yerr=grpo_sds,
               error_kw={"ecolor": "#0F172A", "elinewidth": 1.3, "capsize": 4.0}, zorder=3, label="GRPO (3 seeds, mean ± SD)")

        # Reference horizontal lines (1.7B base is labeled in legend to avoid crowding short cfta-only bars)
        if base_4b:
            v4 = _exact_group_mean(base_4b, metric_key, unr) * scale
            ax.axhline(v4, color=PALETTE["4b"], linestyle=":", linewidth=1.2, alpha=0.75, zorder=2)
            ax.text(len(present) - 0.52, v4 + ylim[1] * 0.012, f"4B base ({fmt.format(v4)})",
                    ha="right", va="bottom", fontsize=7.8, color=PALETTE["4b"],
                    bbox={"facecolor": "#FFFFFF", "edgecolor": "none", "pad": 0.6, "alpha": 0.85}, zorder=4)
        if base_17b:
            v17 = _exact_group_mean(base_17b, metric_key, unr) * scale
            ax.axhline(v17, color=PALETTE["1.7b"], linestyle=":", linewidth=1.3, alpha=0.8, zorder=2)
        if q14:
            v14 = _exact_group_mean(q14, metric_key, unr) * scale
            ax.axhline(v14, color="#059669", linestyle="--", linewidth=1.2, alpha=0.75, zorder=2)
            ax.text(len(present) - 0.52, v14 + ylim[1] * 0.012, f"Qwen3-14B zero-shot ({fmt.format(v14)})",
                    ha="right", va="bottom", fontsize=7.8, fontweight="bold", color="#059669",
                    bbox={"facecolor": "#FFFFFF", "edgecolor": "none", "pad": 0.6, "alpha": 0.85}, zorder=4)

        # Value & delta annotations above bars (with subtle white backing so reference lines never collide)
        txt_bbox = {"facecolor": "#FFFFFF", "edgecolor": "none", "pad": 0.9, "alpha": 0.88}
        for i, (sm, ss, gm, gs) in enumerate(zip(sft_means, sft_sds, grpo_means, grpo_sds)):
            ax.text(i - w / 2, sm + ss + ylim[1] * 0.014, fmt.format(sm), ha="center", va="bottom",
                    fontsize=8.0, color="#475569", bbox=txt_bbox, zorder=5)
            delta = gm - sm
            sign = "+" if delta >= 0 else ""
            d_col = "#047857" if delta > 0 else "#B91C1C"
            ax.text(i + w / 2, gm + gs + ylim[1] * 0.014, f"{fmt.format(gm)}\n({sign}{fmt.format(delta)})",
                    ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=d_col, bbox=txt_bbox, zorder=5)

        ax.set_xticks(x)
        ax.set_xticklabels([lbl for lbl, _, _, _, _ in present], fontsize=8.8, fontweight="bold")
        ax.set_ylim(*ylim)
        ax.set_ylabel(ylabel, fontsize=9.2, fontweight="bold", color=PALETTE["accent"])
        ax.set_title(title, fontsize=10.6, fontweight="bold", color=PALETTE["accent"], pad=10)

    leg = [
        plt.Rectangle((0, 0), 1, 1, color="#94A3B8", alpha=0.88, label="SFT (3 independent seeds, mean ± SD)"),
        plt.Rectangle((0, 0), 1, 1, color=PALETTE["4b"], alpha=0.92, label="4B GRPO (6/6 seeds beat SFT reward)"),
        plt.Rectangle((0, 0), 1, 1, color=PALETTE["1.7b"], alpha=0.92, label="1.7B GRPO (capacity-limited: 3/6 beat SFT)"),
        plt.Line2D([0], [0], color=PALETTE["1.7b"], linestyle=":", linewidth=1.5,
                   label="1.7B base (16.9% pass / 0.203 rew)"),
    ]
    fig.legend(handles=leg, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 0.018), ncol=2, fontsize=8.4)

    fig.suptitle(
        "Phase 3: 3-Seed Independent Training Replication (SFT → GRPO, 24 Cloud Runs on benchmark_v2)",
        fontsize=13.2, fontweight="bold", color=PALETTE["accent"], y=0.955,
    )
    fig.text(
        0.5, 0.892,
        "SFT is low-variance across both scales; GRPO lifts verifier reward on 6/6 4B runs (pass rate: 2/6 up, 2/6 tie, 2/6 down; 1 eval seed/ckpt) vs 3/6 at 1.7B.",
        ha="center", fontsize=8.8, color=PALETTE["muted"],
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def generate_cloud_v2_charts(
    cloud_json: Path,
    frontier_v2_json: Path,
    assets_dir: Path,
    stats_json: Path | None = None,
) -> list[Path]:
    cloud_groups = json.loads(cloud_json.read_text(encoding="utf-8")).get("groups", [])
    frontier_rows = (
        json.loads(frontier_v2_json.read_text(encoding="utf-8")).get("models", [])
        if frontier_v2_json.exists()
        else []
    )
    resolved_stats = stats_json if stats_json is not None else (cloud_json.parent / "stats_summary.json")
    unrounded = _load_unrounded_group_means(resolved_stats)
    out1 = assets_dir / "multiseed_v2_scoreboard.png"
    out2 = assets_dir / "scaling_and_quantization.png"
    out3 = assets_dir / "train_multiseed_replication.png"
    plot_multiseed_v2_scoreboard(cloud_groups, frontier_rows, out1)
    plot_scaling_and_quantization(cloud_groups, frontier_rows, out2, unrounded=unrounded)
    plot_train_multiseed_replication(cloud_groups, out3, unrounded=unrounded)
    return [out1, out2, out3]


def main(argv: list[str] | None = None) -> int:
    repo_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description="Generate multi-seed benchmark_v2 charts.")
    parser.add_argument("--cloud-json", default=str(repo_root / "docs" / "cloud_v2_results.json"))
    parser.add_argument("--frontier-v2-json", default=str(repo_root / "docs" / "frontier_v2_results.json"))
    parser.add_argument("--assets-dir", default=str(repo_root / "docs" / "assets"))
    args = parser.parse_args(argv)
    outs = generate_cloud_v2_charts(Path(args.cloud_json), Path(args.frontier_v2_json), Path(args.assets_dir))
    print(f"Generated {len(outs)} multi-seed v2 charts: {[p.name for p in outs]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
