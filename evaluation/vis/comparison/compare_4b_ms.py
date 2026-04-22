#!/usr/bin/env python3
"""
Compare MS Score (LLM version) between two SAE groups.

Reads the corrected ms_score_llm.json (per-feature activation-weighted pairwise
embedding similarity, mirroring the vision paper Eq. 9).

Five output figures:
  1. ms_llm_matched.png        — exact-matched pairs, Wilcoxon significance (best-window).
  2. ms_llm_by_config.png      — MS score grouped by architecture and by width.
  3. ms_llm_overview.png       — distribution overlay + overall summary.
  4. ms_llm_by_window.png      — comparison across all window sizes (w4/w8/w16/w32).
  5. ms_llm_best_window.png    — best-window-per-feature aggregation (matched + overview).

Usage:
    python compare_4b_ms.py \\
        --dir-a /data/gavin/sae_aiu_post/training_results/gpt2/linear \\
        --dir-b /data/gavin/sae_aiu_post/training_results/gpt2/resnet
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import sys

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "SAELens-main"))

from compare_shared import (
    _config_key,
    base_arch,
    label_from_dir,
    parse_combo_id,
    save_comparison_plot,
)
from evaluation.metrics.shared import discover_checkpoints

WINDOW_SIZES = ["4", "8", "16", "32"]
METRIC_DIR = "m4_monosemanticity/ms_llm"

# ── Loading ─────────────────────────────────────────────────────────────


def load_ms_scores(base_dir):
    """Load ms_score_llm.json for all checkpoints, return list of dicts."""
    ckpts = discover_checkpoints(Path(base_dir))
    rows = []
    for c in ckpts:
        ms_path = c["path"] / "ms_score_llm.json"
        if not ms_path.exists():
            continue
        with open(ms_path) as f:
            d = json.load(f)
        p = parse_combo_id(c["combo_id"])
        summary = d.get("summary", {})
        bw = summary.get("best_window", {})

        row = {
            "combo_id": c["combo_id"],
            "config_key": _config_key(c["combo_id"]),
            "arch": base_arch(p["arch"]),
            "width": p["width"],
            "sparsity": p["sparsity"],
            # Best-window-per-feature aggregation (primary metric)
            "mean_score": bw.get("mean"),
            "weighted_mean_score": bw.get("weighted_mean"),
            "top25_mean_score": bw.get("top25_mean"),
            "median_score": bw.get("median"),
            # Feature counts
            "n_alive": summary.get("n_alive", 0),
            "n_dead": summary.get("n_dead", 0),
            "n_features": summary.get("n_features", 0),
        }
        # Per-window summary scores
        for w in WINDOW_SIZES:
            wd = summary.get(f"w{w}", {})
            row[f"w{w}_mean"] = wd.get("mean")
            row[f"w{w}_weighted"] = wd.get("weighted_mean")
            row[f"w{w}_n_valid"] = wd.get("n_valid", 0)
        rows.append(row)
    return rows


def match_exact(rows_a, rows_b, score_key="mean_score"):
    """Match rows by config_key (base_arch + width + sparsity)."""
    map_b = defaultdict(list)
    for r in rows_b:
        map_b[r["config_key"]].append(r)
    pairs = []
    for ra in rows_a:
        for rb in map_b.get(ra["config_key"], []):
            if ra.get(score_key) is not None and rb.get(score_key) is not None:
                pairs.append((ra, rb))
    return pairs


# ── Significance helpers ────────────────────────────────────────────────


def wilcoxon_test(vals_a, vals_b):
    diffs = np.array(vals_a) - np.array(vals_b)
    diffs = diffs[diffs != 0]
    n = len(diffs)
    if n < 5:
        return None, None, n
    res = stats.wilcoxon(diffs)
    return res.statistic, res.pvalue, n


def sig_label(p):
    if p is None:
        return "n<5"
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "ns"


# ── Plot helpers ────────────────────────────────────────────────────────


def _paired_bar(ax, pairs, label_a, label_b, score_key, score_label, group_key):
    by_group = defaultdict(lambda: ([], []))
    for ra, rb in pairs:
        by_group[ra[group_key]][0].append(ra[score_key])
        by_group[ra[group_key]][1].append(rb[score_key])

    all_groups = sorted(by_group.keys())
    x = np.arange(len(all_groups))
    bw = 0.35
    means_a, means_b, stds_a, stds_b, annotations = [], [], [], [], []
    for g in all_groups:
        va, vb = by_group[g]
        means_a.append(np.mean(va))
        means_b.append(np.mean(vb))
        stds_a.append(np.std(va))
        stds_b.append(np.std(vb))
        _, p, n = wilcoxon_test(va, vb)
        annotations.append(f"{sig_label(p)} (n={n})")

    ax.bar(
        x - bw / 2,
        means_a,
        bw,
        yerr=stds_a,
        label=label_a,
        capsize=3,
        alpha=0.85,
        color="#4C72B0",
    )
    ax.bar(
        x + bw / 2,
        means_b,
        bw,
        yerr=stds_b,
        label=label_b,
        capsize=3,
        alpha=0.85,
        color="#DD8452",
    )
    for i, ann in enumerate(annotations):
        y_top = max(means_a[i] + stds_a[i], means_b[i] + stds_b[i])
        ax.text(x[i], y_top + 0.01, ann, ha="center", fontsize=8, fontstyle="italic")
    ax.set_xticks(x)
    ax.set_xticklabels(all_groups, rotation=30, ha="right")
    ax.set_ylabel(score_label)
    ax.legend()


def _grouped_bar(ax, rows_a, rows_b, label_a, label_b, group_key, score_key, ylabel):
    def group_means(rows):
        by_g = defaultdict(list)
        for r in rows:
            v = r.get(score_key)
            if v is not None:
                by_g[r[group_key]].append(v)
        return {k: (np.mean(v), np.std(v), len(v)) for k, v in sorted(by_g.items())}

    gm_a = group_means(rows_a)
    gm_b = group_means(rows_b)
    all_keys = sorted(set(gm_a.keys()) | set(gm_b.keys()))
    x = np.arange(len(all_keys))
    bw = 0.35
    ma = [gm_a.get(k, (0, 0, 0))[0] for k in all_keys]
    sa = [gm_a.get(k, (0, 0, 0))[1] for k in all_keys]
    mb = [gm_b.get(k, (0, 0, 0))[0] for k in all_keys]
    sb = [gm_b.get(k, (0, 0, 0))[1] for k in all_keys]
    ax.bar(
        x - bw / 2,
        ma,
        bw,
        yerr=sa,
        label=label_a,
        capsize=3,
        alpha=0.85,
        color="#4C72B0",
    )
    ax.bar(
        x + bw / 2,
        mb,
        bw,
        yerr=sb,
        label=label_b,
        capsize=3,
        alpha=0.85,
        color="#DD8452",
    )
    for i, k in enumerate(all_keys):
        na = gm_a.get(k, (0, 0, 0))[2]
        nb = gm_b.get(k, (0, 0, 0))[2]
        if na:
            ax.text(
                x[i] - bw / 2, ma[i] + sa[i] + 0.005, f"n={na}", ha="center", fontsize=7
            )
        if nb:
            ax.text(
                x[i] + bw / 2, mb[i] + sb[i] + 0.005, f"n={nb}", ha="center", fontsize=7
            )
    ax.set_xticks(x)
    rot = 30 if group_key == "arch" else 0
    ax.set_xticklabels(all_keys, rotation=rot, ha="right" if rot else "center")
    ax.set_ylabel(ylabel)
    ax.legend()


# ── Plot 1: Exact-matched pairs (best-window scores) ──────────────────


def plot_matched(
    pairs,
    label_a,
    label_b,
    dir_a,
    dir_b,
    score_key="mean_score",
    score_label="MS Score (Best Window)",
    filename="ms_llm_matched.png",
):
    if not pairs:
        print(f"No exact-matched pairs found, skipping {filename}")
        return

    fig, axes = plt.subplots(1, 3, figsize=(24, 7))

    _paired_bar(axes[0], pairs, label_a, label_b, score_key, score_label, "arch")
    axes[0].set_title("Paired by Architecture (Wilcoxon)")

    _paired_bar(axes[1], pairs, label_a, label_b, score_key, score_label, "width")
    axes[1].set_title("Paired by Width (Wilcoxon)")

    ax = axes[2]
    all_a = [ra[score_key] for ra, rb in pairs]
    all_b = [rb[score_key] for ra, rb in pairs]
    ax.scatter(all_a, all_b, alpha=0.6, s=30, edgecolors="none")
    lo = min(min(all_a), min(all_b))
    hi = max(max(all_a), max(all_b))
    margin = (hi - lo) * 0.05
    ax.plot(
        [lo - margin, hi + margin],
        [lo - margin, hi + margin],
        "k--",
        alpha=0.3,
        label="y=x",
    )
    _, p_overall, n_overall = wilcoxon_test(all_a, all_b)
    mean_diff = np.mean(np.array(all_b) - np.array(all_a))
    direction = f"{label_b} higher" if mean_diff > 0 else f"{label_a} higher"
    ax.set_xlabel(f"{label_a} {score_label}")
    ax.set_ylabel(f"{label_b} {score_label}")
    ax.set_title(
        f"Paired Wilcoxon: {n_overall} matches, p={p_overall:.4f} ({sig_label(p_overall)})\n"
        f"mean diff={mean_diff:+.4f} ({direction})"
    )
    ax.legend()
    ax.set_aspect("equal")

    fig.suptitle(
        f"{score_label} — Exact-Matched Pairs: {label_a} vs {label_b}", fontsize=14
    )
    fig.tight_layout()
    save_comparison_plot(fig, dir_a, dir_b, METRIC_DIR, filename=filename)
    print(
        f"Matched pairs ({score_label}): {len(pairs)}, p={p_overall}, diff={mean_diff:+.4f}"
    )


# ── Plot 2: Grouped by config ──────────────────────────────────────────


def plot_by_config(
    rows_a,
    rows_b,
    label_a,
    label_b,
    dir_a,
    dir_b,
    score_key="mean_score",
    score_label="MS Score (Best Window)",
    filename="ms_llm_by_config.png",
):
    fig, axes = plt.subplots(1, 2, figsize=(18, 7))
    _grouped_bar(
        axes[0], rows_a, rows_b, label_a, label_b, "arch", score_key, score_label
    )
    axes[0].set_title(f"{score_label} by Architecture")
    _grouped_bar(
        axes[1], rows_a, rows_b, label_a, label_b, "width", score_key, score_label
    )
    axes[1].set_title(f"{score_label} by Width")
    fig.suptitle(
        f"{score_label} — All SAEs, Unpaired: {label_a} vs {label_b}", fontsize=14
    )
    fig.tight_layout()
    save_comparison_plot(fig, dir_a, dir_b, METRIC_DIR, filename=filename)


# ── Plot 3: Overview ───────────────────────────────────────────────────


def plot_overview(
    rows_a,
    rows_b,
    label_a,
    label_b,
    dir_a,
    dir_b,
    score_key="mean_score",
    score_label="MS Score (Best Window)",
    filename="ms_llm_overview.png",
):
    sa = [r[score_key] for r in rows_a if r.get(score_key) is not None]
    sb = [r[score_key] for r in rows_b if r.get(score_key) is not None]
    if not sa or not sb:
        print(f"Not enough data for {filename}")
        return

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    ax = axes[0]
    hi = max(max(sa), max(sb)) + 0.02
    bin_edges = np.linspace(0, hi, 25)
    ax.hist(sa, bins=bin_edges, alpha=0.6, label=label_a)
    ax.hist(sb, bins=bin_edges, alpha=0.6, label=label_b)
    ax.set_xlabel(score_label)
    ax.set_ylabel("Count")
    ax.set_title(f"{score_label} Distribution")
    ax.legend()

    ax = axes[1]
    ax.axis("off")
    u_stat, u_p = stats.mannwhitneyu(sa, sb, alternative="two-sided")
    lines = [
        f"{'':>20s}  {'Mean':>8s}  {'Median':>8s}  {'Std':>8s}  {'N':>4s}",
        f"{label_a:>20s}  {np.mean(sa):8.4f}  {np.median(sa):8.4f}  {np.std(sa):8.4f}  {len(sa):4d}",
        f"{label_b:>20s}  {np.mean(sb):8.4f}  {np.median(sb):8.4f}  {np.std(sb):8.4f}  {len(sb):4d}",
        "",
        f"Mann-Whitney U test (unpaired):",
        f"  U = {u_stat:.1f}, p = {u_p:.4f} ({sig_label(u_p)})",
    ]
    ax.text(
        0.05,
        0.95,
        "\n".join(lines),
        transform=ax.transAxes,
        fontsize=10,
        verticalalignment="top",
        fontfamily="monospace",
    )
    ax.set_title("Overall Summary")

    fig.suptitle(f"{score_label} — Overview: {label_a} vs {label_b}", fontsize=14)
    fig.tight_layout()
    save_comparison_plot(fig, dir_a, dir_b, METRIC_DIR, filename=filename)

    print(
        f"\n{score_label} — {label_a}: mean={np.mean(sa):.4f}, median={np.median(sa):.4f}"
    )
    print(
        f"{score_label} — {label_b}: mean={np.mean(sb):.4f}, median={np.median(sb):.4f}"
    )
    print(f"Mann-Whitney U: p={u_p:.4f} ({sig_label(u_p)})")


# ── Plot 4: Multi-window comparison ────────────────────────────────────


def plot_by_window(rows_a, rows_b, label_a, label_b, dir_a, dir_b):
    """Compare MS scores across all window sizes (w4/w8/w16/w32)."""
    fig, axes = plt.subplots(1, 2, figsize=(18, 7))

    # Left: overall mean per window (unweighted)
    ax = axes[0]
    means_a, means_b, stds_a, stds_b = [], [], [], []
    for w in WINDOW_SIZES:
        key = f"w{w}_mean"
        va = [r[key] for r in rows_a if r.get(key) is not None]
        vb = [r[key] for r in rows_b if r.get(key) is not None]
        means_a.append(np.mean(va) if va else 0)
        means_b.append(np.mean(vb) if vb else 0)
        stds_a.append(np.std(va) if va else 0)
        stds_b.append(np.std(vb) if vb else 0)

    x = np.arange(len(WINDOW_SIZES))
    bw = 0.35
    ax.bar(
        x - bw / 2,
        means_a,
        bw,
        yerr=stds_a,
        label=label_a,
        capsize=3,
        alpha=0.85,
        color="#4C72B0",
    )
    ax.bar(
        x + bw / 2,
        means_b,
        bw,
        yerr=stds_b,
        label=label_b,
        capsize=3,
        alpha=0.85,
        color="#DD8452",
    )
    ax.set_xticks(x)
    ax.set_xticklabels([f"w={w}" for w in WINDOW_SIZES])
    ax.set_xlabel("Window Size (tokens)")
    ax.set_ylabel("Mean MS Score")
    ax.set_title("Unweighted MS by Window Size")
    ax.legend()

    # Right: freq-weighted per window
    ax = axes[1]
    means_a, means_b, stds_a, stds_b = [], [], [], []
    for w in WINDOW_SIZES:
        key = f"w{w}_weighted"
        va = [r[key] for r in rows_a if r.get(key) is not None]
        vb = [r[key] for r in rows_b if r.get(key) is not None]
        means_a.append(np.mean(va) if va else 0)
        means_b.append(np.mean(vb) if vb else 0)
        stds_a.append(np.std(va) if va else 0)
        stds_b.append(np.std(vb) if vb else 0)

    ax.bar(
        x - bw / 2,
        means_a,
        bw,
        yerr=stds_a,
        label=label_a,
        capsize=3,
        alpha=0.85,
        color="#4C72B0",
    )
    ax.bar(
        x + bw / 2,
        means_b,
        bw,
        yerr=stds_b,
        label=label_b,
        capsize=3,
        alpha=0.85,
        color="#DD8452",
    )
    ax.set_xticks(x)
    ax.set_xticklabels([f"w={w}" for w in WINDOW_SIZES])
    ax.set_xlabel("Window Size (tokens)")
    ax.set_ylabel("Freq-Weighted MS Score")
    ax.set_title("Freq-Weighted MS by Window Size")
    ax.legend()

    fig.suptitle(f"MS Score (LLM) by Window Size: {label_a} vs {label_b}", fontsize=14)
    fig.tight_layout()
    save_comparison_plot(fig, dir_a, dir_b, METRIC_DIR, filename="ms_llm_by_window.png")


# ── Plot 5: Best-window-per-feature (matched + overview combined) ──────


def plot_best_window(rows_a, rows_b, label_a, label_b, dir_a, dir_b):
    """Best-window-per-feature: matched pairs + by-arch comparison."""
    pairs = match_exact(rows_a, rows_b)

    fig, axes = plt.subplots(2, 2, figsize=(18, 14))

    # Top-left: unweighted matched by arch
    if pairs:
        _paired_bar(
            axes[0, 0],
            pairs,
            label_a,
            label_b,
            "mean_score",
            "MS (Best Window, Unweighted)",
            "arch",
        )
        axes[0, 0].set_title("Unweighted: Paired by Architecture")
    else:
        axes[0, 0].text(
            0.5,
            0.5,
            "No matched pairs",
            ha="center",
            va="center",
            transform=axes[0, 0].transAxes,
        )

    # Top-right: unweighted matched scatter
    if pairs:
        ax = axes[0, 1]
        all_a = [ra["mean_score"] for ra, rb in pairs]
        all_b = [rb["mean_score"] for ra, rb in pairs]
        ax.scatter(all_a, all_b, alpha=0.6, s=30, edgecolors="none")
        lo = min(min(all_a), min(all_b))
        hi = max(max(all_a), max(all_b))
        margin = (hi - lo) * 0.05
        ax.plot(
            [lo - margin, hi + margin],
            [lo - margin, hi + margin],
            "k--",
            alpha=0.3,
            label="y=x",
        )
        _, p, n = wilcoxon_test(all_a, all_b)
        diff = np.mean(np.array(all_b) - np.array(all_a))
        ax.set_xlabel(label_a)
        ax.set_ylabel(label_b)
        ax.set_title(f"n={n}, p={p:.4f} ({sig_label(p)}), diff={diff:+.4f}")
        ax.legend()
        ax.set_aspect("equal")
    else:
        axes[0, 1].text(
            0.5,
            0.5,
            "No matched pairs",
            ha="center",
            va="center",
            transform=axes[0, 1].transAxes,
        )

    # Bottom-left: freq-weighted matched by arch
    pairs_w = match_exact(rows_a, rows_b, score_key="weighted_mean_score")
    if pairs_w:
        _paired_bar(
            axes[1, 0],
            pairs_w,
            label_a,
            label_b,
            "weighted_mean_score",
            "MS (Best Window, Freq-Weighted)",
            "arch",
        )
        axes[1, 0].set_title("Freq-Weighted: Paired by Architecture")
    else:
        axes[1, 0].text(
            0.5,
            0.5,
            "No matched pairs",
            ha="center",
            va="center",
            transform=axes[1, 0].transAxes,
        )

    # Bottom-right: top-25% matched by arch
    pairs_t = match_exact(rows_a, rows_b, score_key="top25_mean_score")
    if pairs_t:
        _paired_bar(
            axes[1, 1],
            pairs_t,
            label_a,
            label_b,
            "top25_mean_score",
            "MS (Best Window, Top-25% Freq)",
            "arch",
        )
        axes[1, 1].set_title("Top-25% Freq: Paired by Architecture")
    else:
        axes[1, 1].text(
            0.5,
            0.5,
            "No matched pairs",
            ha="center",
            va="center",
            transform=axes[1, 1].transAxes,
        )

    fig.suptitle(f"Best-Window-Per-Feature MS: {label_a} vs {label_b}", fontsize=14)
    fig.tight_layout()
    save_comparison_plot(
        fig, dir_a, dir_b, METRIC_DIR, filename="ms_llm_best_window.png"
    )


# ── Main ────────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir-a", required=True)
    parser.add_argument("--dir-b", required=True)
    args = parser.parse_args()

    label_a = label_from_dir(args.dir_a)
    label_b = label_from_dir(args.dir_b)

    rows_a = load_ms_scores(args.dir_a)
    rows_b = load_ms_scores(args.dir_b)
    print(f"Loaded: {label_a}={len(rows_a)}, {label_b}={len(rows_b)}")

    if not rows_a or not rows_b:
        print("Not enough data.")
        return

    # 1. Matched pairs (best-window, unweighted)
    pairs = match_exact(rows_a, rows_b)
    plot_matched(pairs, label_a, label_b, args.dir_a, args.dir_b)

    # 2. By config (arch, width)
    plot_by_config(rows_a, rows_b, label_a, label_b, args.dir_a, args.dir_b)

    # 3. Overview (distribution + summary)
    plot_overview(rows_a, rows_b, label_a, label_b, args.dir_a, args.dir_b)

    # 4. Multi-window comparison
    plot_by_window(rows_a, rows_b, label_a, label_b, args.dir_a, args.dir_b)

    # 5. Best-window-per-feature (all aggregation variants)
    plot_best_window(rows_a, rows_b, label_a, label_b, args.dir_a, args.dir_b)

    # --- Frequency-weighted versions of plots 1-3 ---
    has_weighted = any(
        r.get("weighted_mean_score") is not None for r in rows_a + rows_b
    )
    if has_weighted:
        print("\n--- Frequency-weighted MS Score ---")
        wk, wl = "weighted_mean_score", "MS Score (Best Window, Freq-Weighted)"
        pairs_w = match_exact(rows_a, rows_b, score_key=wk)
        plot_matched(
            pairs_w,
            label_a,
            label_b,
            args.dir_a,
            args.dir_b,
            score_key=wk,
            score_label=wl,
            filename="ms_llm_matched_freq_weighted.png",
        )
        plot_by_config(
            rows_a,
            rows_b,
            label_a,
            label_b,
            args.dir_a,
            args.dir_b,
            score_key=wk,
            score_label=wl,
            filename="ms_llm_by_config_freq_weighted.png",
        )
        plot_overview(
            rows_a,
            rows_b,
            label_a,
            label_b,
            args.dir_a,
            args.dir_b,
            score_key=wk,
            score_label=wl,
            filename="ms_llm_overview_freq_weighted.png",
        )

    # --- Top-25% frequency versions ---
    has_top25 = any(r.get("top25_mean_score") is not None for r in rows_a + rows_b)
    if has_top25:
        print("\n--- Top-25% Frequency MS Score ---")
        tk, tl = "top25_mean_score", "MS Score (Best Window, Top-25% Freq)"
        pairs_t = match_exact(rows_a, rows_b, score_key=tk)
        plot_matched(
            pairs_t,
            label_a,
            label_b,
            args.dir_a,
            args.dir_b,
            score_key=tk,
            score_label=tl,
            filename="ms_llm_matched_top25.png",
        )
        plot_by_config(
            rows_a,
            rows_b,
            label_a,
            label_b,
            args.dir_a,
            args.dir_b,
            score_key=tk,
            score_label=tl,
            filename="ms_llm_by_config_top25.png",
        )
        plot_overview(
            rows_a,
            rows_b,
            label_a,
            label_b,
            args.dir_a,
            args.dir_b,
            score_key=tk,
            score_label=tl,
            filename="ms_llm_overview_top25.png",
        )


if __name__ == "__main__":
    main()
