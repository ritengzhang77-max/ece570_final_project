#!/usr/bin/env python3
"""
Compare MS Score (Vision) between two SAE groups.

Three output figures:
  1. ms_matched.png — exact-matched pairs (arch+width+sparsity), per-arch
     significance tests (Wilcoxon signed-rank), and overall comparison.
  2. ms_by_config.png — MS score grouped by architecture and by width.
  3. ms_overview.png — distribution overlay + overall summary.

Usage:
    python compare_4c_ms_vision.py \
        --dir-a /data/gavin/sae_aiu_post/training_results/clip/linear \
        --dir-b /data/gavin/sae_aiu_post/training_results/clip/resnet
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

# ── Loading ─────────────────────────────────────────────────────────────


def load_ms_scores(base_dir):
    """Load ms_score_vision.json for all checkpoints, return list of dicts."""
    ckpts = discover_checkpoints(Path(base_dir))
    rows = []
    for c in ckpts:
        ms_path = c["path"] / "ms_score_vision.json"
        if not ms_path.exists():
            continue
        with open(ms_path) as f:
            d = json.load(f)
        p = parse_combo_id(c["combo_id"])
        rows.append(
            {
                "combo_id": c["combo_id"],
                "config_key": _config_key(c["combo_id"]),
                "arch": base_arch(p["arch"]),
                "width": p["width"],
                "sparsity": p["sparsity"],
                "mean_score": d.get("mean_score"),
                "weighted_mean_score": d.get("weighted_mean_score"),
                "top25_mean_score": d.get("top25_mean_score"),
                "median_score": d.get("median_score"),
                "n_dead": d.get("n_dead", 0),
                "n_features": d.get("n_features", 0),
            }
        )
    return rows


def match_exact(rows_a, rows_b, score_key="mean_score"):
    """Match rows by config_key (base_arch + width + sparsity). Returns list of (row_a, row_b)."""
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
    """Wilcoxon signed-rank test on paired values. Returns (stat, p_value, n)."""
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


# ── Plot 1: Exact-matched comparison ───────────────────────────────────


def _paired_bar(ax, pairs, label_a, label_b, score_key, score_label, group_key):
    """Draw a paired bar chart grouped by group_key, with Wilcoxon annotations."""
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


def plot_matched(
    pairs,
    label_a,
    label_b,
    dir_a,
    dir_b,
    score_key="mean_score",
    score_label="MS Score",
    filename="ms_matched.png",
):
    if not pairs:
        print(f"No exact-matched pairs found, skipping {filename}")
        return

    fig, axes = plt.subplots(1, 3, figsize=(24, 7))

    # Left: by architecture (paired Wilcoxon per arch)
    _paired_bar(axes[0], pairs, label_a, label_b, score_key, score_label, "arch")
    axes[0].set_title(f"Paired by Architecture (Wilcoxon)")

    # Middle: by width (paired Wilcoxon per width)
    _paired_bar(axes[1], pairs, label_a, label_b, score_key, score_label, "width")
    axes[1].set_title(f"Paired by Width (Wilcoxon)")

    # Right: overall paired scatter + diagonal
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
        f"{score_label} — Exact-Matched Pairs (Paired Wilcoxon): {label_a} vs {label_b}",
        fontsize=14,
    )
    fig.tight_layout()
    save_comparison_plot(
        fig, dir_a, dir_b, "m4_monosemanticity/ms_vision", filename=filename
    )
    print(
        f"Matched pairs ({score_label}): {len(pairs)}, overall p={p_overall}, diff={mean_diff:+.4f}"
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
    score_label="MS Score",
    filename="ms_by_config.png",
):
    def group_means(rows, key):
        by_g = defaultdict(list)
        for r in rows:
            if r.get(score_key) is not None:
                by_g[r[key]].append(r[score_key])
        return {k: (np.mean(v), np.std(v), len(v)) for k, v in sorted(by_g.items())}

    fig, axes = plt.subplots(1, 2, figsize=(18, 7))

    # By architecture
    ax = axes[0]
    am_a = group_means(rows_a, "arch")
    am_b = group_means(rows_b, "arch")
    all_archs = sorted(set(am_a.keys()) | set(am_b.keys()))
    x = np.arange(len(all_archs))
    bw = 0.35
    ma = [am_a.get(a, (0, 0, 0))[0] for a in all_archs]
    sa = [am_a.get(a, (0, 0, 0))[1] for a in all_archs]
    mb = [am_b.get(a, (0, 0, 0))[0] for a in all_archs]
    sb = [am_b.get(a, (0, 0, 0))[1] for a in all_archs]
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
    for i, a in enumerate(all_archs):
        na = am_a.get(a, (0, 0, 0))[2]
        nb = am_b.get(a, (0, 0, 0))[2]
        if na:
            ax.text(
                x[i] - bw / 2, ma[i] + sa[i] + 0.005, f"n={na}", ha="center", fontsize=7
            )
        if nb:
            ax.text(
                x[i] + bw / 2, mb[i] + sb[i] + 0.005, f"n={nb}", ha="center", fontsize=7
            )
    ax.set_xticks(x)
    ax.set_xticklabels(all_archs, rotation=30, ha="right")
    ax.set_ylabel(score_label)
    ax.set_title(f"{score_label} by Architecture")
    ax.legend()

    # By width
    ax = axes[1]
    wm_a = group_means(rows_a, "width")
    wm_b = group_means(rows_b, "width")
    all_widths = sorted(set(wm_a.keys()) | set(wm_b.keys()))
    x = np.arange(len(all_widths))
    ma = [wm_a.get(w, (0, 0, 0))[0] for w in all_widths]
    sa = [wm_a.get(w, (0, 0, 0))[1] for w in all_widths]
    mb = [wm_b.get(w, (0, 0, 0))[0] for w in all_widths]
    sb = [wm_b.get(w, (0, 0, 0))[1] for w in all_widths]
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
    for i, w_val in enumerate(all_widths):
        na = wm_a.get(w_val, (0, 0, 0))[2]
        nb = wm_b.get(w_val, (0, 0, 0))[2]
        if na:
            ax.text(
                x[i] - bw / 2, ma[i] + sa[i] + 0.005, f"n={na}", ha="center", fontsize=7
            )
        if nb:
            ax.text(
                x[i] + bw / 2, mb[i] + sb[i] + 0.005, f"n={nb}", ha="center", fontsize=7
            )
    ax.set_xticks(x)
    ax.set_xticklabels(all_widths)
    ax.set_ylabel(score_label)
    ax.set_title(f"{score_label} by Width")
    ax.legend()

    fig.suptitle(
        f"{score_label} — All SAEs, Unpaired: {label_a} vs {label_b}", fontsize=14
    )
    fig.tight_layout()
    save_comparison_plot(
        fig, dir_a, dir_b, "m4_monosemanticity/ms_vision", filename=filename
    )


# ── Plot 3: Overview ───────────────────────────────────────────────────


def plot_overview(
    rows_a,
    rows_b,
    label_a,
    label_b,
    dir_a,
    dir_b,
    score_key="mean_score",
    score_label="MS Score",
    filename="ms_overview.png",
):
    scores_a = [r[score_key] for r in rows_a if r.get(score_key) is not None]
    scores_b = [r[score_key] for r in rows_b if r.get(score_key) is not None]

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # Distribution overlay
    ax = axes[0]
    hi = max(max(scores_a), max(scores_b)) + 0.02
    bin_edges = np.linspace(0, hi, 25)
    ax.hist(scores_a, bins=bin_edges, alpha=0.6, label=label_a)
    ax.hist(scores_b, bins=bin_edges, alpha=0.6, label=label_b)
    ax.set_xlabel(score_label)
    ax.set_ylabel("Count")
    ax.set_title(f"{score_label} Distribution")
    ax.legend()

    # Summary table as text
    ax = axes[1]
    ax.axis("off")
    # Mann-Whitney U for unpaired overall comparison
    u_stat, u_p = stats.mannwhitneyu(scores_a, scores_b, alternative="two-sided")
    lines = [
        f"{'':>20s}  {'Mean':>8s}  {'Median':>8s}  {'Std':>8s}  {'N':>4s}",
        f"{label_a:>20s}  {np.mean(scores_a):8.4f}  {np.median(scores_a):8.4f}  {np.std(scores_a):8.4f}  {len(scores_a):4d}",
        f"{label_b:>20s}  {np.mean(scores_b):8.4f}  {np.median(scores_b):8.4f}  {np.std(scores_b):8.4f}  {len(scores_b):4d}",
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

    fig.suptitle(
        f"{score_label} — Overview (Unpaired Mann-Whitney U): {label_a} vs {label_b}",
        fontsize=14,
    )
    fig.tight_layout()
    save_comparison_plot(
        fig, dir_a, dir_b, "m4_monosemanticity/ms_vision", filename=filename
    )

    print(
        f"\n{score_label} — {label_a}: mean={np.mean(scores_a):.4f}, median={np.median(scores_a):.4f}"
    )
    print(
        f"{score_label} — {label_b}: mean={np.mean(scores_b):.4f}, median={np.median(scores_b):.4f}"
    )
    print(f"Mann-Whitney U: p={u_p:.4f} ({sig_label(u_p)})")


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

    # --- Unweighted (mean_score) ---
    pairs = match_exact(rows_a, rows_b)
    plot_matched(pairs, label_a, label_b, args.dir_a, args.dir_b)
    plot_by_config(rows_a, rows_b, label_a, label_b, args.dir_a, args.dir_b)
    plot_overview(rows_a, rows_b, label_a, label_b, args.dir_a, args.dir_b)

    # --- Frequency-weighted (weighted_mean_score) ---
    has_weighted = any(
        r.get("weighted_mean_score") is not None for r in rows_a + rows_b
    )
    if has_weighted:
        print("\n--- Frequency-weighted MS Score ---")
        wk = "weighted_mean_score"
        wl = "Freq-Weighted MS Score"
        pairs_w = match_exact(rows_a, rows_b, score_key=wk)
        plot_matched(
            pairs_w,
            label_a,
            label_b,
            args.dir_a,
            args.dir_b,
            score_key=wk,
            score_label=wl,
            filename="ms_matched_freq_weighted.png",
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
            filename="ms_by_config_freq_weighted.png",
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
            filename="ms_overview_freq_weighted.png",
        )
    else:
        print("\nNo weighted_mean_score found — skipping frequency-weighted plots.")

    # --- Top-25% frequency (top25_mean_score) ---
    has_top25 = any(r.get("top25_mean_score") is not None for r in rows_a + rows_b)
    if has_top25:
        print("\n--- Top-25% Frequency MS Score ---")
        tk = "top25_mean_score"
        tl = "MS Score (Top-25% Freq)"
        pairs_t = match_exact(rows_a, rows_b, score_key=tk)
        plot_matched(
            pairs_t,
            label_a,
            label_b,
            args.dir_a,
            args.dir_b,
            score_key=tk,
            score_label=tl,
            filename="ms_matched_top25.png",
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
            filename="ms_by_config_top25.png",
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
            filename="ms_overview_top25.png",
        )
    else:
        print("\nNo top25_mean_score found — skipping top-25% plots.")
        print("Re-run run_ms_score_vision.py to generate all score variants.")


if __name__ == "__main__":
    main()
