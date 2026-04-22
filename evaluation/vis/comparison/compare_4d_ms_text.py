#!/usr/bin/env python3
"""
Compare MS Score (Text) between two SAE groups.

Four output figures:
  1. ms_text_matched.png — exact-matched pairs, per-arch significance (Wilcoxon).
  2. ms_text_by_config.png — MS score grouped by architecture and by width.
  3. ms_text_overview.png — distribution overlay + overall summary.
  4. ms_text_by_window.png — comparison across all window sizes.

Usage:
    python compare_4d_ms_text.py \
        --dir-a /data/gavin/sae_aiu_post/training_results/gpt2/linear \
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
PRIMARY_WINDOW = "16"
METRIC_DIR = "m4_monosemanticity/ms_text"

# ── Loading ─────────────────────────────────────────────────────────────


def load_ms_scores(base_dir):
    """Load ms_score_text.json for all checkpoints, return list of dicts."""
    ckpts = discover_checkpoints(Path(base_dir))
    rows = []
    for c in ckpts:
        ms_path = c["path"] / "ms_score_text.json"
        if not ms_path.exists():
            continue
        with open(ms_path) as f:
            d = json.load(f)
        p = parse_combo_id(c["combo_id"])
        row = {
            "combo_id": c["combo_id"],
            "config_key": _config_key(c["combo_id"]),
            "arch": base_arch(p["arch"]),
            "width": p["width"],
            "sparsity": p["sparsity"],
            "mean_score": d.get("mean_score"),  # primary window unweighted
            "weighted_mean_score": d.get("weighted_mean_score"),  # freq-weighted
            "median_score": d.get("median_score"),
            "n_dead": d.get("n_dead", 0),
            "n_features": d.get("n_features", 0),
        }
        # Add per-window scores (both unweighted and weighted)
        by_window = d.get("by_window", {})
        for w in WINDOW_SIZES:
            wd = by_window.get(w, {})
            row[f"w{w}"] = wd.get("mean_score")
            row[f"w{w}_wt"] = wd.get("weighted_mean_score")
        rows.append(row)
    return rows


def match_exact(rows_a, rows_b):
    """Match rows by config_key (base_arch + width + sparsity)."""
    map_b = defaultdict(list)
    for r in rows_b:
        map_b[r["config_key"]].append(r)
    pairs = []
    for ra in rows_a:
        for rb in map_b.get(ra["config_key"], []):
            if ra["mean_score"] is not None and rb["mean_score"] is not None:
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


# ── Plot 1: Exact-matched comparison ───────────────────────────────────


def _plot_matched_row(axes, pairs, label_a, label_b, score_field, score_label):
    """Plot one row of matched comparison (arch bars + scatter) for a given score field."""
    by_arch = defaultdict(lambda: ([], []))
    valid_pairs = [
        (ra, rb)
        for ra, rb in pairs
        if ra.get(score_field) is not None and rb.get(score_field) is not None
    ]
    for ra, rb in valid_pairs:
        by_arch[ra["arch"]][0].append(ra[score_field])
        by_arch[ra["arch"]][1].append(rb[score_field])

    all_archs = sorted(by_arch.keys())
    n_archs = len(all_archs)

    # Left: per-architecture paired comparison
    ax = axes[0]
    x = np.arange(n_archs)
    bw = 0.35
    means_a, means_b, stds_a, stds_b = [], [], [], []
    annotations = []
    for arch in all_archs:
        va, vb = by_arch[arch]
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
        ax.text(x[i], y_top + 0.002, ann, ha="center", fontsize=8, fontstyle="italic")
    ax.set_xticks(x)
    ax.set_xticklabels(all_archs, rotation=30, ha="right")
    ax.set_ylabel(score_label)
    ax.set_title(f"{score_label} by Architecture")
    ax.legend()

    # Right: scatter
    ax = axes[1]
    all_a = [ra[score_field] for ra, rb in valid_pairs]
    all_b = [rb[score_field] for ra, rb in valid_pairs]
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
    ax.set_xlabel(f"{label_a}")
    ax.set_ylabel(f"{label_b}")
    ax.set_title(
        f"n={n_overall}, p={p_overall:.4f} ({sig_label(p_overall)}), "
        f"diff={mean_diff:+.4f} ({direction})"
    )
    ax.legend()
    ax.set_aspect("equal")
    return p_overall, mean_diff


def plot_matched(pairs, label_a, label_b, dir_a, dir_b):
    if not pairs:
        print("No exact-matched pairs found, skipping ms_text_matched.png")
        return

    fig, axes = plt.subplots(2, 2, figsize=(18, 14))

    # Top row: unweighted
    p1, d1 = _plot_matched_row(
        axes[0], pairs, label_a, label_b, "mean_score", "Unweighted MS (w=16)"
    )
    # Bottom row: freq-weighted
    p2, d2 = _plot_matched_row(
        axes[1],
        pairs,
        label_a,
        label_b,
        "weighted_mean_score",
        "Freq-Weighted MS (w=16)",
    )

    fig.suptitle(f"MS Text (Exact Match): {label_a} vs {label_b}", fontsize=14)
    fig.tight_layout()
    save_comparison_plot(fig, dir_a, dir_b, METRIC_DIR, filename="ms_text_matched.png")
    print(f"Matched pairs: {len(pairs)}")
    print(f"  Unweighted: p={p1}, diff={d1:+.4f}")
    print(f"  Freq-weighted: p={p2}, diff={d2:+.4f}")


# ── Plot 2: Grouped by config ──────────────────────────────────────────


def _grouped_bar(ax, rows_a, rows_b, label_a, label_b, group_key, score_field, ylabel):
    """Generic grouped bar chart by a grouping key."""

    def group_means(rows):
        by_g = defaultdict(list)
        for r in rows:
            v = r.get(score_field)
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
                x[i] - bw / 2, ma[i] + sa[i] + 0.002, f"n={na}", ha="center", fontsize=7
            )
        if nb:
            ax.text(
                x[i] + bw / 2, mb[i] + sb[i] + 0.002, f"n={nb}", ha="center", fontsize=7
            )
    ax.set_xticks(x)
    rot = 30 if group_key == "arch" else 0
    ax.set_xticklabels(all_keys, rotation=rot, ha="right" if rot else "center")
    ax.set_ylabel(ylabel)
    ax.legend()


def plot_by_config(rows_a, rows_b, label_a, label_b, dir_a, dir_b):
    fig, axes = plt.subplots(2, 2, figsize=(18, 12))

    # Top row: unweighted — by arch and by width
    _grouped_bar(
        axes[0, 0],
        rows_a,
        rows_b,
        label_a,
        label_b,
        "arch",
        "mean_score",
        "Unweighted MS (w=16)",
    )
    axes[0, 0].set_title("Unweighted by Architecture")
    _grouped_bar(
        axes[0, 1],
        rows_a,
        rows_b,
        label_a,
        label_b,
        "width",
        "mean_score",
        "Unweighted MS (w=16)",
    )
    axes[0, 1].set_title("Unweighted by Width")

    # Bottom row: freq-weighted — by arch and by width
    _grouped_bar(
        axes[1, 0],
        rows_a,
        rows_b,
        label_a,
        label_b,
        "arch",
        "weighted_mean_score",
        "Freq-Weighted MS (w=16)",
    )
    axes[1, 0].set_title("Freq-Weighted by Architecture")
    _grouped_bar(
        axes[1, 1],
        rows_a,
        rows_b,
        label_a,
        label_b,
        "width",
        "weighted_mean_score",
        "Freq-Weighted MS (w=16)",
    )
    axes[1, 1].set_title("Freq-Weighted by Width")

    fig.suptitle(f"MS Text (By Config): {label_a} vs {label_b}", fontsize=14)
    fig.tight_layout()
    save_comparison_plot(
        fig, dir_a, dir_b, METRIC_DIR, filename="ms_text_by_config.png"
    )


# ── Plot 3: Overview ───────────────────────────────────────────────────


def plot_overview(rows_a, rows_b, label_a, label_b, dir_a, dir_b):
    fig, axes = plt.subplots(2, 2, figsize=(18, 12))

    for row_idx, (score_field, title_prefix) in enumerate(
        [
            ("mean_score", "Unweighted"),
            ("weighted_mean_score", "Freq-Weighted"),
        ]
    ):
        sa = [r[score_field] for r in rows_a if r.get(score_field) is not None]
        sb = [r[score_field] for r in rows_b if r.get(score_field) is not None]
        if not sa or not sb:
            continue

        # Distribution overlay
        ax = axes[row_idx, 0]
        hi = max(max(sa), max(sb)) + 0.02
        bin_edges = np.linspace(0, hi, 25)
        ax.hist(sa, bins=bin_edges, alpha=0.6, label=label_a)
        ax.hist(sb, bins=bin_edges, alpha=0.6, label=label_b)
        ax.set_xlabel(f"{title_prefix} MS Score (w=16)")
        ax.set_ylabel("Count")
        ax.set_title(f"{title_prefix} Distribution")
        ax.legend()

        # Summary table
        ax = axes[row_idx, 1]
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
        ax.set_title(f"{title_prefix} Summary")

        print(f"\n{title_prefix}:")
        print(f"  {label_a}: mean={np.mean(sa):.4f}, median={np.median(sa):.4f}")
        print(f"  {label_b}: mean={np.mean(sb):.4f}, median={np.median(sb):.4f}")
        print(f"  Mann-Whitney U: p={u_p:.4f} ({sig_label(u_p)})")

    fig.suptitle(f"MS Text (Overview): {label_a} vs {label_b}", fontsize=14)
    fig.tight_layout()
    save_comparison_plot(fig, dir_a, dir_b, METRIC_DIR, filename="ms_text_overview.png")


# ── Plot 4: Multi-window comparison ────────────────────────────────────


def _plot_window_row(axes, rows_a, rows_b, label_a, label_b, suffix, ylabel_prefix):
    """Plot one row: left = by window size, right = size-matched by arch."""
    # Left: overall mean per window
    ax = axes[0]
    means_a, means_b, stds_a, stds_b = [], [], [], []
    for w in WINDOW_SIZES:
        key = f"w{w}{suffix}"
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
    ax.set_xlabel("Window Size")
    ax.set_ylabel(f"{ylabel_prefix} MS Score")
    ax.set_title(f"{ylabel_prefix} by Window Size")
    ax.legend()

    # Right: size-matched by arch at primary window
    ax = axes[1]
    score_field = f"w{PRIMARY_WINDOW}{suffix}"

    def group_by_arch_width(rows):
        g = defaultdict(list)
        for r in rows:
            v = r.get(score_field)
            if v is not None:
                g[(r["arch"], r["width"])].append(v)
        return g

    ga = group_by_arch_width(rows_a)
    gb = group_by_arch_width(rows_b)
    common_keys = sorted(set(ga.keys()) & set(gb.keys()))
    if common_keys:
        by_arch = defaultdict(lambda: ([], []))
        for arch, width in common_keys:
            for va in ga[(arch, width)]:
                for vb in gb[(arch, width)]:
                    by_arch[arch][0].append(va)
                    by_arch[arch][1].append(vb)

        all_archs = sorted(by_arch.keys())
        x = np.arange(len(all_archs))
        ma = [np.mean(by_arch[a][0]) for a in all_archs]
        sa = [np.std(by_arch[a][0]) for a in all_archs]
        mb = [np.mean(by_arch[a][1]) for a in all_archs]
        sb = [np.std(by_arch[a][1]) for a in all_archs]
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
            na = len(by_arch[a][0])
            nb = len(by_arch[a][1])
            ax.text(
                x[i] - bw / 2, ma[i] + sa[i] + 0.002, f"n={na}", ha="center", fontsize=7
            )
            ax.text(
                x[i] + bw / 2, mb[i] + sb[i] + 0.002, f"n={nb}", ha="center", fontsize=7
            )
        ax.set_xticks(x)
        ax.set_xticklabels(all_archs, rotation=30, ha="right")
        ax.set_ylabel(f"{ylabel_prefix} MS (w=16)")
        ax.set_title(f"Size-Matched {ylabel_prefix} by Arch")
        ax.legend()
    else:
        ax.text(
            0.5,
            0.5,
            "No size-matched pairs",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )


def plot_by_window(rows_a, rows_b, label_a, label_b, dir_a, dir_b):
    """Two rows: unweighted and freq-weighted, each with window comparison + size-matched arch."""
    fig, axes = plt.subplots(2, 2, figsize=(18, 12))

    _plot_window_row(axes[0], rows_a, rows_b, label_a, label_b, "", "Unweighted")
    _plot_window_row(axes[1], rows_a, rows_b, label_a, label_b, "_wt", "Freq-Weighted")

    fig.suptitle(
        f"MS Text (Window & Size-Matched): {label_a} vs {label_b}", fontsize=14
    )
    fig.tight_layout()
    save_comparison_plot(
        fig, dir_a, dir_b, METRIC_DIR, filename="ms_text_by_window.png"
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

    # 1. Exact-matched with significance tests
    pairs = match_exact(rows_a, rows_b)
    plot_matched(pairs, label_a, label_b, args.dir_a, args.dir_b)

    # 2. Grouped by config (arch, width)
    plot_by_config(rows_a, rows_b, label_a, label_b, args.dir_a, args.dir_b)

    # 3. Overview (distribution + summary stats)
    plot_overview(rows_a, rows_b, label_a, label_b, args.dir_a, args.dir_b)

    # 4. Multi-window + size-matched comparison
    plot_by_window(rows_a, rows_b, label_a, label_b, args.dir_a, args.dir_b)


if __name__ == "__main__":
    main()
