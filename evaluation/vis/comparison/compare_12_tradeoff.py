#!/usr/bin/env python3
"""
Merged m1+m2: L0 vs EV tradeoff scatter plot.

Since L0 (sparsity) and EV (completeness) are naturally in tradeoff,
this combines them into a single view instead of separate plots.

Produces:
  - tradeoff.png       : all SAEs from both groups, colored by architecture
  - tradeoff_matched.png : exact-matched pairs connected by lines (if available)

Usage:
    python compare_12_tradeoff.py \
        --dir-a /data/gavin/sae_aiu_post/training_results/gpt2/linear \
        --dir-b /data/gavin/sae_aiu_post/training_results/gpt2/resnet
"""

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from compare_shared import (
    _config_key,
    _load_reconstruction,
    base_arch,
    label_from_dir,
    load_group,
    match_checkpoints,
    parse_combo_id,
    save_comparison_plot,
)

# Architecture colors (consistent across plots)
ARCH_COLORS = {
    "standard": "#1f77b4",
    "gated": "#ff7f0e",
    "jumprelu": "#2ca02c",
    "topk": "#d62728",
    "top_k": "#d62728",
    "matryoshka_topk": "#9467bd",
}

GROUP_MARKERS = {"a": "o", "b": "^"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir-a", required=True)
    parser.add_argument("--dir-b", required=True)
    args = parser.parse_args()

    label_a = label_from_dir(args.dir_a)
    label_b = label_from_dir(args.dir_b)

    rows_a = load_group(args.dir_a)
    rows_b = load_group(args.dir_b)
    print(f"Loaded: {label_a}={len(rows_a)}, {label_b}={len(rows_b)}")

    if not rows_a and not rows_b:
        print("No data.")
        return

    # ── Plot 1: All SAEs, colored by architecture ────────────────────────
    fig, ax = plt.subplots(figsize=(12, 8))

    for group_label, rows, marker, group_name in [
        (label_a, rows_a, "o", "a"),
        (label_b, rows_b, "^", "b"),
    ]:
        # Group by architecture for legend
        by_arch = {}
        for r in rows:
            arch = r["arch"]
            by_arch.setdefault(arch, []).append(r)

        for arch, arch_rows in sorted(by_arch.items()):
            l0s = [r["l0"] for r in arch_rows]
            evs = [r["ev"] for r in arch_rows]
            color = ARCH_COLORS.get(arch, "#999999")
            ax.scatter(
                l0s,
                evs,
                c=color,
                marker=marker,
                s=60,
                alpha=0.7,
                edgecolors="white",
                linewidths=0.5,
                label=f"{group_label} / {arch}",
            )

    ax.set_xscale("log")
    ax.invert_xaxis()
    ax.set_xlabel("L0 (Sparsity) — sparser →", fontsize=12)
    ax.set_ylabel("Explained Variance", fontsize=12)
    ax.set_title(
        f"L0 vs EV Tradeoff: {label_a} vs {label_b}  (top-right = better)",
        fontsize=14,
    )
    ax.legend(fontsize=8, loc="lower left", ncol=2)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    save_comparison_plot(fig, args.dir_a, args.dir_b, "m1_m2", filename="tradeoff.png")

    # ── Plot 2: Matched pairs with connecting lines ──────────────────────
    pairs = match_checkpoints(args.dir_a, args.dir_b, mode="exact")
    if not pairs:
        print("No exact-matched pairs for tradeoff_matched plot.")
        return

    # Load recon metrics for matched pairs (prefers core.json)
    matched = []
    for ca, cb in pairs:
        ra = _load_reconstruction(ca["path"])
        rb = _load_reconstruction(cb["path"])
        if not ra or not rb:
            continue
        l0_a, ev_a = ra.get("l0"), ra.get("explained_variance")
        l0_b, ev_b = rb.get("l0"), rb.get("explained_variance")
        if None in (l0_a, ev_a, l0_b, ev_b):
            continue
        pa = parse_combo_id(ca["combo_id"])
        matched.append(
            {
                "arch": base_arch(pa["arch"]),
                "l0_a": l0_a,
                "ev_a": ev_a,
                "l0_b": l0_b,
                "ev_b": ev_b,
                "combo_a": ca["combo_id"],
                "combo_b": cb["combo_id"],
            }
        )

    if not matched:
        print("No valid matched pairs with recon metrics.")
        return

    print(f"Matched pairs: {len(matched)}")

    fig, ax = plt.subplots(figsize=(12, 8))

    # Draw connecting lines and points
    for m in matched:
        color = ARCH_COLORS.get(m["arch"], "#999999")
        # Line connecting the pair
        ax.plot(
            [m["l0_a"], m["l0_b"]],
            [m["ev_a"], m["ev_b"]],
            color=color,
            alpha=0.3,
            linewidth=1,
            zorder=1,
        )

    # Draw points on top
    for group_label, l0_key, ev_key, marker in [
        (label_a, "l0_a", "ev_a", "o"),
        (label_b, "l0_b", "ev_b", "^"),
    ]:
        by_arch = {}
        for m in matched:
            by_arch.setdefault(m["arch"], []).append(m)
        for arch, arch_ms in sorted(by_arch.items()):
            l0s = [m[l0_key] for m in arch_ms]
            evs = [m[ev_key] for m in arch_ms]
            color = ARCH_COLORS.get(arch, "#999999")
            ax.scatter(
                l0s,
                evs,
                c=color,
                marker=marker,
                s=70,
                alpha=0.8,
                edgecolors="white",
                linewidths=0.5,
                label=f"{group_label} / {arch}",
                zorder=2,
            )

    ax.set_xscale("log")
    ax.invert_xaxis()
    ax.set_xlabel("L0 (Sparsity) — sparser →", fontsize=12)
    ax.set_ylabel("Explained Variance", fontsize=12)
    ax.set_title(
        f"L0 vs EV Tradeoff (Matched Pairs): {label_a} vs {label_b}  (top-right = better)\n"
        f"Lines connect same config (arch + width + sparsity)",
        fontsize=13,
    )

    # Deduplicate legend entries
    handles, labels = ax.get_legend_handles_labels()
    seen = {}
    unique_handles, unique_labels = [], []
    for h, l in zip(handles, labels):
        if l not in seen:
            seen[l] = True
            unique_handles.append(h)
            unique_labels.append(l)
    ax.legend(unique_handles, unique_labels, fontsize=8, loc="lower left", ncol=2)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    save_comparison_plot(
        fig, args.dir_a, args.dir_b, "m1_m2", filename="tradeoff_matched.png"
    )


if __name__ == "__main__":
    main()
