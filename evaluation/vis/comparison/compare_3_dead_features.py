#!/usr/bin/env python3
"""Compare metric 3 (dead features) between two groups — binned by L0."""

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from compare_shared import (
    arch_bar,
    binned_bar,
    label_from_dir,
    load_group,
    save_comparison_plot,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir-a", required=True)
    parser.add_argument("--dir-b", required=True)
    args = parser.parse_args()

    label_a = label_from_dir(args.dir_a)
    label_b = label_from_dir(args.dir_b)

    rows_a = [r for r in load_group(args.dir_a) if r.get("dead_features") is not None]
    rows_b = [r for r in load_group(args.dir_b) if r.get("dead_features") is not None]
    print(f"Loaded: {label_a}={len(rows_a)}, {label_b}={len(rows_b)}")

    if not rows_a or not rows_b:
        print("Not enough data.")
        return

    fig, axes = plt.subplots(1, 2, figsize=(18, 6))
    binned_bar(
        rows_a,
        rows_b,
        label_a,
        label_b,
        "dead_features",
        "Dead Features",
        bin_by="l0",
        ax=axes[0],
    )
    binned_bar(
        rows_a,
        rows_b,
        label_a,
        label_b,
        "dead_features",
        "Dead Features",
        bin_by="ev",
        ax=axes[1],
    )
    fig.suptitle(f"Dead Features: {label_a} vs {label_b}", fontsize=14)
    fig.tight_layout()
    save_comparison_plot(
        fig,
        args.dir_a,
        args.dir_b,
        "m3_dead_features",
        filename="dead_features_by_l0_and_ev.png",
    )

    # By architecture
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    arch_bar(rows_a, rows_b, label_a, label_b, "dead_features", "Dead Features", ax=ax)
    fig.suptitle(f"Dead Features by Architecture: {label_a} vs {label_b}", fontsize=14)
    fig.tight_layout()
    save_comparison_plot(
        fig,
        args.dir_a,
        args.dir_b,
        "m3_dead_features",
        filename="dead_features_by_arch.png",
    )


if __name__ == "__main__":
    main()
