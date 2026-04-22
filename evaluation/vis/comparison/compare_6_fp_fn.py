#!/usr/bin/env python3
"""
Compare metric 6 (FP/FN rates) between two systematic training groups.

Produces 6 plots:
  - FP/FN rate binned by L0 and EV
  - FP/FN rate grouped by architecture

Usage:
    python compare_6_fp_fn.py \
        --dir-a /data/gavin/sae_aiu_post/training_results/gpt2/linear \
        --dir-b /data/gavin/sae_aiu_post/training_results/gpt2/resnet
"""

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

    rows_a = load_group(args.dir_a, "fp_fn.json", ["fp_rate", "fn_rate"])
    rows_b = load_group(args.dir_b, "fp_fn.json", ["fp_rate", "fn_rate"])
    print(f"Loaded: {label_a}={len(rows_a)}, {label_b}={len(rows_b)}")

    if not rows_a or not rows_b:
        print("Not enough data.")
        return

    for metric_field, metric_label in [("fp_rate", "FP Rate"), ("fn_rate", "FN Rate")]:
        # Binned by L0 and EV
        fig, axes = plt.subplots(1, 2, figsize=(18, 6))
        binned_bar(
            rows_a,
            rows_b,
            label_a,
            label_b,
            metric_field,
            metric_label,
            bin_by="l0",
            ax=axes[0],
        )
        binned_bar(
            rows_a,
            rows_b,
            label_a,
            label_b,
            metric_field,
            metric_label,
            bin_by="ev",
            ax=axes[1],
        )
        fig.suptitle(f"{metric_label}: {label_a} vs {label_b}", fontsize=14)
        fig.tight_layout()
        save_comparison_plot(
            fig,
            args.dir_a,
            args.dir_b,
            "m6_fp_fn",
            filename=f"{metric_field}_by_l0_and_ev.png",
        )

        # By architecture
        fig, ax = plt.subplots(1, 1, figsize=(10, 6))
        arch_bar(rows_a, rows_b, label_a, label_b, metric_field, metric_label, ax=ax)
        fig.suptitle(
            f"{metric_label} by Architecture: {label_a} vs {label_b}", fontsize=14
        )
        fig.tight_layout()
        save_comparison_plot(
            fig,
            args.dir_a,
            args.dir_b,
            "m6_fp_fn",
            filename=f"{metric_field}_by_arch.png",
        )


if __name__ == "__main__":
    main()
