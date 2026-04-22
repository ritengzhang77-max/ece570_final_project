#!/usr/bin/env python3
"""Compare metric 5 (redundancy) between two groups — binned by L0."""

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


def _extract_redundancy(data):
    freq = data.get("frequency_quantile_redundancy", {})
    # Use median quantile as representative
    for q in ["q50", "q_50", "median"]:
        if q in freq:
            qdata = freq[q]
            break
    else:
        # Use first available quantile
        if not freq:
            return None
        qdata = list(freq.values())[len(freq) // 2]

    rp = qdata.get("redundant_pairs", {})
    dec_cos = qdata.get("decoder_cosine_sim", {})
    return {
        "redundant_frac": rp.get("fraction", 0),
        "dec_cosine_mean": dec_cos.get("mean", 0),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir-a", required=True)
    parser.add_argument("--dir-b", required=True)
    args = parser.parse_args()

    label_a = label_from_dir(args.dir_a)
    label_b = label_from_dir(args.dir_b)

    rows_a = load_group(args.dir_a, "redundancy.json", extract_fn=_extract_redundancy)
    rows_b = load_group(args.dir_b, "redundancy.json", extract_fn=_extract_redundancy)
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
        "redundant_frac",
        "Redundant Pair Fraction",
        bin_by="l0",
        ax=axes[0],
    )
    binned_bar(
        rows_a,
        rows_b,
        label_a,
        label_b,
        "dec_cosine_mean",
        "Decoder Cosine Sim (mean)",
        bin_by="l0",
        ax=axes[1],
    )
    fig.suptitle(f"Redundancy: {label_a} vs {label_b}", fontsize=14)
    fig.tight_layout()
    save_comparison_plot(
        fig, args.dir_a, args.dir_b, "m5_redundancy", filename="redundancy_by_l0.png"
    )

    # By architecture
    fig, axes = plt.subplots(1, 2, figsize=(18, 6))
    arch_bar(
        rows_a,
        rows_b,
        label_a,
        label_b,
        "redundant_frac",
        "Redundant Pair Fraction",
        ax=axes[0],
    )
    arch_bar(
        rows_a,
        rows_b,
        label_a,
        label_b,
        "dec_cosine_mean",
        "Decoder Cosine Sim (mean)",
        ax=axes[1],
    )
    fig.suptitle(f"Redundancy by Architecture: {label_a} vs {label_b}", fontsize=14)
    fig.tight_layout()
    save_comparison_plot(
        fig, args.dir_a, args.dir_b, "m5_redundancy", filename="redundancy_by_arch.png"
    )


if __name__ == "__main__":
    main()
