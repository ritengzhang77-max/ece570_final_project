#!/usr/bin/env python3
"""Compare metric 9 (mean direction divergence) between two groups — binned by L0."""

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


def _extract_direction(data):
    div = data.get("divergences", {})
    enc = div.get("encoder", {}).get("mean")
    dec = div.get("decoder", {}).get("mean")
    if enc is None or dec is None:
        return None
    return {"enc_divergence": enc, "dec_divergence": dec}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir-a", required=True)
    parser.add_argument("--dir-b", required=True)
    args = parser.parse_args()

    label_a = label_from_dir(args.dir_a)
    label_b = label_from_dir(args.dir_b)

    rows_a = load_group(
        args.dir_a, "mean_direction.json", extract_fn=_extract_direction
    )
    rows_b = load_group(
        args.dir_b, "mean_direction.json", extract_fn=_extract_direction
    )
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
        "enc_divergence",
        "Encoder Divergence",
        bin_by="l0",
        ax=axes[0],
    )
    binned_bar(
        rows_a,
        rows_b,
        label_a,
        label_b,
        "dec_divergence",
        "Decoder Divergence",
        bin_by="l0",
        ax=axes[1],
    )
    fig.suptitle(f"Mean Direction: {label_a} vs {label_b}", fontsize=14)
    fig.tight_layout()
    save_comparison_plot(
        fig,
        args.dir_a,
        args.dir_b,
        "m9_mean_direction",
        filename="mean_direction_by_l0.png",
    )

    # By architecture
    fig, axes = plt.subplots(1, 2, figsize=(18, 6))
    arch_bar(
        rows_a,
        rows_b,
        label_a,
        label_b,
        "enc_divergence",
        "Encoder Divergence",
        ax=axes[0],
    )
    arch_bar(
        rows_a,
        rows_b,
        label_a,
        label_b,
        "dec_divergence",
        "Decoder Divergence",
        ax=axes[1],
    )
    fig.suptitle(f"Mean Direction by Architecture: {label_a} vs {label_b}", fontsize=14)
    fig.tight_layout()
    save_comparison_plot(
        fig,
        args.dir_a,
        args.dir_b,
        "m9_mean_direction",
        filename="mean_direction_by_arch.png",
    )


if __name__ == "__main__":
    main()
