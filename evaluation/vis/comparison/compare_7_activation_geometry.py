#!/usr/bin/env python3
"""Compare metric 7 (activation geometry) between two groups — binned by L0."""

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


def _extract_geom(data):
    dec = data.get("decoder", {})
    angle = dec.get("mean_pairwise_angle")
    hole = dec.get("hole_indicator")
    if angle is None or hole is None:
        return None
    return {"mean_pairwise_angle": angle, "hole_indicator": hole}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir-a", required=True)
    parser.add_argument("--dir-b", required=True)
    args = parser.parse_args()

    label_a = label_from_dir(args.dir_a)
    label_b = label_from_dir(args.dir_b)

    rows_a = load_group(
        args.dir_a, "activation_geometry.json", extract_fn=_extract_geom
    )
    rows_b = load_group(
        args.dir_b, "activation_geometry.json", extract_fn=_extract_geom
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
        "mean_pairwise_angle",
        "Mean Pairwise Angle",
        bin_by="l0",
        ax=axes[0],
    )
    binned_bar(
        rows_a,
        rows_b,
        label_a,
        label_b,
        "hole_indicator",
        "Hole Indicator",
        bin_by="l0",
        ax=axes[1],
    )
    fig.suptitle(f"Activation Geometry: {label_a} vs {label_b}", fontsize=14)
    fig.tight_layout()
    save_comparison_plot(
        fig,
        args.dir_a,
        args.dir_b,
        "m7_activation_geometry",
        filename="geometry_by_l0.png",
    )

    # By architecture
    fig, axes = plt.subplots(1, 2, figsize=(18, 6))
    arch_bar(
        rows_a,
        rows_b,
        label_a,
        label_b,
        "mean_pairwise_angle",
        "Mean Pairwise Angle",
        ax=axes[0],
    )
    arch_bar(
        rows_a, rows_b, label_a, label_b, "hole_indicator", "Hole Indicator", ax=axes[1]
    )
    fig.suptitle(
        f"Activation Geometry by Architecture: {label_a} vs {label_b}", fontsize=14
    )
    fig.tight_layout()
    save_comparison_plot(
        fig,
        args.dir_a,
        args.dir_b,
        "m7_activation_geometry",
        filename="geometry_by_arch.png",
    )


if __name__ == "__main__":
    main()
