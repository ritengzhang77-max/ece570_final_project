#!/usr/bin/env python3
"""Compare metric 8 (angular distance) between two groups — binned by L0."""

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


def _extract_angular(data):
    s = data.get("summary", {})
    p100 = s.get("percentile_100", {})
    ei = p100.get("encoder_to_input", {})
    di = p100.get("decoder_to_input", {})
    ed = p100.get("encoder_to_decoder", {})
    vals = {
        "enc_to_input": ei.get("mean"),
        "dec_to_input": di.get("mean"),
        "enc_to_dec": ed.get("mean"),
    }
    if any(v is None for v in vals.values()):
        return None
    return vals


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir-a", required=True)
    parser.add_argument("--dir-b", required=True)
    args = parser.parse_args()

    label_a = label_from_dir(args.dir_a)
    label_b = label_from_dir(args.dir_b)

    rows_a = load_group(
        args.dir_a, "angular_distance.json", extract_fn=_extract_angular
    )
    rows_b = load_group(
        args.dir_b, "angular_distance.json", extract_fn=_extract_angular
    )
    print(f"Loaded: {label_a}={len(rows_a)}, {label_b}={len(rows_b)}")

    if not rows_a or not rows_b:
        print("Not enough data.")
        return

    fields = [
        ("enc_to_input", "Encoder→Input Angle"),
        ("dec_to_input", "Decoder→Input Angle"),
        ("enc_to_dec", "Encoder→Decoder Angle"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(22, 6))
    for ax, (field, label) in zip(axes, fields):
        binned_bar(rows_a, rows_b, label_a, label_b, field, label, bin_by="l0", ax=ax)
    fig.suptitle(f"Angular Distance: {label_a} vs {label_b}", fontsize=14)
    fig.tight_layout()
    save_comparison_plot(
        fig,
        args.dir_a,
        args.dir_b,
        "m8_angular_distance",
        filename="angular_distance_by_l0.png",
    )

    # By architecture
    fig, axes = plt.subplots(1, 3, figsize=(22, 6))
    for ax, (field, label) in zip(axes, fields):
        arch_bar(rows_a, rows_b, label_a, label_b, field, label, ax=ax)
    fig.suptitle(
        f"Angular Distance by Architecture: {label_a} vs {label_b}", fontsize=14
    )
    fig.tight_layout()
    save_comparison_plot(
        fig,
        args.dir_a,
        args.dir_b,
        "m8_angular_distance",
        filename="angular_distance_by_arch.png",
    )


if __name__ == "__main__":
    main()
