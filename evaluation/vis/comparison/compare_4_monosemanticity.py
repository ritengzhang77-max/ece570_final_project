#!/usr/bin/env python3
"""Compare metric 4 (DAME monosemanticity) between two groups — binned by L0."""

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


def _extract_dame(data):
    s = data.get("summary", {})
    tok = s.get("token_metrics", {})
    sen = s.get("sentence_metrics", {})
    tp = tok.get("pairwise")
    tc = tok.get("correlation")
    sp = sen.get("pairwise")
    sc = sen.get("correlation")
    if any(v is None for v in [tp, tc, sp, sc]):
        return None
    return {
        "token_pairwise": tp,
        "token_correlation": tc,
        "sentence_pairwise": sp,
        "sentence_correlation": sc,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir-a", required=True)
    parser.add_argument("--dir-b", required=True)
    args = parser.parse_args()

    label_a = label_from_dir(args.dir_a)
    label_b = label_from_dir(args.dir_b)

    rows_a = load_group(args.dir_a, "dame_results.json", extract_fn=_extract_dame)
    rows_b = load_group(args.dir_b, "dame_results.json", extract_fn=_extract_dame)
    print(f"Loaded: {label_a}={len(rows_a)}, {label_b}={len(rows_b)}")

    if not rows_a or not rows_b:
        print("Not enough data.")
        return

    fields = [
        ("token_pairwise", "Token Pairwise"),
        ("token_correlation", "Token Correlation"),
        ("sentence_pairwise", "Sentence Pairwise"),
        ("sentence_correlation", "Sentence Correlation"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(18, 12))
    for ax, (field, label) in zip(axes.flat, fields):
        binned_bar(rows_a, rows_b, label_a, label_b, field, label, bin_by="l0", ax=ax)
    fig.suptitle(f"DAME: {label_a} vs {label_b}", fontsize=14)
    fig.tight_layout()
    save_comparison_plot(
        fig,
        args.dir_a,
        args.dir_b,
        "m4_monosemanticity/dame",
        filename="dame_by_l0.png",
    )

    # By architecture
    fig, axes = plt.subplots(2, 2, figsize=(18, 12))
    for ax, (field, label) in zip(axes.flat, fields):
        arch_bar(rows_a, rows_b, label_a, label_b, field, label, ax=ax)
    fig.suptitle(f"DAME by Architecture: {label_a} vs {label_b}", fontsize=14)
    fig.tight_layout()
    save_comparison_plot(
        fig,
        args.dir_a,
        args.dir_b,
        "m4_monosemanticity/dame",
        filename="dame_by_arch.png",
    )


if __name__ == "__main__":
    main()
