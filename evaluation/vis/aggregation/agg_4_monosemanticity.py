#!/usr/bin/env python3
"""Aggregate metric 4 (Monosemanticity / DAME) for a single training group."""

import argparse

from agg_shared import bar_by_arch, collect_metric, dist_plot

METRIC = "m4_monosemanticity"
JSON_FILE = "dame.json"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-dir", required=True)
    args = parser.parse_args()

    records = collect_metric(args.base_dir, JSON_FILE)
    print(f"Found {len(records)} SAEs with {JSON_FILE}")
    if not records:
        return

    bar_by_arch(
        records, "token_pairwise_score", args.base_dir, METRIC, "Token Pairwise Score"
    )
    bar_by_arch(
        records,
        "sentence_correlation_score",
        args.base_dir,
        METRIC,
        "Sentence Correlation Score",
    )
    dist_plot(
        records, "token_pairwise_score", args.base_dir, METRIC, "Token Pairwise Score"
    )


if __name__ == "__main__":
    main()
