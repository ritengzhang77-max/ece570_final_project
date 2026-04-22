#!/usr/bin/env python3
"""Aggregate metric 10 (Absorption & Splitting) for a single training group."""

import argparse

from agg_shared import bar_by_arch, collect_metric, dist_plot

METRIC = "m10_absorption_splitting"
JSON_FILE = "absorption_splitting.json"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-dir", required=True)
    args = parser.parse_args()

    records = collect_metric(args.base_dir, JSON_FILE)
    print(f"Found {len(records)} SAEs with {JSON_FILE}")
    if not records:
        return

    bar_by_arch(records, "absorption_score", args.base_dir, METRIC, "Absorption Score")
    bar_by_arch(records, "mean_split_count", args.base_dir, METRIC, "Mean Split Count")
    dist_plot(
        records,
        "absorption_score",
        args.base_dir,
        METRIC,
        "Absorption Score",
        color="#d62728",
    )
    dist_plot(
        records,
        "mean_split_count",
        args.base_dir,
        METRIC,
        "Mean Split Count",
        color="#ff7f0e",
    )


if __name__ == "__main__":
    main()
