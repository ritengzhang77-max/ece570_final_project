#!/usr/bin/env python3
"""Aggregate metric 1 (Completeness) for a single training group."""

import argparse

from agg_shared import bar_by_arch, collect_metric, dist_plot

METRIC = "m1_completeness"
JSON_FILE = "completeness.json"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-dir", required=True)
    args = parser.parse_args()

    records = collect_metric(args.base_dir, JSON_FILE)
    print(f"Found {len(records)} SAEs with {JSON_FILE}")
    if not records:
        return

    bar_by_arch(
        records, "explained_variance", args.base_dir, METRIC, "Explained Variance"
    )
    bar_by_arch(records, "mse_loss", args.base_dir, METRIC, "MSE Loss")
    dist_plot(
        records, "explained_variance", args.base_dir, METRIC, "Explained Variance"
    )


if __name__ == "__main__":
    main()
