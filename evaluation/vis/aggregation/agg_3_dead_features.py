#!/usr/bin/env python3
"""Aggregate metric 3 (Dead Features) for a single training group."""

import argparse

from agg_shared import bar_by_arch, collect_metric, dist_plot

METRIC = "m3_dead_features"
JSON_FILE = "dead_features.json"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-dir", required=True)
    args = parser.parse_args()

    records = collect_metric(args.base_dir, JSON_FILE)
    print(f"Found {len(records)} SAEs with {JSON_FILE}")
    if not records:
        return

    bar_by_arch(records, "n_dead", args.base_dir, METRIC, "Dead Feature Count")
    bar_by_arch(
        records, "dead_fraction", args.base_dir, METRIC, "Dead Feature Fraction"
    )
    dist_plot(
        records,
        "dead_fraction",
        args.base_dir,
        METRIC,
        "Dead Feature Fraction",
        color="#d62728",
    )


if __name__ == "__main__":
    main()
