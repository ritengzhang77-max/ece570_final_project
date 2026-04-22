#!/usr/bin/env python3
"""Aggregate metric 11 (Composition) for a single training group."""

import argparse
from agg_shared import bar_by_arch, collect_metric, dist_plot

METRIC = "m11_composition"
JSON_FILE = "composition.json"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-dir", required=True)
    args = parser.parse_args()

    records = collect_metric(args.base_dir, JSON_FILE)
    print(f"Found {len(records)} SAEs with {JSON_FILE}")
    if not records:
        return

    bar_by_arch(records, "composition_rate", args.base_dir, METRIC, "Composition Rate")
    bar_by_arch(records, "mean_max_cosim", args.base_dir, METRIC, "Mean Max Cosine Sim")
    dist_plot(
        records,
        "composition_rate",
        args.base_dir,
        METRIC,
        "Composition Rate",
        color="#2ca02c",
    )


if __name__ == "__main__":
    main()
