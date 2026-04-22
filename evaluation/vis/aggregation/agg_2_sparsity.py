#!/usr/bin/env python3
"""Aggregate metric 2 (Sparsity) for a single training group."""

import argparse

from agg_shared import bar_by_arch, collect_metric, dist_plot

METRIC = "m2_sparsity"
JSON_FILE = "sparsity.json"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-dir", required=True)
    args = parser.parse_args()

    records = collect_metric(args.base_dir, JSON_FILE)
    print(f"Found {len(records)} SAEs with {JSON_FILE}")
    if not records:
        return

    bar_by_arch(records, "mean_l0", args.base_dir, METRIC, "Mean L0")
    dist_plot(records, "mean_l0", args.base_dir, METRIC, "Mean L0")


if __name__ == "__main__":
    main()
