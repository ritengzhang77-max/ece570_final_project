#!/usr/bin/env python3
"""Aggregate metric 6 (FP/FN) for a single training group."""

import argparse

from agg_shared import bar_by_arch, collect_metric, dist_plot

METRIC = "m6_fp_fn"
JSON_FILE = "fp_fn.json"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-dir", required=True)
    args = parser.parse_args()

    records = collect_metric(args.base_dir, JSON_FILE)
    print(f"Found {len(records)} SAEs with {JSON_FILE}")
    if not records:
        return

    bar_by_arch(records, "fp_rate", args.base_dir, METRIC, "FP Rate")
    bar_by_arch(records, "fn_rate", args.base_dir, METRIC, "FN Rate")
    bar_by_arch(records, "fp_plus_fn_rate", args.base_dir, METRIC, "FP+FN Rate")
    dist_plot(records, "fp_rate", args.base_dir, METRIC, "FP Rate", color="#d62728")
    dist_plot(records, "fn_rate", args.base_dir, METRIC, "FN Rate", color="#1f77b4")


if __name__ == "__main__":
    main()
